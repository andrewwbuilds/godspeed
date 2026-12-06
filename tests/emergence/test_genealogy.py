import json
import time

import numpy as np
import polars as pl
import pytest

from emergence import genealogy as G
from emergence.evidence import EvidenceLevel
from emergence.store import EventStore
from mocks.analytics_fixtures import lineage
from mocks.analytics_fixtures.base import make_births, make_events


def _truth_generation(parent):
    out = {}
    for a in parent:
        d, p = 0, parent[a]
        while p is not None:
            d, p = d + 1, parent[p]
        out[a] = d
    return out


def _truth_children(parent):
    ch = {a: [] for a in parent}
    for a, p in parent.items():
        if p is not None:
            ch[p].append(a)
    return ch


def _truth_descendants(ch, a):
    out, stack = [], list(ch[a])
    while stack:
        x = stack.pop()
        out.append(x)
        stack.extend(ch[x])
    return sorted(out)


def _visible(bundle, tr):
    """Agents the genealogy can see: founders without a birth row appear only via children."""
    if bundle.params["log_founders"]:
        return dict(tr["parent"])
    has_kids = {p for p in tr["parent"].values() if p is not None}
    return {a: p for a, p in tr["parent"].items() if p is not None or a in has_kids}


@pytest.fixture(scope="module", params=[True, False], ids=["founders_logged", "founders_implicit"])
def bundle(request):
    return lineage.generate("planted", seed=3, log_founders=request.param)


def test_queries_match_planted_truth_exactly(bundle):
    g = G.build(bundle.store())
    assert g is not None
    for w, tr in bundle.truth.items():
        parent = _visible(bundle, tr)
        gen = _truth_generation(parent)
        ch = _truth_children(parent)
        idx = g.select(world_id=w)
        assert sorted(g.agent[idx].tolist()) == sorted(parent)
        for a, p in parent.items():
            assert g.parent_of(w, a) == p
            assert g.root_of(w, a) == tr["root"][a]
            assert g.generation_of(w, a) == gen[a]
            assert g.children(w, a) == sorted(ch[a])
        rng = np.random.default_rng(w)
        for a in rng.choice(list(parent), 15, replace=False).tolist():
            anc, p = [], parent[a]
            while p is not None:
                anc.append(p)
                p = parent[p]
            assert g.ancestors(w, a) == anc
            assert g.descendants(w, a) == _truth_descendants(ch, a)
            assert g.descendants(w, a, max_depth=1) == sorted(ch[a])
        desc = g.descendant_counts()
        for i in idx[:40].tolist():
            a = int(g.agent[i])
            assert desc[i] == len(_truth_descendants(ch, a))


def test_extinction_and_persistence_match_truth(bundle):
    s = bundle.store()
    g = G.build(s)
    lin = g.lineages()
    for w, tr in bundle.truth.items():
        vis = _visible(bundle, tr)
        lw = lin.filter(pl.col("world_id") == w)
        assert sorted(lw["root_id"].to_list()) == sorted(f for f in tr["founders"] if f in vis)
        ext = {r["root_id"]: r for r in lw.filter(pl.col("extinct")).iter_rows(named=True)}
        truth_ext = {k: v for k, v in tr["extinct"].items() if k in vis}
        assert set(ext) == set(truth_ext)
        for root, t in truth_ext.items():
            assert ext[root]["extinction_tick"] == t["tick"]
            assert ext[root]["size"] == t["size"]
            assert tr["death_tick"][ext[root]["last_death_agent"]] == t["tick"]
        for r in lw.filter(~pl.col("extinct")).iter_rows(named=True):
            members = [a for a, rt in tr["root"].items() if rt == r["root_id"]]
            assert r["living"] == sum(a not in tr["death_tick"] for a in members)
            first = min(
                tr["birth_tick"][a]
                for a in members
                if a in vis and (bundle.params["log_founders"] or tr["parent"][a] is not None)
            )
            assert r["persistence"] == g.end_tick - first
    fs = G.extinction_findings(g, s, max_findings=None)
    n_ext = sum(
        len([k for k in t["extinct"] if k in _visible(bundle, t)]) for t in bundle.truth.values()
    )
    assert len(fs) == n_ext
    for f in fs:
        assert f.evidence_level is EvidenceLevel.OBSERVED_EVENT
        ev = f.events[0]
        tr = bundle.truth[ev.world_id]
        assert tr["death_tick"][ev.agent_id] == ev.tick == f.metrics["extinction_tick"]
        assert f.data_label.value == "SYNTHETIC"
        json.dumps(f.to_dict(), allow_nan=False)


def test_living_counts_over_time_match_brute_force(bundle):
    g = G.build(bundle.store())
    ticks = [0, 1, 10, 37, 60, 119]
    sizes = g.lineage_sizes_over_time(ticks=ticks, top_k=None)
    for w, tr in bundle.truth.items():
        for t in ticks:
            vis = _visible(bundle, tr)
            for root in [f for f in tr["founders"] if f in vis]:
                members = [a for a, rt in tr["root"].items() if rt == root and a in vis]
                born = [a for a in members if tr["birth_tick"][a] <= t]
                alive = [a for a in born if tr["death_tick"].get(a, 10**9) > t]
                row = sizes.filter(
                    (pl.col("world_id") == w) & (pl.col("root_id") == root) & (pl.col("tick") == t)
                )
                assert row["living"].item() == len(alive)
                assert row["ever_born"].item() == len(born)
        lp = g.living_per_lineage(60).filter(pl.col("world_id") == w)
        tot = sizes.filter((pl.col("world_id") == w) & (pl.col("tick") == 60))["living"].sum()
        assert lp["living"].sum() == tot
    top = g.lineage_sizes_over_time(top_k=2)
    assert top.group_by("world_id").agg(pl.col("root_id").n_unique())["root_id"].max() <= 2


def test_tree_filters_and_json(bundle):
    g = G.build(bundle.store())
    tr = bundle.truth[1]
    a = next(
        x for x, p in tr["parent"].items() if p is not None and _truth_children(tr["parent"])[x]
    )
    t = g.tree(world_id=1, agent_id=a)
    ids = {n["agent_id"] for n in t["nodes"]}
    expect = {a, *g.ancestors(1, a), *g.descendants(1, a)}
    assert ids == expect
    assert len(t["edges"]) == len(ids) - 1  # a path plus a subtree is itself a tree
    json.dumps(t, allow_nan=False)
    root = tr["root"][a]
    lin = g.tree(world_id=1, lineage=root)
    assert {n["agent_id"] for n in lin["nodes"]} == {x for x, r in tr["root"].items() if r == root}
    g1 = g.tree(world_id=1, generation=(1, 2))
    assert all(1 <= n["generation"] <= 2 for n in g1["nodes"])
    small = g.tree(max_nodes=5)
    assert small["truncated"] and len(small["nodes"]) == 5 and small["n_matching"] == g.n
    assert all(n["generation"] == 0 for n in small["nodes"])


def test_world_filter_and_reused_ids():
    b = lineage.generate("planted", seed=5, n_worlds=2)
    frames = {k: pl.from_arrow(v) for k, v in b.arrow_tables().items()}
    founder = b.truth[0]["founders"][0]
    assert founder in b.truth[1]["parent"]  # the same id exists in both worlds
    g_all = G.build(EventStore.from_frames(**frames))
    g1 = G.build(EventStore.from_frames(world_id=1, **frames))
    assert set(np.unique(g1.world)) == {1}
    assert g1.n == len(b.truth[1]["parent"])
    assert g_all.descendants(1, founder) == g1.descendants(1, founder)
    with pytest.raises(KeyError):
        g_all.tree(agent_id=founder)  # ambiguous without world_id


def test_summary_json_and_unavailable():
    s = lineage.generate("planted", seed=2).store()
    out = G.summary(s)
    json.dumps(out, allow_nan=False)
    assert out["status"] == "ok" and out["data_label"] == "SYNTHETIC"
    assert min(20, sum(w["n_extinct"] for w in out["worlds"])) == len(out["findings"])
    ev = make_events(0, [1, 2], "move", [1, 2], row=0.0, col=0.0)
    empty = EventStore.from_frames(events=ev)
    assert G.summary(empty)["status"] == "unavailable"
    assert G.build(empty) is None


def test_small_exact_case_and_cycles():
    births = make_births(0, [0, 0, 1, 2, 2, 3], [None, None, 1, 1, 3, 4], [1, 2, 3, 4, 5, 6])
    deaths = make_events(0, [5, 7, 9], "death", [3, 4, 6])
    g = G.Genealogy.from_frames(births, deaths.select("world_id", "tick", "agent_id"), end_tick=10)
    assert g.ancestors(0, 6) == [4, 1]
    assert g.descendants(0, 1) == [3, 4, 5, 6]
    assert g.generation_of(0, 6) == 2 and g.root_of(0, 5) == 1
    lin = {r["root_id"]: r for r in g.lineages().iter_rows(named=True)}
    assert lin[1]["size"] == 5 and lin[1]["living"] == 2 and not lin[1]["extinct"]
    assert lin[2]["size"] == 1 and lin[2]["persistence"] == 10
    deaths2 = make_events(0, [5, 7, 9, 8, 8, 8], "death", [3, 4, 6, 1, 2, 5])
    g2 = G.Genealogy.from_frames(
        births, deaths2.select("world_id", "tick", "agent_id"), end_tick=10
    )
    lin2 = {r["root_id"]: r for r in g2.lineages().iter_rows(named=True)}
    assert lin2[1]["extinct"] and lin2[1]["extinction_tick"] == 9
    assert lin2[1]["last_death_agent"] == 6 and lin2[1]["persistence"] == 9
    assert lin2[2]["extinction_tick"] == 8
    with pytest.raises(G.GenealogyError):
        G.pointer_jump(np.array([1, 2, 0, -1]))
    with pytest.raises(G.GenealogyError):
        G.Genealogy.from_frames(make_births(0, [0, 1], [2, 1], [1, 2]))


def test_pointer_jumping_scales_vectorized():
    rng = np.random.default_rng(0)
    n = 200_000
    parent = np.full(n, -1, dtype=np.int64)
    parent[100:] = (rng.random(n - 100) * np.arange(100, n)).astype(np.int64)
    parent[1000:21000] = np.arange(999, 20999)  # a 20k-deep chain
    t = time.perf_counter()
    root, depth = G.pointer_jump(parent)
    dt = time.perf_counter() - t
    assert np.all(parent[root] == -1)
    assert depth[20999] == depth[999] + 20000
    nz = parent >= 0
    assert np.all(depth[nz] == depth[parent[nz]] + 1)
    assert dt < 2.0
