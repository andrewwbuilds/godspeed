"""Social analytics (brief section 15): exact unit tests on hand-made SYNTHETIC events, SBM
community recovery, and detector calibration on SYNTHETIC fixtures (FPR on matched nulls,
power on planted structure)."""

import json

import networkx as nx
import numpy as np
import polars as pl
import pytest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from emergence import social as S
from mocks.analytics_fixtures import social as F
from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_births, make_events
from mocks.analytics_fixtures.calibration import run_case


def _store(events, births=None):
    return FixtureBundle("hand", "planted", 0, {}, {}, concat_events(events), births).store()


def _moves(world, positions):
    """positions: {agent: [(tick, row, col), ...]} -> move events."""
    rows = [(t, a, r, c) for a, ps in positions.items() for t, r, c in ps]
    t, a, r, c = (np.array(x) for x in zip(*rows, strict=True))
    return make_events(world, t, "move", a, row=r, col=c)


# ---------------------------------------------------------------------------------------------
# calibration (SYNTHETIC fixtures): FPR on matched nulls, power on planted structure
N_NULL, MAX_FP, N_POWER, MIN_POWER = 200, 18, 50, 40


# slowest first so pytest-xdist packs workers well
@pytest.mark.parametrize(
    "case", sorted(F.CALIBRATION_CASES, key=lambda c: c.expect_detect), ids=lambda c: c.name
)
def test_calibration(case):
    if case.expect_detect:
        res = run_case(case, N_POWER, seed0=10_000)
        assert res.detected >= MIN_POWER, res.as_row()
    else:
        res = run_case(case, N_NULL, seed0=20_000)
        assert res.detected <= MAX_FP, res.as_row()


def test_modularity_fires_on_proximity_only_clustering():
    """Documented behaviour: modularity vs the configuration model is not a proximity control."""
    res = run_case(F.PROXIMITY_MODULARITY_CASE, 20, seed0=30_000)
    assert res.detected >= 16, res.as_row()


# ---------------------------------------------------------------------------------------------
# graph construction
def test_interaction_events_directions_and_filters():
    ev = [
        make_events(0, [1], "give", [1], [2], payload={"item": "food", "amount": [1.0]}),
        make_events(0, [2], "receive", [3], [1], payload={"symbol": [4]}),  # 1 -> 3
        make_events(0, [3], "attack", [2], [3]),
        make_events(0, [4], "manipulate", [2], None),  # no target agent: ignored
        make_events(0, [5], "give", [4], [4], payload={"item": "x", "amount": [1.0]}),  # self
        make_events(0, [6], "move", [1], row=0.0, col=0.0),
    ]
    ie = S.interaction_events(_store(ev))
    assert ie.select("tick", "src", "dst", "kind").rows() == [
        (1, 1, 2, "give"),
        (2, 1, 3, "receive"),
        (3, 2, 3, "attack"),
    ]


def test_interaction_graph_typed_weighted_directed():
    ev = [
        make_events(0, [1, 2, 3], "give", [1, 2, 1], [2, 1, 2], payload={"item": "f"}),
        make_events(0, [4], "receive", [2], [1], payload={"symbol": [0]}),  # 1 -> 2
        make_events(1, [1], "attack", [5], [6]),
    ]
    st = _store(ev)
    und = S.interaction_graph(st)
    assert set(und) == {0, 1}
    e = und[0][1][2]
    assert (e["weight"], e["n_give"], e["n_receive"]) == (4, 3, 1)
    assert und[1][5][6]["n_attack"] == 1
    di = S.interaction_graph(st, directed=True)[0]
    assert di[1][2]["weight"] == 3 and di[2][1]["weight"] == 1
    assert di[1][2]["n_receive"] == 1 and di[2][1]["n_receive"] == 0
    unw = S.interaction_graph(st, weighted=False)[0]
    assert unw[1][2]["weight"] == 1
    assert S.interaction_graph(st, kinds=("attack",))[0].number_of_edges() == 0


def test_proximity_edges_and_exposure_exact():
    pos = {
        1: [(t, 0, 0) for t in range(6)],
        2: [(t, 0, 1) for t in range(4)] + [(t, 0, 9) for t in (4, 5)],
        3: [(t, 9, 9) for t in range(6)],
    }
    st = _store([_moves(0, pos)])
    pe = S.proximity_edges(st, radius=1.5, min_ticks=3)
    assert pe.select("a", "b", "ticks").rows() == [(1, 2, 4)]
    assert S.proximity_edges(st, radius=1.5, min_ticks=5).height == 0
    g = S.position_grids(st)[0]
    ex = S.exposure_matrix(g, 1.5)
    assert ex[0, 1] == ex[1, 0] == 4 and ex[0, 2] == 0 and ex[1, 1] == 0
    gr = S.interaction_graph(st, proximity=(1.5, 3))[0]
    assert gr[1][2]["n_proximity"] == 4 and gr[1][2]["weight"] == 4


def test_position_grid_forward_fill_and_staleness():
    st = _store([_moves(0, {1: [(0, 1, 1), (10, 2, 2)], 2: [(t, 5, 5) for t in range(11)]})])
    g = S.position_grids(st, max_stale=3)[0]
    i1 = g.agent_index([1])[0]
    assert g.agent_index([99])[0] == -1
    assert np.allclose(g.xy[g.tick_index([2])[0], i1], [1, 1])
    assert np.isnan(g.xy[g.tick_index([5])[0], i1]).all()
    assert np.allclose(g.xy[g.tick_index([10])[0], i1], [2, 2])
    m = S.colocated_with(g, g.tick_index([0, 5]), g.agent_index([2, 2]), 10.0)
    assert m[0, i1] and not m[1, i1] and not m[:, g.agent_index([2])[0]].any()


# ---------------------------------------------------------------------------------------------
# metrics
def test_communities_recover_planted_sbm():
    sizes = [15, 15, 15, 15]
    p = np.full((4, 4), 0.02) + np.eye(4) * 0.48
    for seed in range(3):
        g = nx.stochastic_block_model(sizes, p.tolist(), seed=seed)
        part = S.detect_communities(g, seed=seed)
        truth = [g.nodes[n]["block"] for n in sorted(g)]
        pred = [part[n] for n in sorted(g)]
        assert adjusted_rand_score(truth, pred) > 0.9
        assert normalized_mutual_info_score(truth, pred) > 0.9


def test_modularity_two_triangles_exact():
    g = nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    part = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    assert S.modularity(g, part) == pytest.approx(6 / 7 - 0.5)
    assert S.detect_communities(g) in (part, {n: 1 - c for n, c in part.items()})


def test_spectral_modularity_disjoint_cliques():
    w = np.zeros((6, 6))
    w[:3, :3] = 1
    w[3:, 3:] = 1
    np.fill_diagonal(w, 0)
    assert S.spectral_modularity(w) == pytest.approx(0.5)
    assert S.spectral_modularity(np.zeros((3, 3))) == 0.0


def test_reciprocity_exact():
    assert S.weighted_reciprocity(np.array([[0, 2], [1, 0]])) == pytest.approx(2 / 3)
    g = nx.DiGraph()
    g.add_weighted_edges_from([(1, 2, 3), (2, 1, 1), (1, 3, 1)])
    r = S.reciprocity(g)
    assert r["edge_reciprocity"] == pytest.approx(2 / 3)
    assert r["weighted_reciprocity"] == pytest.approx(2 / 5)
    assert S.reciprocity(nx.DiGraph())["edge_reciprocity"] is None


def test_centrality_star():
    c = S.centrality(nx.star_graph(4))
    top = c.row(0, named=True)
    assert top["agent_id"] == 0 and top["degree"] == 4 and top["betweenness"] == pytest.approx(1)
    assert c.filter(pl.col("agent_id") == 1)["betweenness"][0] == 0


def test_match_partitions_persistence_and_migration():
    m = S.match_partitions({0: 0, 1: 0, 2: 1, 3: 1}, {0: 0, 1: 0, 2: 0, 3: 1})
    assert m["persistence"] == pytest.approx(7 / 12)
    assert (m["n_agents_both"], m["n_migrated"], m["migration_rate"]) == (4, 1, 0.25)
    assert S.match_partitions({}, {1: 0})["persistence"] is None


def test_attribute_assortativity_matches_networkx():
    g = nx.gnm_random_graph(40, 120, seed=3)
    lab = {n: n % 3 for n in g}
    nx.set_node_attributes(g, lab, "c")
    assert S.attribute_assortativity(g, lab) == pytest.approx(
        nx.attribute_assortativity_coefficient(g, "c")
    )
    two = nx.Graph([(0, 1), (2, 3)])
    assert S.attribute_assortativity(two, {0: "a", 1: "a", 2: "b", 3: "b"}) == pytest.approx(1)


def test_lineage_roots_follow_chains():
    b = make_births([0, 0, 0, 1], [1, 2, 3, 1], [1, 2, None, 1], [2, 3, 7, 5])
    st = _store([make_events(0, [0], "move", [1], row=0.0, col=0.0)], births=b)
    lr = S.lineage_roots(st)
    assert lr.rows() == [(0, 2, 1), (0, 3, 1), (0, 7, 7), (1, 5, 1)]


def test_shuffle_targets_preserves_strengths_without_self_loops():
    rng = np.random.default_rng(0)
    src = rng.integers(0, 10, 300)
    dst = (src + rng.integers(1, 10, 300)) % 10
    out = S.shuffle_targets(src, dst, 50, rng)
    assert not (out == src).any()
    assert all((np.bincount(r, minlength=10) == np.bincount(dst, minlength=10)).all() for r in out)


def test_exposure_matched_null_exact_probabilities():
    pos = {a: [(0, 0, a)] for a in range(4)}  # agents 0..3 on a line, 1 apart
    g = S.position_grids(_store([_moves(0, pos)]))[0]
    label = np.array([0, 0, 1, 1])
    # source 1 sees {0, 2} within radius 1: P(same) = 1/2; source 3 sees {2}: P(same) = 1
    obs, null, n = S.exposure_matched_same_label(
        g, [1, 3, 0], [0, 2, 3], [0, 0, 0], label, 1.0, 4000, np.random.default_rng(0)
    )
    assert n == 2  # 0 -> 3 is not within radius: held fixed (different label)
    assert obs == pytest.approx(2 / 3)
    assert null.mean() == pytest.approx((0.5 + 1) / 3, abs=0.01)


def test_temporal_and_persistence_frames():
    st = F.generate("planted", 0, n_worlds=2, n_agents=20, ticks=80).store()
    te = S.temporal_evolution(st, n_windows=4)
    assert te.height == 8 and set(te["world_id"]) == {0, 1}
    cp = S.community_persistence(st, n_windows=3)
    assert cp.height == 4
    assert cp["persistence"].is_between(0, 1).all()


# ---------------------------------------------------------------------------------------------
# detectors: contract
def test_detectors_unavailable_without_events():
    st = _store([make_events(0, [0], "move", [1], row=0.0, col=0.0)])
    for fn in S.DETECTORS.values():
        assert fn(st) is None
    only_events = _store([make_events(0, range(40), "give", 1, 2, payload={"item": "x"})])
    assert S.detect_community_beyond_proximity(only_events) is None  # no positions


def test_detector_findings_contract_and_determinism():
    b = F.generate(
        "planted",
        1,
        n_worlds=1,
        **{k: v for k, v in F.CALIBRATION_PARAMS.items() if k != "n_worlds"},
    )
    st = b.store()
    for name, fn in S.DETECTORS.items():
        f1, f2 = fn(st, seed=3), fn(st, seed=3)
        assert f1.to_dict() == f2.to_dict(), name
        assert f1.data_label.value == "SYNTHETIC"
        assert all(t.n_units == 1 and t.unit.value == "world" for t in f1.tests)
        assert any("single world" in x for x in f1.limitations)
        assert f1.evidence_level.value == "statistical_pattern"
        low = f1.claim.lower()
        assert "alliance" not in low and "leader" not in low


def test_summary_is_strict_json():
    st = F.generate("null:proximity", 0, n_worlds=2, n_agents=20, ticks=80).store()
    s = S.summary(st)
    json.dumps(s, allow_nan=False)
    assert s["data_label"] == "SYNTHETIC" and s["n_worlds"] == 2
    assert set(s["findings"]) == set(S.DETECTORS)
    assert s["findings"]["community_beyond_proximity"]["status"] == "ok"
    empty = _store([make_events(0, [0], "move", [1], row=0.0, col=0.0)])
    s2 = S.summary(empty)
    json.dumps(s2, allow_nan=False)
    assert all(v == {"status": "unavailable"} for v in s2["findings"].values())
