import itertools
import json

import networkx as nx
import numpy as np
import polars as pl
import pytest

from emergence import technology as T
from emergence.evidence import EvidenceLevel, Outcome
from emergence.store import EventStore
from mocks.analytics_fixtures import technology as fx
from mocks.analytics_fixtures.base import concat_events, make_events
from mocks.analytics_fixtures.calibration import run_case

ALPHA = 0.05
N_NULL, MAX_FP = 200, 18  # one-sided binomial P(X >= 19 | p = 0.05, n = 200) ~ 0.01
N_POWER, MIN_POWER = 50, 0.8


def _assembly(world, asm, edges, types, start=0, pid0=0, order=None, kind="attach"):
    order = range(len(edges)) if order is None else order
    rows = [edges[i] for i in order]
    return make_events(
        world,
        np.arange(start, start + len(rows)),
        kind,
        1,
        payload={
            "assembly_id": np.full(len(rows), asm),
            "part_a": np.array([pid0 + a for a, _ in rows]),
            "part_b": np.array([pid0 + b for _, b in rows]),
            "type_a": np.array([types[a] for a, _ in rows]),
            "type_b": np.array([types[b] for _, b in rows]),
        },
    )


SQUARE_TAIL = [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)]
SQUARE_TYPES = ["A", "B", "A", "C", "D"]


def _store(*frames):
    return EventStore.from_frames(events=concat_events(list(frames)))


def test_canonical_hash_invariances():
    g = T.design_graph([(a, b, SQUARE_TYPES[a], SQUARE_TYPES[b]) for a, b in SQUARE_TAIL])
    perm = {0: 7, 1: 3, 2: 11, 3: 0, 4: 5}
    g2 = nx.relabel_nodes(g, perm)
    assert T.wl_hash(g) == T.wl_hash(g2)
    # same design built with other part ids and every attach order permutation
    frames = [_assembly(0, 1, SQUARE_TAIL, SQUARE_TYPES)]
    for k, order in enumerate(itertools.islice(itertools.permutations(range(5)), 0, 120, 17)):
        frames.append(_assembly(0, 10 + k, SQUARE_TAIL, SQUARE_TYPES, 10 * k, 100 * (k + 1), order))
    # node relabelling inside the design (rotate the square, keep types attached to nodes)
    rot = [3, 0, 1, 2, 4]
    frames.append(
        _assembly(
            0,
            99,
            [(rot[a], rot[b]) for a, b in SQUARE_TAIL],
            [SQUARE_TYPES[rot.index(i)] for i in range(5)],
            pid0=5000,
        )
    )
    # different structure (path) and different typing give different ids
    frames.append(_assembly(0, 200, [(0, 1), (1, 2), (2, 3), (3, 4)], SQUARE_TYPES, pid0=9000))
    frames.append(_assembly(0, 201, SQUARE_TAIL, ["A", "B", "A", "C", "C"], pid0=9100))
    asm = T.assemblies(_store(*frames))
    ids = dict(zip(asm["assembly_id"].to_list(), asm["design_id"].to_list(), strict=True))
    same = {ids[a] for a in ids if a < 200}
    assert len(same) == 1
    assert len({ids[1], ids[200], ids[201]}) == 3
    dup = T.duplicates(asm)
    assert dup.height == 1 and dup["n"].item() == len([a for a in ids if a < 200])
    seqs = asm.filter(pl.col("assembly_id") < 200)["seq_signature"].n_unique()
    assert seqs > 1  # construction orders differ while the design is the same


def test_wl_collision_is_split_by_exact_isomorphism():
    two_triangles = T.design_graph(
        [(a, b, "A", "A") for a, b in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]]
    )
    hexagon = T.design_graph([(i, (i + 1) % 6, "A", "A") for i in range(6)])
    assert T.wl_hash(two_triangles) == T.wl_hash(hexagon)
    assert not nx.is_isomorphic(two_triangles, hexagon)
    ids = T.canonical_design_ids(
        [two_triangles, hexagon, nx.relabel_nodes(hexagon, lambda x: x + 9)]
    )
    assert ids[0] != ids[1] and ids[1] == ids[2]
    assert ids[0].startswith(T.wl_hash(hexagon))


def test_vectorized_wl_matches_networkx_partition():
    rng = np.random.default_rng(0)
    graphs = []
    for _ in range(60):
        n = int(rng.integers(3, 6))
        edges = fx.random_graph(rng, n)
        types = rng.choice(["A", "B"], n, p=[0.7, 0.3])
        graphs.append((edges, types))
    src, dst, node_graph, labels = [], [], [], []
    off = 0
    for gi, (edges, types) in enumerate(graphs):
        for a, b in edges:
            src += [off + a, off + b]
            dst += [off + b, off + a]
        node_graph += [gi] * len(types)
        labels += [0 if t == "A" else 1 for t in types]
        off += len(types)
    sig = T.wl_signatures(np.array([labels]), np.array(src), np.array(dst), np.array(node_graph))[0]
    hashes = [T.wl_hash(T.design_graph([(a, b, t[a], t[b]) for a, b in e])) for e, t in graphs]
    for i, j in itertools.combinations(range(len(graphs)), 2):
        assert (sig[i] == sig[j]) == (hashes[i] == hashes[j])
    assert len(set(hashes)) < len(graphs)  # some genuine duplicates were exercised


def test_complexity_state_and_lifetime():
    g = T.design_graph([(a, b, SQUARE_TYPES[a], SQUARE_TYPES[b]) for a, b in SQUARE_TAIL])
    assert T.complexity(g) == {
        "n_parts": 5,
        "n_types": 4,
        "n_edges": 5,
        "n_components": 1,
        "n_cycles": 1,
    }
    build = _assembly(0, 1, SQUARE_TAIL, SQUARE_TYPES, start=0)  # ticks 0..4
    det = _assembly(0, 1, [(3, 4)], SQUARE_TYPES, start=20, kind="detach")
    other = _assembly(0, 2, [(0, 1), (1, 2)], ["A", "A", "B"], start=0, pid0=50)
    marker = make_events(0, [40], "move", 1)
    s = _store(build, det, other, marker)
    st = T.assembly_state(s, tick=2)
    assert st.filter(pl.col("assembly_id") == 1).height == 3
    assert T.assembly_state(s, tick=25).filter(pl.col("assembly_id") == 1).height == 4
    asm = {r["assembly_id"]: r for r in T.assemblies(s).iter_rows(named=True)}
    assert asm[1]["n_parts"] == 5 and asm[1]["n_cycles"] == 1  # built state before the detach
    assert asm[1]["end_tick"] == 20 and asm[1]["lifetime"] == 20 and not asm[1]["censored"]
    assert asm[2]["censored"] and asm[2]["lifetime"] == 40
    sig1, toks = T.sequence_signature([(5, 6, "A", "B"), (6, 7, "B", "A")])
    sig2, _ = T.sequence_signature([(15, 16, "B", "A"), (16, 17, "B", "A")])
    sig3, _ = T.sequence_signature([(5, 6, "A", "B"), (5, 6, "A", "B")])
    assert toks == ["A-B/2", "A-B/1"] and sig1 == sig2 != sig3


def test_cross_world_recurrence_and_unavailable():
    s = _store(
        _assembly(0, 1, SQUARE_TAIL, SQUARE_TYPES),
        _assembly(1, 1, SQUARE_TAIL, SQUARE_TYPES, pid0=40, order=[4, 3, 2, 1, 0]),
        _assembly(1, 2, SQUARE_TAIL, SQUARE_TYPES, pid0=80),
    )
    rec = T.design_recurrence(T.assemblies(s))
    assert rec.height == 1
    r = rec.row(0, named=True)
    assert r["n_worlds"] == 2 and r["n_assemblies"] == 3 and r["cross_world"] and r["recurring"]
    empty = _store(make_events(0, [1], "move", 1))
    assert T.detect_recurring_designs(empty) is None
    assert T.detect_functional_association(empty) is None
    assert T.summary(empty)["status"] == "unavailable"
    assert T.detect_functional_association(s) is None  # no use events


def test_findings_and_summary_are_json_safe():
    b = fx.generate("planted", seed=3)
    s = b.store()
    out = T.summary(s, seed=3)
    json.dumps(out, allow_nan=False)
    assert out["data_label"] == "SYNTHETIC"
    kinds = {f["kind"]: f for f in out["findings"]}
    assert set(kinds) == {"recurring_designs", "functional_association"}
    for f in kinds.values():
        assert f["evidence_level"] == EvidenceLevel.STATISTICAL_PATTERN.value
        assert f["tests"][0]["n_units"] == 4 and f["tests"][0]["unit"] == "world"
    assert "assembly_removal" in kinds["functional_association"]["validation_hooks"]
    one = T.detect_recurring_designs(EventStore.from_frames(world_id=0, **b.store().frames))
    assert any("single world" in x for x in one.limitations)
    # planted designs are recovered exactly
    asm = T.assemblies(s)
    for w, t in b.truth.items():
        for d in t["designs"].values():
            ids = asm.filter(
                (pl.col("world_id") == w) & pl.col("assembly_id").is_in(d["assembly_ids"])
            )
            assert ids["design_id"].n_unique() == 1
    a1 = T.detect_recurring_designs(s, seed=5)
    a2 = T.detect_recurring_designs(s, seed=5)
    assert a1.to_dict() == a2.to_dict()


@pytest.mark.parametrize(
    "case", [c for c in fx.CALIBRATION_CASES if not c.expect_detect], ids=lambda c: c.name
)
def test_calibration_null_fpr(case):
    res = run_case(case, N_NULL, seed0=10_000, alpha=ALPHA)
    assert res.detected <= MAX_FP, res.as_row()


@pytest.mark.parametrize(
    "case", [c for c in fx.CALIBRATION_CASES if c.expect_detect], ids=lambda c: c.name
)
def test_calibration_power(case):
    res = run_case(case, N_POWER, seed0=20_000, alpha=ALPHA)
    assert res.rate >= MIN_POWER, res.as_row()


def test_detector_outcomes_on_variants():
    s = fx.generate("null:recurring_nonfunctional", seed=1).store()
    assert T.detect_recurring_designs(s, seed=1).outcome is Outcome.DETECTED
    assert T.detect_functional_association(s, seed=1).outcome is Outcome.NOT_DETECTED
