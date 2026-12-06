import json

import polars as pl
import pytest

from emergence import civilization, pipeline
from emergence.api import KINDS, analyze
from emergence.evidence import DataLabel
from emergence.store import EventStore, StoreError
from mocks.analytics_fixtures import communication as C
from mocks.analytics_fixtures.base import FixtureBundle, make_events


@pytest.fixture(scope="module")
def comm_source(tmp_path_factory):
    d = tmp_path_factory.mktemp("store")
    return C.generate("planted", seed=1).write(str(d))


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_returns_strict_json(kind, comm_source):
    r = analyze(kind, comm_source)
    json.dumps(r, allow_nan=False)
    assert r["status"] in ("ok", "unavailable")
    assert r["kind"] == kind and r["schema"].startswith("godspeed.emergence.api/")
    assert set(r["evidence_legend"]) == {
        "observed_event",
        "statistical_pattern",
        "experimentally_validated",
        "speculative",
    }
    if r["status"] == "ok":
        assert r["data_label"] == "SYNTHETIC"


def test_analytics_envelope(comm_source):
    r = analyze("analytics", comm_source)
    assert r["status"] == "ok"
    res = r["result"]
    kinds = {f["kind"]: f for f in res["pipeline"]["findings"]}
    f = kinds["candidate_signaling_protocol"]
    assert f["outcome"] == "detected" and f["evidence_level"] == "statistical_pattern"
    assert all(t["correction"].startswith("BH") for t in f["tests"])
    assert res["pipeline"]["validation_requests"], "detected candidates must request validation"
    civ = res["civilization"]
    assert civ["label"] == "gameplay index, not a scientific definition"
    dims = {d["name"]: d for d in civ["dimensions"]}
    assert len(dims) == 10
    assert dims["communication_functionality"]["status"] == "available"
    # no deaths or births are logged in this fixture: unavailable, never zero
    assert dims["survival"]["status"] == "unavailable" and dims["survival"]["value"] is None
    assert "survival" in civ["composite"]["missing"]


def test_errors_are_predictable(comm_source):
    assert analyze("nope", comm_source)["status"] == "error"
    assert analyze("communications", {})["status"] == "error"
    assert analyze("communications", {"data_dir": "/does/not/exist"})["status"] == "unavailable"
    bad = analyze("communications", {**comm_source, "params": {"no_such_param": 1}})
    assert bad["status"] == "error" and bad["error"]["code"] == "bad_params"


def test_world_filter(comm_source):
    r = analyze("communications", {**comm_source, "world_id": 2})
    assert r["status"] == "ok"
    assert list(r["result"]["symbols"]["per_world"]) == ["2"]
    f = r["result"]["findings"][0]
    assert f["provenance"]["world_ids"] == [2]
    assert any("single world" in x for x in f["limitations"])


def _labeled(label, mock=False):
    ev = make_events(0, [1, 2], "move", [1, 2], None, 0, 0)
    return ev.with_columns(pl.lit(label).alias("data_label"), pl.lit(mock).alias("mock"))


def test_synthetic_vs_real_separation():
    real = EventStore.from_frames(events=_labeled("REAL"))
    assert real.data_label() is DataLabel.REAL
    mock = EventStore.from_frames(events=_labeled("REAL", mock=True))
    assert mock.data_label() is DataLabel.MOCK
    mixed = EventStore.from_frames(events=pl.concat([_labeled("REAL"), _labeled("SYNTHETIC")]))
    with pytest.raises(StoreError):
        mixed.data_label()
    unl = EventStore.from_frames(events=make_events(0, [1], "move", [1], None, 0, 0))
    assert unl.data_label() is DataLabel.UNLABELED
    declared = EventStore.from_frames(events=_labeled("SYNTHETIC"))
    declared.declared_label = "REAL"
    with pytest.raises(StoreError):
        declared.data_label()


def test_fixture_files_are_labeled_synthetic(comm_source):
    import glob

    import pyarrow.parquet as pq

    files = glob.glob(f"{comm_source['data_dir']}/events/world=*/branch=*/events/*.parquet")
    assert len(files) == 4
    for f in files:
        md = pq.read_schema(f).metadata
        assert md[b"data_label"] == b"SYNTHETIC" and md[b"contract"] == b"SimulationEvent"
        assert set(pq.read_table(f, columns=["data_label"]).column(0).to_pylist()) == {"SYNTHETIC"}


def test_pipeline_survives_failing_detector():
    s = C.generate("planted", seed=2, n_worlds=2).store()

    def boom(store, **kw):
        raise RuntimeError("broken analysis")

    import types

    mod = types.ModuleType("emergence._boom_test")
    mod.DETECTORS = (boom,)
    import sys

    sys.modules["emergence._boom_test"] = mod
    try:
        res = pipeline.run(s, modules=("emergence.communication", "emergence._boom_test"))
    finally:
        del sys.modules["emergence._boom_test"]
    assert any("broken analysis" in v for v in res.skipped.values())
    kinds = {f.kind for f in res.findings}
    assert {"candidate_signaling_protocol", "sequential_dependence"} <= kinds


def test_composite_uses_transparent_weights():
    s = C.generate("planted", seed=2, n_worlds=3).store()
    res = pipeline.run(s, modules=("emergence.communication",))
    only_comm = {d: 0.0 for d in civilization.DIMENSIONS} | {"communication_functionality": 1.0}
    dash = civilization.dashboard(s, res.findings, weights=only_comm)
    dims = {d["name"]: d for d in dash["dimensions"]}
    assert dash["composite"]["value"] == pytest.approx(dims["communication_functionality"]["value"])
    assert dash["composite"]["weights"] == only_comm


def test_unlabeled_fixture_bundle_store_is_synthetic():
    b = FixtureBundle("t", "planted", 0, {}, {}, make_events(0, [1], "move", [1], None, 0, 0))
    assert b.store().data_label() is DataLabel.SYNTHETIC


def test_server_source_with_segments_and_file_lists(tmp_path):
    """Mirrors GODS-6's source: explicit file lists per table and ancestry segments, where an
    ancestor branch contributes rows only up to the fork tick."""
    root = FixtureBundle(
        "seg", "planted", 0, {}, {}, make_events(0, list(range(0, 100)), "move", 1, None, 0, 0)
    )
    root.branch_id = "root"
    fork = FixtureBundle(
        "seg", "planted", 0, {}, {}, make_events(0, list(range(51, 80)), "move", 1, None, 0, 0)
    )
    fork.branch_id = "fork"
    root.write(str(tmp_path))
    fork.write(str(tmp_path))
    import glob

    files = sorted(glob.glob(f"{tmp_path}/events/world=0/branch=*/events/*.parquet"))
    source = {
        "data_dir": str(tmp_path),
        "world_id": 0,
        "branch_id": "fork",
        "data_label": "SYNTHETIC",
        "mock": False,
        "segments": [
            {"world_id": 0, "branch_id": "fork", "max_tick": None},
            {"world_id": 0, "branch_id": "root", "max_tick": 50},
        ],
        "tables": {"events": files, "births": [], "interventions": [], "snapshots": []},
    }
    s = EventStore.from_source(source)
    ticks = s.events()["tick"].to_list()
    assert sorted(ticks) == list(range(0, 51)) + list(range(51, 80))
    assert s.duckdb().execute("select count(*) from events").fetchone()[0] == 80
    assert s.data_label() is DataLabel.SYNTHETIC
    r = analyze("communications", source)
    assert r["status"] == "unavailable"  # no emissions in this timeline
    assert EventStore.from_source({**source, "mock": True}).data_label() is DataLabel.MOCK
    with pytest.raises(StoreError):
        EventStore.from_source({**source, "data_label": "REAL"}).data_label()
