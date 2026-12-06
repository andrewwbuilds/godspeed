"""End-to-end: one SYNTHETIC store holding every planted fixture family, through the pipeline,
the civilization dashboard and the server API -- including the on-disk server layout."""

import json

import pytest

from emergence import pipeline
from emergence.api import analyze
from mocks.analytics_fixtures import mixed


@pytest.fixture(scope="module")
def combined(tmp_path_factory):
    bundle = mixed.generate_combined(seed=42)
    src = bundle.write(str(tmp_path_factory.mktemp("mixed")))
    return bundle, src


def test_every_domain_produces_findings(combined):
    bundle, src = combined
    r = analyze("analytics", src)
    assert r["status"] == "ok"
    json.dumps(r, allow_nan=False)
    res = r["result"]
    assert not res["pipeline"]["skipped"], res["pipeline"]["skipped"]
    found = {(f["domain"], f["kind"]) for f in res["pipeline"]["findings"]}
    for expected in [
        ("communication", "candidate_signaling_protocol"),
        ("economic", "reciprocal_exchange"),
        ("assembly", "recurring_designs"),
        ("assembly", "functional_association"),
        ("social_learning", "social_transmission"),
        ("genealogy", "lineage_extinction"),
    ]:
        assert expected in found, f"missing {expected}: {sorted(found)}"
    assert any(d.startswith("social") for d, _ in found)
    labels = {f["data_label"] for f in res["pipeline"]["findings"]}
    assert labels == {"SYNTHETIC"}


def test_no_finding_exceeds_its_evidence(combined):
    _, src = combined
    res = analyze("analytics", src)["result"]
    for f in res["pipeline"]["findings"]:
        assert f["evidence_level"] in ("observed_event", "statistical_pattern")
        if f["evidence_level"] == "observed_event":
            assert f["events"] and not f["tests"]
        else:
            assert f["tests"] and all(t["null_model"] for t in f["tests"])
            assert all(t["n_units"] >= 1 and t["unit"] in ("world", "run") for t in f["tests"])
        if f["outcome"] == "detected" and f["evidence_level"] == "statistical_pattern":
            assert "experimentally_validated" not in json.dumps(f)
            assert f["validation_hooks"], "a detected candidate must name its validation hooks"


def test_dashboard_dimensions_are_inspectable(combined):
    _, src = combined
    res = analyze("analytics", src)["result"]
    civ = res["civilization"]
    assert civ["label"] == "gameplay index, not a scientific definition"
    assert len(civ["dimensions"]) == 10
    for d in civ["dimensions"]:
        assert d["definition"]
        if d["status"] == "available":
            assert 0.0 <= d["value"] <= 1.0 and d["evidence_level"]
            assert d["ci95"][0] is None or d["ci95"][0] <= d["value"] <= d["ci95"][1]
        else:
            assert d["value"] is None and d["reason"]
    comp = civ["composite"]
    assert comp["label"] == "gameplay index, not a scientific definition"
    assert set(comp["weights"]) == {d["name"] for d in civ["dimensions"]}
    assert 0 <= comp["coverage"] <= 1
    assert comp["missing"] == [d["name"] for d in civ["dimensions"] if d["status"] != "available"]


def test_pipeline_deterministic(combined):
    bundle, src = combined
    s = bundle.store()
    a = pipeline.run(s, modules=("emergence.communication", "emergence.economic"))
    b = pipeline.run(s, modules=("emergence.communication", "emergence.economic"))
    assert [f.to_dict() for f in a.findings] == [f.to_dict() for f in b.findings]
