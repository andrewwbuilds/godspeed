import json

import numpy as np
import polars as pl
import pytest

from emergence import communication as E
from emergence.evidence import DataLabel, EvidenceLevel, Outcome
from emergence.interventions import (
    InterventionKind,
    InterventionSpec,
    communication_specs,
    validate,
)
from emergence.store import EventStore
from mocks.analytics_fixtures import communication as C
from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events
from mocks.analytics_fixtures.calibration import run_case

NULL_CASES = [c for c in C.CALIBRATION_CASES if not c.expect_detect]
PLANTED_CASES = [c for c in C.CALIBRATION_CASES if c.expect_detect]


@pytest.mark.parametrize("case", NULL_CASES, ids=lambda c: c.name)
def test_false_positive_rate_at_alpha(case):
    r = run_case(case, n_reps=200, seed0=10_000)
    # one-sided binomial: P(X >= 19 | n=200, p=0.05) ~ 0.01
    assert r.detected <= 18, r.as_row()


@pytest.mark.parametrize("case", PLANTED_CASES, ids=lambda c: c.name)
def test_power_on_planted_pattern(case):
    r = run_case(case, n_reps=50, seed0=20_000)
    assert r.rate >= 0.8, r.as_row()


def _tiny_store():
    # world 0: sender 1 emits symbol 3 in context 2 at tick 10, receiver 2 acts at tick 12
    ev = concat_events(
        [
            make_events(0, [10], "context", [1], None, 0, 0, {"name": "local", "value": 2}),
            make_events(0, [9], "context", [2], None, 0, 1, {"name": "local", "value": 0}),
            make_events(0, [10], "emit", [1], None, 0, 0, {"symbol": 3}),
            make_events(0, [10], "receive", [2], [1], 0, 1, {"symbol": 3}),
            make_events(
                0, [12, 30], "action", [2, 2], None, 0, 1, {"action": np.array(["a", "b"])}
            ),
        ]
    )
    return FixtureBundle("tiny", "planted", 0, {}, {}, ev).store()


def test_feature_joins_exact():
    s = _tiny_store()
    em = E.emissions_with_context(s)
    assert em.select("sender", "symbol", "context").row(0) == (1, 3, 2)
    rr = E.reception_responses(s, window=5)
    row = rr.row(0, named=True)
    assert (row["receiver"], row["sender"], row["symbol"]) == (2, 1, 3)
    assert (row["own_context"], row["sender_context"]) == (0, 2)
    assert (row["response"], row["latency"]) == ("a", 2)
    rr1 = E.reception_responses(s, window=1)
    assert rr1.row(0, named=True)["response"] is None


def test_range_based_receptions():
    ev = concat_events(
        [
            make_events(0, [5], "emit", [1], None, 0, 0, {"symbol": 1}),
            make_events(0, [5, 5], "move", [2, 3], None, [1, 9], [1, 9]),
        ]
    )
    s = FixtureBundle("t", "planted", 0, {}, {}, ev).store()
    rec = E.receptions_from_range(s, radius=2)
    assert rec["receiver"].to_list() == [2]


def test_descriptive_statistics_and_json():
    s = C.generate("planted", seed=3).store()
    sm = E.summary(s)
    json.dumps(sm, allow_nan=False)
    assert sm["status"] == "ok" and sm["data_label"] == "SYNTHETIC"
    w0 = sm["symbols"]["per_world"][0]
    assert w0["n_messages"] == 300
    assert 0 < w0["entropy_bits_mm"] <= np.log2(6) + 0.05
    # each world's modal symbol per context recovers the planted (arbitrary) convention
    truth = C.generate("planted", seed=3).truth["worlds"]
    for w, t in truth.items():
        modal = sm["conditional"][str(w)]["modal_symbol"]
        assert [int(modal[str(c)]) for c in range(4)] == t["mapping"]
    lat = sm["response_latency"]
    assert lat["median_latency"] < lat["median_baseline_latency"]
    # no sequential structure was planted: the calibrated (circular) null does not fire
    assert sm["temporal"]["circular_null"]["outcome"] == "not_detected"
    assert sm["temporal"]["mean_autocorrelation_time"] >= 1.0
    cue = sm["cue"]
    assert cue["status"] == "ok" and cue["requires_policy_reevaluation"] is True
    assert cue["aggregate"]["speaker_entropy_bits"] > 0
    json.dumps(cue, allow_nan=False)
    names = {f["kind"]: f for f in sm["findings"]}
    assert names["candidate_signaling_protocol"]["outcome"] == "detected"
    assert names["candidate_signaling_protocol"]["evidence_level"] == "statistical_pattern"


def test_correlated_null_is_association_without_use():
    s = C.generate("null:correlated", seed=5).store()
    a = E.detect_symbol_context_association(s)
    b = E.detect_information_beyond_own_observation(s)
    c = E.detect_candidate_signaling_protocol(s)
    assert a.outcome is Outcome.DETECTED
    assert b.outcome is Outcome.NOT_DETECTED
    assert c.outcome is Outcome.NOT_DETECTED
    # marginal symbol-response MI exists (the confound) even though CMI does not
    assert np.mean(list(b.metrics["marginal_mi_symbol_response_mm"].values())) > 0.02


def test_units_are_worlds_and_labels_propagate():
    s = C.generate("planted", seed=1, n_worlds=3).store()
    f = E.detect_candidate_signaling_protocol(s)
    assert all(t.n_units == 3 and t.unit.value == "world" for t in f.tests)
    assert f.data_label is DataLabel.SYNTHETIC
    assert any("SYNTHETIC" in x for x in f.limitations)
    one = C.generate("planted", seed=1, n_worlds=1).store()
    f1 = E.detect_candidate_signaling_protocol(one)
    assert any("single world" in x for x in f1.limitations)


def test_unavailable_without_messages():
    ev = make_events(0, [1], "move", [1], None, 0, 0)
    s = FixtureBundle("t", "planted", 0, {}, {}, ev).store()
    assert E.detect_candidate_signaling_protocol(s) is None
    assert E.summary(s)["status"] == "unavailable"


def test_promotion_via_delegated_interventions():
    s = C.generate("planted", seed=7).store()
    f = E.detect_candidate_signaling_protocol(s)
    ex = C.SyntheticCommExecutor("planted")
    specs = communication_specs(f, n_runs=8, seed=1)
    v = validate(f, specs[0], ex, executed_by="mocks.analytics_fixtures (SYNTHETIC)")
    assert v.evidence_level is EvidenceLevel.EXPERIMENTALLY_VALIDATED
    assert v.experiment.effect_size.value < 0
    assert "signaling protocol validated" in v.claim
    # shuffling the channel also destroys the receivers' advantage
    v2 = validate(f, specs[1], ex, executed_by="synthetic")
    assert v2.evidence_level is EvidenceLevel.EXPERIMENTALLY_VALIDATED
    # in the correlated null the channel is irrelevant: removal does not validate anything
    fc = E.detect_symbol_context_association(C.generate("null:correlated", seed=7).store())
    spec = InterventionSpec(InterventionKind.CHANNEL_REMOVAL, "receiver_success", n_runs_per_arm=8)
    v3 = validate(fc, spec, C.SyntheticCommExecutor("null:correlated"), executed_by="synthetic")
    assert v3.evidence_level is EvidenceLevel.STATISTICAL_PATTERN
    assert "failed_validation" in v3.metrics


def test_intervention_rows_match_contract():
    from contracts import schemas as cs

    spec = InterventionSpec(
        InterventionKind.DELAYED_DELIVERY, "receiver_success", params={"delay_ticks": 5}
    )
    rows = spec.to_world_intervention_rows(world_id=3)
    t = cs.to_table("WorldIntervention", rows)
    cs.validate_table("WorldIntervention", t)
    assert t.num_rows == 2


def test_disk_and_memory_paths_agree(tmp_path):
    b = C.generate("planted", seed=11, n_worlds=2)
    src = b.write(str(tmp_path))
    disk = EventStore.from_source(src)
    mem = b.store()
    f1 = E.detect_candidate_signaling_protocol(disk)
    f2 = E.detect_candidate_signaling_protocol(mem)
    assert [t.p_value for t in f1.tests] == [t.p_value for t in f2.tests]
    assert f1.provenance.config_hash == b.config_hash()
    assert f1.provenance.seeds == (11,)
    one = EventStore.from_source({**src, "world_id": 1})
    assert one.world_ids() == [1]
    assert pl.Series(E.emissions_with_context(one)["world_id"]).unique().to_list() == [1]
