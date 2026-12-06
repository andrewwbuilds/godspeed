import json

import pytest

from emergence.evidence import (
    DataLabel,
    EffectSize,
    EventRef,
    EvidenceError,
    EvidenceLevel,
    ExperimentResult,
    Finding,
    Outcome,
    Provenance,
    StatTest,
    benjamini_hochberg,
    combine_labels,
    promote,
)

PROV = Provenance(world_ids=(0, 1, 2), tick_range=(0, 100), branch_id="b", seeds=(1, 2, 3))


def _test(p=0.001, n=3):
    return StatTest("perm", "MI", 0.3, "symbols shuffled", n_units=n, p_value=p)


def _pattern(p=0.001, claim="symbol use is associated with sender context"):
    return Finding(
        "communication",
        "symbol_context_association",
        claim,
        EvidenceLevel.STATISTICAL_PATTERN,
        Outcome.DETECTED if p < 0.05 else Outcome.NOT_DETECTED,
        DataLabel.SYNTHETIC,
        PROV,
        tests=(_test(p),),
    )


def _experiment(p=0.001, n=5):
    return ExperimentResult(
        intervention="channel_removed",
        control="randomized_control",
        metric="receiver_success",
        n_treatment=n,
        n_control=n,
        effect_size=EffectSize("g", -2.0, -3.0, -1.0),
        p_value=p,
        test="permutation",
    )


def test_agents_are_not_a_unit_and_units_required():
    with pytest.raises(ValueError):
        StatTest("t", "s", 1.0, "null", n_units=10, unit="agent", p_value=0.1)
    with pytest.raises(EvidenceError):
        StatTest("t", "s", 1.0, "null", n_units=0, p_value=0.1)
    with pytest.raises(EvidenceError):
        StatTest("t", "s", 1.0, "null", n_units=3)
    with pytest.raises(EvidenceError):
        StatTest("t", "s", 1.0, "", n_units=3, p_value=0.1)


def test_pattern_needs_tests_and_significance():
    with pytest.raises(EvidenceError):
        Finding("c", "k", "x", "statistical_pattern", "detected", "SYNTHETIC", PROV)
    with pytest.raises(EvidenceError):
        _pattern(p=0.2).__class__(**{**_pattern(p=0.2).__dict__, "outcome": Outcome.DETECTED})
    f = _pattern(p=0.2)
    assert f.outcome is Outcome.NOT_DETECTED


def test_cannot_construct_validated_without_experiment():
    with pytest.raises(EvidenceError):
        Finding(
            "c",
            "k",
            "x",
            "experimentally_validated",
            "detected",
            "SYNTHETIC",
            PROV,
            tests=(_test(),),
        )


def test_promotion_requires_significant_controlled_experiment():
    f = _pattern()
    v = promote(f, _experiment())
    assert v.evidence_level is EvidenceLevel.EXPERIMENTALLY_VALIDATED
    assert v.experiment is not None
    neg = promote(f, _experiment(p=0.4))
    assert neg.evidence_level is EvidenceLevel.STATISTICAL_PATTERN
    assert "failed_validation" in neg.metrics
    with pytest.raises(EvidenceError):
        _experiment(n=1)
    with pytest.raises(EvidenceError):
        promote(_pattern(p=0.3), _experiment())


def test_observed_event_needs_event_refs_and_no_stats():
    with pytest.raises(EvidenceError):
        Finding("g", "birth", "agent 3 was born", "observed_event", "detected", "REAL", PROV)
    f = Finding(
        "g",
        "birth",
        "agent 3 was born",
        "observed_event",
        "detected",
        "REAL",
        PROV,
        events=(EventRef(0, 5, "birth", 3),),
    )
    assert f.to_dict()["evidence_level"] == "observed_event"


@pytest.mark.parametrize(
    "claim",
    [
        "agents invented a language",
        "an alliance formed",
        "agent 4 is the leader",
        "technology detected",
        "a shared protocol",
        "a currency emerged",
        "cultural transmission",
    ],
)
def test_restricted_wording_below_validated(claim):
    with pytest.raises(EvidenceError):
        _pattern(claim=claim)


def test_candidate_signaling_protocol_wording_allowed():
    f = _pattern(claim="candidate signaling protocol: symbols carry sender context")
    assert f.outcome is Outcome.DETECTED


def test_json_roundtrip_is_strict_json():
    f = promote(_pattern(), _experiment())
    s = f.to_json()
    d = json.loads(s)
    assert d["data_label"] == "SYNTHETIC" and d["is_evidence"]
    g = Finding.from_dict(d)
    assert g.to_dict() == f.to_dict()
    assert g.id == f.id


def test_label_combination():
    assert combine_labels(["REAL", "REAL"]) is DataLabel.REAL
    assert combine_labels(["REAL", "SYNTHETIC"]) is DataLabel.SYNTHETIC
    assert combine_labels(["SYNTHETIC", "MOCK"]) is DataLabel.MOCK
    assert combine_labels([]) is DataLabel.UNLABELED


def test_bh_adjustment_can_revoke_detection():
    fs = [_pattern(p=0.04)] + [_pattern(p=0.9) for _ in range(9)]
    adj = benjamini_hochberg(fs)
    assert adj[0].outcome is Outcome.NOT_DETECTED
    assert adj[0].tests[0].p_adjusted == pytest.approx(0.4)
    assert adj[0].tests[0].correction.startswith("BH")
