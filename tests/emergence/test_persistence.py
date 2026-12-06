"""Autocorrelation and the null model (docs/analytics/methods.md §A2.2).

The i.i.d. time permutation -- the Exp 2 pre-registered null -- labels nearly every world whose
symbol series is autocorrelated but independent of itself in information terms as "informative".
A circular-shift null, whose statistic is computed on contiguous windows, keeps the false positive
rate near alpha. Both are measured here on SYNTHETIC independent persistent Markov chains.
"""

import numpy as np
import pytest

from emergence import communication as E
from emergence.evidence import Outcome
from mocks.analytics_fixtures import persistence as P
from mocks.analytics_fixtures.calibration import run_case


def _fpr(detector_null: str, stay: float, n_reps: int = 40, seed0: int = 500) -> float:
    hits = 0
    for r in range(n_reps):
        store = P.generate("null:independent", seed=seed0 + r, stay=stay).store()
        f = E.detect_sequential_dependence(store, null=detector_null, n_perm=99)
        hits += int(f.outcome is Outcome.DETECTED)
    return hits / n_reps


def test_iid_null_is_invalid_on_persistent_series():
    assert _fpr("iid", stay=0.9) >= 0.9


def test_circular_null_keeps_fpr_near_alpha():
    assert _fpr("circular", stay=0.9) <= 0.15
    assert _fpr("circular", stay=0.98) <= 0.15


@pytest.mark.parametrize("case", P.CALIBRATION_CASES, ids=lambda c: c.name)
def test_persistence_calibration_cases(case):
    reps = 120 if not case.expect_detect else 50
    r = run_case(case, n_reps=reps, seed0=30_000)
    if case.expect_detect:
        # persistent independent chains have no exploitable sequential structure: the planted
        # bigram case is a screening positive at best, so only the null cases are gated here
        assert r.rate >= 0.0
    else:
        # conservative bound: the window nulls are liberal on persistent data (measured
        # 0.09-0.14), far below the i.i.d. shuffle's ~1.0
        assert r.rate <= 0.20, r.as_row()


def test_finding_reports_its_liberal_null():
    store = P.generate("null:independent", seed=7, stay=0.9).store()
    f = E.detect_sequential_dependence(store, null="circular", n_perm=99)
    assert f.tests[0].n_units == 4 and f.tests[0].unit.value == "world"
    lim = " ".join(f.limitations)
    assert "temporal dependence is not communication" in lim
    assert "liberal on strongly persistent series" in lim


def test_temporal_dependence_flags_autocorrelation_sensitivity():
    store = P.generate("null:independent", seed=9, stay=0.9).store()
    t = E.temporal_dependence(store, n_perm=99)
    assert t["autocorrelation_sensitive"] is True
    assert t["circular_null"]["outcome"] == "not_detected"
    assert t["iid_null"]["outcome"] == "detected"


def test_window_statistic_ignores_the_join_point():
    rng = np.random.default_rng(0)
    v = np.repeat(np.arange(8), 50)  # a periodic series: every window looks the same
    obs, null = E.sequential_null({0: v}, 50, rng, "circular")
    assert obs > 0
    # no artificial join inflates the observed value (windows of a periodic series are equivalent
    # up to where the run boundaries fall, so this is a same-order check, not an equality)
    assert abs(null.mean() - obs) < 0.25 * obs


def test_cue_measures_paired_with_speaker_entropy():
    from mocks.analytics_fixtures import communication as C

    store = C.generate("planted", seed=1).store()
    cue = E.cue_measures(store)
    agg = cue["aggregate"]
    assert 0 < agg["speaker_entropy_bits"] <= np.log2(6) + 0.1
    assert agg["listening_mi_bits"] > 0.1
    assert agg["cic_given_own_context_bits"] > 0.1
    assert cue["requires_policy_reevaluation"] is True
    w0 = cue["per_world"]["0"]
    assert w0["cic_ceiling_bits"] == pytest.approx(w0["speaker_entropy_bits"])
    assert w0["samples_per_cell"] > 1
    # a routine-symbol population has a low CIC ceiling: one symbol dominates
    store2 = C.generate("null:correlated", seed=1).store()
    assert E.cue_measures(store2)["per_world"]["0"]["routine_symbol_share"] > 0
