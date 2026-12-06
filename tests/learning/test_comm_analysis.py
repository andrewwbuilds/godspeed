"""Communication statistics: values, CIs, Welch/Holm, and the amended N1 null."""

from __future__ import annotations

import math

import numpy as np
import pytest

from learning.comm_analysis import (
    EpisodeStats,
    cic,
    cic_ceiling,
    cic_conditional,
    entropy,
    episode_permutation_mi,
    holm,
    mean_ci95,
    mi_from_joint,
    miller_madow_mi,
    null_fixture_fpr,
    pack,
    permutation_null,
    run_statistics,
    student_t_sf,
    welch_t,
    wilson_ci,
)


def test_mutual_information_extremes():
    # independent 2x2 table
    p = np.array([[0.25, 0.25], [0.25, 0.25]])
    assert abs(mi_from_joint(p)) < 1e-12
    # deterministic copy: MI = entropy of the row marginal
    q = np.array([[0.5, 0.0], [0.0, 0.5]])
    assert abs(mi_from_joint(q) - math.log(2)) < 1e-12
    assert abs(entropy(np.array([0.5, 0.5])) - math.log(2)) < 1e-12


def test_miller_madow_correction_shrinks_bias():
    counts = np.array([[10.0, 0.0], [0.0, 10.0]])
    plug = mi_from_joint(counts)
    mm = miller_madow_mi(counts)
    assert mm > plug  # positive bias correction


def test_wilson_and_mean_ci():
    lo, hi = wilson_ci(3, 10)
    assert 0.0 <= lo < 0.3 < hi <= 1.0
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.4
    m, lo, hi = mean_ci95(np.array([1.0, 2.0, 3.0, 4.0]))
    assert m == 2.5 and lo < m < hi


def test_student_t_and_welch_match_reference_values():
    # two-sided p for t=2.228, df=10 is 0.05
    assert abs(2 * student_t_sf(2.228, 10) - 0.05) < 2e-3
    scipy_stats = pytest.importorskip("scipy.stats")
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
    ref = scipy_stats.ttest_ind(a, b, equal_var=False)
    got = welch_t(a, b)
    assert abs(got["p"] - float(ref.pvalue)) < 1e-6
    assert abs(got["t"] - float(ref.statistic)) < 1e-9


def test_holm_adjustment_is_monotone_and_controls_family():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.2})
    assert adj["a"]["p_holm"] == pytest.approx(0.03)
    assert adj["b"]["p_holm"] == pytest.approx(0.08)
    assert adj["c"]["p_holm"] == pytest.approx(0.2)
    assert adj["a"]["reject"] and not adj["b"]["reject"]


def _planted_stats(n_episodes=16, signal=True, n=128, seed=0):
    """Each episode uses its own 4-symbol alphabet; listeners copy the message exactly."""
    rng = np.random.default_rng(seed)
    stats = []
    for e in range(n_episodes):
        alphabet = np.array([(e * 4 + k) % 16 for k in range(4)])
        msgs = alphabet[rng.integers(0, 4, n)]
        acts = ((np.searchsorted(alphabet, msgs) + e) % 4) if signal else rng.integers(0, 4, n)
        s = EpisodeStats.empty()
        s.listen_joint = np.zeros((17, 8))
        np.add.at(s.listen_joint, (msgs, acts), 1)
        s.n_listen = n
        s.listen_pm = s.listen_joint.sum(axis=1) / n
        s.emitted_counts = np.bincount(msgs, minlength=17).astype(float)
        s.task_joint = np.zeros((17, 9))
        np.add.at(s.task_joint, (msgs, acts % 9), 1)
        s.task_n = n
        s.task_pm = s.task_joint.sum(axis=1) / n
        s.cic_sums = np.zeros((17, 8))
        if signal:
            for k, m in enumerate(alphabet):
                s.cic_sums[m, (k + e) % 4] = n / 4
        else:
            for m in alphabet:
                s.cic_sums[m] = n / (4 * 8)
        s.cic_pairs = float(n)
        s.p_m_cic = np.zeros(17)
        s.p_m_cic[alphabet] = 0.25
        s.cic_ctx_sums = np.zeros((9, 17, 8))
        s.cic_ctx_sums[0] = s.cic_sums
        s.cic_ctx_pairs = np.zeros(9)
        s.cic_ctx_pairs[0] = n
        stats.append(s)
    return stats


def _series(n_episodes=16, n=128, signal=True, stay=0.9, seed=0):
    """Autocorrelated message and outcome series; the outcome copies the message if planted."""
    rng = np.random.default_rng(seed)
    m = np.stack([
        np.array([0] + [0] * (n - 1), np.int64) for _ in range(n_episodes)
    ])
    m = np.stack([_markov_series(rng, n, stay, 16) for _ in range(n_episodes)])
    if signal:
        x = (m % 8)
        # add a little noise in both series: the copy is not deterministic
        flip = rng.random(x.shape) < 0.1
        x = np.where(flip, rng.integers(0, 8, x.shape), x)
    else:
        x = np.stack([_markov_series(rng, n, stay, 8) for _ in range(n_episodes)])
    valid = np.ones_like(m, bool)
    return m, x, valid


def _markov_series(rng, n, stay, k):
    x = np.empty(n, np.int64)
    x[0] = rng.integers(k)
    steps = rng.random(n)
    for t in range(1, n):
        x[t] = x[t - 1] if steps[t] < stay else rng.integers(k)
    return x


def test_planted_protocol_is_informative_under_n1():
    m, x, valid = _series(signal=True)
    res = episode_permutation_mi(m, x, valid, b=200, seed=1)
    assert res["informative"] and res["p"] < 0.01
    assert res["observed"] > res["null_p95"]


def test_independent_channels_are_not_informative_under_n1():
    m, x, valid = _series(signal=False)
    res = episode_permutation_mi(m, x, valid, b=200, seed=1)
    assert not res["informative"]
    assert res["p"] > 0.05


def test_n1_preserves_autocorrelation_of_each_series():
    """A persistence-matched null fixture must not be flagged by the i.i.d. bias artefact."""
    m, x, valid = _series(signal=False, stay=0.98)
    res = episode_permutation_mi(m, x, valid, b=200, seed=2)
    assert res["p"] > 0.01
    assert abs(res["observed"] - res["null_mean"]) < 0.05


def test_cic_is_bounded_by_message_entropy():
    stats = _planted_stats(signal=True, n_episodes=4)
    observed = run_statistics(stats)
    assert 0.0 < observed["cic"] <= observed["cic_ceiling"] + 1e-9
    assert observed["cic"] == pytest.approx(math.log(4), abs=1e-6)  # copies the message
    assert cic_ceiling(np.full(17, 1 / 17)) == pytest.approx(math.log(17))


def test_cic_null_is_conservative_for_a_deterministic_response():
    """N1 cannot reject a response that is a fixed map of the message (MI = H(m) for any
    episode's marginal); the CIC flag is therefore descriptive and the across-arm contrast and
    the interventions carry the causal claim."""
    packed = pack(_planted_stats(signal=True))
    res = permutation_null(packed, "cic", b=200, seed=1)
    assert res["observed"] == pytest.approx(math.log(4), abs=1e-6)
    assert res["p"] > 0.05


def test_cic_conditional_uses_receiver_cells():
    sums = np.zeros((9, 17, 8))
    pairs = np.zeros(9)
    sums[0][np.arange(4), np.arange(4)] = 32
    pairs[0] = 128
    sums[1][np.arange(4), np.arange(4)] = 32
    pairs[1] = 128
    pm = np.zeros(17)
    pm[:4] = 0.25
    value = cic_conditional(sums, pairs, pm)
    assert value == pytest.approx(math.log(4), abs=1e-6)
    assert cic(sums.sum(axis=0), pairs.sum(), pm) == pytest.approx(math.log(4), abs=1e-6)


def test_n1_gate_on_independent_autocorrelated_fixtures():
    res = null_fixture_fpr(episodes=16, horizon=64, runs=60, b=100, stay=0.9, seed=99)
    assert 0.0 <= res["fpr"] <= 0.15  # small-n binomial band around 0.05
    assert res["runs"] == 60


def test_null_needs_two_episodes():
    with pytest.raises(ValueError):
        permutation_null(pack([EpisodeStats.empty()]), "cic", b=10)
    with pytest.raises(ValueError):
        episode_permutation_mi(np.zeros((1, 8), np.int64), np.zeros((1, 8), np.int64),
                               np.ones((1, 8), bool), b=10)
