import numpy as np
import pytest
from sklearn.metrics import mutual_info_score

from emergence import stats as S


def test_mi_matches_reference_and_bias_correction():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 2000)
    y = (x + rng.integers(0, 2, 2000)) % 4
    ref = mutual_info_score(x, y) / np.log(2)
    assert S.mutual_information(x, y, "none") == pytest.approx(ref, abs=1e-10)
    # independent variables: plug-in MI is biased upward, Miller-Madow removes most of it
    xs = rng.integers(0, 8, (200, 300))
    ys = rng.integers(0, 8, (200, 300))
    plug = np.mean([S.mutual_information(a, b, "none") for a, b in zip(xs, ys, strict=True)])
    mm = np.mean([S.mutual_information(a, b) for a, b in zip(xs, ys, strict=True)])
    assert plug > 0.1 and abs(mm) < 0.25 * plug


def test_mi_controlled_values():
    x = np.repeat(np.arange(4), 250)
    assert S.mutual_information(x, x, "none") == pytest.approx(2.0)
    assert S.entropy(np.bincount(x), "none") == pytest.approx(2.0)


def test_cmi_zero_when_conditionally_independent():
    rng = np.random.default_rng(1)
    z = rng.integers(0, 4, 5000)
    x = (z + (rng.random(5000) < 0.2)) % 4
    y = (z + (rng.random(5000) < 0.2)) % 4
    assert S.mutual_information(x, y) > 0.5
    obs, null, p = S.cmi_permutation_test(x, y, z, 199, rng)
    assert p > 0.01
    assert obs < 0.01


def test_stratified_permutation_stays_in_strata():
    rng = np.random.default_rng(2)
    s = rng.integers(0, 5, 100)
    perm = S.permutation_indices(100, 50, rng, s)
    assert (s[perm] == s[None, :]).all()
    assert all(sorted(p) == list(range(100)) for p in perm)


def test_permutation_test_calibrated():
    rng = np.random.default_rng(3)
    ps = [
        S.mi_permutation_test(rng.integers(0, 4, 200), rng.integers(0, 3, 200), 99, rng)[2]
        for _ in range(400)
    ]
    fpr = np.mean(np.array(ps) < 0.05)
    lo, hi = S.clopper_pearson(int(fpr * 400), 400)
    assert lo <= 0.05 + 0.02 and fpr <= 0.08


def test_fisher_and_ci():
    assert S.fisher_combine([0.5]) == 0.5
    assert S.fisher_combine([0.01, 0.01, 0.01]) < 0.001
    m, lo, hi = S.mean_ci([1, 2, 3, 4])
    assert lo < m < hi
    assert S.mean_ci([1.0])[1] is None


def test_gini_and_jsd():
    assert S.gini([1, 1, 1, 1]) == pytest.approx(0)
    assert S.gini([0, 0, 0, 10]) == pytest.approx(0.75)
    assert S.jensen_shannon([1, 0], [0, 1]) == pytest.approx(1.0)
