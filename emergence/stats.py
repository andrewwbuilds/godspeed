"""Statistical primitives: entropies, (conditional) mutual information with bias correction,
vectorized permutation nulls, per-world tests combined across independent worlds, and
confidence intervals over independent units.

Conventions: logs are base 2 (bits). Permutation p-values use the (1 + #{null >= obs}) /
(1 + P) estimator, which is valid (super-uniform) under exchangeability.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats as sps

from emergence.evidence import EffectSize, StatTest, Unit

LOG2 = np.log(2.0)


# ---------------------------------------------------------------------------------------------
# encoding
def encode(values) -> tuple[np.ndarray, int]:
    """Map arbitrary hashable labels to dense ints 0..k-1."""
    arr = np.asarray(values)
    _, inv = np.unique(arr, return_inverse=True)
    inv = inv.reshape(-1).astype(np.int64)
    return inv, int(inv.max()) + 1 if inv.size else 0


def _xlogx(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    out = np.zeros_like(c)
    m = c > 0
    out[m] = c[m] * np.log(c[m])
    return out


# ---------------------------------------------------------------------------------------------
# entropy
def entropy(counts, correction: str = "miller_madow") -> float:
    """Entropy in bits of a count vector. ``correction``: 'none' (plug-in) or 'miller_madow'."""
    c = np.asarray(counts, dtype=np.float64).ravel()
    n = c.sum()
    if n <= 0:
        return 0.0
    h = (np.log(n) - _xlogx(c).sum() / n) / LOG2
    if correction == "miller_madow":
        h += (np.count_nonzero(c) - 1) / (2.0 * n * LOG2)
    return float(h)


def _mi_from_codes(codes: np.ndarray, kx: int, ky: int) -> np.ndarray:
    """Plug-in MI (bits) for each row of a [P, n] array of joint codes x*ky + y."""
    codes = np.atleast_2d(codes)
    p, n = codes.shape
    offs = (np.arange(p, dtype=np.int64) * (kx * ky))[:, None]
    joint = np.bincount((codes + offs).ravel(), minlength=p * kx * ky).reshape(p, kx, ky)
    jx = joint.sum(2)
    jy = joint.sum(1)
    s = _xlogx(joint).sum((1, 2)) - _xlogx(jx).sum(1) - _xlogx(jy).sum(1) + n * np.log(n)
    return s / n / LOG2


def mutual_information(x, y, correction: str = "miller_madow") -> float:
    """I(X;Y) in bits for discrete samples. Miller-Madow correction subtracts the expected
    positive bias (Kx_eff*Ky_eff - Kx_eff - Ky_eff + 1) / (2 n ln 2)."""
    xi, kx = encode(x)
    yi, ky = encode(y)
    n = xi.size
    if n == 0:
        return 0.0
    mi = float(_mi_from_codes(xi * ky + yi, kx, ky)[0])
    if correction == "miller_madow":
        joint = np.bincount(xi * ky + yi, minlength=kx * ky)
        kxy = np.count_nonzero(joint)
        kx_e = np.count_nonzero(np.bincount(xi, minlength=kx))
        ky_e = np.count_nonzero(np.bincount(yi, minlength=ky))
        mi -= (kxy - kx_e - ky_e + 1) / (2.0 * n * LOG2)
    return mi


def _cmi_from_codes(
    xc: np.ndarray, y: np.ndarray, z: np.ndarray, kx: int, ky: int, kz: int
) -> np.ndarray:
    """Plug-in I(X;Y|Z) for each row of X codes [P, n] with fixed y, z [n]."""
    xc = np.atleast_2d(xc)
    p, n = xc.shape
    k = kx * ky * kz
    offs = (np.arange(p, dtype=np.int64) * k)[:, None]
    codes = (z[None, :] * (kx * ky) + xc * ky + y[None, :]) + offs
    joint = np.bincount(codes.ravel(), minlength=p * k).reshape(p, kz, kx, ky)
    pxz = joint.sum(3)
    pyz = joint.sum(2)
    pz = joint.sum((2, 3))
    s = (
        _xlogx(joint).sum((1, 2, 3))
        + _xlogx(pz).sum(1)
        - _xlogx(pxz).sum((1, 2))
        - _xlogx(pyz).sum((1, 2))
    )
    return s / n / LOG2


def conditional_mutual_information(x, y, z) -> float:
    """Plug-in I(X;Y|Z) in bits."""
    xi, kx = encode(x)
    yi, ky = encode(y)
    zi, kz = encode(z)
    if xi.size == 0:
        return 0.0
    return float(_cmi_from_codes(xi, yi, zi, kx, ky, kz)[0])


# ---------------------------------------------------------------------------------------------
# permutations
def permutation_indices(n: int, n_perm: int, rng: np.random.Generator, strata=None) -> np.ndarray:
    """[n_perm, n] permutations; with ``strata`` values only move within their stratum."""
    base = np.broadcast_to(np.arange(n, dtype=np.int64), (n_perm, n))
    if strata is None:
        return rng.permuted(base, axis=1)
    s, k = encode(strata)
    order = np.argsort(s, kind="stable")
    bounds = np.searchsorted(s[order], np.arange(k + 1))
    out = np.empty((n_perm, n), dtype=np.int64)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        idx = order[a:b]
        if idx.size == 1:
            out[:, idx] = idx
        elif idx.size:
            out[:, idx] = idx[
                rng.permuted(np.broadcast_to(np.arange(idx.size), (n_perm, idx.size)), axis=1)
            ]
    return out


def permutation_pvalue(observed: float, null: np.ndarray, alternative: str = "greater") -> float:
    null = np.asarray(null, dtype=np.float64)
    eps = 1e-12 * max(1.0, abs(observed))
    if alternative == "greater":
        k = np.count_nonzero(null >= observed - eps)
    elif alternative == "less":
        k = np.count_nonzero(null <= observed + eps)
    else:
        mu = null.mean()
        k = np.count_nonzero(np.abs(null - mu) >= abs(observed - mu) - eps)
    return float((1 + k) / (1 + null.size))


def mi_permutation_test(x, y, n_perm: int, rng: np.random.Generator, strata=None):
    """Observed plug-in I(X;Y), its permutation null (X shuffled, optionally within strata),
    and the permutation p-value."""
    xi, kx = encode(x)
    yi, ky = encode(y)
    obs = float(_mi_from_codes(xi * ky + yi, kx, ky)[0])
    null = np.concatenate(
        [
            _mi_from_codes(
                xi[permutation_indices(xi.size, m, rng, strata)] * ky + yi[None, :], kx, ky
            )
            for m in _chunks(n_perm, xi.size)
        ]
    )
    return obs, null, permutation_pvalue(obs, null)


def _chunks(n_perm: int, n: int, budget: int = 2**22) -> list[int]:
    """Split ``n_perm`` permutations into chunks of at most ``budget`` elements each."""
    per = max(1, budget // max(1, n))
    return [min(per, n_perm - i) for i in range(0, n_perm, per)]


def cmi_permutation_test(x, y, z, n_perm: int, rng: np.random.Generator):
    """I(X;Y|Z) with the conditional-permutation null: X shuffled within strata of Z, which
    preserves X-Z and Y-Z dependence and destroys only X-Y dependence given Z."""
    xi, kx = encode(x)
    yi, ky = encode(y)
    zi, kz = encode(z)
    obs = float(_cmi_from_codes(xi, yi, zi, kx, ky, kz)[0])
    null = np.concatenate(
        [
            _cmi_from_codes(xi[permutation_indices(xi.size, m, rng, zi)], yi, zi, kx, ky, kz)
            for m in _chunks(n_perm, xi.size)
        ]
    )
    return obs, null, permutation_pvalue(obs, null)


# ---------------------------------------------------------------------------------------------
# combining independent units
def fisher_combine(pvalues: Sequence[float]) -> float:
    p = np.clip(np.asarray(pvalues, dtype=np.float64), 1e-300, 1.0)
    if p.size == 0:
        return 1.0
    if p.size == 1:
        return float(p[0])
    return float(sps.chi2.sf(-2.0 * np.log(p).sum(), 2 * p.size))


def mean_ci(
    values: Sequence[float], level: float = 0.95
) -> tuple[float, float | None, float | None]:
    """Mean and Student-t CI over independent units (None when n < 2)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), None, None
    m = float(v.mean())
    if v.size < 2:
        return m, None, None
    se = float(v.std(ddof=1) / np.sqrt(v.size))
    if se == 0:
        return m, m, m
    h = float(sps.t.ppf(0.5 + level / 2, v.size - 1) * se)
    return m, m - h, m + h


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float | None, float | None]:
    """Percentile bootstrap over independent units."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), None, None
    est = float(stat(v))
    if v.size < 2:
        return est, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, (n_boot, v.size))
    boots = np.array([stat(v[i]) for i in idx])
    a = (1 - level) / 2
    return est, float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def world_permutation_test(
    test: str,
    statistic_name: str,
    null_model: str,
    observed: Sequence[float],
    nulls: Sequence[np.ndarray],
    alpha: float = 0.05,
    alternative: str = "greater",
    unit: Unit = Unit.WORLD,
) -> StatTest:
    """Combine per-world permutation tests into one StatTest with worlds as the unit.

    Per-world p-values are combined with Fisher's method (worlds are independent). The effect
    size is the mean across worlds of the standardized excess (obs - mean(null)) / sd(null),
    with a Student-t CI over worlds.
    """
    ps, zs, excess = [], [], []
    n_perm = None
    for obs, null in zip(observed, nulls, strict=True):
        null = np.asarray(null, dtype=np.float64)
        n_perm = null.size
        ps.append(permutation_pvalue(obs, null, alternative))
        sd = null.std(ddof=1) if null.size > 1 else 0.0
        excess.append(obs - null.mean())
        zs.append((obs - null.mean()) / sd if sd > 0 else 0.0)
    m, lo, hi = mean_ci(zs)
    em, elo, ehi = mean_ci(excess)
    return (
        StatTest(
            test=test,
            statistic_name=statistic_name,
            statistic=float(np.mean(observed)) if len(observed) else float("nan"),
            null_model=null_model,
            n_units=len(ps),
            unit=unit,
            p_value=fisher_combine(ps),
            alpha=alpha,
            effect_size=EffectSize(
                "mean standardized excess over null (z)", m, lo, hi, ci_method="t over units"
            ),
            n_permutations=n_perm,
            alternative=alternative,
            per_unit_p=tuple(float(p) for p in ps),
        )
        if ps
        else _empty_test(test, statistic_name, null_model, alpha)
    )


def _empty_test(test, statistic_name, null_model, alpha) -> StatTest:
    return StatTest(test, statistic_name, float("nan"), null_model, 1, p_value=1.0, alpha=alpha)


def excess_over_null(observed: Sequence[float], nulls: Sequence[np.ndarray]) -> EffectSize:
    ex = [o - np.mean(n) for o, n in zip(observed, nulls, strict=True)]
    m, lo, hi = mean_ci(ex)
    return EffectSize("mean excess over null mean", m, lo, hi, ci_method="t over units")


# ---------------------------------------------------------------------------------------------
# two-arm comparisons (controlled experiments; units = runs)
def hedges_g(a: Sequence[float], b: Sequence[float], level: float = 0.95) -> EffectSize:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = a.size, b.size
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else 0.0
    j = 1 - 3 / (4 * (na + nb) - 9)
    g = d * j
    se = np.sqrt((na + nb) / (na * nb) + g * g / (2 * (na + nb)))
    z = sps.norm.ppf(0.5 + level / 2)
    return EffectSize(
        "Hedges g (treatment - control)",
        float(g),
        float(g - z * se),
        float(g + z * se),
        level,
        "normal approx",
    )


def two_sample_permutation(
    a, b, n_perm: int = 9999, seed: int = 0, alternative: str = "two-sided"
) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    obs = a.mean() - b.mean()
    perm = permutation_indices(pooled.size, n_perm, rng)
    x = pooled[perm]
    null = x[:, : a.size].mean(1) - x[:, a.size :].mean(1)
    if alternative == "two-sided":
        return permutation_pvalue(abs(obs), np.abs(null))
    return permutation_pvalue(obs, null, alternative)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(sps.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(sps.beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def jensen_shannon(p, q) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def gini(values) -> float:
    v = np.sort(np.asarray(values, dtype=np.float64))
    if v.size == 0 or v.sum() == 0:
        return 0.0
    n = v.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


# ---------------------------------------------------------------------------------------------
# time-series nulls (autocorrelation-preserving)
def circular_shift_indices(
    n: int, n_perm: int, rng: np.random.Generator, min_frac: float = 0.1
) -> np.ndarray:
    """[n_perm, n] indices of circular shifts by k in [min_frac*n, (1-min_frac)*n).

    Preserves the series' autocorrelation exactly (it is a rotation of the sequence), so it is the
    correct exchangeability null for autocorrelated event series (messages, contexts, positions).
    """
    lo = max(1, int(round(min_frac * n)))
    hi = max(lo + 1, int(round((1 - min_frac) * n)))
    shifts = rng.integers(lo, hi, n_perm)
    base = np.arange(n, dtype=np.int64)
    return (base[None, :] + shifts[:, None]) % n


def block_permutation_indices(
    n: int, n_perm: int, rng: np.random.Generator, block: int
) -> np.ndarray:
    """[n_perm, n] indices from permuting contiguous blocks of length ``block``.

    Choose ``block`` at several autocorrelation times (see :func:`integrated_autocorr_time`) so
    within-block dependence survives the null.
    """
    block = max(1, min(int(block), n))
    nb = int(np.ceil(n / block))
    blocks = [np.arange(i * block, min(n, (i + 1) * block)) for i in range(nb)]
    out = np.empty((n_perm, n), dtype=np.int64)
    for r in range(n_perm):
        order = rng.permutation(nb)
        out[r] = np.concatenate([blocks[i] for i in order])[:n]
    return out


def integrated_autocorr_time(values, max_lag: int | None = None) -> float:
    """Integrated autocorrelation time of a discrete or numeric series (Sokal's window).

    Returns 1.0 for an independent series; values near the mean run length for a persistent chain.
    """
    v = np.asarray(values)
    n = v.size
    if n < 3:
        return 1.0
    codes, _ = encode(v)
    x = codes.astype(np.float64) if np.issubdtype(v.dtype, np.number) else codes.astype(np.float64)
    x = x - x.mean()
    var = float(x.dot(x) / n)
    if var <= 0:
        return 1.0
    max_lag = max_lag or min(n // 4, 1000)
    tau = 1.0
    for k in range(1, max_lag):
        rho = float(x[:-k].dot(x[k:]) / (n * var))
        if rho <= 0:
            break
        tau += 2.0 * rho
    return float(tau)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (familywise error control over a fixed test family)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order, start=1):
        val = min(1.0, (m - rank + 1) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def by_adjust(pvalues: Sequence[float]) -> list[float]:
    """Benjamini-Yekutieli adjusted p-values (FDR under arbitrary dependence)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    c = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        running = min(running, p[idx] * m * c / rank)
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


def geyer_tau(values, max_lag: int | None = None) -> float:
    """Integrated autocorrelation time tau = 1 + 2 sum_k rho_k with Geyer's initial positive
    sequence truncation (stop at the first pair k with rho_2k + rho_2k+1 <= 0).

    Applied to the discrete series itself (coded as integers). For a two-state persistent chain
    with self-transition probability ``stay`` this returns 1 + 2*stay/(1-stay), i.e. about twice
    the mean run length, which is deliberately conservative when sizing blocks or deciding whether
    a circular shift is admissible (Exp 2 amendment v1 §2, N2/N3).
    """
    v = np.asarray(values)
    if v.size < 3:
        return 1.0
    if not np.issubdtype(v.dtype, np.number) or v.dtype.kind in "USbO":
        v, _ = encode(v)
    x = np.asarray(v, dtype=np.float64)
    x = x - x.mean()
    n = x.size
    var = float(x.dot(x) / n)
    if var <= 0:
        return 1.0
    max_lag = max_lag or max(2, n // 2)
    taus = []
    for k in range(0, max_lag - 1, 2):
        r0 = float(x[: n - k].dot(x[k:]) / n)
        r1 = float(x[: n - k - 1].dot(x[k + 1 :]) / n) if n - k - 1 > 0 else 0.0
        gamma = (r0 + r1) / var
        if gamma <= 0:
            break
        taus.append(gamma)
    return float(max(1.0, -1.0 + 2.0 * sum(taus)))


def episode_labels(ticks, episode_length: int) -> np.ndarray:
    """Contiguous episode index per observation: floor((tick - min) / episode_length)."""
    t = np.asarray(ticks, dtype=np.int64)
    if t.size == 0:
        return np.zeros(0, dtype=np.int64)
    if episode_length <= 0:
        raise ValueError("episode_length must be positive")
    return (t - t.min()) // int(episode_length)


def episode_permutation_test(
    x, y, episodes, n_perm: int, rng: np.random.Generator, statistic, alternative: str = "greater"
):
    """Episode-level permutation null (Exp 2 amendment v1, N1).

    Pairs episode *i*'s ``x`` series with episode ``j``'s ``y`` series (tick-aligned, truncated to
    the shorter episode), averaged over episodes and over pooled across episodes. Episodes are
    exchangeable under H0, so the null is exact up to Monte Carlo error, within-episode
    autocorrelation is preserved exactly, and the effective sample is the number of episodes, not
    the number of ticks.

    ``statistic(x, y) -> float`` accepts two 1-D arrays of equal length. Returns
    ``(observed, null, p, n_episodes)``.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    episodes = np.asarray(episodes)
    n = min(x.size, y.size, episodes.size)
    x, y, episodes = x[:n], y[:n], episodes[:n]
    lab, k = encode(episodes)
    if k < 2:
        return float("nan"), np.zeros(0), float("nan"), 0
    xs = [x[lab == e] for e in range(k)]
    ys = [y[lab == e] for e in range(k)]
    obs = float(np.mean([statistic(a, b[: a.size]) for a, b in zip(xs, ys, strict=True)]))
    null = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        perm = rng.permutation(k)
        while k > 1 and np.array_equal(perm, np.arange(k)):  # never pair an episode with itself
            perm = rng.permutation(k)
        vals = []
        for i in range(k):
            a = xs[i]
            c = ys[perm[i]][: a.size]
            m = min(a.size, c.size)
            if m >= 2:
                vals.append(statistic(a[:m], c[:m]))
        null[b] = float(np.mean(vals)) if vals else np.nan
    null = null[np.isfinite(null)]
    p = permutation_pvalue(obs, null, alternative) if null.size else float("nan")
    return obs, null, p, k
