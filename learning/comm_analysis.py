"""Communication statistics and their calibrated nulls (Experiment 2, amended null N1).

Implements, per run, from recorded evaluation episodes:

* **speaker entropy** H(m) of the emitted-symbol distribution (16 symbols + SILENT);
* **listening MI** I(m_t ; a_listener,t+1) over delivered messages and the listener's action
  type one tick later, plug-in estimated (Miller–Madow correction available);
* **CIC** one-step causal influence of communication (Lowe et al. 2019, Algorithm 1),
  reconstructed from per-episode sums of p(a | m_j) over (receiver state, in-range slot)
  pairs and the message marginal p(m_j); reported beside its entropy ceiling H(m);
* **CIC conditioned on the receiver's own observation**, computed per coarse receiver cell
  and pooled as I(m ; a | cell).

The null is the adopted amendment's **N1 episode-level permutation** (B = 1,000, exact
Monte-Carlo p = (1 + #{T_b ≥ T_obs}) / (B + 1)): episode i's messages are paired with
episode π(i)'s listener states/actions, so within-episode autocorrelation is preserved and
the effective sample is the 32 independent episodes, not the ticks.

Everything here is read-only with respect to policies and reward.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

NUM_TOKENS = 17
NUM_SYMBOLS = 16
NUM_ACTION_TYPES = 8
CONTEXTS = 9


# ---------------------------------------------------------------- information measures
def mi_from_joint(p: np.ndarray) -> float:
    """Plug-in MI (nats) of a joint distribution whose rows sum to p(m)."""
    p = np.asarray(p, np.float64)
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p / total
    pm = p.sum(axis=1, keepdims=True)
    pa = p.sum(axis=0, keepdims=True)
    denom = pm * pa
    ok = (p > 0) & (denom > 0)
    return float(np.sum(p[ok] * np.log(p[ok] / denom[ok])))


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, np.float64)
    p = p / max(p.sum(), 1e-12)
    pos = p > 0
    return float(-(p[pos] * np.log(p[pos])).sum())


def miller_madow_mi(counts: np.ndarray) -> float:
    """Plug-in MI plus the Miller–Madow bias correction (K occupied cells, N samples)."""
    counts = np.asarray(counts, np.float64)
    n = counts.sum()
    if n <= 0:
        return 0.0
    mi = mi_from_joint(counts)
    k = int((counts > 0).sum())
    return float(mi + (k - 1) / (2.0 * n))


def cic(sums: np.ndarray, n_pairs: float, marginal: np.ndarray) -> float:
    """One-step CIC from sums of p(a | m_j) over (state, slot) pairs and p(m_j)."""
    if n_pairs <= 0:
        return 0.0
    p_am = (np.asarray(sums, np.float64) / n_pairs) * np.asarray(marginal, np.float64)[:, None]
    return mi_from_joint(p_am)


def cic_from_block(block: np.ndarray) -> float:
    """CIC from an unnormalized p(a, m_j) block (episode-marginal weighted sums)."""
    return mi_from_joint(block)


def conditional_mi(blocks: np.ndarray, weights: np.ndarray) -> float:
    """Pair-weighted average of within-cell MI of unnormalized p(a, m) blocks."""
    weights = np.asarray(weights, np.float64)
    total = weights.sum()
    if total <= 0:
        return 0.0
    out = 0.0
    for c in range(weights.size):
        if weights[c] > 0:
            out += (weights[c] / total) * mi_from_joint(blocks[c])
    return float(out)


def cic_ceiling(marginal: np.ndarray) -> float:
    return entropy(marginal)


def cic_conditional(ctx_sums: np.ndarray, ctx_pairs: np.ndarray, marginal: np.ndarray) -> float:
    """I(m ; a | receiver cell) as a pair-count-weighted average of within-cell CIC."""
    ctx_sums = np.asarray(ctx_sums, np.float64)
    ctx_pairs = np.asarray(ctx_pairs, np.float64)
    total = ctx_pairs.sum()
    if total <= 0:
        return 0.0
    out = 0.0
    for k in range(ctx_sums.shape[0]):
        if ctx_pairs[k] > 0:
            out += (ctx_pairs[k] / total) * cic(ctx_sums[k], ctx_pairs[k], marginal)
    return float(out)


# ---------------------------------------------------------------- per-episode statistics
@dataclasses.dataclass
class EpisodeStats:
    """Sufficient statistics of one evaluation episode."""

    listen_joint: np.ndarray       # [17, 8] counts of (message at t, listener action at t+1)
    n_listen: int
    listen_pm: np.ndarray          # [17] message marginal over counted ticks
    emitted_counts: np.ndarray     # [17] emitted symbols of every living slot
    task_joint: np.ndarray         # [17, 9] emitted symbol vs emitter's patch direction
    task_n: int
    task_pm: np.ndarray            # [17] emitted-symbol marginal over those ticks
    cic_sums: np.ndarray           # [17, 8] sum of p(a | m_j) over (state, slot) pairs
    cic_pairs: float
    p_m_cic: np.ndarray            # [17] marginal of slot-j values at decision points
    cic_ctx_sums: np.ndarray       # [9, 17, 8]
    cic_ctx_pairs: np.ndarray      # [9]

    @classmethod
    def empty(cls) -> EpisodeStats:
        return cls(
            listen_joint=np.zeros((NUM_TOKENS, NUM_ACTION_TYPES)),
            n_listen=0,
            listen_pm=np.zeros(NUM_TOKENS),
            emitted_counts=np.zeros(NUM_TOKENS),
            task_joint=np.zeros((NUM_TOKENS, 9)),
            task_n=0,
            task_pm=np.zeros(NUM_TOKENS),
            cic_sums=np.zeros((NUM_TOKENS, NUM_ACTION_TYPES)),
            cic_pairs=0.0,
            p_m_cic=np.zeros(NUM_TOKENS),
            cic_ctx_sums=np.zeros((CONTEXTS, NUM_TOKENS, NUM_ACTION_TYPES)),
            cic_ctx_pairs=np.zeros(CONTEXTS),
        )


def run_statistics(stats: list[EpisodeStats]) -> dict:
    """Observed per-run statistics (pooled over the run's episodes)."""
    listen_joint = sum((s.listen_joint for s in stats), np.zeros((NUM_TOKENS, NUM_ACTION_TYPES)))
    n_listen = sum(s.n_listen for s in stats)
    cic_sums = sum((s.cic_sums for s in stats), np.zeros((NUM_TOKENS, NUM_ACTION_TYPES)))
    cic_pairs = float(sum(s.cic_pairs for s in stats))
    ctx_sums = sum(
        (s.cic_ctx_sums for s in stats), np.zeros((CONTEXTS, NUM_TOKENS, NUM_ACTION_TYPES))
    )
    ctx_pairs = sum((s.cic_ctx_pairs for s in stats), np.zeros(CONTEXTS))
    emitted = sum((s.emitted_counts for s in stats), np.zeros(NUM_TOKENS))
    p_m_cic = sum((s.p_m_cic * s.cic_pairs for s in stats), np.zeros(NUM_TOKENS))
    p_m_cic = p_m_cic / max(cic_pairs, 1.0)
    p_m_cic = p_m_cic / max(cic_pairs, 1.0)
    block = (cic_sums / max(cic_pairs, 1.0)) * p_m_cic[:, None]
    ctx_block = (ctx_sums / np.maximum(ctx_pairs, 1e-12)[:, None, None]) * p_m_cic[None, :, None]
    return {
        "listening_mi": mi_from_joint(listen_joint) if n_listen else 0.0,
        "listening_mi_mm": miller_madow_mi(listen_joint) if n_listen else 0.0,
        "speaker_entropy": entropy(emitted),
        "speaker_entropy_ceiling": math.log(NUM_TOKENS),
        "cic": cic_from_block(block),
        "cic_ceiling": cic_ceiling(p_m_cic),
        "cic_conditional": conditional_mi(ctx_block, ctx_pairs),
        "n_listen": n_listen,
        "cic_pairs": cic_pairs,
        "emissions": float(emitted.sum()),
        "emission_rate": float(emitted.sum() / max(sum(s.n_listen for s in stats), 1)),
    }


# ---------------------------------------------------------------- amended null (N1)
def _rows_to_conditional(counts: np.ndarray) -> np.ndarray:
    """p(column | row) with zero rows left at zero."""
    counts = np.asarray(counts, np.float64)
    denom = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, denom, out=np.zeros_like(counts), where=denom > 0)


def pack(stats: list[EpisodeStats]) -> dict:
    """Stack per-episode sufficient statistics into arrays for vectorised permutation."""
    return {
        "listen_joint": np.stack([s.listen_joint for s in stats]),
        "listen_pa": np.stack([s.listen_joint.sum(axis=0) / max(s.n_listen, 1) for s in stats]),
        "listen_pm": np.stack([s.listen_pm for s in stats]),
        "n_listen": np.array([s.n_listen for s in stats], np.float64),
        "cic_sums": np.stack([s.cic_sums for s in stats]),
        "cic_pm": np.stack([s.p_m_cic for s in stats]),
        "ctx_sums": np.stack([s.cic_ctx_sums for s in stats]),
        "ctx_pairs": np.stack([s.cic_ctx_pairs for s in stats]),
        "task_joint": np.stack([s.task_joint for s in stats]),
        "task_px": np.stack([s.task_joint.sum(axis=0) / max(s.task_n, 1) for s in stats]),
        "task_pm": np.stack([s.task_pm for s in stats]),
        "task_n": np.array([s.task_n for s in stats], np.float64),
    }


def mi_batch(p: np.ndarray) -> np.ndarray:
    """Plug-in MI for a batch of joint distributions [B, r, c] (nats)."""
    p = np.asarray(p, np.float64)
    total = p.sum(axis=(1, 2), keepdims=True)
    p = np.divide(p, total, out=np.zeros_like(p), where=total > 0)
    pm = p.sum(axis=2, keepdims=True)
    pa = p.sum(axis=1, keepdims=True)
    denom = pm * pa
    ok = (p > 0) & (denom > 0)
    terms = np.where(ok, p * np.log(np.where(ok, p / np.where(ok, denom, 1.0), 1.0)), 0.0)
    return terms.sum(axis=(1, 2))


def pair_joint_tables(series_m: np.ndarray, series_x: np.ndarray, valid: np.ndarray,
                      r_m: int, r_x: int) -> np.ndarray:
    """Joint counts [E, E, r_m, r_x] of (episode j's message, episode i's outcome).

    ``series_m``/``series_x`` are [E, L] integer series (one entry per decision point) and
    ``valid`` is [E, L] bool; a pair keeps only positions valid in both episodes. This is the
    amended N1 pairing: whole episodes are exchangeable, their ticks are not.
    """
    e = series_m.shape[0]
    joint = np.zeros((e, e, r_m, r_x))
    for i in range(e):
        for j in range(e):
            m = valid[i] & valid[j]
            if not m.any():
                continue
            np.add.at(joint[i, j], (series_m[j][m], series_x[i][m]), 1)
    return joint


def episode_permutation_mi(series_m: np.ndarray, series_x: np.ndarray, valid: np.ndarray,
                           b: int = 1000, seed: int = 0, r_m: int = 17, r_x: int = 8) -> dict:
    """N1 episode-level permutation for an MI statistic computed on two tick series.

    The observed statistic pools the real within-episode pairs; the null pairs episode i's
    outcome series with episode pi(i)'s message series over the ticks valid in both, so each
    series keeps its own autocorrelation and the effective sample is the number of episodes.
    """
    e = series_m.shape[0]
    if e < 2:
        raise ValueError("N1 needs at least two episodes")
    joint = pair_joint_tables(series_m, series_x, valid, r_m, r_x)
    observed = float(mi_from_joint(joint[np.arange(e), np.arange(e)].sum(axis=0)))
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(e) for _ in range(b)])
    pooled = joint[np.arange(e)[None, :], perms]  # [b, i, m, x]
    null = mi_batch(pooled.sum(axis=1))
    p_value = (1.0 + float(np.sum(null >= observed))) / (b + 1.0)
    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_p95": float(np.quantile(null, 0.95)),
        "null_sd": float(null.std()),
        "p": p_value,
        "b": int(b),
        "informative": bool(observed > np.quantile(null, 0.95)),
        "shuffle_subtracted": float(observed - null.mean()),
    }


def _perm_stats(packed: dict, perm: np.ndarray, statistic: str) -> np.ndarray:
    """CIC statistics for every row of the permutation matrix ``perm`` [B, E].

    Listening MI and speaker task information are computed on the tick series by
    :func:`episode_permutation_mi`; only the CIC statistics live on sufficient statistics.
    """
    if statistic in ("listening_mi", "task_mi"):
        raise ValueError(f"{statistic} uses episode_permutation_mi on the tick series")
    if statistic == "cic":
        block = np.einsum("bim,ima->bma", packed["cic_pm"][perm], packed["cic_sums"])
        return mi_batch(block)
    if statistic == "cic_conditional":
        blocks = np.einsum("bim,icma->bcma", packed["cic_pm"][perm], packed["ctx_sums"])
        weights = packed["ctx_pairs"].sum(axis=0)  # [C] (permutation-invariant)
        total = weights.sum()
        if total <= 0:
            return np.zeros(perm.shape[0])
        per_cell = mi_batch(blocks.reshape(-1, blocks.shape[2], blocks.shape[3]))
        per_cell = per_cell.reshape(perm.shape[0], blocks.shape[1])
        return (per_cell * (weights / total)[None, :]).sum(axis=1)
    raise ValueError(f"unknown statistic {statistic!r}")


def permutation_null(packed: dict, statistic: str, b: int = 1000, seed: int = 0) -> dict:
    """N1 episode-level permutation null for one run and one statistic.

    ``packed`` comes from :func:`pack`; ``statistic`` is ``"listening_mi"``, ``"cic"`` or
    ``"cic_conditional"``. p = (1 + #{T_b >= T_obs}) / (B + 1), never 0.
    """
    e = len(packed["cic_pm"])
    if e < 2:
        raise ValueError("N1 needs at least two episodes")
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(e) for _ in range(b)])
    observed = float(_perm_stats(packed, np.arange(e)[None, :], statistic)[0])
    null = _perm_stats(packed, perms, statistic)
    p_value = (1.0 + float(np.sum(null >= observed))) / (b + 1.0)
    return {
        "observed": observed,
        "null_mean": float(null.mean()),
        "null_p95": float(np.quantile(null, 0.95)),
        "null_sd": float(null.std()),
        "p": p_value,
        "b": int(b),
        "informative": bool(observed > np.quantile(null, 0.95)),
        "shuffle_subtracted": float(observed - null.mean()),
    }


# ---------------------------------------------------------------- calibration gate
def null_fixture_fpr(
    episodes: int = 32,
    horizon: int = 128,
    runs: int = 200,
    b: int = 200,
    stay: float = 0.9,
    seed: int = 20261206,
) -> dict:
    """False-positive rate of the N1 series null on independent, autocorrelated fixtures.

    Each run draws two independent two-state Markov chains (message and action) that keep
    their value with probability ``stay``; every run is null by construction.
    """
    rng = np.random.default_rng(seed)
    flags = 0
    pvals = []
    for _ in range(runs):
        m = np.stack([_markov(rng, horizon, stay, 17) for _ in range(episodes)])
        a = np.stack([_markov(rng, horizon, stay, 8) for _ in range(episodes)])
        valid = np.ones_like(m, bool)
        res = episode_permutation_mi(m, a, valid, b=b, seed=int(rng.integers(1 << 30)))
        flags += res["informative"]
        pvals.append(res["p"])
    return {
        "runs": runs,
        "fpr": flags / runs,
        "alpha": 0.05,
        "binomial_95": [0.02, 0.08],
        "gate_pass": 0.02 <= flags / runs <= 0.08,
        "mean_p": float(np.mean(pvals)),
    }


def _markov(rng, n: int, stay: float, k: int) -> np.ndarray:
    x = np.empty(n, np.int64)
    x[0] = rng.integers(k)
    steps = rng.random(n)
    for t in range(1, n):
        x[t] = x[t - 1] if steps[t] < stay else rng.integers(k)
    return x


def _joint_counts(m: np.ndarray, a: np.ndarray, k: int, j: int) -> np.ndarray:
    c = np.zeros((k, j))
    np.add.at(c, (np.asarray(m), np.asarray(a)), 1)
    return c


# ---------------------------------------------------------------- frequentist helpers
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_ci95(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, np.float64)
    if x.size < 2:
        return float(x.mean()), float("nan"), float("nan")
    se = x.std(ddof=1) / math.sqrt(x.size)
    return float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(ln_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """Upper-tail probability of Student's t (two-sided p is 2 * sf(|t|))."""
    if not math.isfinite(t):
        return float("nan")
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    return 0.5 * _betai(df / 2.0, 0.5, x)


def welch_t(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = math.sqrt(va + vb)
    t = (a.mean() - b.mean()) / se if se > 0 else 0.0
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1)) if se > 0 else 1.0
    p = 2.0 * student_t_sf(abs(t), df)
    return {"diff": float(a.mean() - b.mean()), "t": float(t), "df": float(df), "p": float(p)}


def one_sample_t(x: np.ndarray, mu: float = 0.0) -> dict:
    """Two-sided one-sample t test of mean(x) != mu."""
    x = np.asarray(x, np.float64)
    se = x.std(ddof=1) / math.sqrt(x.size) if x.size > 1 else 0.0
    t = (x.mean() - mu) / se if se > 0 else 0.0
    p = 2.0 * student_t_sf(abs(t), max(x.size - 1, 1))
    return {"diff": float(x.mean() - mu), "t": float(t), "df": float(x.size - 1),
            "p": float(p)}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    prev = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[name] = {"p": p, "p_holm": adj, "reject": adj < alpha}
    return out


__all__ = [
    "CONTEXTS",
    "EpisodeStats",
    "NUM_TOKENS",
    "cic",
    "cic_ceiling",
    "cic_conditional",
    "entropy",
    "episode_permutation_mi",
    "holm",
    "mean_ci95",
    "mi_from_joint",
    "miller_madow_mi",
    "mi_batch",
    "one_sample_t",
    "null_fixture_fpr",
    "pack",
    "pair_joint_tables",
    "permutation_null",
    "run_statistics",
    "student_t_sf",
    "welch_t",
    "wilson_ci",
]
