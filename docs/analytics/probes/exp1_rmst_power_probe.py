"""RMST estimator, interval-coverage and power probe for docs/analytics/exp1_analysis_plan.md (P3).

Simulates n = 10 runs of 32 x 32 exponential agent-episodes with arm means 100 and 200 ticks
and an administrative censor at horizon 256, then measures: the bias of the step-integral
Kaplan-Meier RMST and the censoring fraction (400 replicates), the coverage at n = 10 of the
percentile bootstrap against the Student-t interval for a single mean and for the RMST
difference (600 replicates, 2,000 resamples), Welch and Mann-Whitney detection of the planted
2x effect (1,000 replicates), and the cost of the planned contrast/IQM statistic block.

All output is SYNTHETIC simulated lifespans, not a GODSEED result.

Seed: `np.random.default_rng(20261206)` for every replicate.
Command (from the repo root):
    uv run -q --with numpy --with scipy python docs/analytics/probes/exp1_rmst_power_probe.py
"""

import time

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20261206)
HORIZON = 256
N_RUNS, N_EP, N_SLOT = 10, 32, 32
B = 10_000


def km_rmst(t, c, tau):
    """Kaplan-Meier restricted mean survival time: area under the step survival curve up to tau."""
    t = np.asarray(t, float)
    c = np.asarray(c, bool)
    order = np.argsort(t)
    t, c = t[order], c[order]
    times, surv = [0.0], [1.0]
    s, n, i = 1.0, len(t), 0
    while i < len(t):
        tt = t[i]
        d = cnt = 0
        while i < len(t) and t[i] == tt:
            d += int(not c[i])
            cnt += 1
            i += 1
        if d and tt <= tau:
            s *= 1.0 - d / n
            times.append(tt)
            surv.append(s)
        n -= cnt
    times, surv = np.asarray(times), np.asarray(surv)
    return float(np.sum(np.diff(times) * surv[:-1]) + max(0.0, tau - times[-1]) * surv[-1])


def sim_run(mean_life, rng, n_ep=N_EP, n_slot=N_SLOT, horizon=HORIZON):
    t = rng.exponential(mean_life, size=(n_ep, n_slot))
    return np.minimum(t, horizon), t >= horizon


def run_scores(mean_life, rng):
    t, c = sim_run(mean_life, rng)
    return float(t.mean()), km_rmst(t.ravel(), c.ravel(), HORIZON), float(c.mean())


def true_rmst(mu, horizon=HORIZON):
    return mu * (1.0 - np.exp(-horizon / mu))


# 1. estimator bias and censoring fraction
ta, tb = true_rmst(100.0), true_rmst(200.0)
ea, eb, cf = [], [], []
for _ in range(400):
    _, ra, ca = run_scores(100.0, RNG)
    _, rb, cb_ = run_scores(200.0, RNG)
    ea.append(ra)
    eb.append(rb)
    cf.append((ca + cb_) / 2)
ea, eb = np.array(ea), np.array(eb)
print(
    f"true_rmst_a={ta:.3f} est={ea.mean():.3f} sd={ea.std():.3f} | "
    f"true_b={tb:.3f} est={eb.mean():.3f} sd={eb.std():.3f}"
)
print(
    f"ratio_true={tb / ta:.4f} ratio_est={eb.mean() / ea.mean():.4f} "
    f"censored_fraction={np.mean(cf):.4f}"
)

# 2. CI coverage at n=10: percentile bootstrap (pre-registered) vs Student-t
cov_p = cov_t = cov_dp = 0
reps = 600
for _ in range(reps):
    _, ra, _ = run_scores(100.0, RNG)
    ra = np.array([km_rmst(*map(np.ravel, sim_run(100.0, RNG)), HORIZON) for _ in range(N_RUNS)])
    rb = np.array([km_rmst(*map(np.ravel, sim_run(200.0, RNG)), HORIZON) for _ in range(N_RUNS)])
    idx = RNG.integers(0, N_RUNS, size=(2000, N_RUNS))
    bm = ra[idx].mean(1) if False else ra[RNG.integers(0, N_RUNS, size=(2000, N_RUNS))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    cov_p += lo <= ta <= hi
    se = ra.std(ddof=1) / np.sqrt(N_RUNS)
    h = stats.t.ppf(0.975, N_RUNS - 1) * se
    cov_t += ra.mean() - h <= ta <= ra.mean() + h
    bd = rb[idx].mean(1) - ra[idx].mean(1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    cov_dp += lo <= tb - ta <= hi
print(
    f"coverage_percentile_mean={cov_p / reps:.3f} coverage_t_mean={cov_t / reps:.3f} "
    f"coverage_percentile_diff={cov_dp / reps:.3f}"
)

# 3. planted-effect recovery in the planned fixture (arm B = 2x arm A lifespan)
hits_w = hits_m = 0
reps = 1000
for _ in range(reps):
    a = np.array([run_scores(100.0, RNG)[1] for _ in range(N_RUNS)])
    b = np.array([run_scores(200.0, RNG)[1] for _ in range(N_RUNS)])
    hits_w += stats.ttest_ind(b, a, equal_var=False).pvalue < 0.05
    hits_m += stats.mannwhitneyu(b, a, alternative="two-sided").pvalue < 0.05
print(f"planted_2x_detected_welch={hits_w}/{reps} mwu={hits_m}/{reps}")

# 4. timing of the full planned statistic set at the real cardinality
t0 = time.perf_counter()
per_run = {
    a: np.array([run_scores(120.0, RNG)[1] for _ in range(N_RUNS)])
    for a in ("rand", "heur", "ff", "gru", "evo", "hybrid")
}
for a, b in (("gru", "rand"), ("gru", "ff"), ("hybrid", "evo")):
    stats.ttest_ind(per_run[a], per_run[b], equal_var=False)
    stats.mannwhitneyu(per_run[a], per_run[b])
    idx = RNG.integers(0, N_RUNS, size=(B, N_RUNS))
    d = per_run[a][idx].mean(1) - per_run[b][idx].mean(1)
    np.percentile(d, [2.5, 97.5])
    g = (per_run[a].mean() - per_run[b].mean()) / np.sqrt(
        (per_run[a].var(ddof=1) + per_run[b].var(ddof=1)) / 2
    )
    # Cliff's delta with bootstrap
    x, y = per_run[a][:, None], per_run[b][None, :]
    delta = (np.sign(x - y)).mean()
    idx2 = RNG.integers(0, N_RUNS, size=(B, N_RUNS))
    bs = [(np.sign(per_run[a][i][:, None] - per_run[b][i][None, :])).mean() for i in idx2]
    np.percentile(bs, [2.5, 97.5])
for a in per_run:
    s = per_run[a]
    idx = RNG.integers(0, N_RUNS, size=(B, N_RUNS))
    np.percentile(np.sort(s[idx], axis=1)[:, 1:-1].mean(1), [2.5, 97.5])
print(f"stats_block_s={time.perf_counter() - t0:.2f}")
