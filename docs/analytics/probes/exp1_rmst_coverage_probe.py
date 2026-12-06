"""RMST interval-coverage probe for docs/analytics/exp1_analysis_plan.md (P4, §7).

Reproduces the plan's Appendix A figures: at n = 10 runs of 32 x 32 exponential
agent-episodes with means 100 and 200 ticks and an administrative censor at horizon 256,
it measures (a) how often the 95% percentile bootstrap interval on a single run-mean RMST
covers the true RMST, (b) how often the Student-t interval does, and (c) how often Welch's t
detects the planted 2x lifespan effect, over 600 replicates with 2,000 bootstrap resamples.

All output is SYNTHETIC simulated lifespans, not a GODSEED result.

Seed: `np.random.default_rng(20261206)`, one stream for the whole run.
Command (from the repo root):
    uv run -q --with numpy --with scipy python docs/analytics/probes/exp1_rmst_coverage_probe.py
"""

import numpy as np
from scipy import stats


def km_rmst(t, c, tau):
    t = np.asarray(t, float)
    c = np.asarray(c, bool)
    order = np.argsort(t)
    t, c = t[order], c[order]
    times, surv = [0.0], [1.0]
    s = 1.0
    n = len(t)
    i = 0
    while i < len(t):
        tt = t[i]
        d = 0
        cnt = 0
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


rng = np.random.default_rng(20261206)
HOR, N = 256, 10


def sim(mu):
    t = rng.exponential(mu, size=(32, 32))
    return np.minimum(t, HOR), t >= HOR


REPS = 600
cov_p = cov_t = hit = 0
ta = 100 * (1 - np.exp(-HOR / 100))
for _ in range(REPS):
    a = np.array([km_rmst(*map(np.ravel, sim(100.0)), HOR) for _ in range(N)])
    b = np.array([km_rmst(*map(np.ravel, sim(200.0)), HOR) for _ in range(N)])
    idx = rng.integers(0, N, size=(2000, N))
    lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
    cov_p += lo <= ta <= hi
    se = a.std(ddof=1) / np.sqrt(N)
    h = stats.t.ppf(0.975, N - 1) * se
    cov_t += a.mean() - h <= ta <= a.mean() + h
    hit += stats.ttest_ind(b, a, equal_var=False).pvalue < 0.05
print(f"{cov_p / REPS:.4f} {cov_t / REPS:.4f} {hit / REPS}")
print(
    f"coverage_percentile_mean={cov_p}/{REPS} coverage_t_mean={cov_t}/{REPS} "
    f"planted_2x_detected_welch={hit}/{REPS}"
)
