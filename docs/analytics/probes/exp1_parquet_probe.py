"""Parquet schema, timing and power probe for docs/analytics/exp1_analysis_plan.md (P1, §2, §4).

Builds the projected `eval_episode` table (6 arms x 10 runs x 2 distributions x 2 protocols x
32 episodes x 32 slots) and times build/write/read, then measures Welch detection of the
planted 2x effect over 1,000 replicates, 95% interval coverage of the RMST ratio over 200
replicates with 2,000 resamples, and the cost of the planned contrast/IQM statistics at the
real cardinality.

All output is SYNTHETIC fixture data, not a GODSEED result.

Seed: `np.random.default_rng(20261206)` for the table and every replicate.
Command (from the repo root):
    uv run -q --with numpy --with scipy --with pyarrow \
        python docs/analytics/probes/exp1_parquet_probe.py
"""

import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats

RNG = np.random.default_rng(20261206)
ARMS = ["rand", "heur", "ff", "gru", "evo", "hybrid"]
N_RUNS, N_EP, N_SLOT, HORIZON, N_DIST = 10, 32, 32, 256, 2
RESAMPLES = 10_000


def km_rmst(t, c, tau):
    """Kaplan-Meier restricted mean survival time up to tau."""
    t = np.asarray(t, float)
    c = np.asarray(c, bool)
    order = np.argsort(t)
    t, c = t[order], c[order]
    times, surv = [0.0], [1.0]
    s, n = 1.0, len(t)
    i = 0
    while i < len(t):
        tt = t[i]
        d = 0
        cnt = 0
        while i < len(t) and t[i] == tt:
            d += int(not c[i])
            cnt += 1
            i += 1
        if d:
            s *= 1.0 - d / n
            times.append(min(tt, tau))
            surv.append(s)
        n -= cnt
    times, surv = np.asarray(times), np.asarray(surv)
    times[-1] = min(times[-1], tau)
    return float(np.trapezoid(surv, times) if hasattr(np, "trapezoid") else np.trapz(surv, times))


def sim_run(mean_life, rng, n_ep=N_EP, n_slot=N_SLOT, horizon=HORIZON):
    t = rng.exponential(mean_life, size=(n_ep, n_slot))
    cens = t >= horizon
    return np.minimum(t, horizon), cens


def run_score(mean_life, rng):
    t, c = sim_run(mean_life, rng)
    return t.mean(), km_rmst(t.ravel(), c.ravel(), HORIZON)


# --- timing: build the projected eval_episode table and write it -----------------
t0 = time.perf_counter()
rows_t, rows_c, rows_a, rows_d, rows_m, rows_e, rows_g = [], [], [], [], [], [], []
aid = 0
for a in ARMS:
    for r in range(N_RUNS):
        run_id = f"{a}-{r:02d}"
        for dist in ("train", "held_out"):
            for mode in ("sampled", "greedy"):
                for ep in range(N_EP):
                    for _slot in range(N_SLOT):
                        life = float(RNG.exponential(120.0))
                        cen = life >= HORIZON
                        rows_t.append(min(life, HORIZON))
                        rows_c.append(cen)
                        rows_a.append(aid)
                        rows_d.append(dist)
                        rows_m.append(mode)
                        rows_e.append("run" + run_id)
                        rows_g.append(1000 + ep)
                        aid += 1
t_build = time.perf_counter() - t0
n_rows = len(rows_t)
schema = pa.schema(
    [
        ("schema_version", pa.string()),
        ("run_id", pa.string()),
        ("arm", pa.string()),
        ("eval_distribution", pa.string()),
        ("greedy_or_sampled", pa.string()),
        ("episode_index", pa.int32()),
        ("env_seed", pa.int64()),
        ("horizon", pa.int32()),
        ("agent_slot", pa.int32()),
        ("agent_episode_id", pa.int64()),
        ("lifetime_ticks", pa.float32()),
        ("censored", pa.bool_()),
        ("energy_gained", pa.float32()),
        ("energy_spent", pa.float32()),
        ("food_consumed", pa.float32()),
        ("deaths", pa.int8()),
        ("offspring", pa.int8()),
        ("data_label", pa.string()),
    ]
)
ep_idx = np.tile(np.arange(N_EP), n_rows // N_EP)[:n_rows]
slot_idx = np.tile(np.arange(N_SLOT), n_rows // N_SLOT)[:n_rows]
table = pa.table(
    {
        "schema_version": pa.array(["0.1.0"] * n_rows),
        "run_id": pa.array(rows_e),
        "arm": pa.array(rows_a),
        "eval_distribution": pa.array(rows_d),
        "greedy_or_sampled": pa.array(rows_m),
        "episode_index": pa.array(ep_idx, pa.int32()),
        "env_seed": pa.array(5000 + ep_idx, pa.int64()),
        "horizon": pa.array([HORIZON] * n_rows, pa.int32()),
        "agent_slot": pa.array(slot_idx, pa.int32()),
        "agent_episode_id": pa.array(rows_a, pa.int64()),
        "lifetime_ticks": pa.array(rows_t, pa.float32()),
        "censored": pa.array(rows_c, pa.bool_()),
        "energy_gained": pa.array(np.full(n_rows, np.nan), pa.float32()),
        "energy_spent": pa.array(np.full(n_rows, np.nan), pa.float32()),
        "food_consumed": pa.array(RNG.random(n_rows), pa.float32()),
        "deaths": pa.array((~np.array(rows_c)).astype(np.int8), pa.int8()),
        "offspring": pa.array(np.zeros(n_rows, np.int8), pa.int8()),
        "data_label": pa.array(["SYNTHETIC"] * n_rows),
    },
    schema=schema,
)
t1 = time.perf_counter()
pq.write_table(table, "/tmp/exp1_probe_eval_episode.parquet", compression="zstd")
t_write = time.perf_counter() - t1
t2 = time.perf_counter()
back = pq.read_table("/tmp/exp1_probe_eval_episode.parquet")
t_read = time.perf_counter() - t2
size = os.path.getsize("/tmp/exp1_probe_eval_episode.parquet")
print(
    f"rows={n_rows} build_s={t_build:.2f} write_s={t_write:.2f} "
    f"read_s={t_read:.2f} MB={size / 1e6:.2f}"
)
print(f"censored_fraction={np.mean(rows_c):.4f}")

# --- power / fixture recovery: 1000 replicates, n=10 per arm ---------------------
t0 = time.perf_counter()
reps = 1000
hit_welch = 0
hit_ratio_ci = 0

for _ in range(reps):
    a = np.array([run_score(100.0, RNG)[0] for _ in range(N_RUNS)])
    b = np.array([run_score(200.0, RNG)[0] for _ in range(N_RUNS)])
    p = stats.ttest_ind(b, a, equal_var=False).pvalue
    hit_welch += p < 0.05
t_power = time.perf_counter() - t0

# RMST ratio CI coverage on 200 replicates, 2000 resamples
t0 = time.perf_counter()
cover, cover_true = 0, 0
reps2, B = 200, 2000
for _ in range(reps2):
    ra = np.array([run_score(100.0, RNG)[1] for _ in range(N_RUNS)])
    rb = np.array([run_score(200.0, RNG)[1] for _ in range(N_RUNS)])
    # true RMST under exp(100), exp(200) censored at 256, by simulation
    t_a, c_a = sim_run(100.0, np.random.default_rng(7), n_ep=2000, n_slot=32)
    t_b, c_b = sim_run(200.0, np.random.default_rng(8), n_ep=2000, n_slot=32)
    rmst_b = km_rmst(t_b.ravel(), c_b.ravel(), HORIZON)
    rmst_a = km_rmst(t_a.ravel(), c_a.ravel(), HORIZON)
    true_ratio = rmst_b / rmst_a
    idx = RNG.integers(0, N_RUNS, size=(B, N_RUNS))
    boot = rb[idx].mean(1) / ra[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    cover_true += lo <= true_ratio <= hi
t_rmst = time.perf_counter() - t0
print(f"welch_hits={hit_welch}/{reps} ({hit_welch / reps:.3f}) time_s={t_power:.1f}")
print(f"rmst_ratio_ci_covers_true={cover_true}/{reps2} time_s={t_rmst:.1f}")

# --- timing: full statistics at the real cardinality ---------------------------
t0 = time.perf_counter()
per_run = {}
for arm in ARMS:
    per_run[arm] = np.array(
        [run_score(120.0 * (1 + 0.3 * (i == 3)), RNG)[1] for i in range(N_RUNS)]
    )
contrasts = [("gru", "rand"), ("gru", "ff"), ("hybrid", "evo")]
B = RESAMPLES
for x, y in contrasts:
    a, b = per_run[x], per_run[y]
    stats.ttest_ind(a, b, equal_var=False)
    stats.mannwhitneyu(a, b)
    idx = RNG.integers(0, N_RUNS, size=(B, N_RUNS))
    boot = a[idx].mean(1) - b[idx].mean(1)
    np.percentile(boot, [2.5, 97.5])
# IQM stratified bootstrap, 6 arms x 2 distributions
for arm in ARMS:
    s = per_run[arm]
    nx = 7  # round(0.25*32) etc; here n_runs=10 -> trimmed IQM on 10 values
    idx = RNG.integers(0, N_RUNS, size=(B, N_RUNS))
    mean = np.sort(s[idx], axis=1)[:, 1:-1].mean(1)
    np.percentile(mean, [2.5, 97.5])
t_stats = time.perf_counter() - t0
print(f"full_stats_s={t_stats:.2f}")
