# Experiment 1 analysis plan: survival adaptation results report

Status: analysis plan, written before any Experiment 1 run exists. It fixes the export schema Engineer 2's engine must produce and the report this workstream builds from it, so the engine writes what the analysis needs rather than the analysis reconciling whatever lands. It reuses the pre-registration in [docs/learning/implementation_plan.md](../learning/implementation_plan.md) §0 (methodology) and §2 (Experiment 1) verbatim and never redefines a pre-registered statistic; where it goes further it is marked **beyond pre-registration** and the pre-registered value is still computed and printed. Statistics conventions follow [methods.md](methods.md) §A2.4 (Holm step-down over exactly the pre-registered family) and §A2.5 (the run is the unit; ticks and agents are never pooled into a p-value).

Three rules bind every table. A cell is a number only if a committed script computed it from a run partition; otherwise it is `unavailable` with the reason. Synthetic inputs never enter a results table, and no table exists that the pre-registration did not ask for.

## 1. Unit, budget and the two evaluation conditions

The unit is one independent run: a training seed plus its world population (§0, "Experimental unit"). n = 10 runs per arm is the CPU confirmatory size (seeds: tuning 0–99, development 100–199, confirmatory 1000+, held-out 5000+; §0), where the analytic minimum detectable effect is d ≈ 1.32 at α = 0.05 and d ≈ 1.69 at the Holm-worst α = 0.01 (§0 power). A non-significant contrast with a wide interval is inconclusive, never null.

Evaluation is frozen-policy, E = 32 episodes per condition, sampled actions primary and greedy secondary (§0, "Evaluation protocol"). IV2 has two environment levels (training distribution, held-out at seeds 5000+; §2) and H1.4 needs a per-run gap, so each run is evaluated on 32 episodes per distribution — 64 sampled, plus 64 greedy. Open question 1 (§9); the row counts assume this split.

Horizons stay per-episode: `food_collection` runs 256 ticks, `cue_memory` at D = 16 runs 32 (`mocks/tasks.py`: `max_steps = cue_delay + 16`), and every survival statistic uses the episode's own τ = `horizon`.

## 2. Parquet schemas

Column tables follow `contracts/schemas.py`: `schema_version` first, `data_label` on every table. Files are Hive-partitioned as `experiments/exp1/runs/arm=<arm>/run_id=<run_id>/<table>.parquet`. Cardinalities use 6 arms × 10 runs × 32 episodes × 32 slots: 61,440 agent-episodes per distribution, 122,880 for both.

### (a) `run_manifest` — learning engine, 60 rows

| column | type | notes |
|---|---|---|
| `schema_version` | string | `0.1.0`, `contracts.config.SCHEMA_VERSION` |
| `run_id` | string | `<arm>-<seed>`, immutable |
| `arm` | string | `a_random`, `b_heuristic`, `c_ff_ppo`, `d_gru_ppo`, `e_evo`, `f_hybrid` (§2 IV1) |
| `seed` | int64 | training seed, 1000+ confirmatory |
| `config_hash`, `git_sha` | string | sha256 over the resolved config as sorted JSON; commit the run executed |
| `env_seeds_train` / `env_seeds_heldout` | list\<int64\> | 32 each; held-out from 5000+, disjoint from training |
| `agent_step_budget` | int64 | matched across arms (§0 compute matching) |
| `wall_time_s`, `hardware` | float64, string | measured; e.g. `4vCPU-16GB-cpu-only` |
| `mock_or_real`, `data_label` | string | `mock` for `mocks/` or `eng1`; `REAL` |
| `status`, `exclusion_reason` | string, string, null | `done` / `failed_crash` / `failed_extinct` / `excluded`; reason only with `excluded` (§0: failed runs stay in with a pre-declared score) |

`status` never deletes a run: a crash keeps its row, and its DV enters with the §0 pre-declared score (0 lifespan for extinction, the worst observed value otherwise).

### (b) `eval_episode` — learning engine, 122,880 rows sampled (+122,880 greedy)

| column | type | notes |
|---|---|---|
| `schema_version`, `run_id`, `arm` | string | `arm` duplicated for pruning |
| `eval_distribution` | string | `train` / `held_out`; H1.4 needs it |
| `episode_index`, `agent_slot` | int32 | 0–31 each |
| `env_seed`, `horizon` | int64, int32 | logged, never regenerated; `horizon` is τ for RMST |
| `agent_id`, `agent_episode_id` | int64 | `agent_id` unique within the world forever (contract semantics); `agent_episode_id` the join key for audit rows |
| `birth_tick` | int32 | 0 for founders; a newborn is censored at `horizon − birth_tick` |
| `lifetime_ticks`, `censored` | int32, bool | ticks alive; `censored` iff alive at episode end (`StepInfo.truncated`) |
| `start_energy`, `end_energy`, `energy_gained`, `energy_spent` | float64 | ledger ends; gains and spend separated per §5 |
| `food_consumed` | float64 | `Σ StepInfo.food_consumed` |
| `deaths`, `offspring` | int8 | 0/1; live births from this agent (`EnvState.parent_id`) |
| `n_moves`, `n_emissions`, `n_attacks`, `damage_received` | int32 | ledger inputs; the last needs the env addition in §5 |
| `greedy_or_sampled`, `data_label` | string | `sampled` / `greedy`, never mixed (§0) |

### (c) `run_metrics` — analysis, 2,400 rows

`contracts.schemas.TRAINING_METRIC_SCHEMA` plus `eval_distribution`, `n_units`, `notes`: `schema_version`, `run_id`, `seed`, `world_id` (null), `update_step` (−1 for final), `env_steps`, `wall_time_s`, `metric`, `value`, `data_label`. One row per (run, distribution, metric), 40 metrics × 60 runs; the report's sole per-run DV source. `metric` strings are fixed: `lifespan_mean_ticks`, `lifespan_rmst_ticks`, `lifespan_censoring_fraction`, `energy_efficiency`, `food_per_tick_alive`, `population_integral`, `reproductive_success`, `generalization_gap_rmst`, `eval_episodes_n`; each row also carries `score_source ∈ {observed, predeclared_zero, predeclared_worst}` so a failed run's substituted score is flagged and a missing row is never read as a lost run. Answers Q3 of [contract_review_request.md](../game/contract_review_request.md), including per-update curves in (d).

### (d) `training_curve` — learning engine, ~109,440 rows projected

`schema_version`, `run_id`, `arm`, `update_step`, `env_steps`, `agent_steps`, `metric`, `value`, `data_label`. At the projected 10⁷ agent-steps per run with W = 16, A = 32 (512 per tick) that is 19,531 ticks; logging every 128 ticks gives 152 updates × 12 metrics = 1,824 rows per run, projected and linear in the logging interval.

### (e) `reward_audit` — learning engine, 3,840 rows

Per (run, distribution, episode): `schema_version`, `run_id`, `arm`, `eval_distribution`, `episode_index`, `energy_ledger_error`, `noop_fraction`, `action_ngram_top10` (string, JSON list of `[3-gram, count]`), `inventory_saturation`, `death_at_low_energy_rate`, `reference_arm`, `notes`, `data_label`. Implements criterion 3.3 and attaches to every reported result (§2 interpretation rules).

## 3. Report tables, in order

1. **Run inventory and exclusions** — `exp1_report_table.run_inventory`: runs per arm by `status`, exclusions with reason, failed runs with their pre-declared score, agent-steps and wall-clock.
2. **Per-arm primary DV** — `exp1_build_run_metrics.arm_summary`: mean, sd, n of per-run mean lifespan, censoring fraction, and restricted mean survival time to τ with a 95% interval (`exp1_stats.km_rmst`, `exp1_stats.bootstrap_ci`). RMST is the area under the Kaplan–Meier curve to τ, as in Royston & Parmar 2013 (opened: BMC Med Res Methodol 13:152, RMST is "the area under the survival curve up to" τ), so early-ending or censored episodes do not bias the mean. With administrative censoring only at τ, RMST equals E[min(T, τ)]; the KM form is kept because a crashed episode censors earlier. It also prints the mean over deaths only — the naive-export value — so the bias is visible (§8).
3. **The four pre-registered contrasts** (§2 Holm family of 4): d−a on lifespan, d−c on `cue_memory` at D = 16, f−e at equal agent-steps, and the H1.4 one-sample gap against 0.5. Per contrast: Welch t and p (`exp1_stats.welch`), Mann–Whitney U and p (`exp1_stats.mann_whitney`), direction agreement (`exp1_stats.agree`), Hedges' g with J correction and Cliff's δ (`exp1_stats.hedges_g`, `exp1_stats.cliffs_delta`), 95% percentile bootstrap CIs over runs with 10,000 resamples (`exp1_stats.bootstrap_ci`), raw and Holm-adjusted p (`exp1_stats.holm_stepdown`). The claim needs Welch and MWU to agree in direction and significance (§0); disagreement is a row flag, not a choice.
4. **IQM and performance profiles** — `exp1_iqm.iqm_table`, `exp1_iqm.profiles`: interquartile mean over 2 distributions × 10 runs = 20 units per arm (middle 50%, ranks 6–15), stratified bootstrap CIs resampling runs within each distribution (10,000 resamples), and the fraction of units at or above each score threshold, following Agarwal et al. 2021 (opened, arXiv 2108.13264: IQM is "performance on middle 50% of combined runs", intervals via stratified bootstrap). Also reported: probability of improvement over arm a and the optimality gap against the best arm's IQM.
5. **Secondary DVs** — `exp1_build_run_metrics.secondary`: energy efficiency (energy gained from consumption / energy spent; §2), food intake per tick alive, population-integral (mean alive fraction), reproductive success (offspring per agent, only for arms whose config sets `reproduction=True`, else `unavailable`), each with per-arm mean/sd/n and the row-3 machinery as exploratory, outside the Holm family.
6. **H1.4 in full** — `exp1_report_table.gap_table`: per-run gaps `(train − held_out)/train` on RMST, mean, sd, one-sample t against 0.5 (`exp1_stats.one_sample_t`), 95% interval, and the count of runs below 0.5.
7. **Reward-hacking audit** — `exp1_report_table.audit_table` from `reward_audit`: max `energy_ledger_error` against the 1e-4 criterion (3.3), NOOP fraction against the random/heuristic reference, top-10 action 3-grams, inventory saturation, death-at-low-energy rate. A ledger that does not close invalidates the arm's result.
8. **Learning curves at equal agent-steps** — `exp1_report_table.curve_table`: `training_curve` interpolated onto 20 geometric agent-step knots, per-arm IQM with stratified bootstrap CIs (§0; evolution arms consume agent-steps without updates).
9. **Compute** — `exp1_report_table.compute_table`: agent-steps per arm (primary) and CPU-hours from `Σ wall_time_s / 3600` with the hardware string, plus measured steps/s where logged; a missing `wall_time_s` gives `unavailable`.

## 4. Scripts

Analysis-only, under `docs/analytics/scripts/`, no imports from `emergence/` or `server/`, nothing that feeds a policy (methods.md ground rule). Runtime is NumPy/Pandas/pyarrow plus SciPy (Polars, statsmodels and lifelines absent: `ModuleNotFoundError`); Holm and KM-RMST are implemented here and cross-checked in the test.

| script | input | output | CLI |
|---|---|---|---|
| `exp1_stats.py` | none (library) | functions only | imported |
| `exp1_build_run_metrics.py` | `experiments/exp1/runs/*/*/run_manifest.parquet`, `eval_episode.parquet` | `docs/analytics/results/exp1/run_metrics.parquet`, `arm_summary.csv` | `uv run python docs/analytics/scripts/exp1_build_run_metrics.py --runs 'experiments/exp1/runs/*/*' --out docs/analytics/results/exp1 --bootstrap-seed 20261206` |
| `exp1_contrasts.py` | `run_metrics.parquet` | `contrasts.parquet`, `contrasts.md` | `... exp1_contrasts.py --metrics <same> --out <same> --bootstrap-seed 20261206` |
| `exp1_iqm.py` | `run_metrics.parquet` | `iqm.parquet`, `profiles.parquet` | `... exp1_iqm.py --metrics <same> --out <same> --bootstrap-seed 20261206` |
| `exp1_report_table.py` | `run_metrics.parquet`, `reward_audit.parquet`, `training_curve.parquet` | `tables/*.md` | `... exp1_report_table.py --runs 'experiments/exp1/runs/*/*' --out docs/analytics/results/exp1` |
| `exp1_fixture.py` | none | SYNTHETIC run set | `... exp1_fixture.py --out /tmp/exp1_fixture --seed 20261206` |

`exp1_stats.py` owns `km_rmst`, `bootstrap_ci`, `stratified_bootstrap_ci`, `hedges_g`, `cliffs_delta`, `welch`, `mann_whitney`, `one_sample_t`, `holm_stepdown`, `iqm`, `performance_profile`, `require_columns`.

Bootstrap seed 20261206 everywhere, derived per statistic rather than shared: `default_rng(SeedSequence(20261206, spawn_key=(index of the sorted contrast name,)))`, so adding a contrast cannot move another's interval.

Runtime at 6 arms × 10 runs × 122,880 rows (measured, §8): building the fixture table takes 0.19 s, writing it 0.10 s and reading it back 0.03 s, and the statistics block — three Welch, three MWU, nine 10,000-resample bootstraps and six IQM bootstraps — takes 0.05–0.18 s. Every script must finish under 60 s; `uv` startup and Parquet I/O dominate the small analysis itself.

## 5. What the engine must export

- **Learning engine (Engineer 2)** — all five tables. Non-negotiable: per-agent rows (never only per-episode means), `censored`, `birth_tick`, `horizon`, `eval_distribution`, `greedy_or_sampled`, `env_seed`, split `energy_gained`/`energy_spent`, and cost-model inputs (`n_moves`, `n_emissions`, `n_attacks`, `damage_received`).
- **Mock env (`mocks/`)** — nothing new for `food_collection`; `multi_agent` needs `damage_received` in `StepInfo` (today folded into `energy_delta`), else the audit reports the unexplained residual instead of closing (§6). Accumulating ticks per `agent_id` is the harness's job.
- **Server event-store handoff (Engineer 3)** — for `mock_or_real = eng1`, lifespans are rebuilt from `SimulationEvent`/`BirthEvent` (`contracts/schemas.py`): `world_id`, `tick`, `event_type`, `agent_id`, and a death payload with energy at death and cause. Without it the real-sim audit is `unavailable`.

Versioning: `schema_version` in every file's rows and Parquet metadata (0.1.0), `config_hash` and `git_sha` in every manifest, manifest written last with per-file row counts and sha256. A partition with an unknown `schema_version`, or a `config_hash` differing between tables, is refused: a pre-export manifest looks like a complete run of another config.

Failure modes that force a rework, with what each destroys:

| if the engine does | then |
|---|---|
| keeps only per-episode lifespan means | nothing is reducible to an agent-episode table; RMST, censoring fraction and the audit all need a rerun |
| logs lifetimes without `censored` | dropping censored agents biases RMST (measured 61.0 vs 63.1 ticks at τ = 64, −3.4%) |
| applies no τ to `lifetime_ticks` | censored agents overshoot the horizon (measured 63.844 vs 63.133, +1.1%) |
| logs `energy_delta` only | energy efficiency and the 3.3 ledger check are uncomputable; splitting `Δ` per tick is tautological, so `energy_spent` must come from the cost model plus action counts |
| regenerates eval seeds | episodes are no longer paired across arms; nothing per-seed reproduces |
| mixes greedy and sampled in one column | the primary DV's mean sits between two protocols (§0 makes sampled primary) |
| omits `eval_distribution` | H1.4 has no gap and the fourth pre-registered contrast disappears |

## 6. Cross-checks against the code that exists today

`mocks/gridworld.py` emits `StepInfo(alive, agent_id, born, energy, age, terminated, truncated, energy_delta, food_consumed)` (`contracts/types.py`) with `truncated = alive1 & (tick1 >= cfg.max_steps)`, so every agent alive at the last tick is flagged, not only the slot that acted — the censoring flag the plan needs. The env returns no reward, which is why §5 puts the split on the learning side. Movement costs only successful moves and damage is not exposed, so a combat world yields `energy_unexplained` rather than a closing ledger.

Measured (P2, §8): 4 worlds × 32 slots of `food_collection` with `max_steps=64` under `agents.baselines.random_policy` gave 128 agent-episodes, 37 `terminated`, 91 `truncated`, and KM-RMST at τ = 64 of 63.133, equal to the mean of `min(lifetime, 64)`; the same set gives 61.0 with censored agents dropped and 63.844 with ticks unclipped — 3.4% and 1.1% of the mean. The primary DV is producible today from the mock's primitives.

`learning/rewards.py` does not exist, so the analysis needs this interface:

```python
# learning/rewards.py (required, absent today)
@dataclass(frozen=True)
class RewardConfig:
    food_energy: float; energy_decay: float; move_cost: float
    comm_cost: float; attack_cost: float; reproduce_cost: float; delay_ticks: int = 0

def ledger(start_energy, end_energy, counts: Mapping[str, Array], cfg: RewardConfig) -> dict[str, Array]
    # {"gained", "spent", "by_term": {...}, "error"} per agent-episode
def audit_metrics(actions, step_info, cfg: RewardConfig) -> dict[str, float]
    # {"noop_fraction", "ngram_top10", "inventory_saturation", "death_at_low_energy_rate"}
def survival_reward(step_info, cfg: RewardConfig, prev_inventory) -> Array
```

The analysis reads only `ledger` and `audit_metrics`, plus `RewardConfig` through `config_hash`; `survival_reward` is listed because a ledger that disagrees with the reward trained on is what 3.3 catches. With the module missing, energy efficiency, ledger error and the audit read `unavailable`; the primary DV is unaffected.

Degradation is per column: `require_columns(df, cols)` returns `None` when a column is absent and the caller writes `unavailable: missing column <name>`; a missing column never becomes zero or an interpolation (CREW.md; `docs/game/implementation_plan.md` §0.5 rule 3).

## 7. Verification

`exp1_fixture.py` writes a SYNTHETIC run set in the §2 schema: 6 arms × 10 runs × 2 distributions × 32 episodes × 32 slots, lifetimes exponential with arm means 100 ticks (a, c, e) and 200 (b = the planted 2× effect on both distributions), horizon 256, so censoring lands near the measured 17.7% (P3); arms e and f share a distribution — the null pair. A second variant drops `energy_gained`, `energy_spent` and `n_moves`. Every row is `data_label = SYNTHETIC`.

Acceptance criteria for `tests/emergence/test_exp1_analysis.py` against that fixture:

1. **Planted effect recovered**: b−a has Holm-adjusted p < 0.05 in 20/20 independent fixture draws, the RMST ratio's 95% interval covers 2.0 and the estimate is within 0.1 of it. The equivalent design detects the 2× effect in 1000/1000 Welch and MWU replicates (P3).
2. **Null pair not significant**: e−f non-significant in ≥ 18/20 draws and |g| < 0.5 — noise must not manufacture an effect.
3. **Degradation**: on the dropped-column variant every dependent cell is the literal `unavailable: missing column energy_gained`, exit code 0, no cell 0 or NaN.
4. **Determinism**: two full pipeline runs give byte-identical `contrasts.parquet` and `tables/*.md` (sha256 compared), from the per-contrast `SeedSequence`.
5. **Estimator correctness**: `km_rmst` reproduces 63.1328 on 37 deaths at 61 and 91 censored at 64 (analytic (37·61 + 91·64)/128), equals the mean of `min(T, τ)` to 1e-9, and its survival steps match `lifelines` `KaplanMeierFitter` at every event time (P5).

A measured caveat: at n = 10 the pre-registered percentile bootstrap undercovers a mean — 0.898 (single RMST mean) and 0.890 (RMST difference) over 600 replicates, against 0.955 for the Student-t interval (P3). Percentile stays the headline; the contrast table adds a Student-t column and flags disagreement about excluding zero. Reporting change only, **beyond pre-registration**.

## 8. Measurement log (SYNTHETIC)

Machine: 2 vCPU, 7 GB, CPU only (`nproc`, `free -g`); `.venv`: numpy 2.4.6, scipy 1.17.1, pyarrow 26.0.1, pandas 3.1.2.

- **P1** (§2, §4): `uv run -q --with numpy --with scipy --with pyarrow python docs/analytics/probes/exp1_parquet_probe.py` → `rows=245760 build_s=0.19 write_s=0.10 read_s=0.03 MB=3.58 censored_fraction=0.1186`, `full_stats_s=0.05`; 27.8 s wall including `uv` startup. Transcript: `docs/analytics/probes/outputs/exp1_parquet_probe.txt`. (zstd, §2 cardinality × 2 protocols.)
- **P2** (§3 item 2, §6): `uv run -q --with jax --with numpy --with scipy --with pyarrow python docs/analytics/probes/exp1_lifespan_probe.py` → `n_agent_episodes 128 events 37 censored 91`, `km_rmst_tau64 63.132812 truncated_mean 63.84375`, `mean_over_events_only 61.0`; 32.0 s wall. `food_collection`, `max_steps=64`, W = 4, A = 32, `random_policy`, keys 0 and 1. Transcript: `docs/analytics/probes/outputs/exp1_lifespan_probe.txt`.
- **P3** (§1, §7): `uv run -q --with numpy --with scipy python docs/analytics/probes/exp1_rmst_power_probe.py` → `true_rmst_a=92.270 est=92.377 sd=2.489 | true_b=144.393 est=144.072 sd=2.796`, `ratio_true=1.5649 ratio_est=1.5596 censored_fraction=0.1769`, `coverage_percentile_mean=0.898 coverage_t_mean=0.955 coverage_percentile_diff=0.890`, `planted_2x_detected_welch=1000/1000 mwu=1000/1000`, `stats_block_s=0.18`; 20.1 s wall. Transcript: `docs/analytics/probes/outputs/exp1_rmst_power_probe.txt`. Exponential lifetimes, means 100/200, horizon 256, n = 10, 32 × 32 agent-episodes, 10,000 resamples, seed 20261206.
- **P4** (§7, the Appendix A source): `uv run -q --with numpy --with scipy python docs/analytics/probes/exp1_rmst_coverage_probe.py` → `0.9033 0.9517 1.0` (coverage of the percentile and t intervals, planted 2× detection), 7.6 s wall: detection reproduced exactly, coverage within Monte-Carlo error. Transcript: `docs/analytics/probes/outputs/exp1_rmst_coverage_probe.txt`.
- **P5** (§7): `uv run -q --with lifelines --with numpy --with scipy python -c "<toy vector, KaplanMeierFitter>"` → `[0.7109375 0.7109375]`, survival at 61 and 64; lifelines exposes no RMST method, so the check is on the steps.

Every probe above is a committed script under `docs/analytics/probes/` with its transcript in `docs/analytics/probes/outputs/` and its command, seed and runtime in `docs/analytics/probes/README.md`; P5 is the only inline one-liner and needs no script because it is a single library call. No probe number enters a results table: they size the schemas and validate the statistics, and `exp1_fixture.py` is the SYNTHETIC fixture the analysis scripts are tested on.

## 9. Open questions

1. **E = 32 per condition or split 16/16?** §0 says E = 32 episodes per run, IV2 has two environment levels; I assume 32 + 32. If it is 16 + 16, halve every `eval_episode` count and H1.4's precision.
2. **Population-integral normalisation.** §2 names it without one; propose mean alive fraction (integral / (slots · horizon)).
3. **Gap when train RMST is near zero.** Pre-declared: gap = 0.0 with `gap_floor_reason = train_rmst_lt_1`, counted and reported, never dropped.
4. **Reproduction arms and newborn censoring.** Arms e and f generate agents mid-episode, so their RMST needs `birth_tick` and τ relative to birth. If they are population processes only, the rows stay and the report says so.
5. **`docs/analytics/exp2_amendment_v1.md` was not in the tree at write time**; if it changes the §0 bootstrap policy, this plan inherits it.

## Appendix A: probe source for P2 and P3

```python
import numpy as np
from scipy import stats

def km_rmst(t, c, tau):
    t = np.asarray(t, float); c = np.asarray(c, bool)
    order = np.argsort(t); t, c = t[order], c[order]
    times, surv, s, n, i = [0.0], [1.0], 1.0, len(t), 0
    while i < len(t):
        tt = t[i]; d = cnt = 0
        while i < len(t) and t[i] == tt:
            d += int(not c[i]); cnt += 1; i += 1
        if d and tt <= tau:
            s *= 1.0 - d / n; times.append(tt); surv.append(s)
        n -= cnt
    times, surv = np.asarray(times), np.asarray(surv)
    return float(np.sum(np.diff(times) * surv[:-1]) + max(0.0, tau - times[-1]) * surv[-1])

rng = np.random.default_rng(20261206)
HOR, N = 256, 10
def sim(mu):
    t = rng.exponential(mu, size=(32, 32)); return np.minimum(t, HOR), t >= HOR
cov_p = cov_t = hit = 0; ta = 100 * (1 - np.exp(-HOR / 100))
for _ in range(600):
    a = np.array([km_rmst(*map(np.ravel, sim(100.0)), HOR) for _ in range(N)])
    b = np.array([km_rmst(*map(np.ravel, sim(200.0)), HOR) for _ in range(N)])
    idx = rng.integers(0, N, size=(2000, N))
    lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5])
    cov_p += lo <= ta <= hi
    se = a.std(ddof=1) / np.sqrt(N); h = stats.t.ppf(0.975, N - 1) * se
    cov_t += a.mean() - h <= ta <= a.mean() + h
    hit += stats.ttest_ind(b, a, equal_var=False).pvalue < 0.05
print(cov_p / 600, cov_t / 600, hit / 600)
```
