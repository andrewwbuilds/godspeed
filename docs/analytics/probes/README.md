# Analytics probe scripts

Standalone verification scripts for the SYNTHETIC numbers quoted in
`docs/analytics/methods.md`. Part A is information/communication statistics, Part B is social
structure, economics and culture. Every number these scripts print is synthetic fixture output
and every script is labelled `SYNTHETIC` in its module docstring or its own output; none of it
is a result from a GODSEED run.

Run every command from the repo root. `uv` fetches the pinned dependencies per command, so no
project extra is needed. Recorded transcript of each invocation (exact command, date, machine,
full stdout) lives in `outputs/<script>_<section>.txt`.

Re-run everything, sequentially:

```bash
for sec in events spatial spatialw spatialb spatials er reslim speed wl recip dol gini nbda curve
do uv run --python 3.11 --with numpy --with scipy --with networkx==3.6.1 --with igraph \
   --with leidenalg --with pynauty --with scikit-learn --with polars --with duckdb \
   python docs/analytics/probes/social_fixtures_probe.py "$sec"; done
```

## Scripts

Runtimes are wall clock on this machine (Linux, 2 vCPU, 7 GB, `nproc` = 2), including `uv`
startup, measured 2026-12-05 with nothing else running.

| Script | What it verifies | Command per section | Seed | Runtime | Numbers appear in |
|---|---|---|---|---|---|
| `mi_estimators_probe.py` | Plug-in / Miller–Madow / jackknife / Chao–Shen / shuffle-subtracted MI against the analytic bias `(kx-1)(ky-1)/2N` for a 17×9 table, plus a known positive (y = x mod 9 w.p. 0.5). `null`: FPR of the "statistic > 95th pct of B=1000 permutations" rule under independent i.i.d. and persistent sequences, and the binomial tails for 7/10 and 1/10. `timing`: cost of 1,000 batched i.i.d. permutations. | `uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py bias` (24.2 s)<br>`uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py null` (82.0 s)<br>`uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py timing` (3.0 s) | 20261206 (all sections) | 109 s total | Part A §1.3 (C1), §2.2 (C2), §1.3 implementation (C4) |
| `cic_probe.py` | One-step CIC (Lowe Alg. 1) for a listener that maps symbol → direction w.p. 0.9, under uniform / deterministic / 94%-one-symbol speakers, and the shuffle-influence KL; shows CIC ≤ H(speaker policy) and 0 for a deterministic speaker or a listener that ignores symbols. | `uv run -q --with numpy --with scipy python docs/analytics/probes/cic_probe.py` (0.5 s) | 20261208 | 0.5 s | Part A §3.1 (C3) |
| `cmi_probe.py` | Plug-in I(m; y\|o) against a within-strata permutation null and a global permutation null in redundant / complementary / random-message worlds (16 symbols, 8 directions, 9 receiver states, N = 3000 × 10 runs, B = 1000), then the leave-one-run-out multinomial-logistic decoder gain. | `uv run -q --with numpy --with scipy --with scikit-learn python docs/analytics/probes/cmi_probe.py` (56.1 s) | 20261207 | 56.1 s | Part A §4.1 and §4.2 (C5) |
| `shift_calibration_probe.py` | Type-I size of the circular track-shift null on 20 independent 4-patch membership chains with no space and no social term (T = 300 and T = 3000, 200 agents, 1% switch rate, B = 100/40): shows the shift null rejects for the max-type strongest-partner statistic when residence time is T/3 and stays nominal for the additive total co-location statistic. | `uv run --python 3.11 --with numpy python docs/analytics/probes/shift_calibration_probe.py` (117.0 s) | world seeds 100 + w, w = 0..19; shift-null seeds w·1000 + k | 117.0 s | Part B §2.2 and §2.4 |
| `social_fixtures_probe.py` | Graph nulls and statistics for part B, one section each: `events` (Polars/DuckDB edge aggregation cost), `spatial` (rewiring and full-track time-shift nulls), `spatialw` (windowed shift, w = 30), `spatialb` (50-tick burn-in dropped), `spatials` (co-located identity swap), `er` (Leiden Q on Erdős–Rényi), `reslim` (ring of 30 K5 cliques), `speed` (Louvain/Leiden/multilevel time, Q, NMI), `wl` (WL hash collision vs nauty certificate), `recip` (r, ρ, directed-swap null), `dol` (division of labour vs global and zone-matched nulls), `gini` (small-sample Gini bias and bootstrap CI), `nbda` (OADA ŝ and LRT with and without a resource ILV), `curve` (asocial 3-step vs 1-step acquisition curve). | `uv run --python 3.11 --with numpy --with scipy --with networkx==3.6.1 --with igraph --with leidenalg --with pynauty --with scikit-learn --with polars --with duckdb python docs/analytics/probes/social_fixtures_probe.py events` (4.7 s)<br>… ` spatial` (1092.3 s)<br>… ` spatialw` (101.2 s)<br>… ` spatialb` (163.1 s)<br>… ` spatials` (268.2 s)<br>… ` er` (9.3 s)<br>… ` reslim` (0.8 s)<br>… ` speed` (4.2 s)<br>… ` wl` (0.8 s)<br>… ` recip` (5.9 s)<br>… ` dol` (1.7 s)<br>… ` gini` (1.6 s)<br>… ` nbda` (1.7 s)<br>… ` curve` (0.8 s) | SEED = 20261206; per-replicate null seeds derived from it inside each section | 1656 s total | Part B §1 (`events`), §2.4 (`spatial`, `spatialw`, `spatialb`, `spatials`), §3 (`er`, `reslim`, `speed`), §4 (`recip`), §5 (`dol`, `gini`), §6 (`wl`), §7 (`nbda`, `curve`) |

`social_fixtures_probe.py` with no arguments runs every section except `spatialw`, `spatialb`
and `spatials`, which must be named explicitly because they are the expensive follow-ups to
`spatial`.

## Experiment 1 analysis-plan probes

The four `exp1_*` scripts back the SYNTHETIC numbers quoted in
`docs/analytics/exp1_analysis_plan.md` §8 (P1–P4). Each module docstring names what it verifies,
its seed and its exact command; each transcript in `outputs/exp1_*.txt` carries the command,
date, machine and wall clock in its header. None of it is a GODSEED result. Runtimes below are
wall clock including `uv` startup, measured 2026-12-06 on this machine (Linux, 2 vCPU, 7 GB,
`nproc` = 2) with nothing else running.

| Script | What it verifies | Command | Seed | Runtime | Numbers appear in |
|---|---|---|---|---|---|
| `exp1_parquet_probe.py` | §2 `eval_episode` cardinality and cost: builds the projected 245,760-row table (6 arms × 10 runs × 2 distributions × 2 protocols × 32 episodes × 32 slots) and times build/write/read; then Welch detection of the planted 2× effect over 1,000 replicates, 95% interval coverage of the RMST ratio over 200 replicates (2,000 resamples), and the cost of the planned contrast/IQM statistic block. | `uv run -q --with numpy --with scipy --with pyarrow python docs/analytics/probes/exp1_parquet_probe.py` | 20261206 | 27.8 s | §8 P1; §2, §4 |
| `exp1_lifespan_probe.py` | §3 item 2 / §6: `food_collection` (4 worlds × 32 slots, `max_steps = 64`, `random_policy`) gives 128 agent-episodes with 37 `terminated` and 91 `truncated`; prints KM-RMST at τ = 64, mean `min(T, 64)`, mean over deaths only, and the unclipped mean. | `uv run -q --with jax --with numpy --with scipy --with pyarrow python docs/analytics/probes/exp1_lifespan_probe.py` | jax keys 0 (reset) and 1 (actions/steps) | 32.0 s | §8 P2; §3 item 2, §6 |
| `exp1_rmst_power_probe.py` | §1 / §7: exponential lifetimes (means 100/200, horizon 256, n = 10 runs of 32 × 32): KM-RMST bias and censoring fraction over 400 replicates, coverage at n = 10 of the percentile bootstrap vs Student-t for the single mean and the RMST difference over 600 replicates, Welch/Mann–Whitney detection of the planted 2× effect over 1,000 replicates, and the full statistic block's cost. | `uv run -q --with numpy --with scipy python docs/analytics/probes/exp1_rmst_power_probe.py` | 20261206 | 20.1 s | §8 P3; §1, §7 |
| `exp1_rmst_coverage_probe.py` | §7 Appendix A: coverage of the true RMST by the percentile bootstrap (0.9033) and by the Student-t interval (0.9517) at n = 10 over 600 replicates with 2,000 resamples, and Welch detection of the planted 2× effect (600/600). | `uv run -q --with numpy --with scipy python docs/analytics/probes/exp1_rmst_coverage_probe.py` | 20261206 | 7.6 s | §8 P4; §7 |

## Experiment 2 amendment probes

| Script | What it verifies | Command | Seed | Runtime | Numbers appear in |
|---|---|---|---|---|---|
| `exp2_null_calibration_probe.py` | Empirical false-positive rate of seven candidate null constructs (i.i.d. time permutation, per-episode and whole-run circular shift, block order and block bootstrap at L = 32, block order at L = 128, episode-level permutation) at the Experiment 2 evaluation shape (32 episodes x 128 ticks, B = 1000, 300 runs per cell) for persistence 0.9 and 0.98, plus the observed/null bias decomposition on a contiguous 4096-tick series | `uv run -q --with numpy --with scipy python docs/analytics/probes/exp2_null_calibration_probe.py` (about 3 min) | 20261211 | ~180 s | `docs/analytics/exp2_amendment_v1.md` §1.3, §2 gate table, C6 |
| `exp2_power_probe.py` | Deterministic power figures: statsmodels minimum detectable effect at n = 5/10/20 for alpha 0.05 and 0.01; exhaustive Fisher exact power for a share-of-runs contrast at 10 vs 10 against a 0.05 baseline; binomial tails for the 7-of-10 rule; permutation p-value floors | `uv run -q --with numpy --with scipy --with statsmodels python docs/analytics/probes/exp2_power_probe.py` | none (closed form) | ~1 s | `docs/analytics/exp2_amendment_v1.md` §3 and §6 (P1-P3) |

## Notes

- **Machine-dependent numbers.** Anything printed in seconds (C4 in Part A §1.3, the `speed`
  and `events` sections of Part B, the `took N s` trailer of each social section) is a
  measurement of the machine, not of the fixture. They were re-measured here and differ from
  the values quoted in the docs by 10–30%; every count, Q, NMI, p, statistic and CI is
  bit-identical to the docs. (The `spatials` p-value list prints ten 0.02 values; some viewers
  collapse repeated tokens to `[0.02, 0.02]`, and the doc's line was captured that way.)
- **`spatial` is slow by construction**: 2 × (100 NetworkX `double_edge_swap` rewirings of a
  12k-edge graph + 200 dense co-location recomputations) at 200 agents × 300 ticks. 18 minutes
  on 2 vCPU; the doc's "infeasible at 10k agents" projection refers to this section.
- **Expected warnings.** `wl` prints a NetworkX `UserWarning` that hashes changed in v3.5 — that
  version binding is exactly why the doc requires storing `networkx.__version__` with a
  canonical form. `uv` may build `pynauty` from source (C toolchain required, GPL-3).
- **Do not weaken the seeds.** Every printed value depends on the RNG call order in these
  scripts; reordering RNG draws silently changes the doc numbers even with the same seed.
