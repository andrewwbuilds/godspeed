# GODSEED reproducibility: one command per table

Every table quoted in [research_report.md](research_report.md) is produced by a committed script from committed data. This file lists, for each one, the command to regenerate it, what it reads, the seed range and budget behind the data, and the measured runtime.

Two classes of command:

- **Regenerate (R)**: pure post-processing of committed Parquet/JSON. Seconds to a few minutes. Reproduces the numbers in the report exactly.
- **Retrain (T)**: re-runs training or evaluation. Hours. Needed only to reproduce the underlying runs, which are already committed under `benchmarks/learning/results/`.

All commands run from the repository root. Machine for the measured runtimes: 2–4 vCPU, 7–16 GB, CPU only, no GPU (the same class as CREW.md's 4 vCPU / 16 GB, so runtimes are indicative, not exact; JAX 0.10–0.12 CPU). "Seeds" means the run-level seeds, never agent seeds: a run is the experimental unit.

Check every command below still exists before trusting this file:

```bash
python -m benchmarks.learning.check_reproducibility --doc docs/learning/reproducibility.md --jobs 4
```

The same check runs in CI as `tests/learning/test_reproducibility_doc.py`, so a command that stops existing fails the build.

## 1. Coverage table (every campaign, every seed)

| field | value |
|---|---|
| produced by | `python -m benchmarks.learning.report_tables --out docs/learning/tables` |
| writes | `docs/learning/tables/coverage.md` |
| reads | `benchmarks/learning/results/{exp1,exp2,exp2_survival,exp2b}/**/run_manifest.parquet` |
| seeds | all committed seeds: Exp 1 canonical 1000–1009; AND-27/AND-28 1000–1004; Exp 2 7000–7509; Exp 2 gate 9000–9003; Exp 2 (validated preset) 7400–7405; Exp 2b the same with `-team-`/`-kin-` suffixes |
| budget | per run, from the manifest: 245,760–3,932,160 agent-steps for Exp 1; 409,600 for Exp 2; 1,228,800 for Exp 2 survival/2b |
| runtime (R) | about 2 s |

## 2. Experiment 1 endpoints and contrasts

| table | command | reads | seeds | runtime (R) |
|---|---|---|---|---|
| M1 food_collection | `python -m experiments.exp1_tables --root benchmarks/learning/results/exp1 --task food_collection --out docs/learning/tables/exp1_endpoints.md` | exp1 runs | 1000–1009 (a, b, c, d), 1000–1004 (g) | 2.4–10.6 s |
| M2 cue_memory, canonical D = 16 | `python -m experiments.exp1_tables --root benchmarks/learning/results/exp1 --task cue_memory --out docs/learning/tables/exp1_m2.md` | exp1 runs | 1000–1009 | 2.4–10.6 s |
| M2 delay sweep, one rung per command | `python -m experiments.exp1_tables --root benchmarks/learning/results/exp1 --task cue_memory --run-id-tag D16 --out docs/learning/tables/exp1_m2_D16.md` (repeat with `D4`, `D64`, and with `AND27-d16-u60`, `AND27-d16-u240`, `AND27-d16-u960`, `AND27-d64-u960` for the ladder rungs) | exp1 runs | 1000–1004 | 2.4–10.6 s |
| AND-27 ladder, one rung | `python benchmarks/learning/and27_ladder_summary.py --root benchmarks/learning/results/exp1` | exp1 runs with `AND27-*` tags | 1000–1004 | 1.7 s |
| MAPPO vs IPPO contrast (not reproducible as committed; see §6) | `python -m experiments.exp1_mappo_contrast --root benchmarks/learning/results/exp1 --out docs/learning/tables/exp1_mappo.md` | exp1 runs | 1000–1004 (g), 1000–1009 (d) | about 3 s |
| gamma sweep on M4 | `python -m experiments.exp1_tables --root benchmarks/learning/results/exp1 --task delayed_reward --out docs/learning/tables/exp1_gamma.md` | exp1 runs | 1000–1004 × 3 gammas | 2.4–10.6 s |

Caveats that travel with these tables (see [known_limitations.md](known_limitations.md) §3–§5): the M1 and M4 lifespan columns are saturated, the MAPPO cell is budget-mismatched (983,040 vs 655,360 agent-steps) and n = 5, and the old-preset D = 64 sweep cell is degenerate and must not be pooled with AND-27's D = 64 cells (which use `--run-id-tag AND27-d64-u960`).

## 3. Experiment 2, 2b and 2c

| table | command | reads | seeds | runtime (R) |
|---|---|---|---|---|
| six-arm campaign, M5 non-rival | `python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2 --b 1000` | exp2 runs | 7000–7509 (10 per arm) | 47.0 s |
| validated preset, n = 3 | `python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2_survival --b 1000` | exp2_survival runs | 7400–7405 (3 per arm) | 24.5 s |
| incentive structures (2b) | `python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2b --b 1000` | exp2b runs | 3 per arm × 3 structures | 44.1 s |
| contrast and intervention tables | `python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2b --b 1000` (same command also writes the contrast and intervention tables) | as above | as above | included above |
| scripted privileged follower (gate evidence) | `python -m experiments.exp2_scripted_oracle --task information_sharing_survival --episodes 16` | no training | evaluation episodes only | 11.2 s |
| communication analysis unit tests | `python -m pytest tests/learning/test_comm_analysis.py -q` | planted fixtures | — | 1.0 s |

Retrain (T) for the underlying runs, from each campaign's own section — `communication.md` §5 for Exp 2 and 2b, `communication.md` §7.4 for the gate:

```bash
python -m experiments.exp2_comm run --arms no_comm random_messages learned_ff learned_recurrent oracle_messages frozen_symbol_head --runs 10 --updates 200 --worlds 8 --rollout-len 64 --task information_sharing --out benchmarks/learning/results/exp2
python -m experiments.exp2_gate --task information_sharing_survival --runs 4 --updates 600 --worlds 8 --rollout-len 64 --arm oracle_messages --out benchmarks/learning/results/exp2_gate
```

Exp 2b adds `--reward-structures independent team kin` to the `run` subcommand. Wall clock: 5.37 h for the 60-run campaign, 4.95 h for the 18-run validated-preset campaign, 13.19 h for the 45-run 2b campaign (summed per-run manifest times, median 5.8–17.4 min per run).

## 4. Evolution, engine and benchmark tables

| table | command | reads | seeds | runtime |
|---|---|---|---|---|
| selection criteria 4.3 / 4.4 / 4.5 | `python benchmarks/learning/render_results.py benchmarks/learning/results/evolution_selection_43.json` (and `_44`, `_45`) | committed JSON | 5 seeds per cell (4.5: 5 per regime) | 0.1 s each (R) |
| evolution budget scaling | `python benchmarks/learning/render_results.py benchmarks/learning/results/evolution_budget.json` | committed JSON | 5 seeds × 4 budget rungs | 0.1 s (R) |
| OpenES/GA vs random (mock food) | `python benchmarks/learning/render_results.py benchmarks/learning/results/evolution_mock_food.json` | committed JSON | 5 seeds | 0.1 s (R) |
| hybrid inheritance and learning sweep | `python benchmarks/learning/render_results.py benchmarks/learning/results/hybrid_inheritance.json` (and `hybrid_learning_sweep.json`) | committed JSON | 5 seeds per regime; 5 seeds × learning rates in the sweep | 0.1 s (R) |
| parameter counts | `python benchmarks/learning/param_counts.py` | none (constructs networks) | — | 10.5 s |
| engine throughput on 4 vCPU | `python benchmarks/learning/bench_engine.py --worlds 16 --rollout-len 64` | none (times the engine) | — | 6–8 min (T) |
| mock-env throughput | `python benchmarks/learning/bench_mock_env.py` | none | — | about 3 min (T) |
| baseline gap (random vs heuristic vs trained) | `python benchmarks/learning/baseline_gap.py --worlds 16 --steps 256 --seeds 0 1 2` | none (evaluates policies) | 3 seeds × 16 worlds per cell; the unit is a world | 328 s (T) |
| rendered engine table block | `python benchmarks/learning/render_results.py benchmarks/learning/results_cpu.json` | committed JSON | — | 0.1 s (R) |

Retrain (T) for the evolution experiments themselves:

```bash
python -m experiments.learning.evolution_selection --criterion 43 --out-dir benchmarks/learning/results
python -m experiments.exp1.evolution_budget --out-dir benchmarks/learning/results
python -m experiments.exp2.hybrid_inheritance --out-dir benchmarks/learning/results
python -m experiments.exp2.hybrid_learning_sweep --out-dir benchmarks/learning/results
```

## 5. Experiment 1 retraining (the runs, not the tables)

The canonical Exp 1 runs are produced by the export runner, which trains and evaluates in one pass:

```bash
python -m experiments.exp1_export --task food_collection --arms a_random b_heuristic c_ff_ppo d_gru_ppo --runs 10 --updates 40 --out benchmarks/learning/results/exp1
python -m experiments.exp1_run --task cue_memory --arm d_gru_ppo --seed 1000 --updates 60 --tag AND27-d16-u60 --out benchmarks/learning/results/exp1
```

Budgets and seeds are in `coverage.md`; the wallet cost is the order of 5–14 h of 4-vCPU time per campaign (see §3 and [known_limitations.md](known_limitations.md) §2).

## 6. What cannot be regenerated, and why

Four artefacts in earlier docs are not reproducible from the tree. They are listed here so nobody spends a day finding out (details in [known_limitations.md](known_limitations.md) §8):

1. `docs/learning/exp1_tables_sweep.md` — generated from zero runs (`--run-id-tag=hp` cannot match the field `hp0`). The 24 sweep runs exist; no committed table summarises them.
2. The IPPO reference in `docs/learning/exp1_tables_mappo.md` — rests on five `d_gru_ppo` food_collection runs that were never exported. The documented command now pools the tuning-sweep runs instead, which changes the conclusion.
3. `docs/learning/communication.md` §7.2 rows 1–3 — three single pilot runs of preset versions that have no committed artefacts.
4. `docs/learning/evolution.md:388` — the "statistically indistinguishable" claim about the 4.5 regimes is a presentation choice, not a computed result; the committed Parquet supports paired differences that the report states instead.

## 7. Determinism notes

- Training is seeded per run and the mock env is deterministic given a seed; JAX CPU reductions are deterministic for the configurations used here. Re-running a campaign on different hardware gives the same numbers only if the same JAX version is pinned — the committed manifests record the version actually used.
- The bootstrap seed for every CI in this report is 20261206 (`exp1_stats` convention: `SeedSequence(20261206, spawn_key=(index of the sorted contrast name,))`), so intervals do not move when unrelated code changes.
- Wall-clock fields are hardware- and load-dependent and are never used as a result; they appear only in run inventories.
