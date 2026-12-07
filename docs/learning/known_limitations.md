# GODSEED known limitations (v1, 2026-12-06)

Companion to [research_report.md](research_report.md). This is the list of things that constrain what the reported numbers can mean, written so a reader can decide whether a result applies to their question. Every item names its evidence: a committed table, a measured value, or a specific piece of code.

## 1. There is no real simulation: everything here is the mock environment

Every result in the report comes from the mock JAX gridworld in `mocks/` (tasks M0–M6), not from Engineer 1's world simulation, which does not exist yet. The consequences are not cosmetic:

- **The environment is a task, not a world.** Small grids, one or two resources, no reproduction pressure in most presets, no object manipulation, no climate, no terrain beyond walls. Nothing here tests whether a behaviour survives contact with a real ecosystem.
- **Agent count is small.** Learned campaigns use 8 worlds × 1–4 slots × 64-tick rollouts; the largest population in any learned run is 32 slots (`reproduction`). There is no result about colony-scale social structure, because there is no colony.
- **The only "survival" pressure is an energy ledger.** `mocks/gridworld.py` kills an agent when energy reaches zero and emits no reward; `learning/` decides what survival is worth. A result about "adaptation" is a result about that ledger.
- **Task presets were edited during the campaign.** The M2 preset changed (`docs/learning/criterion_2_8_m2.md`), the M5 preset changed three times (`communication.md` §7.2), and `delayed_reward_hard` was added. Each change is dated in the docs, but runs across a preset change are never pooled, and a reader comparing two rows must check the preset version and the git sha in `run_manifest.parquet`.
- Transfer to Engineer 1's simulation is an open question, not a projection. Where a result would need the real simulator to matter, the report says so.

## 2. The compute budget sets the ceiling on every claim

Four vCPU, 16 GB, no GPU, no paid cloud (CREW.md). Measured throughput on the mock is about 0.28 ms per agent-tick at 4 threads, which makes multi-million-step campaigns into hours:

| campaign | runs | budget per run | measured wall |
|---|---|---|---|
| Exp 1 canonical (M1, 4 arms × 10 seeds) | 40 + evaluations | 655,360 agent-steps | median 289 s (ff) / 308 s (GRU) per learned run |
| Exp 1 M2 confirmatory (D = 16) | 20 learned + 2 × 10 baselines | 245,760 | median 115 s (AND-27 60-update cell) / 383–397 s (819,200-step D = 16 sweep) |
| Exp 2 six-arm (M5 non-rival) | 60 | 409,600 | 5.37 h summed, median 5.8 min per run |
| Exp 2 (validated preset) / Exp 2b | 18 + 45 | 1,228,800 | 4.95 h / 13.19 h summed, median ~17.4 min per run |
| AND-27 top rung (960 updates) | 10 | 3,932,160 | median 1,576 s |

What that forbids: any GPU-scale cell of the plan, hyperparameter searches wider than one 8-config sweep, population sizes that would make social structure interesting, and any n ≥ 20 confirmatory campaign. Anything marked **[GPU]** in `docs/learning/implementation_plan.md` remains unrun.

## 3. The primary dependent variable saturates on two tasks

`lifespan_rmst_ticks` is the pre-registered primary DV (§2). On `food_collection` (M1) and `delayed_reward` (M4) the learned arms keep every agent alive to the episode horizon, so RMST equals the horizon on every run and censoring is 1.00:

| task | arm | train RMST (tau = 256) | censoring | what it means |
|---|---|---|---|---|
| food_collection | c_ff_ppo (n = 10) | 256.00 | 1.00 | no information |
| food_collection | d_gru_ppo (n = 10) | 256.00 | 1.00 | no information |
| delayed_reward | c_ff_ppo, d_gru_ppo (n = 15 each) | 256.00 | 1.00 | no information |
| partial_observability | d_gru_ppo (n = 5) | 130.4 ± 20.5 | — | informative |
| cue_memory (D = 16) | d_gru_ppo (n = 10) | 32.0 | — | informative only via the success metric |

Consequences, applied in the report: on saturated tasks the lifespan contrast is undefined, "no difference in RMST" is not a finding, and the reported measure moves to secondary DVs (food per slot, food per listener per tick, energy efficiency) or to the task-specific success metric. Two further artefacts follow from saturation and are excluded from any inference:

- **Rank-test tie artefacts.** Mann–Whitney on a saturated column compares ties; the p-values printed for those rows (for example `g_mappo` vs `a_random`, MWU p = 0.0022 in `docs/learning/exp1_tables_m1.md`) are artefacts of the tie handling, not evidence.
- **Horizon saturation masquerading as memory.** In the AND-27 D = 64 cell the RMST difference (79.03 vs 79.33, g = −1.59, p = 0.041) is the horizon, not recall.

## 4. Seed-limited plateaus, with byte-identical episodes across budgets

The AND-27 ladder on `cue_memory` (D = 16) raises the budget 16-fold and reports per-seed train success. At 240 and at 960 updates the five seeds return the same success vector (0.469, 0.000, 0.469, 0.406, 0.562). Two readings are both partly true and neither is separable at this scale:

- **A learner plateau**: the top rung is flat (paired 240 → 960 delta +0.094 per run, 95 % CI [+0.000, +0.281]).
- **A seed-limited plateau**: with five seeds, "flat" can be five policies that each converged to the same local optimum. The identical vectors are evidence of determinism in the seed-to-policy map, not of a task ceiling.

The report therefore states the ladder as a measured budget sensitivity with an unresolved ceiling, and never as "this task cannot be learned". The D = 64 old-preset cell is excluded entirely: every run dies at exactly tick 76, which is the `starve at D + 12` prescription, so its 0.000 success is a preset artefact (`docs/learning/and27_and28_design.md`).

## 5. n = 3, 5 and 10: what each can detect

At two-sided alpha 0.05 and 80 % power, the minimum detectable standardised effect between arms is d ≈ 3.07 (n = 3), 2.02 (n = 5), 1.80 (n = 6), 1.32 (n = 10); under the Holm-worst alpha 0.01, d ≈ 4.80 (n = 3), 2.74 (n = 5), 2.38 (n = 6), 1.69 (n = 10). Command and output: `uv run --with statsmodels python -c "from statsmodels.stats.power import TTestIndPower as T; print([round(T().solve_power(nobs1=n, alpha=a, power=0.8),2) for a in (0.05,0.01) for n in (3,5,6,10)])"` → `[3.07, 2.02, 1.8, 1.32, 4.8, 2.74, 2.38, 1.69]`. The committed campaign docs quote d = 1.62 at n = 3 and d = 1.97 at n = 6 under Holm; both are arithmetic errors, corrected here and in the report and tables. For a share-of-informative-runs contrast at 10 versus 10 against a 0.05 baseline, exhaustive Fisher power is 0.09 / 0.24 / 0.43 / 0.81 / 0.99 at true shares 0.3 / 0.4 / 0.5 / 0.7 / 0.9 (`docs/analytics/probes/exp2_power_probe.py`).

Applied consequences in the report:

- A contrast whose measured Hedges' g is below the MDE for its n is labelled **inconclusive**, never "no effect". Example: the +55 % recurrence point estimate on `partial_observability` (n = 5, so MDE 2.02) and the +2.318 evolution contrast (d = 0.77) both sit in that category.
- Exp 2 and 2b are n = 3 per cell (MDE 1.62), and Exp 2's original campaign was n = 10 on a task whose own validity gate failed, so its primary contrast is not interpretable in either direction.
- The Exp 1 M1 campaign is n = 10 for the four primary arms but n = 5 for `g_mappo`, and the MAPPO runs carry 983,040 agent-steps against 655,360 for the others: the MAPPO comparison is budget-mismatched and cannot be read as an architecture comparison.

## 6. Two gates had to be built before any communication claim was possible

The Exp 2 statistics and the Exp 2 task were both unusable as pre-registered, and the fixes are themselves part of the record:

1. **Environment gate (oracle payoff).** A communication experiment needs a task where information is worth paying for. The first M5 preset failed that requirement: the privileged oracle arm did not beat no-comm (0.0462 vs 0.0429 food/listener/tick, overlapping CIs), because no trip could be wasted. After the preset was rebuilt, `python -m experiments.exp2_gate` measured oracle 0.627 [0.607, 0.648] against no-comm 0.092 [0.078, 0.105], Hedges' g = 26.4, Welch p = 7.6e-8, and a scripted privileged follower collects 0.771, which shows the preset pays for the information. Caveat: the gate script labels that p as Holm-adjusted over a five-contrast family, but it is a single comparison, so the label is wrong and the value is uncorrected.
2. **Memory-requirement gate (criterion 2.8).** A memory task has to make dying the consequence of forgetting. The original `cue_memory` preset killed nobody (32 ticks cost 0.16 of 0.5 energy) and both arms measured 0.0 success; adding starvation alone killed everyone before the reveal ended. The fixed preset derives the energy budget from the reveal delay D, and the baselines now behave: random success 0.000 and the privileged heuristic 1.000 at D ∈ {4, 16, 64} (`docs/learning/criterion_2_8_m2.md`). Caveat: on held-out maps the heuristic itself scores 0.491, so the held-out success metric cannot separate "remembers the cue" from "commits to one site"; chance for a memoryless policy is 0.5, not 0.

Both gates are recorded as design work, not results. Neither is a result about emergence.

## 7. Contract and interface items still unconfirmed by Engineers 1 and 2

The report reads committed Parquet, so it depends on schema decisions that are still proposals (schema 0.1.0, `contracts/`). Open at the time of writing, with Engineer 3's defaults recorded in `docs/game/contract_review_request.md`:

- `data_label` is mandatory only on `TrainingMetric`; the event and snapshot tables accept it as an extra column.
- `emit` payloads have no defined symbol key, and symbol recipients must be reconstructed from positions and the delivery rule.
- Provenance columns (`branch_id`, `run_id`, `experiment_id`, `seed`, `config_hash`) are not standardised across the event tables.
- Object identity (`payload.object_id`) and an assembly event do not exist, so no technology or assembly analysis is possible yet.
- The `parameter` head has no sentinel, so a logged action without its mask cannot be interpreted.
- Engineer 1's event vocabulary is undefined; the mock adapters use a provisional list.

Anything in the report that depends on these is stated with the default we used. If the contract changes, the affected tables must be regenerated, which is why `docs/learning/reproducibility.md` gives one command per table.

## 8. Data-provenance and documentation defects found while writing the report

Recorded because they change how a reader should treat the older docs:

| item | finding | consequence |
|---|---|---|
| `docs/learning/exp1_tables_sweep.md` | claims "8 configs × 3 tuning seeds" but was generated from 0 runs (`--run-id-tag=hp` cannot match the field `hp0`); it contains no data | the 24 sweep runs exist but no committed table summarises them; the report does not cite a sweep result |
| `docs/learning/exp1_tables_m1.md` | title says "4 arms × 10 seeds"; the table has five arms and `g_mappo` has n = 5 at a different budget | the report cites the per-arm n from the table, not the title |
| `docs/learning/exp1_tables_mappo.md` | its food_collection IPPO reference rests on five `d_gru_ppo` runs that were never exported; rerunning the documented command pools the 24 tuning-sweep runs instead (and then the criterion "passes") | the MAPPO comparison is reported as "not adopted; no matched-budget committed data backs the contrast" |
| `docs/learning/evolution.md:388` | says the three 4.5 regimes are "statistically indistinguishable on survival", but the committed Parquet supports paired differences (deaths −11.95 ± 6.09, p = 0.0055; food/slot +0.00063, p = 0.0004) | the report states "no pre-registered regime effect; exploratory paired Lamarckian advantage on deaths and food/slot at n = 5" |
| `docs/learning/communication.md` §7.2 | the three preset-design rows (0.0015/0.0032, 0.0508/0.0645, 0.072/0.136) have no committed run artefacts | they stay labelled single pilot runs, cited as design evidence only |
| `docs/learning/communication.md` §6 | the emitter rate, delivery rate, CIC, I(m; x_priv) and H(m) columns are **one representative run's values, not arm means**: the generator (`experiments/exp2_comm.py:772`) prints `rs[0][...]` and a dict-comprehension `cic` that keeps the last run. Arm means differ materially (random_messages emitter 0.0018 vs 0.0023, delivery 0.0049 vs 0.0066, CIC 1.02e-05 vs 2.71e-05) | the report and `tables/exp2_arms.md` quote per-arm means from `comm_stats.parquet`; fixing the generator is the remaining step |
| `docs/learning/communication.md` §7 and §8 | quote MDE d = 1.62 at n = 3 and "Holm-adjusted" values that are single uncorrected comparisons | corrected values are in the generated tables, this file §5, and the report §3.3 |
| `experiments/exp2_gate.py` | names a field `p_holm_over_family_of_5` while calling Holm on a one-element dict, so the "adjusted" p equals the raw p; the gate's `hedges_g` is an uncorrected Cohen's d | read the gate as one uncorrected comparison; the effect survives either way (d ≈ 26 uncorrected, Hedges' g ≈ 12.5) |
| `experiments/exp1_tables.py` | lists an `f_hybrid` arm, but no hybrid run exists under `exp1/runs`; evolution runs are stored as `arm=openes/truncation_ga/no_evolution`, not `arm=e_evo` | any H1.3 (f vs e) claim is reported as **not run** |

## 9. What would change the conclusions

Stated so the limits are actionable rather than decorative: Engineer 1's simulation replacing `mocks/`; a GPU budget for n ≥ 20 arms at ≥ 10⁷ agent-steps; a dense-arrival variant of M5 that keeps the information valuable (the open design problem in `communication.md` §7.3); a capacity-matched control for the GRU arm; and contract items 1–3 of §7 landing, which would let the append-only event tables carry the provenance the analysis currently reconstructs.
