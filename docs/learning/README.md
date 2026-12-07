# Engineer 2 research docs: reading order

This directory is the record of the learning workstream: what we planned, what we measured, what we could not measure, and how to rebuild every number. Read it in this order.

## 1. The plan (what we set out to test)

| file | what it is |
|---|---|
| [implementation_plan.md](implementation_plan.md) | The pre-registration: methodology, phases 1–8 with acceptance criteria, Experiments 1 and 2 with hypotheses, contrasts, power and stopping rules. Frozen before any run; amendments are separate documents. |
| [literature_review.md](literature_review.md) | The prior work the plan rests on (environments, algorithms, open-endedness, emergent communication, social learning). |
| [architecture_comparison.md](architecture_comparison.md) | Why this controller (recurrent IPPO, shared GRU policy, factorized heads) and not another. |
| [risk_register.md](risk_register.md) | The 37 risks with detection signals and mitigations the results are read against. |
| [reward_design.md](reward_design.md) | The survival reward and the declared team/kin inductive biases, with their labels. |
| [engine.md](engine.md) | The PPO engine: network, training loop, checkpoint format, parameter counts. |

## 2. The results (what we measured)

| file | what it contains |
|---|---|
| **[research_report.md](research_report.md)** | **Start here for results.** The v1 report: questions, system, methods, results per experiment, negative results consolidated as findings, open questions, and a supersession table naming which earlier doc each claim replaces. |
| [tables/](tables/) | Every table the report quotes, generated from committed Parquet by `python -m benchmarks.learning.report_tables`. Never hand-edited. |
| [survival_results.md](survival_results.md) | The first-pass 5-seed survival campaign on M1 and the partially observable variant. |
| [criterion_2_8_m2.md](criterion_2_8_m2.md) | The memory task: the preset failure, the fix, and the protocol for the confirmatory run. |
| [exp1_ladder_and27_gru.md](exp1_ladder_and27_gru.md), [and27_and28_design.md](and27_and28_design.md) | The budget ladder and discount sweeps, with the design reasoning behind each cell. |
| [exp1_tables_*.md](.) | Per-task generated endpoint, contrast and audit tables for Experiment 1 (M1, M2 at D = 4/16/64, M4, M4-hard, MAPPO, the AND-27 ladder). |
| [communication.md](communication.md) | Experiment 2: channel, six arms, interventions, nulls, the M5 redesign log, the validated-preset campaign, and the Experiment 2b incentive ablation. |
| [evolution.md](evolution.md) | Genomes, inheritance regimes, selection criteria 4.3–4.5, budget scaling, hybrid sweeps. |
| [experiment1_export.md](experiment1_export.md) | The export schema the analysis consumes. |

## 3. The limits and the reproduction path

| file | what it contains |
|---|---|
| [known_limitations.md](known_limitations.md) | The honest list: mock environment only, the 4-vCPU ceiling, saturated DVs, seed-limited plateaus, the n = 3/5/10 power ladder, the two gates we had to build, unconfirmed contract items, and the documentation defects the report resolves. |
| [reproducibility.md](reproducibility.md) | One command per table, with seeds, budgets and measured runtimes. Checked in CI by `python -m benchmarks.learning.check_reproducibility` and `tests/learning/test_reproducibility_doc.py`. |

## Rules this directory follows

1. **The run is the unit.** Never a p-value over agents or ticks.
2. **Every number is generated.** A table that a committed script cannot rebuild from committed data does not go in the report; it goes in [known_limitations.md](known_limitations.md) §8 instead.
3. **Every results table carries a scale label** — MOCK-ENV, CPU-SCALE, n, budget — and a sentence on what it cannot support.
4. **Negative results are findings.** The report has a section for them, and no negative is moved into a footnote.
5. **Superseded text stays visible.** The report's §8 names what it replaces; the replaced text is left in place rather than deleted, so the record shows what changed and why.
6. **No projected numbers.** Anything that would need GPU-scale compute is written as "would require", not as an estimate.
