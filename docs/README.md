# GODSEED documentation index

Three document sets, one per workstream, plus this index. Read them in the order below; every link is to a file that exists on this branch.

## Reading order for a reviewer

1. [../README.md](../README.md) — what GODSEED is, what runs today, install, tests, repository map.
2. [learning/implementation_plan.md](learning/implementation_plan.md) — the pre-registration: what we said we would test, with hypotheses, contrasts, power and stopping rules. Read §0 (methodology) and §2–§3 (Experiments 1 and 2) at minimum.
3. [learning/research_report.md](learning/research_report.md) — what we measured, per experiment, with a scale label on every table and a "what this cannot support" line. Its §8 names every earlier claim it supersedes.
4. [learning/known_limitations.md](learning/known_limitations.md) — the honest list: mock environment only, CPU ceiling, saturated dependent variables, seed-limited plateaus, power, and the documentation defects found while writing the report.
5. [analytics/methods.md](analytics/methods.md) and [analytics/evidence_model.md](analytics/evidence_model.md) — how an "emergence" claim is measured, nulled, calibrated and labelled, and the four evidence levels the UI may never blur.
6. [game/server.md](game/server.md), [game/client.md](game/client.md), [game/integration.md](game/integration.md) — what the observatory does and how a trained policy drives a world.
7. [game/running_locally.md](game/running_locally.md) — the exact commands to bring it up on your machine.

Planning and prior art, for context rather than for reading straight through: [game/implementation_plan.md](game/implementation_plan.md) (Engineer 3 phases and acceptance criteria), [game/architecture_comparison.md](game/architecture_comparison.md) (stack decisions with measured probes), [game/prior_art.md](game/prior_art.md) (30 systems and what to borrow), [learning/literature_review.md](learning/literature_review.md).

## `docs/learning/` — the learning workstream (Engineer 2)

| file | one line |
|---|---|
| [README.md](learning/README.md) | The directory's own index and its six working rules. |
| [implementation_plan.md](learning/implementation_plan.md) | The pre-registration for Experiments 1–2 and phases 1–8, written before any run. |
| [research_report.md](learning/research_report.md) | **The results record**: questions, system, methods, results per experiment, consolidated negatives, open questions, supersession table. |
| [known_limitations.md](learning/known_limitations.md) | What the results cannot support, and why, item by item. |
| [reproducibility.md](learning/reproducibility.md) | One command per table with seeds, budgets and runtimes; checked in CI. |
| [tables/](learning/tables/) | Every table the report quotes, generated from committed Parquet by `python -m benchmarks.learning.report_tables`. |
| [communication.md](learning/communication.md) | The channel, the six Exp 2 arms, interventions and nulls, the M5 redesign log, and the Exp 2b incentive ablation. |
| [evolution.md](learning/evolution.md) | Genomes, inheritance regimes, selection criteria 4.3–4.5, budget scaling, hybrid sweeps. |
| [survival_results.md](learning/survival_results.md), [criterion_2_8_m2.md](learning/criterion_2_8_m2.md), [exp1_ladder_and27_gru.md](learning/exp1_ladder_and27_gru.md) | The first-pass survival campaign, the memory task and its preset fix, and the budget ladder. |
| [engine.md](learning/engine.md), [reward_design.md](learning/reward_design.md), [architecture_comparison.md](learning/architecture_comparison.md), [risk_register.md](learning/risk_register.md), [literature_review.md](learning/literature_review.md) | PPO engine, the survival reward with its declared biases, the controller choices, the risk register, and the prior work. |

## `docs/game/` — the engine, visualisation and integration workstream (Engineer 3)

| file | one line |
|---|---|
| [running_locally.md](game/running_locally.md) | Install → server → client → a world, with mock adapters or a trained checkpoint, plus the training and export commands. |
| [server.md](game/server.md) | The FastAPI world server: run states, endpoints, streaming envelope, event store, interventions, checkpoints, branches. |
| [client.md](game/client.md) | The PixiJS observatory: world view, inspector, overlays, screens, and the data sources it accepts. |
| [integration.md](game/integration.md) | How a frozen Experiment 1 checkpoint drives a live world, what the adapter contract is, and where Engineer 1's simulation slots in. |
| [implementation_plan.md](game/implementation_plan.md) | Phases 1–8 with measurable acceptance criteria, tagged CPU / CPU-relative / representative-hardware / integration. |
| [architecture_comparison.md](game/architecture_comparison.md) | Rendering, networking, client state, backend concurrency, storage and graph libraries — with measured probes and a recommendation per area. |
| [prior_art.md](game/prior_art.md) | 30 simulation games, ALife systems and research visualisers, with what to borrow and what to avoid. |
| [visual_design.md](game/visual_design.md) | The visual identity: palette, biome and lineage colours, evidence-level iconography. |
| [contract_review_request.md](game/contract_review_request.md) | The contract questions Engineer 3 put to Engineers 1 and 2, with the default we proceed under while they are unanswered. |
| [openapi.json](game/openapi.json) | The generated API schema the typed client is built from. |
| [client_analytics.md](game/client_analytics.md), [client_benchmarks.md](game/client_benchmarks.md) | The payload map behind each dashboard screen, and rendering benchmarks (software-rendered, not representative hardware). |

## `docs/analytics/` — emergence analytics methods and calibration (Engineer 3)

| file | one line |
|---|---|
| [README.md](analytics/README.md) | What the analytics engine is and the boundary that keeps it read-only with respect to agents. |
| [methods.md](analytics/methods.md) | The statistics: MI estimators and bias correction, permutation and spatially controlled nulls, causal communication measures, community detection, division of labour, assembly-based technology detection, cultural transmission — each mapped to an evidence level. |
| [evidence_model.md](analytics/evidence_model.md) | The `Finding` record every claim must be: level, test, null, effect size, CI, number of independent worlds, data label, provenance. |
| [api.md](analytics/api.md) | The pure-function API the server calls for each analytics endpoint. |
| [calibration.md](analytics/calibration.md), [null_calibration.md](analytics/null_calibration.md) | Measured false-positive rate and power per analysis, and the Exp 2 null-calibration gate results. |
| [exp2_amendment_v1.md](analytics/exp2_amendment_v1.md) | The amendment that replaced Experiment 2's miscalibrated permutation null with a calibration-gated one. |
| [exp1_analysis_plan.md](analytics/exp1_analysis_plan.md) | The Experiment 1 report schema, table order and the scripts that produce them. |
| [crosscheck_cic.md](analytics/crosscheck_cic.md) | The shared closed-form CIC fixture that proves the learning and analytics implementations agree. |
| [benchmarks.md](analytics/benchmarks.md) | Analytics latency against event count, measured. |
| [probes/](analytics/probes/) | The scripts behind every SYNTHETIC number in `methods.md`, with saved transcripts. |

## Conventions

Every generated document says so at the top and names the command that regenerates it (`Generated by …; do not edit by hand`). Documents that state results carry a scale label — MOCK-ENV, CPU-SCALE, n, budget — and any figure that this hardware cannot measure is either absent or written as "would require". Commands quoted in the three top-level documents are checked by `python -m benchmarks.check_docs_commands`, which fails CI if a command names a module, script or package script that no longer exists.
