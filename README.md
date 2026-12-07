# GODSEED

GODSEED is an open-ended artificial-civilisation simulator: primitive neural agents, initialised at random with no pretrained weights, live in a resource-limited world where the environment — not a script — decides what survives, and the player controls only that environment. The research question behind it is whether communication, cooperation, specialisation, technology and culture appear on their own, and the engineering answer has to stay honest about the difference between a behaviour that was observed, a pattern that is statistically detectable, a discovery that survived a controlled experiment, and a story someone told about a chart.

**What exists in this branch today.** Two things, both real and both limited:

1. **A learning engine** (`learning/`, `agents/`, `experiments/`) that trains randomly initialised policies — feedforward PPO, GRU-128 recurrent PPO, a pooled-critic MAPPO variant, in-world neuroevolution and a hybrid arm — on the mock JAX gridworld in `mocks/`. It produced Experiments 1 and 2: survival learning works, memory and communication did not, and the report says exactly which of those results are informative and which are underpowered.
2. **A playable observatory** (`server/`, `client/`, `emergence/`) over mock worlds: a FastAPI world server with a tick loop, WebSocket streaming, an append-only Parquet event store, interventions, checkpoints and branch forks, plus a PixiJS client with a world view, an agent inspector, overlays, a timeline and dashboards fed by an emergence-analytics engine.

**What does not exist here.** Engineer 1's production world simulation. Everything above runs on `mocks/` — a small synthetic gridworld — and every session on it is labelled `mock: true`, `data_label: SYNTHETIC` in the API, the stream, the Parquet rows and the UI chrome. No number in this repository is a result about a real ecosystem.

Nothing in this repository is a claim that agents invented language, technology or an institution. The report's claim ladder is informative → causally used → conventional → compositional, and the highest rung reached is "nothing above uninformative".

## Install

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Node 24 + pnpm for the client.

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv -e ".[dev,server,analytics]"
```

`dev` adds pytest/ruff/hypothesis, `server` FastAPI + uvicorn + websockets, `analytics` polars, duckdb, scipy, networkx, scikit-learn and python-igraph. The client is a separate install:

```bash
cd client && pnpm install
```

## Run the tests

```bash
.venv/bin/python -m pytest tests/learning -q          # learning engine, mock envs, experiments
.venv/bin/python -m pytest tests/server -q            # world server: lifecycle, streaming, store, branching
.venv/bin/python -m pytest tests/emergence -q         # analytics: fixtures, nulls, calibration
cd client && pnpm exec vitest run                     # client logic (74 tests)
cd client && pnpm run typecheck                       # TypeScript strict
```

`ruff check .` covers the Python tree. CI (`.github/workflows/`) runs the same commands in three workflows — learning, server/analytics and client — so a green PR means these actually ran. Measured on a 2 vCPU machine: `tests/server tests/emergence` 254 passed in 13 min, `tests/emergence` alone 169 passed in 13 min, the client suite 74 tests in 3 s. The learning suite is the long one; give it a generous timeout.

## Repository map and ownership

| path | what it is | who owns it |
|---|---|---|
| `contracts/` | The typed interface between the three engineers: JAX pytrees (`Observation`, `AgentAction`, `StepInfo`), PyArrow event/snapshot schemas (schema 0.1.0, a proposal), validators | **shared** — changes need agreement and a `contracts/CHANGELOG.md` entry |
| `mocks/` | The JAX mock gridworld (tasks M0–M6) and its fixtures. The only environment in this branch | **shared** — Engineer 2 develops it, Engineer 3 renders and analyses it |
| `learning/`, `agents/`, `experiments/`, `configs/training/` | PPO engine, controller networks, evolution machinery, rewards, the Experiment 1/2 runners | Engineer 2 |
| `server/` | World orchestration: run-state machine, worker-thread tick loop, WebSocket streaming, event store, interventions, checkpoints, branches | Engineer 3 |
| `client/` | React + PixiJS observatory: world view, inspector, overlays, dashboards, timeline, research lab | Engineer 3 |
| `emergence/` | Emergence analytics: communication, social, economic, technology and cultural measures with calibrated nulls | Engineer 3 |
| `benchmarks/`, `tests/` | Per-workstream benchmarks and tests (`tests/learning`, `tests/server`, `tests/client`, `tests/emergence`) | respective owners |
| `docs/` | The plan, the results, the limits and the methods — see [docs/README.md](docs/README.md) | respective owners |
| `simulation/` | Engineer 1's production simulation | **not ours, and not present** |

## Where to read next

| question | document |
|---|---|
| What did we actually measure, and what does it support? | [docs/learning/research_report.md](docs/learning/research_report.md) |
| What can none of it support? | [docs/learning/known_limitations.md](docs/learning/known_limitations.md) |
| How do I regenerate every number? | [docs/learning/reproducibility.md](docs/learning/reproducibility.md) |
| How do I run the game locally, with or without a trained policy? | [docs/game/running_locally.md](docs/game/running_locally.md) |
| How are emergence claims measured and labelled? | [docs/analytics/methods.md](docs/analytics/methods.md) and [docs/analytics/evidence_model.md](docs/analytics/evidence_model.md) |

## What is proven and what is not

**Proven on this branch** (mock environment, CPU, small n — see the report for every number and its scale label): learning raises survival far above random (train lifespan RMST 107.68 → 256.0 ticks, Hedges' g = 51.4, ceiling-limited); the generalisation gap to held-out worlds is measurable and real (relative gap 0.195 against a pre-registered 0.5 bar); the engine, the streaming server, the event store and the analytics fixtures all run end to end, and the analysis pipeline separates planted structure from matched nulls with calibrated false-positive rates.

**Not proven, and reported as negatives rather than footnotes:** recurrence did not clear the memory task (0.172 held-out success against a 0.5 memoryless chance level, five of ten seeds at zero); the discount factor did not matter on the delayed-reward task because no learned arm ever reached the payout; MAPPO was not adopted; and no functional communication appeared under independent, team or kin incentives — CIC stayed 10⁵ times below its ceiling and every causal intervention was null. The frozen-symbol-head artifact emitted 12× more than trained arms while performing exactly like no-comm, which is why emission statistics alone are never treated as evidence of signalling here.

**Would require more than this machine has:** anything at GPU scale, n ≥ 20 confirmatory campaigns, larger populations, or Engineer 1's simulation. The report writes those as "would require", never as projections.
