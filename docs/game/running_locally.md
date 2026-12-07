# Running GODSEED locally

Everything here runs on one CPU-only machine (tested on 4 vCPU, 16 GB, no GPU: Ubuntu 24.04, Python 3.11, Node 24, pnpm 12). Every command below was executed on a machine of that class before this file was written; where a step printed something worth knowing, the observed output is quoted.

Two data sources exist: the **fixture** adapter (deterministic NumPy, no dependencies beyond the server) and the **mock_jax** adapter (Engineer 2's JAX gridworld in `mocks/`, optionally driven by a trained checkpoint). Both are `mock: true`, `data_label: SYNTHETIC`, and the UI shows a SYNTHETIC ribbon for either. Engine 1's simulation is not integrated (`engine1` reports `available: false` from `/adapters`).

## 1. Install

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv -e ".[dev,server,analytics]"
```

Observed on a clean checkout: jax 0.10.2, fastapi 0.165.2, polars 2.2.0, duckdb 2.0.1, igraph 1.0.0, numpy 2.4.6, and `import learning, server, emergence, mocks, contracts, agents, experiments` all succeed.

The client has its own install:

```bash
cd client && pnpm install
```

## 2. Start the server

```bash
.venv/bin/uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Observed: uvicorn starts in about 10 s with the mock adapters imported. Useful endpoints: `GET /health`, `GET /adapters`, `POST /worlds`, `GET /worlds/{id}`, `GET /worlds/{id}/events`, `WS /worlds/{id}/stream`, and the OpenAPI schema at `/openapi.json` (a copy is committed at `docs/game/openapi.json`).

Environment variables that matter: `GODSPEED_DATA_DIR` (event store and checkpoints, default `./data/godspeed`), `GODSPEED_POLICY_CONFIG` (default `configs/game/policies.yaml`), `GODSPEED_POLICY_CHECKPOINTS` (default `benchmarks/learning/results/exp1/checkpoints`), `GODSPEED_CORS_ORIGINS` (must include the client origin, default includes `http://localhost:5173`).

## 3. Create and start a world

A world must be created with `"initialize": true`, otherwise it stays in `created` and `POST /worlds/{id}/start` answers `409 invalid_state_transition`. The call below creates a mock_jax world; drop `"adapter"`/`"task"` for the deterministic fixture.

```bash
curl -s -XPOST localhost:8000/worlds -H 'content-type: application/json' -d '{
  "adapter": "mock_jax", "task": "food_collection",
  "height": 64, "width": 64, "population": 64, "seed": 1, "tick_rate_hz": 10,
  "initialize": true}'

curl -s -XPOST localhost:8000/worlds/1/start
curl -s localhost:8000/worlds/1
curl -s "localhost:8000/worlds/1/events?limit=5"
```

Observed: the create call returns `state: "paused"` with a `branch_id` (for example `br-d51d22121b82`), `mock: true`, `data_label: "SYNTHETIC"`; the start call returns `state: "running"`; after a few seconds `tick` advances and `/events` returns rows beginning with `branch_created`. **World ids increment**, so read `world_id` from the create response instead of assuming `1`.

Pause, step, speed, interventions, checkpoints and branches are all on the same world id, for example `POST /worlds/{id}/pause`, `POST /worlds/{id}/step`, `POST /worlds/{id}/speed`, `POST /worlds/{id}/interventions`, `POST /worlds/{id}/checkpoints`, `POST /worlds/{id}/fork`. Their exact bodies are in `docs/game/server.md` and the OpenAPI schema; capabilities vary by adapter and are listed per adapter under `GET /adapters`.

## 4. Run the client

```bash
cd client
pnpm dev            # vite on http://127.0.0.1:5173
```

Observed: Vite 8.4.1, ready in about 200 ms, serving HTTP 200. With the server running on port 8000 and `localhost:5173` in the CORS origins, the client lists the worlds the server knows about and streams the selected one. Runs with no server configured it falls back to its built-in SYNTHETIC fixture, which is labelled in the UI.

Static checks and tests:

```bash
cd client && pnpm run typecheck      # tsc --noEmit, strict
cd client && pnpm exec vitest run    # 74 tests, ~3 s
```

## 5. A world driven by a real trained policy

Training happens in `learning/` (Engineer 2); the server only runs frozen inference. Produce a checkpoint — the command below finishes in about 90 s on 2 vCPU because the budget is deliberately tiny:

```bash
.venv/bin/python -m experiments.exp1_run --task food_collection --arm d_gru_ppo --seed 1000 \
    --updates 6 --worlds 2 --out /tmp/exp1demo
```

Observed: `d_gru_ppo-food_collection-s1000-g0.99-b12288: 87s budget=12288`, leaving `/tmp/exp1demo/checkpoints/<run_id>/` (Orbax `state/` + `config/`) and `/tmp/exp1demo/runs/arm=<arm>/run_id=<run_id>/` with the Parquet tables. **The run id carries the budget suffix**, so use the directory name you actually get:

```bash
ls /tmp/exp1demo/checkpoints
```

Point the server at that checkpoint root and name the checkpoint in the world request:

```bash
GODSPEED_POLICY_CHECKPOINTS=/tmp/exp1demo/checkpoints \
  .venv/bin/uvicorn server.app:app --host 127.0.0.1 --port 8001

curl -s -XPOST localhost:8001/worlds -H 'content-type: application/json' -d '{
  "adapter": "mock_jax", "task": "food_collection",
  "policy": "checkpoint:d_gru_ppo-food_collection-s1000-g0.99-b12288",
  "height": 32, "width": 32, "population": 32, "seed": 1, "tick_rate_hz": 10,
  "initialize": true}'
curl -s -XPOST localhost:8001/worlds/3/start
```

Observed: the world is created `paused` with `policy_mode: "frozen"`, starts `running`, and reached `tick: 39` with 140 events after about 20 s. Checkpoints must resolve inside `GODSPEED_POLICY_CHECKPOINTS`; anything outside it or without a `config/` item is refused with `422 adapter_unavailable`. A named registry entry (`configs/game/policies.yaml`) works the same way via `policy: "checkpoint:<name>"`. Details and the failure modes are in `docs/game/integration.md`.

To make a checkpoint the default for the registry, copy the run's checkpoint directory into `benchmarks/learning/results/exp1/checkpoints/` and keep the `configs/game/policies.yaml` path in step with it.

## 6. The learning-side commands

Train, evaluate and export without the server. These are the same entry points the report's numbers came from:

```bash
# one training run (writes Parquet + a checkpoint), a few minutes at the default budget
.venv/bin/python -m experiments.exp1_run --task food_collection --arm d_gru_ppo --seed 1000

# a small campaign with the export tables the Experiment 1 report reads (~100 s for these budgets)
.venv/bin/python -m experiments.exp1_export --task food_collection \
    --arms a_random b_heuristic c_ff_ppo --runs 1 --updates 3 --worlds 2 --episodes 2 \
    --out /tmp/exp1export

# render the Experiment 1 endpoint/contrast tables from whatever runs a root holds
.venv/bin/python -m experiments.exp1_tables --root /tmp/exp1export --task food_collection \
    --out /tmp/exp1export_tables.md

# Experiment 2 arm/contrast analysis over committed runs (post-processing only, ~45 s)
.venv/bin/python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2 --b 1000
```

`python -m experiments.exp1_run --help` and `python -m experiments.exp1_export --help` list every knob (arms, budgets, worlds, episodes, reward, gamma, output root). The full command list per table, with seeds and budgets, is `docs/learning/reproducibility.md`.

## 7. Regenerate the report tables

```bash
.venv/bin/python -m benchmarks.learning.report_tables --out docs/learning/tables
.venv/bin/python -m benchmarks.learning.check_reproducibility --doc docs/learning/reproducibility.md
.venv/bin/python -m benchmarks.check_docs_commands
```

Observed: the first writes the nine tables in about 2 s and is deterministic; the second verifies that every command quoted in `reproducibility.md` still exists (30/30 at the time of writing); the third does the same for the commands in `README.md`, `docs/README.md` and this file. All three run in CI.

## 8. Analytics without a world

The emergence analytics operate on an event store and are testable against SYNTHETIC fixtures with a known answer:

```bash
# server + analytics together: 254 passed, 1 skipped in 13 min on 2 vCPU
.venv/bin/python -m pytest tests/server tests/emergence -q

# analytics alone: 169 passed in 13 min on 2 vCPU
.venv/bin/python -m pytest tests/emergence -q

# learning engine and experiments: the long suite; CI runs it, allow it a long timeout
.venv/bin/python -m pytest tests/learning -q
```

The analytics API the server calls is documented in `docs/analytics/api.md`, and the measured false-positive and power tables are regenerated by `benchmarks/emergence/calibration.py` into `docs/analytics/calibration.md`.

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `409 invalid_state_transition` on start | world created without `"initialize": true` | recreate with `"initialize": true`, or resume from `paused` |
| `404 world_not_found` after a create | world ids increment across sessions; `data/` persists them | use the `world_id` from the create response |
| `422 adapter_unavailable` for a checkpoint | checkpoint path outside `GODSPEED_POLICY_CHECKPOINTS`, or no `config/` item | point the env var at the parent directory of the run id |
| client shows no worlds | server CORS origins do not include the client origin | set `GODSPEED_CORS_ORIGINS=http://localhost:5173` |
| `OSError: [Errno 98] address already in use` | a server from an earlier session is still bound | kill it, or use another `--port` |
