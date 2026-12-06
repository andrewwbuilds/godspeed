# GODSEED world server (Engineer 3)

FastAPI orchestration server for GODSEED worlds: run-state machine, worker-thread tick loop,
WebSocket streaming with resync and backpressure, append-only Parquet event store with a DuckDB
query layer, interventions validated against adapter capabilities, checkpoint orchestration and
branching. It owns orchestration only: the authoritative simulation belongs to Engineer 1 and
the policies/learning state to Engineer 2, each behind an adapter.

> **Data labels.** Two mock simulations are available today: the deterministic NumPy
> **fixture** adapter (`server/adapters/fixture.py`, default) and **mock_jax**, which drives
> Engineer 2's pure-JAX mock gridworld (`mocks/`) with `agents.baselines` policies
> (`server/adapters/mock_jax.py`). Every session on either is `mock: true` and
> `data_label: "SYNTHETIC"` in every REST payload, every stream envelope, every Parquet row and
> every export filename. Nothing they produce is a simulation or research result. Their
> policies (`random`, `heuristic`) are labeled baselines (`is_baseline: true`); the mock_jax
> heuristic is privileged (reads the true food map).

## Run

```bash
uv venv -p 3.11 .venv && . .venv/bin/activate
uv pip install -e ".[dev,server,analytics]"

# server (data under ./data/godspeed by default)
uvicorn server.app:app --host 127.0.0.1 --port 8000
# options via env: GODSPEED_DATA_DIR, GODSPEED_MAX_WORLDS (32), GODSPEED_STREAM_RING (1024),
# GODSPEED_CLIENT_QUEUE (64), GODSPEED_CORS_ORIGINS (http://localhost:5173,...),
# GODSPEED_POLICY_CONFIG (configs/game/policies.yaml),
# GODSPEED_POLICY_CHECKPOINTS (benchmarks/learning/results/exp1/checkpoints)

# a world driven by a real trained policy (frozen Exp 1 checkpoint, see integration.md)
curl -s -XPOST localhost:8000/worlds -H 'content-type: application/json' -d '{
  "adapter": "mock_jax", "task": "food_collection",
  "policy": "checkpoint:exp1-food-collection-gru", "height": 32, "width": 32,
  "population": 128, "seed": 1, "tick_rate_hz": 10, "initialize": true}'
curl -s -XPOST localhost:8000/worlds/1/start

# a mock world in four calls
curl -s -XPOST localhost:8000/worlds -H 'content-type: application/json' \
  -d '{"seed": 1, "height": 64, "width": 64, "population": 64, "tick_rate_hz": 10}'
curl -s -XPOST localhost:8000/worlds/1/init
curl -s -XPOST localhost:8000/worlds/1/start
websocat ws://localhost:8000/worlds/1/stream     # or the generated TS client

# tests, lint, generated artefacts
pytest tests/server -q
ruff check .
python -m server.codegen            # rewrites docs/game/openapi.json + client/src/api/generated/
python -m server.codegen --check    # CI-style staleness check (also a pytest)
```

Interactive docs: `http://localhost:8000/docs`. Machine-readable: [openapi.json](openapi.json).
The typed client lives in `client/src/api/generated/` (`GodseedApi`, all request/response
types, `StreamEnvelope` and payload types, `unpackArray`, `SeqTracker`); it needs only `fetch`
and `WebSocket` and has no npm dependencies.

## Architecture

```mermaid
flowchart LR
  subgraph Client["Browser client (GODS-7)"]
    UI[React + PixiJS] --> TS[generated TS client]
  end
  subgraph Server["FastAPI process (asyncio loop)"]
    REST[REST handlers] -->|validate transition under lock| SES
    WS[WS /worlds/id/stream] -->|subscribe last_seq| HUB
  end
  subgraph Worker["per-world worker thread"]
    SES[WorldSession tick loop] --> SIM[SimulationAdapter]
    SES --> POL[PolicyAdapter]
    SES --> TEL[movement telemetry]
    SES --> HUB[StreamHub ring + per-client bounded queues]
    SES --> BW[BranchWriter buffers]
    SES --> CK[checkpoint orchestration]
  end
  BW --> WR[event-store writer thread] --> PQ[(Parquet world=/branch=/table/)]
  PQ --> DDB[DuckDB queries / exports]
  REST --> DDB
  CK --> SIM
  CK --> POL
  CK --> REG[(checkpoints/ + branches/ JSON)]
  REST -->|analytics endpoints| EM[emergence.api.analyze]
  EM --> PQ
  TS --> REST
  TS --> WS
```

* The asyncio loop never runs simulation, inference, Parquet writes or analytics. REST handlers
  validate a transition under the session lock, set the transitional state and hand a command to
  the world's worker thread; long commands (`init`, `step`, `checkpoint`, `restore`, agent reads)
  return a future the handler awaits. DuckDB queries, exports and analytics run in
  `asyncio.to_thread`.
* Each world has one worker thread that owns its simulation and policy. The tick rate
  (`tick_rate_hz`, `null` = as fast as possible) is per world and independent of clients; with
  zero clients the world ticks at the same rate.
* Parquet writes go through one shared writer thread, so disk latency never lands on a tick.

## State separation

| State | Owner | Where it lives | Notes |
|---|---|---|---|
| Authoritative world state | Simulation adapter (Engineer 1; fixture today) | inside the adapter | Mutated only by `step` and `apply_intervention` on the worker thread. Serialized by the adapter into `checkpoints/<id>/simulation/`. |
| Learning state | Policy adapter (Engineer 2) | inside the adapter | Params, recurrent carry, optimizer, genetics. Serialized by the adapter into `checkpoints/<id>/policy/`. Never exposed to the client or the agent inspector. |
| Render state | Server (`RenderState`, `StreamHub.latest`) | memory | Quantized view (resources as uint8 with `resource_scale`) for streaming. **Never a checkpoint**; cannot be restored from. |
| Analytics state | Emergence engine (GODS-8) | its own outputs | Reads the event store through `emergence.api.analyze(kind, source)`; the server never computes analytics and returns `status: "unavailable"` when the engine is absent. |
| History | Server event store | `events/world=<id>/branch=<id>/<table>/part-*.parquet` | Append-only; one writer per branch. |
| Orchestration metadata | Server | `branches/*.json`, `checkpoints/*/manifest.json`, `experiments/*.json`, `server_state.json` | Branch tree, checkpoint manifests, experiment arms, world id counter. |

## Run states

```mermaid
stateDiagram-v2
  [*] --> created: POST /worlds
  created --> initializing: init
  initializing --> paused
  paused --> running: start
  running --> paused: pause
  paused --> stepping: step(n)
  stepping --> paused
  paused --> checkpointing: checkpoints
  running --> checkpointing: checkpoints
  checkpointing --> paused
  checkpointing --> running
  created --> restoring: restore
  paused --> restoring: restore
  error --> restoring: restore
  restoring --> paused
  initializing --> error
  running --> error
  stepping --> error
```

Any other transition is `409 invalid_state_transition` with `details.allowed_from`. Pause takes
effect at the next tick boundary and responds once the in-flight tick has finished, so the
returned tick is final. `POST /worlds` with `"initialize": true` runs init before
responding; `POST /worlds/{id}/init?wait=false` returns `202` while initializing.

## Errors

Every error body is `{"error": {"code", "message", "details"}}`.

| HTTP | codes |
|---|---|
| 404 | `world_not_found`, `branch_not_found`, `checkpoint_not_found`, `agent_not_found`, `experiment_not_found`, `no_data` |
| 409 | `invalid_state_transition`, `not_initialized`, `too_many_worlds`, `branch_has_children`, `branch_live`, `world_closed` |
| 422 | `validation_error` (malformed JSON, unknown fields, out-of-range values; `details` = Pydantic errors), `adapter_unavailable`, `policy_mode_unsupported`, `invalid_world_config`, `unsupported_intervention`, `invalid_region`, `invalid_parameters`, `scheduled_tick_in_past`, `checkpoint_corrupt`, `invalid_table`, `invalid_filter`, `invalid_experiment` |
| 500 | `world_error`: the adapter or policy raised during a command; the world moves to `error` (message in `GET /worlds/{id}`), recover with `restore` |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/adapters` | service status; adapter availability and declared capabilities |
| POST/GET | `/worlds` | create (state `created`, optional `initialize`) / list |
| GET/DELETE | `/worlds/{id}` | info (state, tick, stats, labels) / stop and remove the session (history stays) |
| GET | `/worlds/{id}/config`, `/worlds/{id}/capabilities` | config, config hash, policy info, supported interventions |
| POST | `/worlds/{id}/init`, `/start`, `/pause`, `/step`, `/speed` | lifecycle |
| GET | `/worlds/{id}/snapshot` | latest render keyframe (same envelope as the stream) |
| GET | `/worlds/{id}/agents/{agent_id}` | observable agent state + recent events (no neural internals) |
| GET | `/worlds/{id}/events` | SimulationEvent rows: `tick_from`, `tick_to`, `event_type` (repeatable), `agent_id`, `branch_id`, `include_ancestry`, `limit`, `offset` |
| GET | `/worlds/{id}/history/{births,interventions,snapshots}` | raw contract rows |
| GET | `/worlds/{id}/export?table=&format=csv\|parquet\|json` | file export via DuckDB `COPY` |
| POST/GET | `/worlds/{id}/interventions` | schedule (202, `pending`) / list with status and applied tick |
| POST/GET | `/worlds/{id}/checkpoints`, GET `/checkpoints/{id}` | create / list / manifest |
| POST | `/worlds/{id}/restore` | restore in place (new branch in the same world) |
| POST | `/worlds/{id}/fork` | restore a checkpoint into a new world id, optionally with interventions and a policy mode |
| GET/DELETE | `/branches`, `/branches/{id}?force=` | branch tree; safeguarded deletion |
| GET | `/worlds/{id}/analytics\|genealogy\|communications\|communities\|technologies` | delegated to `emergence.api.analyze` |
| POST/GET | `/experiments`, `/experiments/{id}` | one world per arm x seed (the world is the experimental unit) |
| WS | `/worlds/{id}/stream?last_seq=` | state/event stream |

## Streaming protocol

Every server message is one JSON text frame:

```json
{"schema_version": "0.1.0", "world_id": 1, "branch_id": "br-...", "seq": 42, "tick": 17,
 "server_time": 1796516021.67, "kind": "delta", "mock": true, "data_label": "SYNTHETIC",
 "payload": {...}}
```

* `snapshot` (keyframe): `status`, `population`, `terrain` `[H,W]` uint8, `resources` `[R,H,W]`
  uint8 (quantized; multiply by the adapter's `resource_scale` for authoritative units),
  `agents.{ids int32 [N], pos float32 [N,2] (row, col), visual float32 [N,F]}`, `objects`.
  Field meanings come from `GET /worlds/{id}/capabilities` (`terrain_legend`,
  `resource_channels`, `agent_visual_fields`).
* `delta`: `agents.upsert` (new or changed agents, same columns), `agents.removed` (ids),
  `terrain` / `resources` as `null` (unchanged), `{cells, values}` (flat indices into the
  row-major array) or `{full}` when more than 25% of cells changed.
* `events`: the tick's SimulationEvent columns (`tick, event_type, agent_id, target_id, row,
  col, payload` with payload as a JSON string) and BirthEvent columns. Movement is not repeated
  here (deltas carry positions); interventions appear as `intervention_applied`.
* `status`: run state, tick, tick rate, population, branch, error, on every state change.

Numeric arrays are `{"dtype", "shape", "b64"}`: little-endian row-major bytes, base64. The TS
helper `unpackArray` turns them into typed arrays without parsing number lists.

**Sequencing and resync.** `seq` increases by one per published message of a world. A client
applies a keyframe, then messages in order; a gap means it must resync. On reconnect it passes
`?last_seq=<last applied seq>`: if every later message is still in the bounded ring buffer
(`GODSPEED_STREAM_RING`, default 1024 messages) the server replays them, otherwise it sends a
fresh keyframe whose `seq` equals the latest published seq. A client can also send
`{"type": "resync"}` at any time to get a keyframe. Restores and forks publish a keyframe in
sequence, so every client re-bases automatically.

**Backpressure.** Messages are encoded once per world on the worker thread and appended to each
client's bounded deque (`GODSPEED_CLIENT_QUEUE`, default 64 messages); a socket that cannot keep
up never blocks the tick. When a deque is full it is replaced by one fresh keyframe
(drop-to-keyframe). The cost of a slow client to the simulation is at most one cached keyframe
encode per tick. `GET /worlds/{id}` reports `stats.dropped_messages` and `stats.keyframes_sent`.

**Encoding choice.** JSON envelopes with base64-packed arrays; msgpack/binary framing is not
used. See "Measured performance" for the numbers behind that decision.

## Interventions

* Only interventions the adapter declares in `capabilities().interventions` are accepted; each
  declares its region rule (`required` / `optional` / `none`) and typed parameters with ranges or
  choices. Anything else is 422. The fixture adapter declares `set_terrain`, `add_resource`,
  `remove_resource`, `set_regrowth_rate`. There is no endpoint that instructs an individual agent.
* `scheduled_tick: null` applies at the next tick boundary; an explicit `scheduled_tick` applies
  at the boundary where the world tick equals it, before the step that leaves that tick. Ticks
  before the current one are rejected. Several interventions due at one boundary apply in
  submission order.
* Applied interventions are written to the `interventions` table (WorldIntervention schema,
  `scheduled_tick` = the tick it was applied at, plus `intervention_id` and `requested_tick`), as
  an `intervention_applied` SimulationEvent, and onto the branch record, so a timeline can be
  replayed exactly. Pending interventions are part of a checkpoint.

## Event store

```
<data_dir>/events/world=<world_id>/branch=<branch_id>/<table>/part-<n>.parquet
```

| table | contract | extra columns |
|---|---|---|
| `events` | SimulationEvent | `branch_id, experiment_id, data_label, mock, source` |
| `births` | BirthEvent | same |
| `interventions` | WorldIntervention | same + `intervention_id, requested_tick` |
| `snapshots` | WorldSnapshot | same (render view, resources dequantized to `resource_scale` precision) |

Contract columns come first with the exact types of `contracts/schemas.py`; every file is
written through `contracts.schemas.write_table` (so it validates) and carries Parquet key-value
metadata: `world_id, branch_id, experiment_id, seed, config_hash, sim_version, policy_version,
checkpoint_ref (parent checkpoint), data_label, mock, adapter, contract, schema_version`.

Server-originated SimulationEvent types: `branch_created`, `policy_assigned`,
`checkpoint_created`, `intervention_applied`, plus movement telemetry rows. Telemetry
granularity (`telemetry` on world create):

| field | default | meaning |
|---|---|---|
| `movement` | `aggregated` | `off`, `full` (one `move` row per agent per tick it moved), `sampled` (`position_sample` for all agents every `movement_every` ticks), `aggregated` (`movement_summary` per agent every `movement_every` ticks: path length, net displacement, ticks observed) |
| `movement_every` | 10 | window / sampling period in ticks |
| `snapshot_every` | 0 | store a WorldSnapshot row every N ticks (0 = off) |
| `flush_rows` | 50000 | rows buffered per table before a Parquet part is written |

All other event types (consumption, births, deaths, communication, interventions, checkpoints,
branching, policy assignment) are stored in full. Queries flush the branch's buffer first, so
results are read-your-writes. `include_ancestry=true` unions the parent branches' rows up to
each fork tick, giving the full history of a forked timeline.

## Checkpoints and branching

```
<data_dir>/checkpoints/<checkpoint_id>/
  simulation/        written by SimulationAdapter.save_state (fixture: state.npz, meta.json with RNG)
  policy/            written by PolicyAdapter.save_state (fixture baselines: RNG state)
  orchestrator.json  pending interventions, world config, tick rate
  manifest.json      tick, seed, config hash, world config, owners (version, per-file sha256, RNG
                     descriptor), pending interventions, versions, policy mode,
                     history_ref (event-store segments), sha256 of every file, size
```

* Checkpoints are taken at a tick boundary on the worker thread, written to `<id>.tmp` and
  renamed atomically. A running world resumes running afterwards.
* Restore verifies every file hash first (`422 checkpoint_corrupt` and no state change on
  mismatch), rebuilds the adapters from the checkpoint's world config, lets each owner load its
  own state, restores pending interventions and opens a **new branch** whose parent is the
  checkpoint. Restore-then-step is bit-identical to continuing (tested).
* Fork = restore into a new world id with an optional name, branch name, tick rate,
  `policy_mode` (`frozen` / `continued_learning`; baselines support only `frozen`) and
  interventions to schedule from the fork tick (e.g. one fork removes food, another is the
  control).
* Branch records hold parent branch, parent checkpoint, fork tick, checkpoints and every applied
  intervention. `DELETE /branches/{id}` refuses while the branch is a live world's timeline
  (`branch_live`) or has children (`branch_has_children`, unless `force=true`, which keeps the
  children and marks them `parent_deleted`). Deletion removes that branch's checkpoints and
  event partitions and leaves a tombstone in `branches/deleted/`.
* Worlds are in-memory sessions; checkpoints, branches and history survive a server restart and
  any checkpoint can be restored into a new world (`POST /worlds` then `POST .../restore`).

## Adapters

```python
class SimulationAdapter(Protocol):      # server/adapters/base.py
    def capabilities(self) -> SimCapabilities: ...
    def reset(self, seed: int) -> TickResult: ...          # initial BirthBatch at tick 0
    tick: int
    def observe(self) -> Any: ...                          # whatever the policy consumes
    def step(self, actions: Any) -> TickResult: ...        # EventBatch + BirthBatch
    def render_state(self) -> RenderState: ...
    def agent_info(self, agent_id: int) -> dict | None: ...
    def apply_intervention(self, type, region, parameters) -> AppliedIntervention: ...
    def save_state(self, directory) -> StatePart: ...
    def load_state(self, directory, part) -> None: ...

class PolicyAdapter(Protocol):
    def info(self) -> PolicyInfo: ...
    def reset(self, seed: int) -> None: ...
    def act(self, observation: Any) -> Any: ...
    def set_learning(self, enabled: bool) -> None: ...
    def save_state(self, directory) -> StatePart: ...
    def load_state(self, directory, part) -> None: ...
```

| adapter | status |
|---|---|
| `fixture` | available; NumPy, deterministic under seed, SYNTHETIC |
| `mock_jax` | available; Engineer 2's pure-JAX mock gridworld, one world per session under `jax.jit`, `task` = `food_collection` (default), `obstacle_navigation`, `partial_observability`, `delayed_reward`, `multi_agent`, `reproduction` (food counts scale with map area; reproduction tasks get 4x population slots); policies `random` = `agents.baselines.random_policy`, `heuristic` = `agents.baselines.heuristic_policy` (privileged); interventions `set_terrain` (floor/wall), `add_resource`, `remove_resource`; events `consume`, `emit`, `death` and births (GIVE/ATTACK outcomes are not reported by the mock); SYNTHETIC |
| `engine1` | placeholder for Engineer 1's simulation; contract in `server/adapters/engine1.py`; returns `adapter_unavailable` |
| trained policies (`policy: "checkpoint:<name>"`) | available when `learning/` is importable and the named checkpoint exists: `server/adapters/policy_checkpoint.py` restores an Exp 1 Orbax checkpoint, runs the recurrent policy frozen (deterministic argmax) in the world's worker thread, and reports `kind: "trained"`, `is_baseline: false`, its version and metadata in `/worlds/{id}`, `/capabilities` and the branch metadata. Registry: `configs/game/policies.yaml`; root: `GODSPEED_POLICY_CHECKPOINTS`. See [integration.md](integration.md) |

### Connecting the real simulation (Engineer 1)

1. Implement `SimulationAdapter` in a module you own; declare `mock=False`,
   `data_label="REAL"`, `observation_format="contract-0.1.0"` and only the interventions you
   support, with parameter specs.
2. `observe()` returns a `contracts.Observation` batch plus the slot -> agent id mapping;
   `step()` consumes `contracts.AgentAction` and returns events with agent ids (not slots).
3. `save_state` / `load_state` must make restore-then-step bit-identical to continuing; include
   all RNG state.
4. Register it in `server/adapters/__init__.py:create_simulation`. The orchestration tests in
   `tests/server` (lifecycle, determinism, checkpoint round trip) can then run against it.

## Analytics delegation

`GET /worlds/{id}/<kind>` (kind = `analytics`, `genealogy`, `communications`, `communities`,
`technologies`) flushes the timeline and calls, in a worker thread,

```python
emergence.api.analyze(kind: str, source: dict) -> dict
# source = {data_dir, world_id, branch_id, data_label, mock,
#           segments: [{world_id, branch_id, max_tick}],     # ancestry when requested
#           tables: {events|births|interventions|snapshots: [parquet paths]}}
```

Missing module or function, `NotImplementedError`, or a result with `status: "unavailable"`
produces `status: "unavailable"`; exceptions produce `status: "error"`. The server adds
`mock`/`data_label` and never fabricates results.

## Measured performance

All numbers were measured on this project's 4 vCPU / 16 GB cloud VM with the SYNTHETIC fixture
adapter unless stated, by the scripts in [benchmarks/server/](../../benchmarks/server/README.md)
(commands, full tables and raw JSON there). They say how the server performs, not how the
simulation behaves, and are not representative of other hardware.

| measurement | result |
|---|---|
| tick rate, map 64/pop 64, fixture | 845 ticks/s with no client, 686 with 1 WS client, 411 with 10 uncompressed clients; tick rate is set by `tick_rate_hz` and independent of clients |
| slow client (200 ms/message) | tick rate unchanged within noise; the slow client gets ~5 msg/s at keyframes, its queue is dropped and replaced by a keyframe |
| keyframe (map 64/pop 64, 128 agents) | 17.8 KB; map 128/pop 256: 54.7 KB; map 256/pop 1024: ~187 KB |
| stream bandwidth, 1 client | 16.4 KB/tick (64/64), 60.7 KB/tick (128/256), 240 KB/tick (256/1024 early phase) = 1.3 / 4.9 / 19.2 Mbit/s at 10 ticks/s |
| encodings, same payloads | JSON+base64 (shipped) 240 KB/tick; msgpack with raw bytes 186 (-22%); plain JSON number lists 427 (+78%, 2.9x slower to encode); zlib-6 or a context-takeover deflate stream 94 (-61%) |
| event store | 858k fixture rows/s including the Parquet flush (5.0 bytes/row, snappy); DuckDB over 1M rows in 20 files: 53 ms for `event_type` + 10% tick range (count + page) |
| checkpoint / restore / fork | 5.6-8.7 / 6.5-9.6 / 5.9-10.5 ms through HTTP (50 KB-701 KB) for map 64-256; restored and forked keyframes are array-identical to the checkpoint's |
| mock_jax adapter | 662 ticks/s at 16x16/pop 8, 534 at 64x64/pop 64 (random), 185 with the heuristic baseline, 20 at 128x128/256 slots; first init of a new env config includes XLA compilation (~0.6-1.0 s) |
| trained-policy adapter (frozen Exp 1 GRU) | 128 slots: 157.8 ticks/s random vs 81.8 trained through HTTP (map 128), 161.5 vs 117.7 in-process (map 64); 1024 slots: 0.80 vs 0.53 ticks/s in-process, ~5 GB RSS each (the HTTP path exceeds this box's memory cap at that size); checkpoint 12-17 ms / 173 KB at 128 slots. The policy runs one batched call per tick in the worker thread, never on the event loop |

Findings that shaped the implementation:

* **Framing stays JSON + base64 typed arrays.** Raw msgpack saves ~22% of bytes but compression
  saves 61%, so the wire format is not the lever; compressing in the transport (or clamping
  browser tick rates) is.
* **permessage-deflate belongs off the event loop.** In the benchmark, 10 WebSocket clients with
  per-message deflate at maximum tick rate push `GET /worlds/{id}` p95 into seconds (the same
  clients uncompressed stay at ~5 ms). The server compresses on the uvicorn event loop because
  the stdlib websocket transport has no off-loop compression; deploy behind a proxy that
  negotiates compression, or keep browser tick rates bounded.
* **Drop-to-keyframe now encodes at most one keyframe per tick.** The keyframe payload is cached
  per render tick and the envelope is composed around it, so an overflow costs one cached
  keyframe encode at most, and the keyframe carries a current `seq` (before this, `seq` advanced
  twice per tick and each overflow re-encoded the whole keyframe, which showed up as HTTP p95
  spikes while a slow client was attached).
* **Backpressure counters are cumulative** (`stats.dropped_messages`, `stats.keyframes_sent`):
  they count every message dropped and every keyframe sent since the world started, not only for
  currently connected clients.
* **Small maps resend the resource grid.** Below roughly 128x128 the 25% change threshold in the
  delta encoder is crossed every tick early in a world, so deltas carry the whole quantised
  resource grid. Documented, not fixed: it is cheap at those sizes and avoids per-cell noise.

## Known limitations

* Only mock adapters run today (fixture, mock_jax); `engine1` is a slot. Trained policies are
  frozen inference only: nothing learns in the server, and a checkpoint's world shape must
  match the checkpoint when its sharing mode is not `shared`.
* mock_jax is dispatch-bound on CPU (one unbatched jitted step plus a host transfer per tick);
  see the benchmarks for its tick rate. Fixed-geometry mock tasks (cue_memory,
  information_sharing, slot_reuse_fixture) are not exposed.
* Sessions are in-memory: a server restart stops running worlds (their checkpoints, branches and
  history persist).
* One worker thread per world shares the GIL with the event loop and other worlds; adapters that
  release the GIL (NumPy, JAX) scale better. A process-per-world mode is not implemented.
* The analytics endpoints return `unavailable` until `emergence.api.analyze` lands.
