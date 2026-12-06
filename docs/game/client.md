# GODSEED client

Browser client for observing GODSEED worlds: world view with procedural terrain and agents,
agent/object/region inspector, event feed, timeline scrubber, a server session flow
(create → initialise → start → stream), and six analytics screens — civilization dashboard,
genealogy, communication, technology, timeline/branches and research laboratory — that read
the server's analytics endpoints. Lives in `client/`.

## Commands

```bash
cd client
pnpm install
pnpm dev                       # http://127.0.0.1:5173  (SYNTHETIC fixture by default)
pnpm typecheck                 # tsc --noEmit, strict
pnpm test                      # vitest: state, interpolation, culling, LOD, decoding, reconnect
pnpm exec playwright install chromium
pnpm e2e                       # playwright: builds, serves with vite preview, runs e2e/
GODSPEED_API=http://127.0.0.1:8000 pnpm dev   # dev proxy to a local FastAPI server
pnpm build                     # typecheck + production build to dist/
node ../benchmarks/client/run_render_bench.mjs   # rendering benchmark (see docs/game/client_benchmarks.md)
```

URL parameters:

| param | default | meaning |
|---|---|---|
| *(none)* | — | opens the connection screen (adapter, task, size, seed, policy) |
| `world` | — | attach to that server world id through the dev/preview proxy |
| `api` | same origin | server base URL for REST + WS, e.g. `?api=http://127.0.0.1:8000` |
| `source` | — | `synthetic` (local fixture in a Web Worker) or `ws` (server stream) |
| `url` | — | explicit stream URL when `source=ws` |
| `seed`, `map`, `agents` | 7, 128, 600 | synthetic fixture: seed, map side (cells), target population |
| `speed`, `paused` | 1, off | synthetic fixture start state |

`vite dev` and `vite preview` proxy `/worlds`, `/adapters`, `/branches`, `/experiments`,
`/checkpoints` and `/health` (including the WebSocket stream) to `GODSPEED_API` (default
`http://127.0.0.1:8000`), so the default same-origin mode needs no CORS. `?api=` overrides the
base for a server on another origin; the server already allows the Vite origins through CORS.

Example: `http://127.0.0.1:5173/?agents=10000&map=256&seed=11`,
`http://127.0.0.1:5173/?source=ws&url=ws://127.0.0.1:8000/worlds/1/stream`.

Keyboard: `Space` pause/resume, `.` step, `F` follow selected, `L` isolate lineage, `I`
isometric, `0` fit, `+`/`-` zoom, arrows/WASD pan, `Esc` clear selection. Mouse: drag to pan,
wheel to zoom at the cursor, click to select, shift-drag to select a region.

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    S[SyntheticSource\nWeb Worker, seeded fixture]
    W[WebSocketSource\nseq tracking, resync, backoff\nREST controls]
  end
  S -- SourceMessage --> M
  W -- SourceMessage --> M
  M[WorldModel\nTickBuffer of frozen frames\nEventLog, Genealogy, resources]
  M -- throttled ≤7 Hz --> Z[Zustand UI store]
  Z --> R[React panels\nHUD, Inspector, Feed, Timeline]
  M -- read-only --> P[WorldRenderer\nPixi ticker loop]
  Z -- getState per frame --> P
  P --> I[interpolate prev→next\ninto RenderState]
```

- **React is for panels, Pixi for the world.** `WorldRenderer` owns its loop (Pixi ticker,
  requestAnimationFrame). It reads UI state with `useUi.getState()` each frame without
  subscribing, so a frame never triggers a React render. The model notifies the store at most
  every 150 ms.
- **Authoritative data is immutable.** Every `AgentFrame` is `Object.freeze`d and typed with
  read-only array views; `TickBuffer.push` rejects unfrozen frames. Interpolation reads two
  frames and writes into a separate `RenderState`; a unit test checksums frames before and
  after interpolating. Deltas from the server are merged into a *new* frame, never in place.
- **Tick rate is independent of frame rate.** `PlaybackClock` renders one tick behind and maps
  wall time since the newest frame's arrival to an interpolation alpha, smoothing the observed
  arrival interval. Paused + step animates the single step over ~160 ms.
- **Rendering.** Terrain is a single sprite of a pre-painted texture (affine-transformed for
  top-down or isometric). Vegetation, resource-density and agent-density layers are 1 texel
  per cell with linear filtering. Agents, trails, effects and objects are `ParticleContainer`s
  (one draw call each) refilled from pooled particles each frame with only the culled,
  visible set.
- **Culling** projects every agent to screen space in one linear pass and keeps those inside
  the viewport plus a margin (50k agents: well under a millisecond in V8; no spatial index to
  maintain for moving agents).
- **LOD** (`render/lod.ts`): `detail` (glow bodies, trails, effects) when zoom ≥ 7 px/cell and
  ≤ 5,000 visible; `density` heatmap when ≥ 80,000 visible, or zoom < 4 px/cell with ≥ 20,000
  visible; otherwise `dots`. 12 % hysteresis prevents flicker. The layers panel can force a
  level.
- **Inspector** shows only observable fields: persistent id, age, lineage, parent / children /
  descendant count (from observed BirthEvents only; "birth not observed" when unknown),
  position, energy, hydration, health, inventory, recent actions (from the tick buffer),
  communication and interaction history (from observed events). Fields a source does not
  provide read "not reported". No policy parameters or training internals are reachable.

## Session flow

The connection screen is the entry point when no `world`/`source`/`url` parameter is present.

1. `GET /adapters` fills the adapter picker (only adapters the server reports `available` can be
   selected; unavailable ones are disabled and show the server's reason) and
   `GET /capabilities` per adapter. The task picker lists exactly the tasks the capabilities
   advertise — with the current server that is the single default mock task named in its
   `notes`; an adapter that advertises none shows "(adapter default)". Policies are limited to
   the baselines the server accepts (`random`, `heuristic`).
2. **Create, initialise and start** runs `POST /worlds` → `POST /worlds/{id}/init` →
   `POST /worlds/{id}/start`, then opens `WS /worlds/{id}/stream`. The phase is shown in the
   button while each call runs.
3. Failures surface as sentences: a `409` explains that the world is not in a state that allows
   the call, a `422` quotes the server's field message, a network failure says the server is
   unreachable — always with the HTTP status. The same applies to live controls: a rejected
   pause/step/speed becomes a dismissible banner over the world view.
4. `GET /worlds` lists existing worlds with state, tick, population, seed and branch; **Attach**
   connects to one without creating anything.
5. The local in-browser synthetic fixture stays available as a button (and via
   `?source=synthetic`) for renderer work without a server.

`/worlds/{id}` metadata feeds the persistent provenance strip: data label (REAL vs
SYNTHETIC/MOCK), adapter, branch, seed, world id, policy and live stream state.

## Analytics screens

Every screen reads the server; none computes a statistic locally. The panels and the exact
payload fields they use are listed in [client_analytics.md](client_analytics.md).

| screen | endpoints | headline |
|---|---|---|
| Civilization | `analytics`, `genealogy`, `communities` | population/resource trends (observed from the stream), lineage distribution, behavioural diversity, candidate communities, validated discoveries, civilization index |
| Genealogy | `genealogy`, `history/births`, `branches` | lineage lifespans, agent pedigree, lineage table; filters by lineage, agent, generation and branch |
| Communication | `communications` | symbol frequencies + entropy, MI vs each null, sender→receiver graph, response latency, temporal findings, candidate-protocol status |
| Technology | `technologies` | canonical assembly designs, recurrence, persistence, duplicates; functional benefit only when a with/without comparison exists |
| Timeline | `events`, `checkpoints`, `branches`, `analytics?branch_id=` | event browser, checkpoint creation, branch tree, per-branch composite comparison |
| Laboratory | `experiments`, `export` | experiment creation (arms × seeds), experiment list, CSV/JSON/Parquet metric export |

Screens fetch on mount, on branch change and on a 20 s poll, and expose a **Recompute** button.
Each domain has four honest states: loading, error (server message + retry), `unavailable`
(the server's own reason, never a zero or an empty table) and ok. A screen opened from the
local fixture says so and offers the connection screen instead of inventing data.

## Honesty UI

- **Evidence badges** reproduce the analytics payload's `evidence_level` verbatim
  (`observed_event`, `statistical_pattern`, `experimentally_validated`, `speculative`) with the
  finding's `n` independent units when the payload supplies a test. Descriptive aggregates with
  no test carry a neutral `descriptive` chip instead, never an evidence level they did not earn.
- **Unavailable** is a first-class rendering: the reason from the payload is shown in place of
  every missing metric. Nothing is shown as 0 for missing data.
- **Civilization index** shows the composite value, coverage, every dimension's value/CI/source
  or its unavailable reason, the full weight table, and the payload's own label ("gameplay
  index, not a scientific definition"). Missing dimensions are struck through, not counted.
- **Validated discoveries** only counts findings whose payload says `experimentally_validated`;
  when there are none the panel says so and lists how many findings sit at lower levels.
- **Provenance strip** is on every screen: REAL/SYNTHETIC/MOCK, adapter, branch, seed, world and
  stream state; the world view carries the same information in its data-label banner.

## Charts

[uPlot](https://github.com/leeoniya/uPlot) (~48 kB minified, canvas, first-party TypeScript
types) is the single charting library. Against the alternatives for this screen set — Recharts
and Chart.js (SVG or canvas with a React/DOM layer per point), D3 (unbounded flexibility but no
ready performant time-series component), and hand-rolled canvas — uPlot gives the best
points-per-millisecond and flat memory for the population/resource trends and keeps the bundle
small enough that the world renderer's load time is unaffected. Small bespoke graphics (the MI
vs-null dot plot, lineage lifespans, branch tree) are plain SVG because they are a handful of
shapes, not series.

## Data sources

### Synthetic fixture (`source=synthetic`)

`client/src/data/synthetic/` is a hand-written, seeded stand-in that produces contract-shaped
data so the client can be built before real data exists: fBm terrain and biomes, plant
biomass that regrows and is grazed, agents that forage, drink, wander, emit random symbols,
randomly give or attack, reproduce and die, in founder lineages. **Its behaviours are scripted
noise, not results.** Every message is labelled `data_label = SYNTHETIC`, `mock = true`, and the
UI shows the SYNTHETIC / MOCK SESSION tag. Deterministic per seed (unit-tested).

### Server stream (`source=ws`)

Written against the Engineer 3 server's stream as of `eng3/server` 231fa9e
(`server/streaming.py`, `server/models.py`):

- Envelope `{schema_version, world_id, branch_id, seq, tick, server_time, kind, mock,
  data_label, payload}`; `kind` = `snapshot | delta | events | status`.
- Packed arrays `{dtype, shape, b64}` (little-endian) decoded straight into typed arrays.
- `snapshot`: `terrain [H,W] u8`, `resources [R,H,W] u8` (0..255, rendered normalised),
  `agents {ids, pos [N,2] (row,col), visual [N,F]}`, `objects [K,Fo]`, `status`.
- `delta`: `agents {upsert {ids,pos,visual}, removed}` and grid deltas (`{full}` or
  `{cells, values}` on the flattened grid) for terrain and resources.
- `events`: column-oriented SimulationEvent and BirthEvent batches.
- Visual-state layout, terrain legend and resource names come from
  `GET /worlds/{id}/capabilities` (`agent_visual_fields`, `terrain_legend`,
  `resource_channels`); without it the fixture adapter order is assumed (`energy, hydration,
  health, lineage_id, age, last_action, last_symbol`).
- **Resync:** the client tracks the last applied `seq`. It reconnects with jittered exponential
  backoff (250 ms doubling to 5 s) to `…/stream?last_seq=N`; mid-stream gaps send
  `{"type":"resync"}` and drop non-contiguous messages until a contiguous replay or a fresh
  keyframe arrives. A keyframe always resets the client's tick buffer.
- **Controls** go to REST: `POST /worlds/{id}/pause`, `/start` (resume), `/step {ticks: 1}`,
  `/speed {tick_rate_hz}` (speed multiplier × the first observed tick rate).
- `schema_version` must match major (and minor while 0.x); mismatches are dropped and counted.

The generated API client (`client/src/api/generated/`, owned by the server thread) will
replace the hand-written payload types in `client/src/data/envelope.ts`; nothing else in the
client knows the wire format.

**Cross-origin note:** the dev client (`:5173`) calling the server (`:8000`) for capabilities
and controls needs CORS on the server or a dev proxy. Without it the stream still works
(WebSockets are not subject to CORS) but controls fail and the fixture field order is assumed.

## Tests

- `client/src/**/*.test.ts` (Vitest, 59 tests): IdIndex, TickBuffer ordering/eviction/memory
  budget/reset, interpolation (lerp, snap, fade, non-mutation), playback clock, event log,
  genealogy, WorldModel ingest + inspector detail + region census, camera round-trips and
  zoom-at-cursor in both projections, texture matrix vs camera, culling and picking, LOD
  thresholds and hysteresis, lineage palette distinctness, terrain painter determinism,
  synthetic determinism and invariants, envelope decoding (keyframes, deltas, grid deltas,
  events, status, malformed input), WebSocket gap/resync/reconnect/backoff and REST controls,
  analytics envelope unwrapping (unavailable never becomes zero), API error wording, URL
  session parsing and the live series sampler.
- `client/e2e/*.spec.ts` (Playwright, 31 tests, Chromium + SwiftShader): rendering smoke with
  pixel statistics, pause/step/speed wiring, agent selection and inspector fields, region
  selection, feed links, wheel/drag/keyboard camera, follow, isometric, overlay toggles and
  forced LOD, scrubber review mode, the connection screen refusing to invent data for a local
  fixture, **create → initialise → start → stream → inspect** against a mock REST+WS server,
  **reconnection mid-session** with `last_seq` resume, analytics screens rendering captured
  MOCK payloads with evidence badges/provenance/unavailable states, a 422 lifecycle rejection
  shown as a human message, 10k agents on a 256 map with LOD transitions, axe-core, keyboard
  reachability, responsive layout at 390, 1024 and 1920 px, plus AND-32 flows: the interventions
  panel listing only advertised specs, **schedule → pending → applied with the resource mean
  moving in the rendered world**, server rejection of an unadvertised type and of a past
  `scheduled_tick`, **fork → labelled branch → independent run → two-branch comparison →
  typed-confirmation delete**, a branch-with-children delete refused without force, **replay
  scrubbing**, and **two branches side by side at the same tick and at independent ticks**.
  CI runs the full suite (`.github/workflows/eng3.yml`, ~2 min locally, 25 min job budget).

Test files live under `client/` rather than `tests/client/` because Vite and Playwright resolve
`vitest` and `@playwright/test` from the importing file's directory; the client's
`node_modules` is in `client/`.

## Interventions, branching and replay (AND-32)

Three surfaces sit on the server's authoritative endpoints; none of them invents state.

**Interventions panel** (world screen, `⚡ Intervene`): the spec list is built only from
`GET /worlds/{id}/capabilities` — an adapter that advertises three interventions gets three
rows, and nothing else is offered. Each form is generated from the server's `ParamSpecOut`
(`number`/`integer` with min/max, `enum` with choices, defaults prefilled), takes an optional
half-open region (or the shift-drag selection, or the whole world), and either the next tick
boundary or an explicit `scheduled_tick`. Submit is a `POST /worlds/{id}/interventions`; the
server validates and applies at the tick boundary, the panel polls the record list (pending →
applied with `applied_tick` and the parameters), the world-screen timeline marks pending ticks
and checkpoint ticks, and a dashed region outline marks recently applied interventions on the
world view. The environmental change itself arrives through the stream's terrain/resource deltas
(`server/streaming.py` `_grid_delta`) — the client never mutates terrain or resources itself.

**Branches screen** (`⑂ Branches`): fork from a checkpoint chosen by tick/label with a branch
name, policy mode and optional fork-time interventions (each advertised spec, parameters from
the same generator). The branch tree labels every branch with its origin checkpoint and tick,
every intervention recorded since fork (type, region, parameters, applied tick), and its policy
mode. Each branch's own world can be started/paused/stepped. The comparison reads each branch
**through its own `world_id`** — the server's segment check rejects cross-world branch reads —
and shows live population, observed living lineages (from the newest stored snapshot, read at
the adapter's `lineage_id` visual-field index), lineage shares, resource mean per cell with
stored-history sparklines, and the analytics composite plus every civilization dimension, with
`unavailable` (and the server's reason where it gives one) instead of a zero. Deletion requires
typing the branch name; a branch with children needs an explicit force checkbox and the reply's
orphaned children are reported.

**Replay screen** (`⏵⏵ Replay`): stored `WorldSnapshot` rows (`history/snapshots`, written every
`telemetry.snapshot_every` ticks) are drawn on a 2D canvas per branch, with an event histogram
scrubber, checkpoint markers and the event rows at the current tick. Two branches can be shown
at the same tick or at independent ticks. Snapshots are render views: the screen says so, never
restores from them, and a branch with no stored snapshots shows `unavailable` with that reason.

Measured on this machine (4 vCPU, 16 GB, no GPU; Chromium with SwiftShader software WebGL,
1440×900, `mock_jax` 40×40 map, 96 agents, SYNTHETIC):

| measurement | value | command |
|---|---|---|
| frame time, p50 / p95, panel closed | 36.3 ms / 41.6 ms | `client/scripts/capture_and32.mjs` |
| frame time, p50 / p95, panel open | 35.4 ms / 42.7 ms | same |
| `POST /interventions` (server-side median) | 2.34 ms | `benchmarks/client/setup_and32_world.py` |
| checkpoint create / fork (server-side median) | 9.6 ms / 56.2 ms | same |
| `GET /branches` (server-side / browser median) | 1.1 ms / 1.1 ms | same |
| `GET /history/snapshots` 300 rows (server / browser) | 74.9 ms / 87.0 ms | same |
| `GET /events` 10k rows (server / browser) | 42.2 ms / 63.5 ms | same |
| `GET /analytics` one branch (server / browser) | 107.5 ms / 106.8 ms | same |
| form fill + POST round trip seen by the UI | 258 ms | `capture_and32.mjs` |
| two-branch comparison (worlds, snapshots, analytics, genealogy) | 811 ms | `capture_and32.mjs` |

Reproduce end to end:

```bash
cd /workspace/godspeed
uvicorn server.app:app --port 8000 &                          # GODSPEED_CORS_ORIGINS must include :4173
.venv/bin/python benchmarks/client/setup_and32_world.py --out /tmp/and32.json
cd client && pnpm exec vite build && pnpm exec vite preview --port 4173 --strictPort &
node scripts/capture_and32.mjs --out /tmp/and32_ui.json --renders renders/GODS-13
```

Screenshots from that run are in `renders/GODS-13/` in the Captain drive (world view,
interventions panel, pending and applied interventions, branch tree, two-branch comparison,
replay at the same tick and at independent ticks).

Limitations specific to these screens:

- The fork UI offers `continued_learning` only when the adapter's policy reports
  `supports_learning`; every adapter today is a fixed policy, and the server answers
  `policy_mode_unsupported`, so the option is shown disabled with that reason. The branch label
  still displays whichever mode the branch actually carries.
- Replay is bounded by what the server stored: a world created without
  `telemetry.snapshot_every` has events but no snapshots, and the screen says so.
- Frame times above are software-rendered; they are not representative of GPU hardware.

## Known limitations

- Software-rendered Chromium on a CPU-only VM caps frame rate well below 60 FPS even for small
  populations; see `client_benchmarks.md`. No representative-GPU measurement has been made.
- The world-screen timeline scrubs only the client's in-memory tick buffer (memory-budgeted,
  8–512 frames) and annotates it with checkpoint and intervention ticks. Replaying across the
  whole branch uses stored render snapshots on the Replay screen; restoring a checkpoint into the
  live renderer is a server operation still not exposed as a client control.
- Population/resource trends are sampled from the stream in the browser (≤1 Hz, 2,400 points);
  they are observed series, not server-computed history. A reload starts a new series.
- `GET /adapters` does not advertise the mock adapter's full task list (only the default task in
  `capabilities.notes`), so the task picker shows the advertised default until the server adds a
  structured list. Genealogy loads at most 5,000 birth rows into the pedigree; the table and
  counts come from the analytics payload over the full store.
- Lineage in the synthetic fixture is supplied by the fixture; from a server it comes from the
  `lineage_id` visual field when present, otherwise it is unknown (genealogy still works from
  observed births).
- Objects from the server are drawn from the first two columns of `objects` as (row, col); the
  fixture adapter currently sends none.
- The inspector's histories cover only what this client has seen since it connected (bounded
  ring of 20,000 events). Full history belongs to the server event store.
