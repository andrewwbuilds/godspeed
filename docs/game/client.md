# GODSEED client

Browser client for observing GODSEED worlds: world view with procedural terrain and agents,
agent/object/region inspector, event feed, timeline scrubber skeleton, and stub screens for
the later analytics views. Lives in `client/`.

## Commands

```bash
cd client
pnpm install
pnpm dev                       # http://127.0.0.1:5173  (SYNTHETIC fixture by default)
pnpm typecheck                 # tsc --noEmit, strict
pnpm test                      # vitest: state, interpolation, culling, LOD, decoding, reconnect
pnpm exec playwright install chromium
pnpm e2e                       # playwright: builds, serves with vite preview, runs e2e/
pnpm build                     # typecheck + production build to dist/
node ../benchmarks/client/run_render_bench.mjs   # rendering benchmark (see docs/game/client_benchmarks.md)
```

URL parameters:

| param | default | meaning |
|---|---|---|
| `source` | `synthetic` | `synthetic` (local fixture in a Web Worker) or `ws` (server stream) |
| `url` | `ws://127.0.0.1:8000/worlds/0/stream` | server stream URL when `source=ws` |
| `seed`, `map`, `agents` | 7, 128, 600 | synthetic fixture: seed, map side (cells), target population |
| `speed`, `paused` | 1, off | synthetic fixture start state |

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

- `client/src/**/*.test.ts` (Vitest, 48 tests): IdIndex, TickBuffer ordering/eviction/memory
  budget/reset, interpolation (lerp, snap, fade, non-mutation), playback clock, event log,
  genealogy, WorldModel ingest + inspector detail + region census, camera round-trips and
  zoom-at-cursor in both projections, texture matrix vs camera, culling and picking, LOD
  thresholds and hysteresis, lineage palette distinctness, terrain painter determinism,
  synthetic determinism and invariants, envelope decoding (keyframes, deltas, grid deltas,
  events, status, malformed input), WebSocket gap/resync/reconnect/backoff and REST controls.
- `client/e2e/*.spec.ts` (Playwright, 19 tests, Chromium + SwiftShader): rendering smoke with
  pixel statistics, pause/step/speed wiring, agent selection and inspector fields, region
  selection, feed links, wheel/drag/keyboard camera, follow, isometric, overlay toggles and
  forced LOD, scrubber review mode, stub screens ("No data yet", no percentages), a mock
  server for streaming + gap resync + reconnection with `last_seq`, 10k agents on a 256 map
  with LOD transitions, axe-core (no serious/critical violations) on the world and a stub
  screen, keyboard reachability, and responsive layout at 390, 1024 and 1920 px.

Test files live under `client/` rather than `tests/client/` because Vite and Playwright resolve
`vitest` and `@playwright/test` from the importing file's directory; the client's
`node_modules` is in `client/`.

## Known limitations

- Software-rendered Chromium on a CPU-only VM caps frame rate well below 60 FPS even for small
  populations; see `client_benchmarks.md`. No representative-GPU measurement has been made.
- The timeline scrubs only the client's in-memory tick buffer (memory-budgeted, 8–512 frames);
  checkpoints, branches and server-side replay are not wired yet.
- Lineage in the synthetic fixture is supplied by the fixture; from a server it comes from the
  `lineage_id` visual field when present, otherwise it is unknown (genealogy still works from
  observed births).
- Objects from the server are drawn from the first two columns of `objects` as (row, col); the
  fixture adapter currently sends none.
- The inspector's histories cover only what this client has seen since it connected (bounded
  ring of 20,000 events). Full history belongs to the server event store.
