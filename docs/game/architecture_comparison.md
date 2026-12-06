# GODSEED Engineer 3: Architecture Comparison (rendering, networking, client state, backend concurrency, analytics storage, graphs)

Status: research input for the Engineer 3 implementation plan. Written 2026-12-05.
Target path: `docs/game/architecture_comparison.md`; probes under `docs/game/probes/`.

All probe data in this document is **SYNTHETIC** (seeded generators, no simulation output). Every number below comes from a probe in `docs/game/probes/` that was run on the machine described in §0.2 with the command, seed and library versions shown. Browser numbers are **SOFTWARE-RENDERED (SwiftShader through ANGLE, no GPU) and NOT REPRESENTATIVE** of player hardware; they compare relative CPU cost between approaches only. Derived numbers (for example bandwidth = frame size × tick rate) are labelled *derived*. Anything I could not verify from a page I opened or a probe I ran is marked **[unverified]**.

## 0. What decides the comparison

### 0.1 Constraints taken from the brief and the contracts

| Constraint | Source | Consequence |
|---|---|---|
| Tick rate independent of frame rate; interpolation must never alter authoritative state | ENG3_BRIEF §6 | Client keeps received ticks in buffers and draws interpolated copies. Draw state is never written back. |
| ~60 FPS on initial configs on *representative* hardware, benchmarked; graceful degradation at high density; LOD, culling, batching | ENG3_BRIEF §6, §24 | We need a renderer with instancing/batching and a benchmark harness. This machine cannot provide representative FPS. |
| Separate authoritative sim / learning / render / analytics / historical state; sequence numbers, timestamps, schema versions; reconnection + resync; compressed binary + incremental updates *when profiling shows need*; bounded queues; no expensive inference/analytics on the async HTTP loop | ENG3_BRIEF §9 | The wire format is a render projection, not the contract table. Sim and inference run outside the uvicorn event loop. |
| Append-only event storage, Parquet (or similar) + DuckDB; tags for world, branch, experiment, seeds, config hashes, versions | ENG3_BRIEF §12 | Partitioned Parquet as the system of record. |
| Eng 3 owns checkpoint/branch orchestration; Eng 1/2 serialize their own state; a render snapshot is never a checkpoint | ENG3_BRIEF §20 | The orchestrator sends commands to world processes; it never builds checkpoints from render frames. |
| Benchmarks: FPS, frame-time distribution, snapshot size, WS bandwidth, event throughput, query latency, session concurrency | ENG3_BRIEF §24 | The probes here are the first version of those benchmarks. |
| `WorldSnapshot`: `terrain list<list<int32>>` [H][W], `resources list<list<list<float32>>>` [H][W][R], `agent_ids list<int64>`, `agent_positions list<fixed_size_list<float32,2>>`, `agent_visual_states list<list<float32>>`, `object_states`, `population`, `schema_version "0.1.0"` | `contracts/README.md`, `contracts/schemas.py` on `origin/eng2/learning` | Row-per-snapshot nested lists suit Parquet storage. As a per-tick wire format they cost extra (measured in §2). |
| `data_label` is a contract column only on `TrainingMetric`; `SimulationEvent`, `BirthEvent`, `WorldSnapshot` and `WorldIntervention` carry `schema_version` but accept `data_label` only as an *extra* column (`validate_table` allows extra columns) | `contracts/schemas.py` | Correction to the task framing: not every contract table has `data_label`. The stream envelope and our Parquet writers must add `data_label` (REAL/SYNTHETIC) themselves. |
| CPU-only, 4 vCPU, 16 GB, no paid cloud; JAX inference with vmapped worlds on the learning side | CREW.md; `docs/learning/architecture_comparison.md` (fully jitted loop, vmap over worlds, scan over T) | JAX work is CPU-heavy and multithreaded. It must run in its own process(es) with capped threads so the server stays responsive. |

### 0.2 Test machine and how to reproduce

- Machine: cloud VM, `lscpu`: AMD EPYC, 4 vCPU (1 socket, 2 cores × 2 threads), 32 MiB L3; 15 GiB RAM; Ubuntu 24.04, kernel 6.1.158+; no GPU.
- Python 3.12.3 (system interpreter, used by `uv run`), uv 0.13.4, Node v24.22.3, Google Chrome 158.0.8127.107 (headless, via Playwright using the system Chrome binary).
- `chrome://gpu` under `--use-angle=swiftshader`: WebGL renderer string `ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)`. Chrome labels Canvas/WebGL "Hardware accelerated" here, but the "hardware" is the SwiftShader CPU rasterizer. WebGPU is "Software only, hardware acceleration unavailable".
- Python library versions printed by the probes: numpy 2.5.5, orjson 3.13.0, msgpack 1.2.4, pyarrow 26.0.1, zstandard 0.26.0, protobuf 7.36.2, duckdb 2.0.1, polars 2.2.0, SQLite 3.45.1, networkx 3.7, igraph 1.0.0, leidenalg 0.12.0, rustworkx 0.18.1, scikit-learn 1.9.1. JS: pixi.js 8.23.0 (CDN-pinned in the render probe), esbuild 0.28.2, @msgpack/msgpack 3.1.3, apache-arrow 21.2.0.
- Repeats: the encoding probe takes the median of 7 timings per cell and was run 3 times. Sizes were identical across runs. The timing tables report the median of the three run medians. Run-to-run spread was up to 65% for sub-millisecond cells. The storage and graph probes take the median of 3 repeats within one run. The render probe runs each configuration 3 times (fresh browser each time) and reports medians.

| Probe | Command (from repo root) |
|---|---|
| (a) encoding | `uv run --with numpy --with orjson --with msgpack --with pyarrow --with zstandard --with protobuf python docs/game/probes/encoding_probe.py --seed 0` |
| (b) render | `uv run --with playwright python docs/game/probes/render_probe/run_render_probe.py --warm 3000 --ms 5000 --repeats 3` |
| (c) storage | `uv run --with numpy --with pyarrow --with duckdb --with polars python docs/game/probes/storage_probe.py --seed 0 --rows 10000000 --out /tmp/storage_probe` |
| (d) graph | `uv run --with networkx --with igraph --with leidenalg --with rustworkx --with scikit-learn python docs/game/probes/graph_probe.py --seed 0 --mu 0.3` (and `--mu 0.5`) |
| (e) bundle size, JS decode | `cd docs/game/probes/bundle_probe && npm install --no-audit --no-fund && node measure.mjs && node decode_probe.mjs` |

None of these touch `pyproject.toml`. The bundle probe has its own throwaway `package.json` with pinned versions. Its `node_modules/` must not be committed.

## 1. Rendering

### 1.1 Options

- **PixiJS v8** (8.23.0, released 2026-11-11 per the npm registry): a 2D scene graph with WebGL/WebGL2 (the default), WebGPU and Canvas 2D renderers. v8 rewrote `ParticleContainer` around lightweight `Particle` objects with per-property static/dynamic GPU uploads, added render groups (container transforms applied on the GPU), and has a `Culler`.
- **Raw WebGPU**: a custom instanced renderer, with compute shaders for field overlays (diffusion, density, communication heatmaps).
- **Thin WebGL** with **regl** ("functional WebGL") or **twgl** ("make using the WebGL API less verbose"): a custom instanced renderer without a scene graph.
- **Canvas 2D**: `drawImage` per agent over a pre-rendered terrain canvas.
- **deck.gl** 9.4.2: data-visualization layers (`ScatterplotLayer`, `BitmapLayer`), WebGL with expanding WebGPU support.

### 1.2 Platform facts (December 2026)

- **WebGPU availability** (gpuweb Implementation Status wiki): Chrome/Edge ship it on Mac, Windows and ChromeOS since 113 and on Android 12+ since 121. **Linux** ships only on Intel Gen12+ (144) and NVIDIA on Wayland (147); other Linux GPUs need `--enable-unsafe-webgpu` plus Vulkan flags. **Firefox** ships it on Windows since 141 and on Apple-silicon macOS since 145/147. Linux and Intel-Mac Firefox are Nightly-only ("Mozilla expects to ship on Linux in 2026"), and Android is behind a flag. **Safari** 26 (macOS/iOS/iPadOS/visionOS) enables it by default. MDN still labels the WebGPU API "Limited availability … not Baseline". caniuse puts global support at 88.46% (86.74% full + 1.72% partial), marks Safari desktop "partial", and lists Firefox as "disabled by default" even for versions the gpuweb wiki says ship on Windows. The two sources disagree on Firefox, so treat Firefox WebGPU as platform-dependent.
- **PixiJS renderer guide**: WebGL is the default renderer. "The WebGPU renderer is feature-complete, but inconsistencies in browser implementations may cause unexpected behavior."
- **PixiJS ParticleContainer**: the v8 blog claims "1,000,000 at 60fps" for particles, which is a vendor benchmark on unspecified hardware [not reproduced]. The guide explains static vs dynamic properties (static ones upload only on `update()`) and the reduced child API (`addParticle`, no `swapChildren`/`reparentChild`).
- **@pixi/react**: v8 was "designed exclusively for React 19" with JSX `pixi*` components. The npm registry now has @pixi/react 9.0.0 (2026-11-25) with peer dependencies `react >=19.0.0` and `pixi.js ^8.2.6`. I did not review its changelog [unverified what changed in 9.0].
- **deck.gl** performance guide: basic layers such as `ScatterplotLayer` render at 60 FPS up to about 1M items on 2015 MacBook Pros, and frequent `data` updates are the expensive path. deck.gl 9.4's notes say "experimental WebGPU support" now covers all official layers, and that v9.4 is "expected to be the final release in the v9 series".
- **Canvas 2D**: MDN's optimization guide recommends pre-rendering repeated primitives to offscreen canvases (which our Canvas probe does).

### 1.3 Local evidence: render probe (SOFTWARE-RENDERED, NOT REPRESENTATIVE; SYNTHETIC)

Page `docs/game/probes/render_probe/index.html`: a 1280×720 canvas. Terrain is one 256×256 procedurally coloured texture (one texel per tile, nearest-neighbour scaled), the "terrain as a texture" approach. N agents are 6×6 dot sprites tinted by one of 16 lineage colours and bounce with sub-pixel motion. The modes are:

- `canvas`: Canvas 2D, terrain `drawImage` + one `drawImage` per agent from 16 pre-tinted dot canvases.
- `pixi-sprite`: PixiJS 8.23.0 WebGL, one `Sprite` per agent in a `Container`.
- `pixi-particle`: PixiJS 8.23.0 WebGL, one `Particle` per agent in a `ParticleContainer` with only `position` dynamic.

Every frame runs step + draw + a **forced GPU sync** (`gl.readPixels` 1×1 for WebGL, `getImageData` 1×1 for Canvas). The sync is needed because, without it, requestAnimationFrame timing under SwiftShader measures only command submission. An early unsynced WebGPU run reported a meaningless 4,087 FPS. "cost" is the synced per-frame time, i.e. the real CPU-rasterized work. "FPS" is the achieved rAF rate at Chrome's normal cadence (capped by vsync). Warm-up 3 s, measured window 5 s, 3 fresh browser launches per cell, medians reported. Flags: `--use-angle=swiftshader --enable-unsafe-swiftshader`. Default headless and `--use-gl=swiftshader` produced the same SwiftShader WebGL2 context.

| mode | renderer | N | mean FPS (rAF, vsync-capped) | p95 frame interval ms | mean cost ms | p95 cost ms | frames in 5 s window (3 runs) |
|---|---|---:|---:|---:|---:|---:|---|
| canvas | Canvas 2D | 1,000 | 11.9 | 116.7 | 84.70 | 113.30 | 60, 60, 62 |
| canvas | Canvas 2D | 5,000 | 12.6 | 83.4 | 84.22 | 78.30 | 65, 67, 66 |
| canvas | Canvas 2D | 20,000 | 3.7 | 300.1 | 270.56 | 299.00 | 19, 18, 19 |
| canvas | Canvas 2D | 50,000 | 1.4 | 733.2 | 692.96 | 730.20 | 8, 8, 8 |
| pixi-sprite | pixi 8.23.0 WebGL | 1,000 | 53.8 | 33.3 | 18.26 | 19.70 | 266, 273, 270 |
| pixi-sprite | pixi 8.23.0 WebGL | 5,000 | 40.9 | 33.4 | 24.03 | 25.50 | 167, 205, 205 |
| pixi-sprite | pixi 8.23.0 WebGL | 20,000 | 21.1 | 50.1 | 47.13 | 52.20 | 110, 106, 99 |
| pixi-sprite | pixi 8.23.0 WebGL | 50,000 | 9.4 | 116.7 | 106.19 | 113.10 | 48, 48, 47 |
| pixi-particle | pixi 8.23.0 WebGL | 1,000 | 50.6 | 33.4 | 19.42 | 21.80 | 256, 231, 254 |
| pixi-particle | pixi 8.23.0 WebGL | 5,000 | 43.3 | 33.4 | 22.49 | 24.80 | 210, 220, 217 |
| pixi-particle | pixi 8.23.0 WebGL | 20,000 | 27.6 | 50.0 | 34.90 | 38.50 | 137, 139, 139 |
| pixi-particle | pixi 8.23.0 WebGL | 50,000 | 20.7 | 50.1 | 47.80 | 53.30 | 79, 105, 104 |

WebGPU result: a WebGPU adapter appears only with `--enable-unsafe-webgpu`, and it is SwiftShader's fallback adapter (`architecture: "swiftshader"`, `isFallbackAdapter: true`). With default flags, or only the ANGLE/GL flags, `requestAdapter()` returned `null`. PixiJS 8.23.0 initialises its WebGPU renderer on that adapter, but every frame's `device.queue.onSubmittedWorkDone()` rejected with `OperationError: A valid external Instance reference no longer exists.` (all 8 WebGPU cells). **No WebGPU frame cost could be measured here.** That is a negative result about this headless environment, not about WebGPU.

What the numbers say (relative only):

1. **Batched WebGL beats Canvas 2D by 4.6–14.5× in per-frame cost** once N ≥ 1k (1k: 84.7 vs 18.3 ms; 50k: 693 vs 47.8 ms). Canvas 2D cost grows linearly with draw calls. The Canvas floor at 1k is noisy: a short smoke run with 0.5 s warm-up measured 38.8 ms, versus 84.7 ms in the full run. The likely cause is Chrome changing canvas acceleration mode around repeated `getImageData` readbacks [unverified mechanism]. The Pixi numbers were stable across both runs (18–22 ms at 1k).
2. **`ParticleContainer` halves the cost at high density** compared with one `Sprite` per agent (50k: 47.8 vs 106.2 ms; 20k: 34.9 vs 47.1 ms). At ≤5k the two are equal within noise, because the fixed cost of filling a 1280×720 frame in software (about 18 ms here) dominates.
3. Nothing here says whether 60 FPS is reachable on player hardware. A representative-hardware benchmark (a GPU laptop or desktop running the same page with `--repeats 3`) is required by brief §6 and §24 and is **not done**.

### 1.4 Design consequences for GODSEED (independent of the library)

- **Terrain as textures, not sprites.** Upload terrain/biome codes as a data texture (one texel per tile, `r8uint`/`R8` with a palette lookup in a shader), split into chunks (for example 64×64 tiles) so an intervention re-uploads only dirty chunks. Elevation, water and vegetation are extra channels. Resource-density and communication overlays are separate float/byte data textures colour-mapped in a fragment shader. Opacity and colormap are uniforms, so toggling overlays costs nothing on the CPU. A 256×256 map is 64K texels per channel; full 256×256 uploads are trivial, and chunking matters for 1024² maps and above (*derived*).
- **Agents instanced.** One particle per agent with only `position` dynamic. Tint (lineage) and texture (state glyph) are static and updated through `update()` when they change. Selection outlines, trails and communication pulses go in separate small containers drawn on top.
- **LOD.** Zoomed out, agents become 1–2 px points or are replaced by a density texture (the same path as the resource overlays), and trails and pulses are dropped. Zoomed in, show glyphs, facing and carried items.
- **Culling.** PixiJS v8 culling is opt-in (`cullable` plus `Culler`). A `ParticleContainer` is a single batch, so culling within it means filtering which slots are written each frame (cheap on the typed-array side). Terrain chunks are culled by the viewport.
- **Interpolation decoupled from the tick** (Gaffer, "Fix Your Timestep!" / "Snapshot Interpolation"): render at rAF time minus one tick interval and lerp between the two bracketing ticks from the `FrameBuffer` (§3). An agent that teleports, is born or dies snaps instead of lerping. Interpolated positions live only in the renderer.
- **Isometric option.** Isometric is a camera/projection change on the same data: a vertex transform for terrain chunks and agent positions plus depth sorting by row. Defer it until the top-down MVP is measured. It roughly doubles overdraw for tall tiles [not measured].
- **React integration.** Keep the world renderer an **imperative module outside React** (`WorldRenderer` class: owns the PixiJS `Application`, the ticker, the `FrameBuffer` reader and camera). React mounts it in one component through a ref, and the renderer reads UI choices (overlay toggles, selection) from the Zustand store with `subscribe`. Agent counts in the tens of thousands should not go through a React reconciler. @pixi/react (v8/v9, React 19-only) remains useful for small, low-churn HUD layers if wanted.

### 1.5 Evidence table

| Criterion | PixiJS v8 | Raw WebGPU | regl / twgl | Canvas 2D | deck.gl |
|---|---|---|---|---|---|
| Performance (measured, software) | 47.8 ms/frame at 50k (particles) | not measurable here (WebGPU sync failed) | not measured; same GPU path as Pixi without scene-graph overhead | 693 ms/frame at 50k | not measured; vendor: 60 FPS to ~1M points (2015 MBP) |
| Browser reach | WebGL2 everywhere; WebGPU optional | Chrome/Edge (not all Linux), Safari 26, Firefox Windows/Apple-silicon only | WebGL everywhere | everywhere | WebGL; WebGPU experimental |
| Maturity / maintenance | active (8.23.0, Nov 2026; v7→v8 had breaking changes) | standard API; we maintain everything | regl 2.1.1, twgl 7.0.5 (versions from npm; maintenance cadence not checked) | platform | active; v9.4 final v9 release |
| Bundle (min+gz, measured) | 159.2 KB | 0 (our code) | regl 40.5 KB; twgl 10.5 KB | 0 | 221.7 KB |
| Ergonomics | scene graph, text, filters, events, culling built in | everything by hand (WGSL, buffers, picking) | shaders and buffers by hand | simplest API | declarative layers, map-oriented |
| Fit with constraints | crew stack; tile/sprite/overlay needs covered | justified only for compute overlays at scale | fallback if Pixi overhead is proven | prototypes, tests and fallback only | data-viz camera/picking model, not game-like rendering |
| Testability | Playwright screenshots; renderer-agnostic logic in TS | same, but needs WebGPU in CI (not available here) | same | trivial | same |

### 1.6 Recommendation

Use **PixiJS v8 with the WebGL renderer as the default**, with WebGPU as an opt-in `preference` once it is tested on real GPUs. The world renderer is an imperative `WorldRenderer` outside React. Terrain and overlays are chunked data textures, agents go in `ParticleContainer`s, and interpolation reads from a typed-array `FrameBuffer`.

**What would change it:** (1) If a representative-hardware profile shows CPU time in Pixi's per-particle JS objects dominating at target density, write a custom instanced layer (regl/twgl or raw WebGL2) that uploads the decoded `Int16Array` positions directly as an instance buffer, hosted inside the Pixi stage or beside it. (2) If overlays need per-frame GPU computation over large fields (diffusion, kernel density of communication events at 1024² and above), add a WebGPU compute path for those overlays only, with a CPU/WebGL fallback for Firefox on Linux. (3) Choose deck.gl only if the product becomes primarily a chart/map dashboard.

**Risks:** software-rendered numbers mislead if quoted as performance (they must never be). PixiJS major-version churn. WebGPU implementation inconsistencies, which the PixiJS docs themselves warn about. CI has no GPU, so visual tests are screenshot or logic tests on SwiftShader, and FPS acceptance must come from a separate hardware run.

Sources opened (§1): https://pixijs.com/blog/pixi-v8-launches · https://pixijs.com/blog/particlecontainer-v8 · https://pixijs.com/8.x/guides/components/scene-objects/particle-container · https://pixijs.com/8.x/guides/concepts/render-groups · https://pixijs.com/8.x/guides/components/renderers · https://pixijs.download/dev/docs/scene.Culler.html · https://pixijs.com/blog/pixi-react-v8-live · https://github.com/gpuweb/gpuweb/wiki/Implementation-Status · https://caniuse.com/webgpu · https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API · https://deck.gl/docs/developer-guide/performance · https://deck.gl/docs/whats-new · https://deck.gl/docs/api-reference/layers/scatterplot-layer · https://github.com/regl-project/regl · https://twgljs.org/ · https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API/Tutorial/Optimizing_canvas · https://gafferongames.com/post/fix_your_timestep/ · https://gafferongames.com/post/snapshot_interpolation/ · npm registry (`npm view`) for pixi.js, @pixi/react, deck.gl, regl, twgl.js versions and dates.

## 2. Networking: wire format, delta encoding, compression, transport, backpressure

### 2.1 Options

- **Serialization:** JSON (stdlib `json`, `orjson`), MessagePack with numpy arrays packed as raw little-endian byte strings, Protocol Buffers (packed repeated fields), FlatBuffers, Apache Arrow IPC stream (our contracts are already pyarrow schemas).
- **Frame strategy:** a full frame every tick; or keyframe plus delta (only agents that moved or changed), with quantized positions (int16 fixed point, 1/64 cell). Keyframes go out on connect, on resync, and periodically.
- **Compression:** none; permessage-deflate (RFC 7692, negotiated per connection); application-level zstd on selected frames.
- **Transport:** WebSocket (FastAPI/Starlette on uvicorn), WebTransport (HTTP/3 over QUIC), Server-Sent Events.

### 2.2 Local evidence: encoding probe (SYNTHETIC)

Frame contents: a 256×256 map (terrain int32 built from smoothed noise in 6 classes; resources f32 with R=3, about 20% non-zero). Agent frames carry `ids` int64, `pos` f32×2 (integer grid cells, because this is a gridworld), and `vis` f32×4 (energy uniform in [0,1], lineage index of 64, last action of 10, carrying 0/1). The quantized keyframe uses ids u32, pos i16 (×64) and vis u8. The delta holds 30% of agents with slot index u32 and new pos i16. "deflate" means raw deflate at zlib level 6 with a 15-bit window, which approximates permessage-deflate cost; the exact uvicorn/websockets compressor settings are **[unverified]**. "zstd-3" means zstandard level 3. Times are Python-side encode/decode on one core. The decoder target for msgpack/Arrow is numpy arrays (zero-copy where possible). JSON decodes to lists, then `np.asarray`.

| frame | codec | bytes | enc ms | dec ms | deflate bytes | deflate ms | zstd-3 bytes | zstd ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| map keyframe | json (stdlib) | 1,873,821 | 44.654 | 63.344 | 437,694 | 36.25 | 441,645 | 6.74 |
| map keyframe | orjson | 1,269,259 | 3.286 | 24.243 | 260,746 | 22.71 | 285,074 | 4.30 |
| map keyframe | msgpack+raw | 1,048,630 | 0.084 | 0.026 | 204,328 | 17.73 | 212,215 | 2.48 |
| map keyframe | arrow ipc | 1,049,136 | 0.114 | 0.025 | 204,519 | 17.51 | 212,639 | 2.48 |
| map keyframe | protobuf packed | 851,976 | 7.447 | 0.263 | 201,816 | 16.64 | 209,412 | 2.34 |

| frame | codec | bytes | enc ms | dec ms | deflate bytes | deflate ms | zstd-3 bytes | zstd ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| agents 10k f32 | json (stdlib) | 601,328 | 12.315 | 16.459 | 184,669 | 25.85 | 192,392 | 2.54 |
| agents 10k f32 | orjson | 444,908 | 1.660 | 6.077 | 134,325 | 18.15 | 138,480 | 1.76 |
| agents 10k f32 | msgpack+raw | 320,057 | 0.024 | 0.009 | 117,603 | 24.54 | 113,742 | 1.18 |
| agents 10k f32 | arrow ipc | 320,640 | 0.064 | 0.024 | 117,886 | 24.99 | 121,922 | 1.21 |
| agents 10k f32 | protobuf packed | 268,386 | 2.147 | 0.080 | 124,728 | 20.74 | 126,997 | 0.95 |
| agents 50k f32 | json (stdlib) | 3,052,229 | 70.121 | 93.156 | 915,611 | 137.71 | 952,601 | 14.39 |
| agents 50k f32 | orjson | 2,270,118 | 8.381 | 36.969 | 667,345 | 102.04 | 695,848 | 9.98 |
| agents 50k f32 | msgpack+raw | 1,600,057 | 0.116 | 0.040 | 576,226 | 128.61 | 557,984 | 6.54 |
| agents 50k f32 | arrow ipc | 1,600,640 | 0.157 | 0.025 | 576,495 | 126.83 | 558,485 | 6.43 |
| agents 50k f32 | protobuf packed | 1,348,351 | 10.489 | 0.355 | 614,859 | 108.15 | 627,974 | 5.91 |

| frame | codec | bytes | enc ms | dec ms | deflate bytes | deflate ms | zstd-3 bytes | zstd ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| agents 50k quantized | orjson | 1,591,062 | 3.882 | 31.034 | 496,913 | 112.68 | 521,115 | 7.57 |
| agents 50k quantized | msgpack+raw | 600,058 | 0.062 | 0.017 | 352,798 | 50.96 | 422,220 | 0.64 |
| agents 50k quantized | arrow ipc | 600,640 | 0.091 | 0.026 | 353,082 | 50.47 | 422,283 | 0.93 |
| agents 50k quantized | protobuf packed | 622,960 | 11.812 | 1.920 | 417,062 | 43.30 | 430,427 | 1.91 |
| delta 10k (30% moved) | orjson | 52,569 | 0.120 | 0.845 | 19,900 | 2.25 | 18,902 | 0.19 |
| delta 10k (30% moved) | msgpack+raw | 24,037 | 0.004 | 0.003 | 12,897 | 1.27 | 15,809 | 0.03 |
| delta 10k (30% moved) | arrow ipc | 24,464 | 0.023 | 0.018 | 13,113 | 1.33 | 15,969 | 0.03 |
| delta 10k (30% moved) | protobuf packed | 20,942 | 0.366 | 0.060 | 15,050 | 0.64 | 15,269 | 0.06 |
| delta 50k (30% moved) | orjson | 276,055 | 0.569 | 4.229 | 93,913 | 17.19 | 95,225 | 1.30 |
| delta 50k (30% moved) | msgpack+raw | 120,037 | 0.009 | 0.004 | 60,224 | 12.93 | 82,625 | 0.11 |
| delta 50k (30% moved) | arrow ipc | 120,464 | 0.031 | 0.018 | 60,426 | 12.95 | 82,786 | 0.11 |
| delta 50k (30% moved) | protobuf packed | 114,915 | 1.839 | 0.350 | 76,481 | 8.98 | 81,458 | 0.36 |

| frame | codec | bytes | enc ms | dec ms | deflate bytes | deflate ms | zstd-3 bytes | zstd ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| contract row, 1k agents + map | arrow ipc (contract WorldSnapshot row) | 1,350,928 | 0.362 | 0.036 | 314,380 | 42.25 | 405,097 | 3.10 |
| contract row, 50k agents + map | arrow ipc (contract WorldSnapshot row) | 3,114,928 | 0.659 | 0.060 | 937,559 | 193.61 | 1,077,983 | 10.20 |

JS-side decode (Node 24/V8, the same JS engine as Chrome but not a browser; `bundle_probe/decode_probe.mjs`, median of 15; frame = ids i32, pos f32×2, vis f32×4):

| N | JSON.parse → typed arrays | msgpack raw bytes → typed-array views | Arrow IPC → `toArray()` |
|---:|---:|---:|---:|
| 1,000 | 0.166 ms (88,841 B) | 0.028 ms (28,022 B) | 0.469 ms (28,848 B) |
| 10,000 | 2.246 ms (898,211 B) | 0.151 ms (280,026 B) | 0.170 ms (280,848 B) |
| 50,000 | 8.397 ms (4,524,801 B) | 0.567 ms (1,400,028 B) | 0.093 ms (1,400,848 B) |

Bundle cost (min+gzip, esbuild 0.28.2, minimal import; `bundle_probe/measure.mjs`): `@msgpack/msgpack` decode 4.1 KB, `apache-arrow` tableFromIPC 49.5 KB, `protobufjs/minimal` Reader 12.5 KB, `flatbuffers` ByteBuffer 1.0 KB (plus generated code, not measured).

What the numbers say:

1. **JSON is out for per-tick agent data.** At 50k agents a JSON frame is 3.05 MB (stdlib) and takes about 70 ms to encode and 93 ms to decode in Python. In JS, `JSON.parse` plus conversion takes 8.4 ms, half a 60 FPS frame budget. Binary raw-byte formats encode the same frame in about 0.1 ms. Even `orjson` (8.4 ms encode) is about 70× slower than packing raw buffers, because every float is formatted as text.
2. **msgpack-with-raw-bytes and Arrow IPC are equivalent on size** (1,600,057 vs 1,600,640 B at 50k f32). Both encode in roughly 0.1 ms because both copy buffers. msgpack decodes faster in JS for small frames (0.028 vs 0.469 ms at 1k; Arrow pays per-message schema parsing). Arrow is faster at 50k because `toArray()` returns zero-copy views while the msgpack path copies. Either is far below frame budget. Arrow costs about 45 KB more gzipped JS.
3. **Protobuf is smaller on varint-friendly data but slow to build from Python.** Packed repeated fields are 1,348,351 B at 50k (ids and small ints shrink as varints), but encoding is about 10.5 ms because the Python API needs `.extend(list)` (no numpy buffer path). Protobuf's own overview says it is not a good fit for messages larger than a few megabytes. FlatBuffers was not measured (it needs a schema compiler step). Its value is zero-copy access to nested records, which raw typed arrays already give us for flat columns.
4. **Quantization and deltas beat general-purpose compression.** At 50k agents the f32 frame is 1.60 MB. The quantized keyframe is 600 KB (2.7× smaller, about 0.06 ms to encode). A 30%-moved delta is 120 KB (13× smaller than the f32 frame). The best zstd-3 result on the unquantized f32 frame is 558 KB, and it costs 6.5 ms.
5. **deflate is expensive on the server.** Raw deflate at level 6 on the 1.6 MB frame takes about 127–129 ms of one core, for a 2.8× reduction. zstd-3 gives a similar ratio in about 6.5 ms. On a 4-vCPU box, compressing every frame per client with deflate-6 at 10 ticks/s would use more than a full core (*derived*). On the 120 KB delta, deflate still costs 12.9 ms to save 60 KB.
6. **The contract `WorldSnapshot` row is a poor wire format.** With 1k agents plus the map it is 1,350,928 B, against 1,048,630 + 32,051 B for the same content as flat msgpack buffers. The nested-list offsets cost about 25%, and it compresses worse (deflate 314 KB vs about 217 KB). It is fine as a stored/exported table, not as the per-tick stream.

*Derived bandwidth* (measured size × tick rate, 10 ticks/s): 10k agents f32 ≈ 3.2 MB/s; quantized keyframes ≈ 1.2 MB/s; 30% deltas ≈ 240 KB/s. At 50k: 16 MB/s, 6 MB/s and 1.2 MB/s. On localhost all of these fit. Over a home uplink only the delta path is comfortable.

### 2.3 Transport status (December 2026, from pages opened)

- **WebSocket**: universally available. FastAPI/Starlette expose `send_bytes`/`receive_bytes` on an ASGI WebSocket. uvicorn has `--ws-max-size`, `--ws-max-queue` (incoming queue length), `--ws-ping-interval/--ws-ping-timeout` and `--ws-per-message-deflate`. The `websockets` library enables compression by default in `connect()`/`serve()`, and its docs explain the memory/CPU trade-off (window bits 9–15, memLevel). Its "Memory and buffers" guide warns that persistently full buffers only add latency (bufferbloat).
- **Browser backpressure**: the classic `WebSocket` API cannot apply backpressure to received messages (Chrome's WebSocketStream article). `WebSocketStream` fixes this with streams. In this Chrome 158, `WebSocketStream` and `WebTransport` both exist (render-probe capability check). Cross-browser `WebSocketStream` support is **[unverified]**.
- **WebTransport**: caniuse shows Chrome 97+, Firefox 114+, Safari 26.4+ (and iOS 26.4+). MDN marks it "Baseline 2026 Newly available", and caniuse says it works across the latest major browsers since March 2026. WebKit's Safari 26.4 feature post lists WebTransport. It requires a secure context and HTTP/3. **Python server side:** aioquic 1.9.2 (released 2026-11-24, BSD) lists "WebTransport (experimental)". Hypercorn 0.18.0 serves HTTP/3 through an optional `h3` extra (aioquic). uvicorn's settings page lists no HTTP/3 option. A Starlette/uvicorn maintainer's aioquic discussion (#626) shows WebTransport-in-ASGI semantics are still being worked out. Local TLS certificates would also be needed for development.
- **SSE**: text-only (`text/event-stream`), so binary frames need base64 (+33%, *derived*). MDN documents a 6-connections-per-browser-per-domain limit over HTTP/1.1, which side-by-side branch views would hit.
- **zstd in the browser**: MDN's `DecompressionStream` page lists a `"zstd"` format, and caniuse has a zstd content-encoding entry. In this Chrome 158 build `new DecompressionStream("zstd")` threw (capability check), so client-side zstd would need a WASM decoder (size not measured).

### 2.4 Evidence table

| Criterion | JSON (orjson) | msgpack + raw buffers | Arrow IPC | Protobuf | FlatBuffers |
|---|---|---|---|---|---|
| Performance (measured, 50k f32) | 2.27 MB; 8.4 ms enc / 37 ms dec (Py); JS 8.4 ms | 1.60 MB; 0.12 / 0.04 ms (Py); JS 0.57 ms | 1.60 MB; 0.16 / 0.03 ms; JS 0.09 ms | 1.35 MB; 10.5 / 0.36 ms (Py) | not measured |
| Maturity | universal | stable spec; official JS lib | Apache project; pyarrow is already a dependency | very mature | mature |
| Bundle (gz) | 0 | 4.1 KB | 49.5 KB | 12.5 KB + generated code | 1.0 KB + generated code |
| Ergonomics | trivial | small hand-written envelope; dtype/shape per field | self-describing columns; schema per message | `.proto` + codegen in two languages | `.fbs` + codegen; builder API is verbose |
| Fit with contracts | matches REST/OpenAPI | maps 1:1 onto numpy/typed arrays | same type system as `contracts/schemas.py` | parallel schema to maintain | parallel schema to maintain |
| Testability | easy | easy (golden byte fixtures) | easy (schema validation) | codegen in CI | codegen in CI |

### 2.5 Recommendation

1. **Control plane: JSON over REST** (FastAPI + Pydantic v2 → OpenAPI → generated TS client), as the brief asks.
2. **Live stream: one WebSocket per client per world, binary frames, a small msgpack envelope with raw little-endian typed-array payloads.** Envelope fields: `schema_version`, `data_label` (REAL|SYNTHETIC), `world_id`, `branch_id`, `tick`, `seq`, `server_time`, `kind` (keyframe | delta | events | status), `baseline_tick` for deltas, and named buffers with dtype/shape. Arrays are 4-byte aligned so the client can view them as `Int16Array`/`Float32Array`.
3. **Keyframe + delta with quantization.** A keyframe holds the agent table (slot→agent_id map, i16 positions at 1/64 cell, u8/u16 visual codes), sent on connect, on resync and every K ticks (start with K = 50). Deltas are encoded against the client's last *acknowledged* baseline, as in Gaffer's snapshot-compression scheme (the sender must only use baselines the receiver has). Terrain and resources go as a separate map keyframe, with dirty-tile patches after interventions. Terrain should be u8 on the wire (852,022 B vs 1,048,630 B per map keyframe, measured).
4. **No permessage-deflate by default** (disable it explicitly in uvicorn). Deltas plus quantization give 13× at 50k agents for under 0.1 ms; deflate-6 gives 2.8× for about 128 ms. Turn on compression only for remote viewers, after profiling, and prefer zstd at a low level on keyframes with a WASM decoder.
5. **Arrow IPC for bulk tabular endpoints**: events pages, snapshot export, analytics results, and genealogy/community tables. DuckDB and Polars produce Arrow natively, and the JS reader gives zero-copy columns.
6. **Sequence numbers and resync.** `seq` increases per connection; `tick` is authoritative. A client that sees a gap, a `baseline_tick` it does not hold, or a schema version it cannot read sends `resync`. The server replies with a keyframe.
7. **Backpressure.** Per client, keep a bounded queue of size 1–2 that holds only the newest outgoing frame ("latest wins"). A dropped delta forces the next frame to be a keyframe or a delta against an acked baseline. A send that exceeds a timeout marks the client "slow" and reduces its rate. The sim never awaits a client.

### 2.6 What would change it

- If a WebSocket stream measurably fails a latency or jitter target on remote links (head-of-line blocking), move to WebTransport datagrams for deltas. The trigger is a measured problem, not WebTransport's availability; the Python WebTransport path is still experimental.
- If Engineer 1 publishes render frames already as Arrow record batches, use Arrow end-to-end for the stream too: equal size, faster JS decode at large N, at a cost of +45 KB bundle.
- If remote viewing becomes primary, revisit compression and measure zstd-wasm decode cost.

### 2.7 Risks

The custom envelope needs golden-fixture tests in both Python and TS. Delta baselines need careful acking, or clients will desync. The contract `WorldSnapshot` and the wire frame can drift apart, so the projection must be tested against `contracts.validate_table` on the source side. Quantization at 1/64 cell must stay a rendering-only transformation; analytics read the authoritative Parquet, never the stream.

Sources opened (§2): https://protobuf.dev/overview/ · https://flatbuffers.dev/ · https://msgpack.org/index.html · https://github.com/msgpack/msgpack-javascript · https://arrow.apache.org/docs/js/ · https://arrow.apache.org/docs/format/Columnar.html · https://gafferongames.com/post/snapshot_compression/ · https://gafferongames.com/post/snapshot_interpolation/ · https://datatracker.ietf.org/doc/html/rfc7692 · https://websockets.readthedocs.io/en/stable/topics/compression.html · https://websockets.readthedocs.io/en/stable/topics/memory.html · https://www.uvicorn.org/settings/ · https://www.starlette.io/websockets/ · https://fastapi.tiangolo.com/advanced/websockets/ · https://developer.chrome.com/docs/capabilities/web-apis/websocketstream · https://caniuse.com/webtransport · https://developer.mozilla.org/en-US/docs/Web/API/WebTransport_API · https://webkit.org/blog/17862/webkit-features-for-safari-26-4/ · https://pypi.org/project/aioquic/ · https://github.com/aiortc/aioquic · https://github.com/aiortc/aioquic/discussions/626 · https://pypi.org/project/Hypercorn/ · https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events · https://developer.mozilla.org/en-US/docs/Web/API/DecompressionStream/DecompressionStream · https://caniuse.com/zstd · npm registry metadata via `npm view` (registry.npmjs.org) for JS package versions.

## 3. Client state: Zustand vs Redux Toolkit vs signals, and where per-tick data lives

### 3.1 The split that matters more than the library

The client has two kinds of state. They differ by several orders of magnitude in update rate:

- **Render state**: positions, visual codes and overlay fields for up to tens of thousands of agents, arriving at the tick rate and interpolated at the display rate. At 50k agents a quantized keyframe is 600 KB (measured, §2.2). Putting that into any reactive store means immutable copies or per-field diffing at 60 Hz, and React reconciliation on every change.
- **UI state**: selection, camera mode, overlay toggles, panel layout, run state (paused/running/speed), connection status, inspector data, filter settings. It changes at human rate, plus a few throttled telemetry values (population, tick, FPS).

**Recommendation for render state (library-independent):** a plain TypeScript `FrameBuffer` module outside React. It is a ring buffer of the last K decoded frames as typed arrays (`Int32Array` slot→agent id, `Int16Array` positions, `Uint8Array` visual codes), indexed by tick. The renderer reads it inside its own `requestAnimationFrame` loop and computes `alpha = (renderTime − t0)/(t1 − t0)` with a render delay of about one tick interval. This is the interpolation-buffer approach from Gaffer's "Snapshot Interpolation" and the fixed-step/accumulator pattern from "Fix Your Timestep!". Interpolated positions go only into renderer-owned buffers and are never written back. React never sees per-tick arrays. React components that need live numbers subscribe to a throttled summary (4–10 Hz) through the store or `useSyncExternalStore`, which React documents for exactly this "subscribe to an external store" case.

### 3.2 Options and evidence

| Criterion | Zustand 5.1.0 | Redux Toolkit 2.16.0 | Preact signals (`@preact/signals-core` 1.14.5 / `-react` 3.12.0) | TC39 Signals |
|---|---|---|---|---|
| Performance | Selector-based subscriptions; README: "Can inform components transiently (without causing render)" via `subscribe`/`getState` | Every update is an action through reducers + Immer; fine at UI rates, pointless overhead for per-tick data | Fine-grained; components re-render only on read signals | n/a |
| Maturity / maintenance | pmndrs, widely used | Redux team; includes RTK Query | Preact team; React adapter recommends a Babel transform (`@preact/signals-react-transform`) or the `useSignals` hook | **Stage 1** (proposal repo); polyfill only |
| Bundle (min+gz, measured) | 0.2 KB vanilla, 0.4 KB with React hook | 7.9 KB (`configureStore`, `createSlice`) | 1.6 KB core (React adapter not measured) | — |
| Ergonomics | One hook, no providers; vanilla store usable from the renderer | Boilerplate reduced but still slices/actions; DevTools time travel | `.value` reads; implicit tracking in React needs build-time transform | — |
| Fit with constraints | Matches crew stack; vanilla store lets non-React code (renderer, WS client) read/write UI state | Overkill for local single-user app; RTK Query overlaps with generated OpenAPI client | Adds a Babel step to a Vite/esbuild toolchain | Not shippable |
| Testability | Store is a plain function; Vitest without React | Excellent (pure reducers) | Good | — |

### 3.3 Recommendation

Use **Zustand for UI state**, with one store per concern (session/run, selection/inspector, view/overlays, connection). Use the **non-React `FrameBuffer` for render data**, written by the WebSocket decoder (ideally in a Web Worker, which posts transferable `ArrayBuffer`s) and read by the renderer. Server data from REST (agent inspector, analytics tables) comes through the generated OpenAPI client, with a small cache (TanStack Query or a Zustand slice; that decision belongs to the implementation plan).

**What would change it:** if UI state grows into many cross-cutting derived values (for example linked filters across the timeline, genealogy and communication explorers) and selector-memoization bugs appear, re-evaluate signals for that subtree. If the team wants time-travel debugging of UI actions, consider RTK. Neither changes the render-buffer design.

**Risks:** someone puts per-tick arrays into Zustand "just for a chart"; prevent this with lint rules and code review. Zustand selector equality mistakes can re-render panels every tick; test with React Profiler and a Vitest render-count check. Worker transfer detaches the buffers, so ownership rules must be explicit.

Sources opened (§3): https://github.com/pmndrs/zustand · https://redux-toolkit.js.org/introduction/getting-started · https://preactjs.com/guide/v10/signals/ · https://github.com/preactjs/signals/blob/main/packages/react/README.md · https://github.com/tc39/proposal-signals · https://react.dev/reference/react/useSyncExternalStore · https://gafferongames.com/post/snapshot_interpolation/ · https://gafferongames.com/post/fix_your_timestep/ · npm registry (`npm view`) for versions.

## 4. Backend concurrency: keeping the simulation, inference and analytics off the HTTP loop

No probe was run for this section. It rests on the documents cited and on the measured costs above: Python-side encode of a 50k-agent quantized frame takes about 0.06 ms (msgpack), and deflate-6 of a 1.6 MB frame takes about 128 ms. The concurrency design below is a proposal to be benchmarked in the implementation phase (session concurrency, branch init time, event-loop lag; brief §24).

### 4.1 Options

1. **Everything in the uvicorn process** (sim stepping in an asyncio task, analytics in `run_in_executor` threads).
2. **asyncio front end + one dedicated simulation process per world (or per world batch) + a process pool for analytics.** IPC goes through pipes/queues for commands and `multiprocessing.shared_memory` for frames.
3. **Threads under free-threaded CPython** (3.13+ `t` builds).
4. **Ray** (local cluster on one machine).

### 4.2 Facts that constrain the choice

- **JAX is not fork-safe.** JAX issue #1805 is titled "jax does not work with the multiprocessing 'fork' strategy"; the maintainer's advice is to use `spawn` or `forkserver`. JAX installs an `os.fork()` warning during backend initialization (PR #20734). The Python 3.15 docs note that `fork` is no longer the default start method on any platform as of 3.14, and that `forkserver` became the POSIX default. We target Python 3.11+, where Linux still defaults to `fork`, so the code must request a `spawn` or `forkserver` context explicitly.
- **JAX/XLA on CPU is multithreaded** (Eigen thread pool). In JAX issue #743 a maintainer points to the `xla_cpu_multi_thread_eigen` and `intra_op_parallelism_threads` XLA options to cap threads; flags go in `XLA_FLAGS` before JAX starts (JAX "XLA flags" doc). Whether those exact flag names still apply in JAX 0.12.1 is **[unverified]**. With 4 vCPUs, an uncapped JAX process will contend with uvicorn and with analytics.
- **Free-threaded CPython**: PEP 779 ("Criteria for supported status for free-threaded Python") is *Final*. It defines phase II as "officially supported but still optional". The free-threading HOWTO gives single-threaded overhead of about 1% (macOS aarch64) to 8% (x86-64 Linux). Free-threaded support across JAX, Polars, DuckDB and igraph is **[unverified]**. Free-threading also gives no crash or memory isolation between sessions.
- **Ray**: `ray.init` documents `local_mode` as "No longer supported". Ray 2.61.0 is the current PyPI release. For a single 4-vCPU machine Ray adds a raylet, an object store and a dashboard, and the brief does not need them.
- **Shared memory**: `multiprocessing.shared_memory.SharedMemory` gives named POSIX-style blocks; `SharedMemoryManager` handles lifecycle across processes. Arrow's IPC format is "relocatable without pointer swizzling, allowing for true zero-copy access in shared memory" (Arrow columnar spec).
- **`concurrent.futures`** supports `ProcessPoolExecutor(mp_context=..., max_tasks_per_child=...)`. The current docs also list an `InterpreterPoolExecutor`.

### 4.3 Evidence table

| Criterion | All in uvicorn | **Front end + per-world process + analytics pool** | Free-threaded threads | Ray local |
|---|---|---|---|---|
| Sim never blocked by clients/analytics | No: a slow `await send` or a CPU-bound step stalls the loop | Yes: sim publishes to shared memory and never awaits clients | Partially: no GIL, but shared heap; one bug stalls all | Yes |
| No inference on HTTP loop | Violated | Satisfied | Satisfied (other thread) | Satisfied |
| Per-session isolation (crash, memory, RNG) | None | Process boundary per world; kill/restart a world without touching others | None | Process boundary |
| Checkpoint/fork orchestration | Simple but blocking | Orchestrator sends `checkpoint(tick)`/`fork(ref)` commands; a branch is a new process started from a checkpoint ref | Simple, but shared mutable state | Actors map well; heavy |
| JAX compatibility | JAX in server process; threads contend | `spawn`/`forkserver` + `XLA_FLAGS` per process | Unverified | Supported, heavy |
| Deps | none | stdlib | special interpreter build | large |
| Testability | easy, but flaky under load | Each process testable alone; integration tests with a fake world | hard to make deterministic | heavy fixtures |

### 4.4 Recommendation

Use **option 2**:

- **uvicorn/FastAPI process (one event loop):** REST control plane, WebSocket fan-out, light envelope encoding. It holds a `WorldHandle` per world: a command pipe, a shared-memory frame ring reader and an event-batch queue reader. Each client gets a sender task with a bounded "latest-wins" queue (§2.5). Nothing CPU-heavy runs here. Even msgpack encode of a 50k frame (about 0.06–0.12 ms, measured) is negligible.
- **World process (one per running world or branch, started with `get_context("spawn")`):** owns the Engineer 1 simulation and the Engineer 2 policy inference (JAX, threads capped through `XLA_FLAGS`). It steps at the requested speed, applies validated interventions only at tick boundaries, and writes each render frame into a shared-memory ring of N fixed-size slots. Each slot has a sequence counter written before and after the payload (seqlock), so readers never block the writer and simply skip torn or stale slots. It streams event batches to a writer (in-process Parquet writer, §5) and acknowledges `checkpoint`/`fork`/`pause` commands with tick numbers. Engineers 1 and 2 serialize their own state; the world process only calls their checkpoint APIs (brief §20).
- **Analytics pool (`ProcessPoolExecutor`, spawn context, `max_tasks_per_child`):** DuckDB/Polars/NetworkX jobs submitted from REST handlers with `loop.run_in_executor`, with results cached as Parquet/Arrow. Concurrency is capped (for example 1–2 workers on 4 vCPU) so headless training keeps its cores (brief §24).
- **Headless training** runs outside the server entirely. The server only reads its Parquet/TrainingMetric outputs.

**What would change it:** if JAX, Polars, DuckDB and NumPy publish free-threaded wheels and a benchmark shows that process IPC (shared-memory copies, pickling of commands) is a measurable fraction of tick time, consider threads within a world process (never across sessions). If GODSEED moves to multi-machine or GPU clusters, consider Ray actors for world processes.

**Risks:** shared-memory blocks leak if a process dies (use `SharedMemoryManager` or explicit unlink in a supervisor). `spawn` start-up re-imports JAX (seconds of start-up per branch; measure "branch init time"). Oversubscription on 4 vCPU if `XLA_FLAGS` are wrong. Command ordering across reconnects (commands are idempotent, carry an id, and are acknowledged with the applying tick).

Sources opened (§4): https://github.com/jax-ml/jax/issues/1805 · https://github.com/jax-ml/jax/pull/20734 · https://github.com/jax-ml/jax/issues/743 · https://docs.jax.dev/en/latest/xla_flags.html · https://docs.python.org/3/library/multiprocessing.html · https://docs.python.org/3/library/multiprocessing.shared_memory.html · https://docs.python.org/3/library/concurrent.futures.html · https://docs.python.org/3/library/asyncio-eventloop.html · https://docs.python.org/3/howto/free-threading-python.html · https://peps.python.org/pep-0779/ · https://docs.ray.io/en/latest/ray-core/api/doc/ray.init.html · https://arrow.apache.org/docs/format/Columnar.html · PyPI release index (`pip index versions`) for ray, jax, fastapi, uvicorn, starlette, websockets.

## 5. Analytics storage: Parquet + DuckDB vs Polars-only vs SQLite

### 5.1 Options

- **A. Partitioned Parquet as the system of record, DuckDB as the SQL engine over it** (read-only, in analytics workers).
- **B. Partitioned Parquet + Polars lazy scans only** (no SQL engine).
- **C. A native DuckDB database file** as the store.
- **D. SQLite** with B-tree indexes.

### 5.2 Local evidence: storage probe (SYNTHETIC)

Setup: 10,000,000 `SimulationEvent`-shaped rows (contract columns plus an extra promoted `amount` column and `data_label = "SYNTHETIC"`). There are 8 worlds × 50,000 ticks; event types follow move 60%, consume 15%, emit 12%, pickup 5%, give 4%, attack 3%, death 1%; 5,000 agent ids per world; `payload` is the contract's JSON string (`{"amount": x}` for give). Appends are batched per world every 1,000 ticks: 400 flushes of 25,000 rows. Each flush goes to all three sinks. Parquet files are zstd-compressed and written as `world_id=W/tick_bucket=B/part-T.parquet` through a temp file plus atomic rename. Peak RSS of the whole probe was 614 MB; wall time 83 s.

| Batched append (10M rows, 25k-row flushes) | total s | rows/s |
|---|---:|---:|
| numpy generation (not storage) | 8.7 | 1,143,981 |
| Parquet (zstd, one file per flush) | 2.1 | 4,698,430 |
| DuckDB native table (`INSERT … SELECT` from Arrow) | 11.0 | 907,817 |
| SQLite (WAL, `executemany` incl. Arrow→tuples) | 14.5 | 690,978 |
| SQLite 3 indexes + ANALYZE after load | 21.4 | — |

On disk: Parquet small files 53 MB (400 files); compacted to one file per partition, 47 MB (40 files, 2.6 s to compact); DuckDB file 82 MB; SQLite with indexes 813 MB.

Queries (median of 3; DuckDB and Polars materialize Arrow/DataFrames, SQLite returns tuples):

| Query | DuckDB over Parquet (small files) | Polars lazy (small files) | DuckDB over Parquet (compacted) | Polars lazy (compacted) | DuckDB native table | SQLite indexed |
|---|---:|---:|---:|---:|---:|---:|
| Q1 counts by type per 1k-tick window (2,800 rows) | 0.083 | 0.079 | 0.063 | 0.070 | 0.031 | 4.465 |
| Q2 give totals per (world, agent, target), promoted column (399,755 rows) | 0.092 | 0.061 | 0.055 | 0.038 | 0.031 | 0.718 |
| Q2j same, `amount` parsed from JSON payload | 0.105 | 0.094 | 0.064 | 0.046 | 0.042 | 0.856 |
| Q3 time-range scan, world 3, 1k ticks (count, distinct agents) | 0.031 | 0.006 | 0.006 | 0.002 | 0.003 | 0.009 |
| Q4 one agent's history (226 rows) | 0.024 | 0.007 | 0.007 | 0.002 | 0.004 | 0.000 |

Cross-process locking, measured: while one process held the DuckDB file open read-write, a second process failed to open it both read-write and `read_only=True` (`IO Error: Could not set lock on file … Conflicting lock is held`).

What the numbers say:

1. **Parquet appends are the cheapest write path** (4.7M rows/s versus 0.9M for DuckDB native and 0.7M for SQLite before indexing). Writes are append-only immutable files, so readers can glob the directory while the writer runs; atomic rename hides partial files.
2. **Columnar engines win scans and aggregates over SQLite**: 54–144× on Q1 (0.031–0.083 s vs 4.465 s) and 8–23× on Q2. SQLite wins point lookups with a matching index (Q4: < 1 ms). It also takes 15× the disk space here.
3. **Small files cost about 1.1–5×** on these queries (Q3 DuckDB 0.031 → 0.006 s after compaction). DuckDB's performance guide says it works best on Parquet row groups of 100K–1M rows and parallelizes over row groups. Our 25k-row flushes are below that. Compaction is cheap (2.6 s for 10M rows).
4. **Promoting hot payload fields to typed columns helps modestly** (Q2 vs Q2j: 0.055 vs 0.064 s DuckDB, 0.038 vs 0.046 s Polars on compacted files). That is reason enough to promote `amount`, `symbol` and `resource_type` as extra columns (allowed by `validate_table`) while keeping `payload` for completeness.
5. **The native DuckDB file is fastest to query** but locks out every other process, readers included (measured). The concurrency docs say the same: one process may read and write, or multiple processes may read with none writing. Multi-process writes need the client-server "Quack" remote protocol (DuckDB blog 2026-05-12). The extension README describes it as pre-release and experimental; I saw that only in a search snippet [unverified].

### 5.3 Evidence table

| Criterion | A. Parquet + DuckDB | B. Parquet + Polars only | C. DuckDB native file | D. SQLite |
|---|---|---|---|---|
| Performance (measured) | scans 0.006–0.10 s; writes 4.7M rows/s | same files; often fastest on compacted data | fastest queries; writes 0.9M rows/s | aggregates 0.7–4.5 s; point lookups < 1 ms |
| Concurrency | any number of reader processes; one writer per partition by convention | same | single process (measured lock) | WAL: readers don't block writer; one writer; same host only |
| Maturity | both mature; DuckDB 2.0.1, pyarrow 26.0.1 | Polars 2.2.0 | mature | very mature |
| Deps | duckdb + pyarrow (already shared) | polars | duckdb | stdlib |
| Ergonomics | SQL for ad-hoc research queries; hive partition filters | expressive lazy API, no SQL | SQL | SQL, row-oriented |
| Fit with contracts | `contracts.write_table` already writes Parquet with KV metadata | same | needs import step | needs flattening of `location` |
| Testability | golden Parquet fixtures | same | file-level fixtures | easy |

### 5.4 Recommendation

**A, with Polars as a peer reader.** Parquet is the append-only system of record, written by the world process (or one writer per world) as `run_id=/world_id=/branch_id=/tick_bucket=/part-<first_tick>.parquet`. Batches are flushed every N ticks (start with 1,000 ticks or 64 MB of buffer, whichever comes first). Files are written as temp + rename and compacted when a tick bucket closes, targeting 100K–1M-row row groups. Run-level tags (experiment id, seeds, config hash, sim/policy versions, checkpoint refs) live in a small manifest table and in Parquet KV metadata. They are not repeated on every row. Analytics workers open **in-memory DuckDB connections** that query the Parquet glob, and use Polars where the dataframe API is more natural. DuckDB's Python docs describe Arrow scans with filter pushdown, so results move between them as Arrow. A **SQLite** file is a good fit for small mutable metadata (sessions, branch tree, checkpoint registry, experiment configs), where single-row updates and point lookups dominate.

**What would change it:** if branch comparison needs transactional multi-table updates or time travel over the event log, evaluate DuckLake (a catalog over Parquet; its docs describe merging small files written by many snapshots). If several processes must write one database file, evaluate DuckDB Quack once it is stable. If high-frequency movement telemetry exceeds disk or write budgets, aggregate movement per agent per K ticks at the source (brief §12 permits configurable granularity).

**Risks:** a small-file explosion if flush intervals are short and compaction lags. Schema drift between Parquet files (pin `schema_version` and validate on write). Readers seeing a partition mid-compaction (write the compacted file, then remove the inputs; readers tolerate missing files). JSON payload parsing in hot queries (promote fields).

Sources opened (§5): https://duckdb.org/docs/stable/connect/concurrency · https://duckdb.org/docs/2.0/data/partitioning/hive_partitioning · https://duckdb.org/docs/2.0/data/partitioning/partitioned_writes · https://duckdb.org/docs/1.4/guides/performance/file_formats · https://raw.githubusercontent.com/duckdb/duckdb-web/refs/heads/main/docs/2.0/guides/python/sql_on_arrow.md · https://duckdb.org/2026/05/12/quack-remote-protocol · https://www.ducklake.select/docs/stable/duckdb/maintenance/merge_adjacent_files · https://docs.pola.rs/user-guide/io/hive/ · https://docs.pola.rs/api/python/stable/reference/api/polars.scan_parquet.html · https://www.sqlite.org/wal.html · https://arrow.apache.org/docs/format/Columnar.html.

## 6. Graph libraries: NetworkX vs python-igraph (+ leidenalg) vs graph-tool vs rustworkx

### 6.1 Local evidence: graph probe (SYNTHETIC)

Planted-partition graphs: k = 10 equal blocks, mean degree about 20, mixing μ = share of a node's edges that leave its block. Generated with `igraph.Graph.SBM`, seed 0. The same edge list is used for every library. Time is the median of 3. NMI is computed against the planted blocks with scikit-learn. Modularity is computed by igraph for every partition. NetworkX was skipped at 100k nodes.

| n (edges) | μ | method | median s | NMI | modularity | #comm |
|---|---|---|---:|---:|---:|---:|
| 1k (9,932) | 0.3 | igraph multilevel (Louvain) | 0.005 | 1.000 | 0.596 | 10 |
| | | igraph `community_leiden` (modularity) | 0.004 | 1.000 | 0.596 | 10 |
| | | leidenalg `ModularityVertexPartition` | 0.073 | 1.000 | 0.596 | 10 |
| | | networkx `louvain_communities` | 0.082 | 1.000 | 0.596 | 10 |
| | | networkx `leiden_communities` (modularity) | 0.259 | 1.000 | 0.596 | 10 |
| 10k (99,409) | 0.3 | igraph multilevel | 0.087 | 0.968 | 0.585 | 9 |
| | | igraph leiden | 0.096 | 1.000 | 0.598 | 10 |
| | | leidenalg | 1.263 | 1.000 | 0.598 | 10 |
| | | networkx louvain | 1.374 | 0.969 | 0.585 | 9 |
| | | networkx leiden | 12.480 | 1.000 | 0.598 | 10 |
| 100k (999,402) | 0.3 | igraph multilevel | 27.062 | 0.549 | 0.422 | 6 |
| | | igraph leiden | 4.106 | 0.899 | 0.559 | 7 |
| | | leidenalg | 22.338 | 0.999 | 0.599 | 10 |
| 1k (9,944) | 0.5 | igraph multilevel / igraph leiden / leidenalg / nx louvain | 0.010 / 0.008 / 0.137 / 0.135 | 0.981 (all four) | 0.403 | 10 |
| | | networkx leiden | 0.610 | 0.977 | 0.402 | 10 |
| 10k (99,321) | 0.5 | igraph multilevel | 0.310 | 0.498 | 0.283 | 9 |
| | | igraph leiden | 0.154 | 0.974 | 0.401 | 10 |
| | | leidenalg | 2.306 | 0.830 | 0.366 | 7 |
| | | networkx louvain | 3.619 | 0.513 | 0.286 | 10 |
| | | networkx leiden | 30.365 | 0.515 | 0.289 | 7 |
| 100k (999,081) | 0.5 | igraph multilevel | 54.358 | 0.243 | 0.199 | 9 |
| | | igraph leiden | 6.651 | 0.965 | 0.400 | 10 |
| | | leidenalg | 39.526 | 0.668 | 0.331 | 4 |

Degree-preserving rewiring null, one null graph with m swap attempts (degree sequence asserted identical): igraph `Graph.rewire` takes 0.003 s (1k), 0.038 s (10k) and 0.713 s (100k). NetworkX `double_edge_swap` takes 0.105 s (1k) and 0.852 s (10k) at μ = 0.3; μ = 0.5 gives the same picture.

What the numbers say:

1. **Speed:** igraph's C implementations are about 12–200× faster than NetworkX on the same graph (10k, μ = 0.3: Louvain 0.087 vs 1.374 s, Leiden 0.096 vs 12.48 s; μ = 0.5: Louvain 0.310 vs 3.619 s, Leiden 0.154 vs 30.365 s). Rewiring nulls are about 22–35× faster. A significance test against 1,000 rewired nulls of the 10k-node (about 99k-edge) graph would take about 38 s in igraph versus about 850 s in NetworkX (*derived*: 1,000 × measured single-null time).
2. **Quality is not monotone in speed or library.** In the hard regime (μ = 0.5, 10k), igraph's `community_leiden` recovered the planted partition (NMI 0.974), while NetworkX Louvain and Leiden and igraph's multilevel stalled at NMI ≈ 0.5. At 100k, igraph multilevel degraded badly (NMI 0.243–0.549, 27–54 s). A separate one-off check found that this is not caused by the Python RNG callback: 14.8 s with the default Python `random` RNG and 25.3 s with igraph's C RNG, same modularity 0.416. That spread also shows large run-to-run time variance for this method at 100k. These results come from one seed and one graph per cell. Detection quality must be validated per analysis with several seeds and planted controls; it cannot be assumed from the library.
3. **API coverage:** NetworkX 3.7 has `louvain_communities` and `leiden_communities` (metric "cpm" by default, "modularity" optional). rustworkx 0.18.1 exposes no community-detection or degree-preserving-swap function (introspection found only `graph_token_swapper`, an unrelated permutation-routing routine). Its algorithm index lists centrality, coloring, connectivity, DAG and other algorithms but no community detection.

### 6.2 Packaging and licence facts

| Library | Licence (package metadata) | Python requirement / wheels | Leiden | Notes |
|---|---|---|---|---|
| NetworkX 3.7 | BSD-3-Clause | `Requires-Python >=3.12, !=3.14.1`. On 3.11, uv resolves NetworkX 3.6.1, which also has `leiden_communities` (checked locally) | yes (pure Python) | crew stack; dispatchable backends |
| python-igraph 1.0.0 | "GNU General Public License (GPL)" | >=3.9; binary wheels installed on 3.11 and 3.12 here without compilation | `community_leiden` built in | brief allows "NetworkX or igraph" |
| leidenalg 0.12.0 | GPL-3.0-or-later | >=3.7; wheels installed | full Leiden with many quality functions | needed only for CPM/RB variants beyond igraph's built-in |
| graph-tool | LGPL-3.0-or-later (conda-forge feedstock) | **no PyPI package**; install via conda(-forge) or Docker per the official installation page | (SBM inference rather than Leiden) | does not fit the `uv`/pip workflow and CI |
| rustworkx 0.18.1 | Apache-2.0 | >=3.10; wheels | **none** | fast paths/centrality only |

Licence note: the repository has no LICENSE file on `origin/eng2/learning` at the time of writing. GPL-licensed igraph/leidenalg are unproblematic for local research use. If GODSEED is ever distributed under a non-GPL licence, they need a licensing decision (a person's call, not ours).

### 6.3 Evidence table

| Criterion | NetworkX | igraph (+ leidenalg) | graph-tool | rustworkx |
|---|---|---|---|---|
| Performance (measured) | slowest; 10k Leiden 12–30 s | fastest; 10k Leiden 0.10–0.15 s; rewiring 0.04 s | not measured (not installable with uv) | no community algorithms |
| Maturity | very mature | mature; 1.0 released | mature | mature (Qiskit) |
| Deps / install | pure Python wheel | C-extension wheels | conda/Docker only | Rust wheels |
| Ergonomics | Pythonic, dict-of-dicts, any hashable node | integer vertex ids; attributes on `vs`/`es` | property maps | integer indices |
| Fit with contracts/constraints | crew stack | brief allows; GPL | breaks uv workflow | incomplete |
| Testability | easy | easy; seed via Python `random` RNG | — | — |

### 6.4 Recommendation

Use **NetworkX as the default graph layer** in `emergence/` (crew stack, BSD, readable, enough for graphs up to a few thousand nodes and for prototyping). Put an **igraph-backed fast path behind the same function signatures**, used when n > ~5k nodes or when an analysis needs many null-model samples. Adding `igraph` (and `leidenalg` only if CPM/RB variants are needed) to `pyproject.toml` is a dependency change. Root `pyproject.toml` belongs to the Foundation thread, so this must be requested and justified by the measured 12–200× speed-up. Pin NetworkX at ≥3.6 because CI runs Python 3.11, where NetworkX 3.7 is unavailable. Exclude graph-tool (no pip install). Exclude rustworkx for community detection.

**What would change it:** if social graphs stay below about 5k nodes and null ensembles stay small, NetworkX alone is enough. Run the probe with real (REAL-labelled) interaction graphs before adding igraph. If a non-GPL distribution is planned, drop igraph/leidenalg and consider NetworkX backends.

**Risks:** community labels are not stable across seeds or library versions, so record library + version + seed + quality function with every result (the evidence-level rules in the brief). Planted-partition NMI on synthetic graphs says nothing about whether communities in GODSEED are meaningful; that needs nulls and controls per analysis.

Sources opened (§6): https://pypi.org/project/networkx/ · https://pypi.org/project/igraph/ · https://pypi.org/project/leidenalg/ · https://pypi.org/project/rustworkx/ · https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.leiden.leiden_communities.html · https://graph-tool.skewed.de/installation.html · https://www.rustworkx.org/api/algorithm_functions/index.html · https://www.nature.com/articles/s41598-019-41695-z (Leiden paper: Louvain can yield badly connected communities, up to 25%, and disconnected ones, up to 16%, in their experiments). Licence and Requires-Python values come from installed package metadata (`importlib.metadata`), except graph-tool's (conda-forge feedstock, seen in a search result snippet [unverified]).

## 7. Summary of recommendations

| Area | Recommendation | Main measured basis (SYNTHETIC; browser numbers software-rendered) | Revisit when |
|---|---|---|---|
| Rendering | PixiJS v8, WebGL default, imperative `WorldRenderer` outside React; terrain/overlays as chunked data textures; agents in `ParticleContainer`; interpolation from a typed-array buffer | 50k agents: Canvas 693 ms/frame, Pixi sprites 106 ms, Pixi particles 47.8 ms (SwiftShader); WebGPU unmeasurable headless | hardware profile shows Pixi per-object CPU cost dominating → custom instanced layer; large compute overlays → WebGPU compute path |
| Networking | REST/JSON control plane; one binary WebSocket per client/world; msgpack envelope + raw typed-array buffers; keyframe + quantized delta against acked baselines; no permessage-deflate by default; Arrow IPC for bulk tables | 50k agents: f32 frame 1.60 MB, quantized 600 KB, 30% delta 120 KB; deflate-6 ≈ 128 ms vs msgpack encode ≈ 0.1 ms; JSON decode 8.4 ms in V8 | measured remote-link jitter → WebTransport datagrams; Engineer 1 emits Arrow → Arrow end-to-end |
| Client state | Zustand for UI state; per-tick data in a non-React `FrameBuffer` (typed arrays, ring buffer), throttled summaries to React | Zustand 0.4 KB vs RTK 7.9 KB vs signals-core 1.6 KB (min+gz) | complex derived cross-panel state → signals for that subtree |
| Backend concurrency | uvicorn loop for I/O only; one spawned process per world/branch (sim + JAX inference, threads capped); shared-memory seqlock frame ring; analytics `ProcessPoolExecutor` (spawn) | (no probe) JAX not fork-safe; Ray `local_mode` no longer supported; free-threading ecosystem unverified | free-threaded wheels for JAX/Polars/DuckDB + measured IPC overhead → threads inside a world process |
| Analytics storage | Partitioned Parquet (run/world/branch/tick bucket) as system of record; DuckDB in-memory over Parquet + Polars lazy; compaction to 100K–1M-row groups; SQLite for small mutable metadata | 10M rows: Parquet append 4.7M rows/s; aggregates 0.04–0.10 s vs SQLite 0.7–4.5 s; native DuckDB file locks out other processes (measured) | transactional branch metadata over the log → DuckLake; multi-writer → DuckDB Quack once stable |
| Graphs | NetworkX default; igraph fast path (Leiden, rewiring) behind the same API for n > ~5k or large null ensembles; no graph-tool, no rustworkx for communities | 10k nodes: igraph Leiden 0.10–0.15 s vs NetworkX Leiden 12–30 s; rewiring 0.038 vs 0.852 s; quality varies by method and μ | real interaction graphs stay small → NetworkX only; non-GPL distribution → drop igraph |

## 8. Unverified items and open questions

- Representative-hardware FPS for every renderer option: **not measured** (CPU-only machine). This is required before any 60 FPS claim (brief §6, §24).
- WebGPU frame cost: **not measured**; PixiJS WebGPU on SwiftShader failed at `onSubmittedWorkDone`.
- The exact permessage-deflate parameters used by uvicorn/websockets (level, window) and uvicorn's `--ws-per-message-deflate` default: **[unverified]**. The probe used zlib level 6 with a 15-bit window as a proxy.
- Cross-browser `WebSocketStream` support; zstd `DecompressionStream` support in other browsers (absent in this Chrome 158 build): **[unverified]**.
- JAX 0.12 CPU thread-capping flag names (`xla_cpu_multi_thread_eigen`, `intra_op_parallelism_threads` come from a 2019-era issue): **[unverified]**.
- Free-threaded wheels for JAX, Polars, DuckDB, igraph: **[unverified]**.
- @pixi/react 9.0.0 changes versus v8: **[unverified]** (only the registry metadata was read).
- graph-tool licence taken from a conda-forge feedstock search snippet; Quack "pre-release/experimental" status taken from a search snippet of the extension README: **[unverified]**.
- The Canvas 2D probe floor varies (38.8–84.7 ms at 1k) with warm-up length; the mechanism is **[unverified]**.
- The igraph multilevel slowdown and quality loss at 100k nodes comes from one graph per μ with large time variance (14.8–54 s observed across runs). It needs multiple seeds before it informs a choice.
- Licence: the repository has no LICENSE file. **Resolved by the Captain on 2026-12-06:** python-igraph (GPL) is acceptable for this open-source project and is used for Leiden and null-model ensembles, but only inside the optional `analytics` extra, imported lazily with a clear error when absent. NetworkX remains the default graph layer, and the BSD-only Louvain fallback stays implemented. `leidenalg` is not needed.
- Dependency changes implied (not made): `igraph` (+ optionally `leidenalg`), `msgpack`, `duckdb`, `polars`, `fastapi`, `uvicorn` for server/emergence extras, and JS deps `pixi.js`, `zustand`, `@msgpack/msgpack`, `apache-arrow`. Root `pyproject.toml` belongs to the Foundation thread.

## 9. Probe files

- `docs/game/probes/encoding_probe.py`: wire-format sizes and encode/decode/compress timings (§2).
- `docs/game/probes/render_probe/index.html` and `run_render_probe.py`: Canvas 2D vs PixiJS v8 (sprites, particles; WebGPU attempt), headless Chrome capability report (§1).
- `docs/game/probes/storage_probe.py`: batched appends and analytics queries in Parquet/DuckDB/Polars/SQLite, plus the DuckDB lock check (§5).
- `docs/game/probes/graph_probe.py`: Louvain/Leiden and rewiring nulls with NMI against planted partitions (§6).
- `docs/game/probes/bundle_probe/` (`package.json`, `entries.mjs`, `measure.mjs`, `decode_probe.mjs`): JS bundle sizes and V8 decode timings (§1–3). Ignore `node_modules/`.
