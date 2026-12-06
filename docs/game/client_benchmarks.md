# Client rendering benchmarks

> **Measured in headless Chromium with SwiftShader (software WebGL) on a 4-vCPU, no-GPU cloud
> VM.** These numbers characterise this machine and software rasterisation. They are not
> representative-hardware numbers and must not be read as the frame rate players would see on
> a GPU. No GPU measurement has been made. Data is the SYNTHETIC fixture.

## Setup

| | |
|---|---|
| command | `pnpm --dir client exec vite build && node benchmarks/client/run_render_bench.mjs --seconds 6 --out benchmarks/client/results/render_auto_lod.json` |
| forced-dots run | `node benchmarks/client/run_render_bench.mjs --seconds 6 --maps 128,256 --pops 50000 --lod dots --out benchmarks/client/results/render_forced_dots_50k.json` |
| raw results | `benchmarks/client/results/render_auto_lod.json`, `render_forced_dots_50k.json` |
| seed | 1 (fixture seed; same world per map size) |
| browser | Chromium 159.0.8154.6 headless, `--use-angle=swiftshader --enable-unsafe-swiftshader` |
| WebGL renderer | ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver) |
| machine | 4 vCPU (AMD EPYC), 15.6 GB RAM, no GPU |
| viewport | 1440x900 @1x, full UI chrome visible |
| protocol | load, wait until ready, 2 s warm-up, then 6 s measured; fixture ticking at 8 Hz (speed 1×) |
| date | 2026-12-06T00:37:17.855Z |

Metrics:

- **frame p50/p95/p99** and **mean FPS**: intervals between successive Pixi ticker callbacks
  (requestAnimationFrame) during the measured window.
- **main-thread work**: time from the start of the client's frame callback to the end of Pixi's
  render submission in the same frame (world update, interpolation, culling, LOD, particle
  writes, draw submission). It excludes GPU-process rasterisation and the fixture's Web
  Worker, so it is the client cost that does not depend on the GPU.
- **ticks/s**: authoritative ticks received during the window (target 8).
- **JS heap**: `performance.memory.usedJSHeapSize` at the end of the window (main thread only;
  the worker's heap is not included).
- **camera** `fit` = whole map fitted to the viewport; `detail` = centred at 16 px/cell.

## Results (auto LOD)

| map | target | population | camera | LOD | visible | mean FPS | frame p50 ms | p95 ms | p99 ms | main-thread work p50 / p95 ms | ticks/s | JS heap MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 100 | 100 | fit | detail | 100 | 29.8 | 32 | 56.6 | 77.6 | 0.3 / 0.4 | 8 | 11.4 |
| 64 | 1,000 | 1,001 | fit | detail | 1,001 | 25.9 | 38.7 | 73.6 | 79.7 | 0.6 / 0.9 | 8 | 15.1 |
| 64 | 10,000 | 10,049 | fit | dots | 10,049 | 24.9 | 42.3 | 77.5 | 89.3 | 1 / 1.5 | 8 | 62.1 |
| 64 | 50,000 | 48,688 | fit | density | 48,688 | 23.5 | 49.2 | 60.4 | 94.1 | 2.4 / 3.7 | 8.17 | 188.7 |
| 128 | 100 | 100 | fit | dots | 100 | 30.3 | 31.8 | 57.5 | 67.6 | 0.2 / 0.4 | 8.16 | 15.6 |
| 128 | 1,000 | 1,003 | fit | dots | 1,003 | 29.8 | 32.6 | 56.7 | 65.6 | 0.3 / 0.6 | 8.17 | 20.5 |
| 128 | 10,000 | 10,034 | fit | dots | 10,034 | 23.9 | 41.7 | 61.7 | 84 | 1 / 1.7 | 8 | 68 |
| 128 | 50,000 | 50,148 | fit | density | 50,148 | 20.4 | 50.6 | 94.5 | 104.4 | 2.6 / 4.2 | 8 | 159.7 |
| 256 | 100 | 101 | fit | dots | 101 | 30.8 | 31.8 | 56 | 66.7 | 0.2 / 0.4 | 8.16 | 22.2 |
| 256 | 1,000 | 1,005 | fit | dots | 1,005 | 29.8 | 32.4 | 60.7 | 67.8 | 0.4 / 0.5 | 8 | 18.1 |
| 256 | 10,000 | 10,040 | fit | dots | 10,040 | 24.2 | 40.3 | 67.7 | 75.2 | 1 / 1.6 | 8.16 | 69.9 |
| 256 | 50,000 | 50,038 | fit | density | 50,038 | 19 | 52 | 93.6 | 121.9 | 2.9 / 5.7 | 8 | 173.2 |
| 256 | 1,000 | 1,005 | detail | detail | 70 | 19.8 | 49.1 | 95.4 | 97.4 | 0.4 / 1.2 | 8 | 17.3 |
| 256 | 10,000 | 10,040 | detail | detail | 829 | 17.2 | 58.6 | 112.9 | 118.7 | 1.5 / 2.3 | 8 | 72.3 |
| 256 | 50,000 | 50,038 | detail | detail | 3,501 | 16.1 | 71.5 | 154.8 | 167.7 | 5 / 8.4 | 8.67 | 166.1 |

## 50k agents with LOD forced to dots

| map | target | population | camera | LOD | visible | mean FPS | frame p50 ms | p95 ms | p99 ms | main-thread work p50 / p95 ms | ticks/s | JS heap MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 50,000 | 50,148 | fit | dots | 50,148 | 14.7 | 74.9 | 181.3 | 235.9 | 4.4 / 9 | 8.16 | 215.1 |
| 256 | 50,000 | 50,038 | fit | dots | 50,038 | 15.3 | 66.7 | 139.2 | 240.6 | 4.3 / 8.9 | 8 | 217.6 |

## Reading the numbers

- Main-thread work stays at or below about 5 ms p50 (9 ms p95) in every configuration, up to
  50k agents. The client's own per-frame work is not the bottleneck here.
- Frame intervals have a floor of about 32 ms p50 (≈30 FPS) even with 100 agents while
  main-thread work is ~0.3 ms, so on this machine the limit is outside the client's frame
  code: most likely SwiftShader rasterising and compositing the 1440×900 page (terrain
  texture, overlays, blurred HTML panels). That attribution is not separately measured here.
- `detail` views are slower than `fit` views at the same population because additive glow
  sprites, trails and effect rings cost fill rate in software rendering.
- At 50k agents auto LOD switches to the density heatmap and keeps frame p50 at 49–52 ms;
  forcing dots at 50k costs 67–75 ms p50 with heavier tails (p99 up to ~240 ms), which is the
  degradation the heatmap avoids.
- Tick delivery held 8 ticks/s in every run, including 50k agents, so the render loop and the
  fixture's tick clock stay decoupled.
- The brief's ~60 FPS target on representative hardware is **unverified**: nothing here
  measures a GPU.

## Wave 2 re-measurement (analytics UI added)

Command (machine idle — every simulation world paused, no dev/preview servers running):

```bash
pnpm --dir client exec vite build
node benchmarks/client/run_render_bench.mjs --seconds 6 --maps 128,256 --pops 1000,10000 \
  --out benchmarks/client/results/render_auto_lod_wave2.json
```

The renderer, interpolation and store paths did not change in wave 2; only the analytics
screens, the session flow and a 20 s analytics poll were added, and none of them touches the
per-frame path (the screens are unmounted while the world view renders). Same machine, same
SwiftShader setup, SYNTHETIC fixture seed 1.

| map | target | population | camera | LOD | visible | mean FPS | frame p50 ms | p95 ms | p99 ms | main-thread work p50 / p95 ms | ticks/s | JS heap MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1,000 | 1,003 | fit | dots | 1,003 | 26.7 | 36.7 | 62.5 | 89.2 | 0.4 / 0.6 | 8.17 | 15.9 |
| 128 | 10,000 | 10,034 | fit | dots | 10,034 | 27.9 | 35.8 | 63.6 | 72.8 | 1 / 1.3 | 8 | 67.6 |
| 256 | 1,000 | 1,005 | fit | dots | 1,005 | 31.8 | 30.3 | 52.9 | 64.3 | 0.3 / 0.5 | 8 | 19.3 |
| 256 | 10,000 | 10,040 | fit | dots | 10,040 | 26.9 | 36.5 | 62.5 | 77.2 | 1 / 1.4 | 8 | 70.3 |

At 10k agents this matches wave 1 (frame p50 40.3–41.7 ms, main-thread work 1.0–1.7 ms); the
small improvement is run-to-run variance, not a change. A first attempt measured while the
FastAPI server was simulating at ~900 ticks/s on the same 4 vCPUs showed p50 65–96 ms: frame
time on this machine is dominated by CPU contention, which is why the numbers above come from
an idle machine.

