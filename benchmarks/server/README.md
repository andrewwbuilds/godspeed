# Server benchmarks (Engineer 3 world server)

Measured, reproducible benchmarks for `server/`: tick throughput with WebSocket clients, stream
keyframe/delta bandwidth and encodings, event-store throughput and query latency, and checkpoint
/ restore / fork latency. Every script writes one JSON under `results/` with the full config, the
command line, machine info and its raw plus summarised numbers. `report.py` renders the tables
below from those files.

**All numbers are SYNTHETIC.** They come from the server's NumPy fixture world
(`server/adapters/fixture.py`, `adapter=fixture`, `mock=true`, `data_label=SYNTHETIC`), which is
orchestration test data, not the GODSEED simulation (Engineer 1 owns that). They say how the
server performs, not how the simulation behaves.

## Machine

Measured on this project's cloud VM only: **4 vCPU (AMD EPYC), 15.6 GB RAM, no GPU**,
Linux 6.1, CPython 3.11.17, NumPy 2.4.6, orjson 3.13.0, msgpack 1.2.4, FastAPI 0.165.2,
uvicorn 0.55.0, websockets 17.4, pyarrow 26.0.1, DuckDB 2.0.1. Nothing here is representative of
other hardware, a browser, or a GPU host. The server, the WebSocket client processes and the
event-store writer thread all share these 4 vCPUs, so client-side work competes with the server.

## Setup

```bash
uv venv -p 3.11 .venv && . .venv/bin/activate && uv pip install -e ".[dev,server,analytics]"
```

## Commands

Every script takes `--seed`, `--quick` (a short smoke run; results are labelled
`"quick": true` and must not be quoted) and `--out`; defaults write to
`benchmarks/server/results/<name>.json`. Run from the repository root:

```bash
python benchmarks/server/bench_ticks.py           # ~12 min full, ~3 min --quick
python benchmarks/server/bench_snapshot.py        # ~9 min full, ~1 min --quick
python benchmarks/server/bench_events.py          # ~11 s full
python benchmarks/server/bench_branching.py       # ~9 s full
python benchmarks/server/report.py                # markdown tables from results/*.json
```

The numbers below were produced with exactly those four commands at seed 0, plus
`python benchmarks/server/report.py > /tmp/tables.md` for the tables.

### `bench_ticks.py` - tick throughput with 0, 1, 10 clients

Runs a real `uvicorn.Server` for `create_app(Settings(...))` in a background thread of the
benchmark process (no `TestClient`, real sockets), creates a fixture world per case
(`policy=random`, `tick_rate_hz=null`, i.e. as fast as possible), connects the WebSocket clients
to `ws://127.0.0.1:<port>/worlds/{id}/stream`, starts the world, then measures a 5 s window
(3 repeats per case). Ticks/s is the delta of `WorldSession.stats()["ticks_total"]` - the value
`GET /worlds/{id}` serves - read in-process at the exact window edges; `ticks/s via GET` is the
same delta from `GET /worlds/{id}` polls that run every 0.25 s during the window (`n/a` when the
event loop is so saturated that fewer than two GETs completed inside it). Clients are
`websockets` asyncio clients in `spawn` processes (2 processes, up to 5 clients each) that count
payload bytes after permessage-deflate decompression, and report staleness (`server_time` in the
envelope vs receive time). Cases: 0, 1 and 10 normal clients (with and without permessage-deflate),
1 normal + 1 slow client that sleeps 200 ms per message, and 10 clients at a fixed 30 ticks/s.
Maps 64/128 x populations 64/256.

### `bench_snapshot.py` - keyframe size and per-tick bandwidth

For map 64/128/256 x population 64/256/1024 a fixture world is created and initialised through
the HTTP API, then stepped through `POST /worlds/{id}/step` in two phases: `early` (200 ticks
from tick 50) and `late` (200 ticks from tick 1000). A subscriber attached directly to the
world's `StreamHub` captures every stream message byte-for-byte, so per-tick bytes are exactly
what the hub encoded. Keyframe size is the body of `GET /worlds/{id}/snapshot`. Every captured
message and keyframe is then re-encoded from the same decoded payload (`server.streaming.unpack`)
as `json_b64` (server format), `json_lists` (plain JSON lists), `json_numpy`
(orjson `OPT_SERIALIZE_NUMPY`), `msgpack_b64` (same dict) and `msgpack_bin` (raw little-endian
bytes), each raw, with zlib level 6 per message, and through one raw-deflate stream with
`Z_SYNC_FLUSH` per message (permessage-deflate with context takeover). Encode time is the median
of 5 runs per message.

### `bench_events.py` - event store

Fixture world at map 128 / 256 agents run for 2000 ticks (aggregated movement telemetry, the
server default) recording 465k rows through `BranchWriter` tick by tick, then 1M-row synthetic
batches with fixture-like event types and payloads appended in batches of 10k and 100k, each
ending in `flush(wait=True)` so Parquet writing is included. `EventStore.query` - the code path
behind `GET /worlds/{id}/events`, without HTTP - is timed with a `count(*)` plus page query for an
`event_type` + tick-range filter, a tick-range filter and an `agent_id = ? OR target_id = ?` filter.

### `bench_branching.py` - checkpoints, restore, fork

Fixture world per map/population, stepped 100 ticks, then 7 repeats of
`POST /worlds/{id}/checkpoints`, `POST /worlds/{id}/restore`, `POST /worlds/{id}/fork` (5 ticks
between repeats so each checkpoint is new), timed as client-observed HTTP latency on 127.0.0.1.
Checkpoint size is measured on disk including `manifest.json`. The first repeat also checks that
the restored world's and the fork's keyframes are array-identical to the keyframe at checkpoint
time.

## Results

### Tick throughput (bench_ticks.py)

_SYNTHETIC fixture data. `python benchmarks/server/bench_ticks.py` (seed 0), 4 CPU (AMD EPYC), 15.64 GB, Python 3.11.17, 2026-12-06T00:28:10Z, 741 s wall._

| map | pop | case | rate | ticks/s median (min-max) | ticks/s via GET | msg/s per client | MB/s per client | client lag ms p50 / p95 | GET /worlds ms p50 / p95 | dropped / keyframes (window) | pop end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 64 | clients_0 | max | 845.4 (843-848) | 850.1 | n/a | n/a | n/a / n/a | 4 / 5 | 0 / 0 | 128 |
| 64 | 64 | clients_1 | max | 685.6 (684-687) | 676.5 | 1,365 | 10.82 | 1 / 23 | 4 / 168 | 0 / 0 | 128 |
| 64 | 64 | clients_10 | max | 631.5 (518-640) | n/a | 173 | 1.38 | 17 / 48 | 2,968 / 3,500 | 54,336 / 849 | 128 |
| 64 | 64 | clients_10_no_deflate | max | 410.6 (395-436) | 407.8 | 827 | 6.57 | 1 / 1 | 3 / 5 | 0 / 0 | 128 |
| 64 | 64 | slow_1_plus_1 | max | 595.0 (595-610) | 599.5 | 1,200 | 9.52 | 1 / 2 | 3 / 44 | 5,952 / 93 | 128 |
| 64 | 64 | clients_10_at_30hz | 30 Hz | 30.0 (30-30) | 30.0 | 60 | 0.48 | 8 / 10 | 7 / 19 | 0 / 0 | 128 |
| 64 | 256 | clients_0 | max | 415.1 (390-423) | 414.7 | n/a | n/a | n/a / n/a | 3 / 4 | 0 / 0 | 512 |
| 64 | 256 | clients_1 | max | 341.2 (336-359) | 343.8 | 692 | 16.36 | 2 / 30 | 3 / 140 | 0 / 0 | 512 |
| 64 | 256 | clients_10 | max | 279.6 (251-337) | n/a | 93 | 2.18 | 36 / 89 | 3,120 / 5,087 | 23,616 / 369 | 512 |
| 64 | 256 | clients_10_no_deflate | max | 251.8 (235-258) | 251.8 | 497 | 11.61 | 1 / 2 | 3 / 5 | 0 / 0 | 511 |
| 64 | 256 | slow_1_plus_1 | max | 308.2 (266-329) | 310.3 | 592 | 14.00 | 2 / 13 | 3 / 475 | 3,008 / 47 | 512 |
| 64 | 256 | clients_10_at_30hz | 30 Hz | 30.0 (30-30) | 29.9 | 60 | 1.38 | 9 / 14 | 11 / 20 | 0 / 0 | 512 |
| 128 | 64 | clients_0 | max | 696.1 (693-741) | 698.3 | n/a | n/a | n/a / n/a | 3 / 4 | 0 / 0 | 128 |
| 128 | 64 | clients_1 | max | 497.1 (458-563) | 488.4 | 1,012 | 8.18 | 1 / 2 | 3 / 24 | 0 / 0 | 127 |
| 128 | 64 | clients_10 | max | 467.7 (409-503) | n/a | 172 | 1.48 | 21 / 58 | 1,807 / 2,795 | 37,888 / 592 | 128 |
| 128 | 64 | clients_10_no_deflate | max | 413.8 (400-425) | 415.1 | 826 | 6.56 | 1 / 1 | 3 / 5 | 0 / 0 | 128 |
| 128 | 64 | slow_1_plus_1 | max | 607.2 (574-610) | 606.1 | 1,083 | 8.80 | 1 / 27 | 4 / 461 | 4,800 / 75 | 128 |
| 128 | 64 | clients_10_at_30hz | 30 Hz | 30.0 (30-30) | 30.0 | 60 | 0.98 | 11 / 14 | 17 / 22 | 0 / 0 | 124 |
| 128 | 256 | clients_0 | max | 361.8 (353-381) | 362.6 | n/a | n/a | n/a / n/a | 3 / 6 | 0 / 0 | 512 |
| 128 | 256 | clients_1 | max | 343.2 (313-344) | 326.6 | 667 | 19.27 | 4 / 34 | 5 / 403 | 0 / 0 | 512 |
| 128 | 256 | clients_10 | max | 346.4 (329-348) | n/a | 71 | 2.07 | 26 / 57 | 7,932 / 9,235 | 30,848 / 482 | 512 |
| 128 | 256 | clients_10_no_deflate | max | 238.0 (235-254) | 238.3 | 485 | 13.79 | 1 / 2 | 3 / 4 | 0 / 0 | 512 |
| 128 | 256 | slow_1_plus_1 | max | 301.8 (278-324) | 251.5 | 514 | 14.88 | 8 / 72 | 10 / 1,865 | 2,816 / 44 | 507 |
| 128 | 256 | clients_10_at_30hz | 30 Hz | 30.0 (30-30) | 30.0 | 60 | 1.87 | 12 / 14 | 16 / 21 | 0 / 0 | 499 |

Slow client (sleeps 200 ms per message):

| map | pop | ticks/s, 1 client | ticks/s, 1 normal + 1 slow | normal msg/s | normal client seq gaps | slow msg/s | slow keyframes received | slow lag ms p50 / max | dropped / keyframes (window) |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 64 | 685.6 | 595.0 | 1,200 | 171 | 5.0 | 1.0 | 3,583 / 5,980 | 5,952 / 93 |
| 64 | 256 | 341.2 | 308.2 | 592 | 149 | 5.0 | 1.0 | 3,562 / 5,950 | 3,008 / 47 |
| 128 | 64 | 497.1 | 607.2 | 1,083 | 875 | 5.0 | 1.3 | 3,534 / 5,937 | 4,800 / 75 |
| 128 | 256 | 343.2 | 301.8 | 514 | 619 | 5.0 | 1.3 | 3,500 / 5,929 | 2,816 / 44 |

### Snapshot and stream bandwidth (bench_snapshot.py)

_SYNTHETIC fixture data. `python benchmarks/server/bench_snapshot.py` (seed 0), 4 CPU (AMD EPYC), 15.64 GB, Python 3.11.17, 2026-12-06T00:40:31Z, 543 s wall._

Keyframe size and stream bandwidth (server format, one client, before transport compression):

| map | pop | phase | pop end | keyframe KB | KB/tick mean | KB/tick p95 | delta KB/tick | events KB/tick | Mbit/s @10 t/s | Mbit/s @30 t/s | % deltas with full resources grid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 64 | early | 116 | 17.8 | 16.4 | 17.3 | 12.7 | 3.7 | 1.31 | 3.93 | 100 |
| 64 | 64 | late | 128 | 18.4 | 16.0 | 16.7 | 12.2 | 3.7 | 1.28 | 3.83 | 0 |
| 64 | 256 | early | 336 | 29.5 | 45.6 | 48.9 | 32.0 | 13.7 | 3.65 | 10.95 | 100 |
| 64 | 256 | late | 512 | 38.9 | 47.2 | 48.7 | 33.2 | 14.0 | 3.77 | 11.32 | 100 |
| 64 | 1024 | early | 653 | 46.4 | 142.8 | 171.0 | 97.1 | 45.6 | 11.42 | 34.27 | 100 |
| 64 | 1024 | late | 686 | 48.2 | 59.5 | 62.5 | 41.2 | 18.4 | 4.76 | 14.29 | 100 |
| 128 | 64 | early | 30 | 45.9 | 32.0 | 37.2 | 28.4 | 3.6 | 2.56 | 7.69 | 64 |
| 128 | 64 | late | 128 | 51.2 | 15.8 | 16.9 | 12.0 | 3.8 | 1.27 | 3.80 | 0 |
| 128 | 256 | early | 193 | 54.7 | 60.7 | 65.6 | 47.3 | 13.4 | 4.85 | 14.56 | 100 |
| 128 | 256 | late | 512 | 71.7 | 58.9 | 60.4 | 45.0 | 13.8 | 4.71 | 14.13 | 0 |
| 128 | 1024 | early | 644 | 78.7 | 174.5 | 191.6 | 121.6 | 52.9 | 13.96 | 41.89 | 100 |
| 128 | 1024 | late | 1,113 | 103.7 | 109.9 | 117.6 | 81.5 | 28.4 | 8.79 | 26.37 | 18 |
| 256 | 64 | early | 16 | 176.3 | 90.8 | 111.9 | 87.4 | 3.4 | 7.26 | 21.78 | 54 |
| 256 | 64 | late | 123 | 182.0 | 13.9 | 15.9 | 10.6 | 3.3 | 1.11 | 3.33 | 0 |
| 256 | 256 | early | 55 | 178.4 | 123.4 | 139.6 | 110.4 | 13.0 | 9.87 | 29.62 | 64 |
| 256 | 256 | late | 505 | 202.4 | 56.6 | 59.1 | 42.8 | 13.9 | 4.53 | 13.60 | 0 |
| 256 | 1024 | early | 216 | 186.9 | 239.9 | 258.3 | 186.1 | 53.8 | 19.19 | 57.57 | 100 |
| 256 | 1024 | late | 699 | 212.7 | 85.0 | 88.9 | 65.0 | 20.0 | 6.80 | 20.39 | 0 |

Payload per tick by format (raw / zlib level 6 per message):

| map | pop | phase | json_b64 KB/tick raw / zlib6 | json_lists KB/tick raw / zlib6 | json_numpy KB/tick raw / zlib6 | msgpack_b64 KB/tick raw / zlib6 | msgpack_bin KB/tick raw / zlib6 | json_b64 zlib6 ratio | json_b64 deflate-stream KB/tick | keyframe KB json_b64 / msgpack_bin |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 64 | early | 16.4 / 7.1 | 27.4 / 8.3 | 25.1 / 7.5 | 15.8 / 7.1 | 12.7 / 6.2 | 2.32 | 5.4 | 17.8 / 13.3 |
| 64 | 64 | late | 16.0 / 6.1 | 19.6 / 6.6 | 17.3 / 5.7 | 15.4 / 6.2 | 12.5 / 5.1 | 2.61 | 4.6 | 18.4 / 13.8 |
| 64 | 256 | early | 45.6 / 15.1 | 64.2 / 17.0 | 55.3 / 14.4 | 44.0 / 15.3 | 36.1 / 13.1 | 3.02 | 14.9 | 29.5 / 22.1 |
| 64 | 256 | late | 47.2 / 15.2 | 67.0 / 17.4 | 58.2 / 14.0 | 45.5 / 15.3 | 37.3 / 13.0 | 3.11 | 15.0 | 38.9 / 29.2 |
| 64 | 1024 | early | 142.8 / 41.9 | 192.8 / 52.7 | 163.2 / 38.8 | 137.6 / 42.3 | 113.4 / 35.3 | 3.40 | 41.9 | 46.4 / 34.8 |
| 64 | 1024 | late | 59.5 / 18.9 | 83.3 / 21.6 | 71.8 / 17.1 | 57.3 / 19.2 | 47.2 / 16.1 | 3.14 | 18.8 | 48.2 / 36.1 |
| 128 | 64 | early | 32.0 / 15.8 | 60.1 / 18.5 | 57.9 / 17.9 | 31.4 / 15.9 | 24.4 / 13.4 | 2.03 | 15.0 | 45.9 / 34.4 |
| 128 | 64 | late | 15.8 / 6.1 | 20.2 / 6.5 | 18.0 / 5.7 | 15.2 / 6.2 | 12.4 / 5.0 | 2.60 | 4.6 | 51.2 / 38.4 |
| 128 | 256 | early | 60.7 / 24.8 | 106.6 / 29.0 | 97.7 / 26.7 | 58.9 / 25.0 | 47.2 / 21.9 | 2.44 | 24.7 | 54.7 / 41.0 |
| 128 | 256 | late | 58.9 / 21.1 | 76.7 / 22.8 | 67.4 / 20.0 | 57.1 / 21.3 | 46.0 / 16.9 | 2.79 | 21.0 | 71.7 / 53.7 |
| 128 | 1024 | early | 174.5 / 55.3 | 252.3 / 65.8 | 217.6 / 54.8 | 168.1 / 55.8 | 137.8 / 47.4 | 3.16 | 55.2 | 78.7 / 59.0 |
| 128 | 1024 | late | 109.9 / 36.2 | 149.2 / 40.0 | 130.8 / 34.5 | 106.3 / 36.4 | 86.1 / 29.3 | 3.04 | 36.0 | 103.7 / 77.8 |
| 256 | 64 | early | 90.8 / 48.0 | 185.1 / 55.9 | 183.1 / 55.3 | 90.1 / 48.0 | 68.4 / 39.7 | 1.89 | 47.9 | 176.3 / 132.2 |
| 256 | 64 | late | 13.9 / 5.3 | 17.9 / 5.6 | 15.8 / 4.9 | 13.4 / 5.4 | 10.8 / 4.4 | 2.60 | 3.8 | 182.0 / 136.5 |
| 256 | 256 | early | 123.4 / 58.7 | 239.4 / 68.2 | 231.0 / 66.3 | 121.6 / 58.9 | 94.1 / 49.7 | 2.10 | 58.6 | 178.4 / 133.8 |
| 256 | 256 | late | 56.6 / 19.8 | 75.1 / 21.0 | 66.0 / 18.4 | 54.7 / 20.0 | 44.2 / 15.8 | 2.86 | 19.7 | 202.4 / 151.8 |
| 256 | 1024 | early | 239.9 / 93.7 | 427.3 / 112.6 | 392.0 / 102.6 | 232.7 / 94.1 | 186.4 / 82.4 | 2.56 | 93.6 | 186.9 / 140.2 |
| 256 | 1024 | late | 85.0 / 30.0 | 113.3 / 32.1 | 99.8 / 28.2 | 82.3 / 30.2 | 66.2 / 23.7 | 2.84 | 29.9 | 212.7 / 159.5 |

Encode cost per tick by format (encode / zlib6 compress, ms):

| map | pop | phase | json_b64 ms/tick encode / zlib6 | json_lists ms/tick encode / zlib6 | json_numpy ms/tick encode / zlib6 | msgpack_b64 ms/tick encode / zlib6 | msgpack_bin ms/tick encode / zlib6 | server orjson ms/tick (hub) |
|---|---|---|---|---|---|---|---|---|
| 64 | 64 | early | 0.08 / 0.39 | 0.15 / 1.03 | 0.05 / 0.97 | 0.09 / 0.41 | 0.07 / 0.38 | 0.03 |
| 64 | 64 | late | 0.09 / 0.49 | 0.13 / 0.50 | 0.04 / 0.44 | 0.09 / 0.51 | 0.08 / 0.39 | 0.02 |
| 64 | 256 | early | 0.24 / 1.31 | 0.47 / 2.23 | 0.15 / 2.07 | 0.25 / 1.32 | 0.22 / 1.15 | 0.08 |
| 64 | 256 | late | 0.26 / 1.35 | 0.51 / 2.36 | 0.16 / 2.12 | 0.26 / 1.36 | 0.23 / 1.22 | 0.06 |
| 64 | 1024 | early | 0.75 / 4.74 | 1.59 / 7.87 | 0.49 / 6.40 | 0.77 / 4.67 | 0.69 / 4.14 | 0.19 |
| 64 | 1024 | late | 0.34 / 1.74 | 0.70 / 3.06 | 0.22 / 2.71 | 0.35 / 1.74 | 0.31 / 1.53 | 0.05 |
| 128 | 64 | early | 0.10 / 1.25 | 0.26 / 3.77 | 0.07 / 3.71 | 0.11 / 1.27 | 0.08 / 0.90 | 0.02 |
| 128 | 64 | late | 0.09 / 0.49 | 0.14 / 0.54 | 0.05 / 0.48 | 0.10 / 0.51 | 0.08 / 0.34 | 0.01 |
| 128 | 256 | early | 0.27 / 1.96 | 0.67 / 5.87 | 0.19 / 5.76 | 0.28 / 1.97 | 0.23 / 1.61 | 0.05 |
| 128 | 256 | late | 0.28 / 2.49 | 0.59 / 3.15 | 0.17 / 2.93 | 0.28 / 2.50 | 0.24 / 1.74 | 0.05 |
| 128 | 1024 | early | 0.89 / 5.72 | 1.99 / 12.33 | 0.59 / 11.23 | 0.91 / 5.62 | 0.80 / 4.85 | 0.18 |
| 128 | 1024 | late | 0.51 / 4.34 | 1.14 / 6.23 | 0.33 / 5.71 | 0.52 / 4.27 | 0.45 / 3.34 | 0.10 |
| 256 | 64 | early | 0.17 / 5.36 | 0.75 / 15.47 | 0.20 / 15.32 | 0.18 / 5.35 | 0.09 / 4.20 | 0.05 |
| 256 | 64 | late | 0.09 / 0.43 | 0.13 / 0.46 | 0.04 / 0.41 | 0.09 / 0.45 | 0.08 / 0.29 | 0.01 |
| 256 | 256 | early | 0.34 / 6.27 | 1.15 / 17.49 | 0.31 / 17.42 | 0.34 / 6.30 | 0.24 / 5.03 | 0.09 |
| 256 | 256 | late | 0.25 / 2.37 | 0.54 / 2.86 | 0.15 / 2.65 | 0.26 / 2.40 | 0.22 / 1.52 | 0.04 |
| 256 | 1024 | early | 0.97 / 8.81 | 2.81 / 26.48 | 0.78 / 25.63 | 0.97 / 8.73 | 0.81 / 7.34 | 0.11 |
| 256 | 1024 | late | 0.36 / 3.78 | 0.79 / 4.81 | 0.22 / 4.45 | 0.37 / 3.79 | 0.31 / 2.59 | 0.05 |

### Event store (bench_events.py)

_SYNTHETIC fixture data. `python benchmarks/server/bench_events.py` (seed 0), 4 CPU (AMD EPYC), 15.64 GB, Python 3.11.17, 2026-12-06T00:49:36Z, 11 s wall._

| workload | rows | rows/s incl. Parquet flush | rows/s append only | final flush ms | bytes/row on disk (events) | files |
|---|---|---|---|---|---|---|
| fixture world map 128 pop 256, 2000 ticks | 465,272 | 858,428 | 967,700 | 49 | 5.01 | 10 |
| synthetic batches of 10,000 rows | 1,000,000 | 2,471,247 | 2,954,791 | 55 | 7.22 | 20 |
| synthetic batches of 100,000 rows | 1,000,000 | 2,996,605 | 3,327,338 | 33 | 6.50 | 10 |

DuckDB queries over 1,000,000 rows in 20 Parquet files:

| query (limit 500, count + page) | matches | cold ms | warm ms median | warm ms p95 |
|---|---|---|---|---|
| event_type='emit' + 10% tick range | 35,092 | 47.9 | 52.7 | 60.7 |
| 10% tick range only | 100,100 | 34.0 | 36.2 | 45.1 |
| agent_id = 123 OR target_id = 123 | 987 | 49.9 | 50.6 | 62.9 |

### Checkpoints and branching (bench_branching.py)

_SYNTHETIC fixture data. `python benchmarks/server/bench_branching.py` (seed 0), 4 CPU (AMD EPYC), 15.64 GB, Python 3.11.17, 2026-12-06T00:49:47Z, 9 s wall._

Medians over repeats, client-observed HTTP latency:

| map | pop | pop at ckpt | checkpoint ms | checkpoint KB on disk | restore ms | fork ms | delete fork ms | restore == ckpt keyframe | fork == ckpt keyframe | repeats |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 64 | 128 | 5.6 | 50.5 | 6.5 | 6.2 | 2.8 | yes | yes | 7 |
| 64 | 256 | 512 | 7.2 | 70.1 | 8.4 | 8.9 | 4.0 | yes | yes | 7 |
| 64 | 1024 | 2,048 | 6.7 | 148.4 | 7.9 | 8.1 | 3.6 | yes | yes | 7 |
| 128 | 64 | 128 | 6.3 | 161.1 | 7.0 | 5.9 | 3.1 | yes | yes | 7 |
| 128 | 256 | 512 | 7.3 | 180.7 | 8.5 | 6.4 | 3.3 | yes | yes | 7 |
| 128 | 1024 | 2,048 | 7.6 | 259.0 | 7.8 | 6.3 | 3.1 | yes | yes | 7 |
| 256 | 64 | 128 | 7.9 | 603.5 | 8.8 | 6.6 | 3.4 | yes | yes | 7 |
| 256 | 256 | 512 | 7.6 | 623.0 | 8.3 | 7.6 | 2.9 | yes | yes | 7 |
| 256 | 1024 | 2,048 | 8.7 | 701.4 | 9.6 | 10.5 | 4.1 | yes | yes | 7 |


## Findings

### permessage-deflate, not the tick loop, is the 10-client limit on 4 vCPUs

10 clients with permessage-deflate (the `websockets` default, and what a browser negotiates):
`GET /worlds/{id}` latency p50 1.8-7.9 s, p95 up to 9.2 s, and 24k-54k messages dropped per 5 s
window per world. The same 10 clients with `compression=None`: GET p50 2.7-3.1 ms, p95 4.1-4.9 ms,
zero dropped messages, and the same or higher tick rate (238-414 vs 280-467 ticks/s). The hub's
own encode time stays at 1.3-1.9 % of wall time in every case, so the cost is not payload
encoding by the server: it is per-connection compression (server side in
`server/app.py:461` `ws.send_text`, plus two client processes decompressing on the same 4 vCPUs,
which the client is inside this measurement). At 30 ticks/s with the same 10 deflate clients
nothing saturates (GET p50 7-17 ms, no drops), so this bites only when the stream is pushed as
fast as the simulation can produce it. The tick loop itself is unaffected in all cases: the worker
thread keeps its rate, while the control plane (HTTP and client sockets) starves.

### Drop-to-keyframe holds the tick rate, but shifts cost onto the HTTP path

With one normal client plus one that sleeps 200 ms per message, the tick rate does not stall:
595 vs 686 ticks/s at 64/64, 308 vs 341 at 64/256, 607 vs 497 at 128/64, 302 vs 343 at 128/256
(single-client baseline is the `clients_1` case of the same map/population, 3 repeats, min-max
ranges overlap), while the server dropped 2.8k-6.0k messages and sent 44-93 keyframes per world in
the 5 s window. What does degrade is `GET /worlds/{id}` latency: p95 44-1866 ms, against p50
2.8-5.5 ms / p95 24-403 ms for the same map and population with a single client, because the
overflow path re-encodes a keyframe inside
`StreamHub.lock` (`server/streaming.py:139-147` calls `_keyframe_locked()` from `_put`, which runs
on the simulation worker thread while `stats()`/`keyframe()` need the same lock,
`server/streaming.py:290-298`). The normal client in that pair also lost messages (64-875 seq gaps
per window: its own queue reaches 64 when the loop is busy). A slow client that only costs
"one cached keyframe encode per tick" is optimistic: the cache is keyed on `seq`
(`server/streaming.py:207-216`), and `seq` advances twice per tick (delta + events), so each
overflow inside a tick re-encodes a full keyframe.

### `stats.dropped_messages` and `stats.keyframes_sent` are per current client, not cumulative

`server/streaming.py:296-297` sums the counters over `self.clients`, and
`unsubscribe` (`server/streaming.py:276-280`) discards the queue, so both numbers reset to 0 as
soon as the last client disconnects, and any client that disconnects takes its drop count with
it. Repro (no HTTP, no traffic shaping needed):

```python
import numpy as np
from server.adapters.base import RenderState
from server.streaming import StreamHub

hub = StreamHub(1, client_queue=4)
rs = RenderState(0, np.zeros((8, 8), np.uint8), np.zeros((1, 8, 8), np.uint8),
                 np.arange(2), np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32),
                 np.zeros((0, 2), np.float32))
hub.publish_keyframe(rs)
q, _ = hub.subscribe(None, None)
for i in range(4):
    hub.publish_status({"tick": 0, "i": i})
print(hub.stats()["dropped_messages"], hub.stats()["keyframes_sent"])   # 4 2
hub.unsubscribe(q)
print(hub.stats()["dropped_messages"], hub.stats()["keyframes_sent"])   # 0 0
```

The benchmarks therefore sample these counters while the clients are still attached, and report
them per window.

### Resource-grid deltas collapse to full grids on small maps

`deltas with full resources grid` in the table above: at 64x64 the quantised food grid changes in
more than `FULL_GRID_FRACTION` (25 %) of cells on 100 % of ticks during the early phase, so every
delta carries a whole resources array and the delta path saves nothing on a 4 KB grid. At 256x256
it is 0-18 %. This is the documented threshold behaving as designed for a fast-changing
resource, but it means delta bandwidth on small maps is grid-dominated: at 64/1024 the delta
alone is 97 KB/tick. Not a bug; worth knowing before tuning `FULL_GRID_FRACTION` or adding a
second resource channel.

### Event store is not a bottleneck

465k fixture rows at 858k rows/s including the Parquet flush (968k rows/s on the append path the
worker thread pays), 1M synthetic rows at 2.5-3.0M rows/s, 5.0-7.2 bytes per row on disk (snappy,
contract schema plus five extra columns). DuckDB over 1M rows in 20 files: `event_type` + 10 %
tick range 53 ms warm, tick range alone 36 ms, agent filter 51 ms - each of those is two scans
(`count(*)` then the page, `server/eventstore.py:305-336`), so roughly half of that is the count.

### Checkpoints, restore and fork are single-digit milliseconds

5.6-8.7 ms to checkpoint (50 KB-701 KB on disk), 6.5-9.6 ms to restore in place, 5.9-10.5 ms to
fork into a new world, all through HTTP, median of 7 repeats, for map 64-256 and 128-2048 live
agents. Restored and forked keyframes were array-identical to the keyframe at checkpoint time in
all 18 cells. At ~8 ms per checkpoint a world can be checkpointed every tick without
affecting tick rate materially (compare `last_tick_ms` of 1.1-3.9 ms in `bench_ticks.py`).


### `bench_mock_jax.py` - mock_jax adapter throughput

Same HTTP path as the other benchmarks but `adapter=mock_jax`: Engineer 2's pure-JAX mock
gridworld stepped inside the world's worker thread (one unbatched `jax.jit` step plus the host
transfer of the state used for events and the render view), with `agents.baselines` policies.
300 ticks per repeat, 3 repeats, seed 0.

| task | policy | map | pop | ticks/s median | ticks/s runs | first init s (JIT) | checkpoint ms | checkpoint KB |
|---|---|---|---|---|---|---|---|---|
| food_collection | random | 16 | 8 | 662.5 | 708, 662, 639 | 0.96 | 9.6 | 12.3 |
| food_collection | random | 64 | 64 | 534.3 | 502, 545, 534 | 0.64 | 7.8 | 54.7 |
| food_collection | heuristic | 64 | 64 | 184.7 | 168, 185, 188 | 0.01 | 29.4 | 54.7 |
| reproduction | random | 64 | 64 | 26.4 | 26, 26, 22 | 0.73 | 17.9 | 132.6 |
| food_collection | random | 128 | 256 | 20.2 | 20, 20, 20 | 0.74 | 17.9 | 195.9 |

Rows: `reproduction` at pop 64 gets 256 slots (the mock's 4x reproduction slots), and 128/256
means 256 slots. Direct profiling of the adapter (not through HTTP) puts the cost where the
size of the state is: 2.6 ms/tick at 64 slots (0.8 ms env.step, 0.7 ms policy) against ~45 ms at
256 slots (`reproduction` 256 slots 44.7 ms, `food_collection` 128x128/256 slots 39.8 ms), i.e.
the mock's per-tick work grows with slots and this CPU's XLA dispatch dominates. It is a
development mock, so these rates are a statement about the mock and this machine, not about
Engineer 1's simulation.

## Recommendation: no msgpack or binary framing yet

From the snapshot table:

* `msgpack_bin` (raw little-endian bytes instead of base64) cuts raw payload 20-25 % at every
  size (e.g. 239.9 -> 186.4 KB/tick at 256/1024 early; keyframe 212.7 -> 159.5 KB) and is at most
  0.16 ms/tick cheaper to encode than `json_b64` - a saving too small to justify a second wire
  format and a TS decoder.
* `msgpack_b64` (same base64 strings) saves 0.7-3.9 %: pointless.
* Plain JSON lists are the format to avoid, and the server already avoids them: 1.2-2.0x bigger
  and 1.5-4.4x slower to encode than base64 typed arrays (427.3 KB/tick and 2.81 ms at 256/1024
  early vs 239.9 KB and 0.97 ms).
* Compression is the real lever and it dwarfs framing: zlib level 6 takes the server format down
  1.9-3.4x (239.9 -> 93.7 KB/tick), and a deflate stream with context takeover does the same
  without per-message overhead. Binary framing would buy 25 % where compression buys 60-70 %.

So keep JSON envelopes with base64 typed arrays. The measured problem is not the format, it is
where the compression runs: at 10 clients pushed at maximum tick rate, per-message deflate on the
event loop costs seconds of HTTP latency (see Findings). If a deployment needs to cut bytes, the
cheaper options in order are (1) fewer/clamped tick rates for browser clients, (2) compression
moved off the event loop, (3) `msgpack_bin` - and only after those, protocol framing work.
Revisit binary framing when a payload is wanted at 30+ ticks/s for many clients over a constrained
link: at 256/1024 early phase the uncompressed stream is 57.6 Mbit/s per client, which is where a
25 % cut starts to matter.

### `bench_policy.py` - frozen trained policy vs the random baseline

A world driven by an Experiment 1 recurrent PPO checkpoint (`policy:
"checkpoint:exp1-food-collection-gru"`, `configs/game/policies.yaml`) against the same mock_jax
world driven by `agents.baselines.random_policy`. SYNTHETIC mock worlds; the checkpoint was
trained on the same mock task, so this measures orchestration cost, not learning.

```bash
# produce the checkpoint once (writes a gitignored directory), then see docs/game/integration.md
python -m experiments.exp1_run --task food_collection --arm d_gru_ppo --seed 1000

# population 128 through HTTP (same path as bench_mock_jax.py), 60 ticks x 3 repeats
python benchmarks/server/bench_policy.py --case 128:128
# population 1024 through WorldSession, one policy per process (each 1024-slot world needs
# ~5 GB, and two of them in one process exceed this machine's 14.1 GiB command cap)
python benchmarks/server/bench_policy.py --mode session --case 64:1024 --only random \
    --ticks-large 2 --repeats 2 --merge
python benchmarks/server/bench_policy.py --mode session --case 64:1024 --only trained \
    --ticks-large 2 --repeats 2 --merge
```

| mode | map | pop (slots) | policy | ticks/s median | runs | peak RSS | checkpoint KB |
|---|---|---|---|---|---|---|---|
| http | 128 | 128 | random baseline | 157.8 | 181.1, 157.8, 153.9 | - | 143 |
| http | 128 | 128 | trained (frozen GRU) | 81.8 | 81.8, 79.0, 97.8 | - | 173 |
| session | 64 | 128 | random baseline | 161.5 | 160.3, 161.5, 162.8 | 0.73 GB | 81 |
| session | 64 | 128 | trained (frozen GRU) | 117.7 | 14.5, 122.8, 117.7 | 0.93 GB | 112 |
| session | 64 | 1024 | random baseline | 0.80 | 0.85, 0.75 | 4.9 GB | 454 |
| session | 64 | 1024 | trained (frozen GRU) | 0.53 | 0.32, 0.74 | 5.2 GB | 693 |

Reading it:

* At 128 slots the trained policy costs ~2.3 ms/tick more than the masked-uniform baseline
  (8.5 vs 6.2 ms/tick in session mode; 12.2 vs 6.3 ms/tick through HTTP) - the recurrent
  forward pass on 128 agents, on a CPU with no vectorisation across agents beyond one batched
  call. The session rows still run at >100 ticks/s, so a 10-30 Hz browser session is not
  limited by the policy.
* At 1024 slots both policies are far below one tick per second and need ~5 GB: at that size the
  mock gridworld's per-tick work (proximity/observation over 1024 slots) dominates everything
  else, and the trained policy adds ~0.6 s/tick on top. The HTTP path did not complete a
  1024-slot world here (the process was killed at the machine's 14.1 GiB cap), which is why the
  1024 rows are session-mode; treat 0.5-0.8 ticks/s as a mock-environment limit on this
  4 vCPU box, not a property of the adapter.
* Checkpointing a trained world costs ~12-17 ms through HTTP and stores 173 KB at 128 slots
  (policy memory included), i.e. the same order as the baseline world.
