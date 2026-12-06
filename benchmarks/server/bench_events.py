"""Event store throughput, on-disk size and DuckDB query latency (SYNTHETIC fixture data).

1. fixture: events recorded from a fixture world (policy=random, aggregated movement telemetry,
   the server defaults) are appended tick by tick through BranchWriter, then flushed to
   Parquet. rows/s counts events + births over append time + flush time.
2. synthetic batches: 1M event rows with fixture-like types and payloads appended as batches of
   10k and 100k rows through BranchWriter, then flushed.
3. queries: EventStore.query (the code path behind GET /worlds/{id}/events) over the 1M-row
   10k-batch dataset: an event_type + tick-range filter and an agent filter
   (agent_id = ? OR target_id = ?), limit 500, cold first call plus repeats.
"""

from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import _common as C
import numpy as np

from server.adapters import create_policy, create_simulation
from server.adapters.base import BirthBatch, EventBatch
from server.eventstore import BranchMeta, EventStore
from server.telemetry import MovementTelemetry

FLUSH_ROWS = 50_000
TYPES = np.array(["consume", "emit", "movement_summary", "death"])
TYPE_P = np.array([0.45, 0.35, 0.18, 0.02])


def meta(world_id: int, branch: str) -> BranchMeta:
    kv = {"world_id": str(world_id), "branch_id": branch, "data_label": C.DATA_LABEL,
          "mock": "true", "adapter": "fixture", "seed": "0", "config_hash": "bench",
          "sim_version": "fixture-0.1.0", "policy_version": "fixture-random@bench",
          "experiment_id": "None", "checkpoint_ref": "None"}
    return BranchMeta(world_id, branch, None, C.DATA_LABEL, True, "fixture", kv)


def record_fixture(size: int, pop: int, ticks: int, seed: int
                   ) -> tuple[list[tuple[EventBatch, BirthBatch]], int]:
    sim = create_simulation("fixture", size, size, pop)
    policy = create_policy("random", sim.capabilities().observation_format)
    r0 = sim.reset(seed)
    policy.reset(seed)
    tel = MovementTelemetry("aggregated", 10)
    tel.prime(sim.render_state())
    out = [(r0.events, r0.births)]
    for _ in range(ticks):
        res = sim.step(policy.act(sim.observe()))
        mv = tel.observe(sim.render_state())
        out.append((EventBatch.concat([res.events, mv]), res.births))
    return out, sim.render_state().population


def synthetic_batch(rng: np.random.Generator, n: int, tick0: int, rows_per_tick: int,
                    agents: int) -> EventBatch:
    types = rng.choice(TYPES, size=n, p=TYPE_P)
    agent = rng.integers(0, agents, n)
    payload = []
    for t, x in zip(types.tolist(), rng.random(n).tolist(), strict=True):
        if t == "consume":
            payload.append(f'{{"amount":{round(x * 0.25, 4)},"resource":"food"}}')
        elif t == "emit":
            payload.append(f'{{"symbol":{int(x * 16)}}}')
        elif t == "death":
            payload.append(f'{{"age":{int(x * 2000)},"cause":"energy"}}')
        else:
            payload.append(f'{{"net_displacement":{x * 10:.3f},"path_length":{int(x * 30)},'
                           f'"ticks":10}}')
    return EventBatch(
        tick=tick0 + np.arange(n, dtype=np.int64) // rows_per_tick,
        event_type=types.tolist(), agent_id=agent.astype(np.int64),
        target_id=np.full(n, -1, np.int64),
        row=rng.integers(0, 128, n).astype(np.float32),
        col=rng.integers(0, 128, n).astype(np.float32), payload=payload,
    )


def write_run(root: Path, world_id: int, branch: str,
              batches: list[tuple[EventBatch, BirthBatch]]) -> dict[str, Any]:
    store = EventStore(root)
    try:
        w = store.open_branch(meta(world_id, branch), FLUSH_ROWS)
        rows = sum(len(e) + len(b) for e, b in batches)
        t = time.perf_counter()
        for ev, births in batches:
            w.append_events(ev)
            w.append_births(births)
        t_append = time.perf_counter() - t
        w.flush(wait=True)
        t_total = time.perf_counter() - t
    finally:
        store.close()
    d = root / f"world={world_id}" / f"branch={branch}"
    ev_rows = sum(len(e) for e, _ in batches)
    ev_bytes = C.dir_bytes(d / "events")
    return {"rows": rows, "event_rows": ev_rows, "append_s": t_append,
            "flush_s": t_total - t_append, "total_s": t_total, "rows_per_s": rows / t_total,
            "append_only_rows_per_s": rows / t_append, "event_files": len(list(
                (d / "events").glob("*.parquet"))),
            "events_disk_bytes": ev_bytes, "event_bytes_per_row": ev_bytes / max(1, ev_rows),
            "total_disk_bytes": C.dir_bytes(d)}


def time_query(store: EventStore, segs, where, repeats: int) -> dict[str, Any]:
    times, total, nrows = [], 0, 0
    for _ in range(repeats + 1):
        t = time.perf_counter()
        rows, total = store.query("events", segs, where, limit=500, offset=0)
        times.append((time.perf_counter() - t) * 1000)
        nrows = len(rows)
    warm = C.summarize(times[1:])
    return {"cold_ms": times[0], "warm_ms_median": warm["median"], "warm_ms_p95": warm["p95"],
            "warm_ms_min": warm["min"], "total_matches": total, "rows_returned": nrows,
            "times_ms": times}


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("rows_per_s", "append_only_rows_per_s", "append_s", "flush_s", "total_s")
    out = {k + "_median": statistics.median(r[k] for r in runs) for k in keys}
    out.update(rows=runs[0]["rows"], event_bytes_per_row=runs[0]["event_bytes_per_row"],
               event_files=runs[0]["event_files"], repeats=len(runs))
    return out


def main() -> None:
    args = C.parser("bench_events", __doc__).parse_args()
    started = time.time()
    repeats = 1 if args.quick else 3
    q_repeats = 3 if args.quick else 20
    fx_size, fx_pop = 128, 256
    fx_ticks = 300 if args.quick else 2000
    total_rows = 100_000 if args.quick else 1_000_000
    rows_per_tick, agents = 100, 1000
    rng = np.random.default_rng(args.seed)
    raw: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="godspeed-bench-events-") as tmp:
        root = Path(tmp)
        t = time.perf_counter()
        fx, fx_pop_end = record_fixture(fx_size, fx_pop, fx_ticks, args.seed)
        record_s = time.perf_counter() - t
        types: dict[str, int] = {}
        for ev, _ in fx:
            for x in ev.event_type:
                types[x] = types.get(x, 0) + 1
        runs = [write_run(root / f"fx{i}", 1, f"br-fx{i}", fx) for i in range(repeats)]
        raw["fixture"] = {"map": fx_size, "population_config": fx_pop, "ticks": fx_ticks,
                          "population_end": fx_pop_end, "record_s": record_s,
                          "event_type_counts": types, "runs": runs}
        summary["fixture"] = {**summarize_runs(runs), "map": fx_size, "population": fx_pop,
                              "ticks": fx_ticks,
                              "rows_per_tick_mean": runs[0]["rows"] / (fx_ticks + 1)}

        query_root = None
        for bsize in (10_000, 100_000):
            n = max(1, total_rows // bsize)
            batches = [(synthetic_batch(rng, bsize, i * bsize // rows_per_tick, rows_per_tick,
                                        agents), BirthBatch.empty()) for i in range(n)]
            runs = []
            for i in range(repeats):
                d = root / f"syn{bsize}_{i}"
                runs.append(write_run(d, 2, f"br-syn{bsize}", batches))
                if bsize == 10_000 and i == 0:
                    query_root = d
            raw[f"synthetic_{bsize}"] = {"batch_rows": bsize, "batches": n, "runs": runs}
            summary[f"synthetic_{bsize}"] = {**summarize_runs(runs), "batch_rows": bsize,
                                             "batches": n}
            del batches

        store = EventStore(query_root)
        try:
            segs = [(2, "br-syn10000", None)]
            max_tick = total_rows // rows_per_tick - 1
            lo, hi = int(max_tick * 0.4), int(max_tick * 0.5)
            filt = [("tick >= ?", [lo]), ("tick <= ?", [hi]),
                    ("list_contains(?, event_type)", [["emit"]])]
            agent_id = 123
            agent = [("(agent_id = ? OR target_id = ?)", [agent_id, agent_id])]
            qf = time_query(store, segs, filt, q_repeats)
            qa = time_query(store, segs, agent, q_repeats)
            q_all_tick = time_query(store, segs, [("tick >= ?", [lo]), ("tick <= ?", [hi])],
                                    q_repeats)
        finally:
            store.close()
        dataset = {"rows": total_rows, "ticks": max_tick + 1, "agents": agents,
                   "files": len(list((query_root / "world=2/branch=br-syn10000/events")
                                     .glob("*.parquet")))}
        raw["queries"] = {"dataset": dataset,
                          "event_type_and_tick_range": {"tick_from": lo, "tick_to": hi,
                                                        "event_type": ["emit"], **qf},
                          "tick_range_only": {"tick_from": lo, "tick_to": hi, **q_all_tick},
                          "agent": {"agent_id": agent_id, **qa}}
        summary["queries"] = {
            "dataset_rows": total_rows, "dataset_files": dataset["files"],
            "event_type_and_tick_range": {k: qf[k] for k in (
                "cold_ms", "warm_ms_median", "warm_ms_p95", "total_matches")},
            "tick_range_only": {k: q_all_tick[k] for k in (
                "cold_ms", "warm_ms_median", "warm_ms_p95", "total_matches")},
            "agent": {k: qa[k] for k in ("cold_ms", "warm_ms_median", "warm_ms_p95",
                                         "total_matches")},
        }

    config = {"flush_rows": FLUSH_ROWS, "repeats": repeats, "query_repeats": q_repeats,
              "fixture": {"map": fx_size, "population": fx_pop, "ticks": fx_ticks,
                          "policy": "random", "movement_telemetry": "aggregated every 10"},
              "synthetic": {"total_rows": total_rows, "batch_sizes": [10_000, 100_000],
                            "rows_per_tick": rows_per_tick, "agents": agents,
                            "event_type_mix": dict(zip(TYPES.tolist(), TYPE_P.tolist(),
                                                       strict=True))},
              "query": {"limit": 500, "api": "EventStore.query (GET /worlds/{id}/events path, "
                        "without HTTP)"}}
    notes = [
        "rows_per_s includes BranchWriter appends on the caller thread and flush(wait=True) "
        "until every Parquet file is written by the writer thread.",
        "append_only_rows_per_s is what the simulation worker thread pays per row.",
        "event_bytes_per_row = size of the events/ Parquet files / event rows (snappy, "
        "contract schema + extra columns).",
        "Each query issues a count(*) and a page query (limit 500) as EventStore.query does.",
        "Fixture rows are SYNTHETIC; synthetic batches are generated with fixture-like types.",
    ]
    C.write_result(args, "bench_events", config, raw, summary, started, notes)
    print(C.dump(summary))


if __name__ == "__main__":
    main()
