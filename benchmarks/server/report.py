"""Render markdown tables from benchmarks/server/results/*.json (SYNTHETIC fixture data)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FORMATS = ("json_b64", "json_lists", "json_numpy", "msgpack_b64", "msgpack_bin")


def f(v: Any, nd: int = 1) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and v != v:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.{nd}f}"


def kb(v: Any) -> str:
    return "n/a" if v is None else f"{v / 1000:,.1f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def header(doc: dict[str, Any]) -> str:
    m = doc["machine"]
    q = " **QUICK RUN, not for reporting**" if doc["quick"] else ""
    return (f"_{doc['data_label']} fixture data. `{doc['command']}` (seed {doc['seed']}), "
            f"{m['cpu_count']} CPU ({m['cpu_model']}), {m['mem_total_gb']} GB, "
            f"Python {m['python']}, {doc['started_utc'][:19]}Z, "
            f"{doc['wall_seconds']:.0f} s wall.{q}_")


def ticks(doc: dict[str, Any]) -> str:
    rows = []
    for r in doc["summary"]:
        rate = "max" if r.get("tick_rate_hz") is None else f"{r['tick_rate_hz']:g} Hz"
        rows.append([
            str(r["map"]), str(r["population_config"]), r["case"], rate,
            f"{f(r['ticks_per_s_median'])} ({f(r['ticks_per_s_min'], 0)}-"
            f"{f(r['ticks_per_s_max'], 0)})",
            f(r.get("ticks_per_s_via_get_median")),
            f(r.get("normal_client_msgs_per_s_mean"), 0),
            f(r.get("normal_client_mb_per_s_mean"), 2),
            f"{f(r.get('normal_client_lag_ms_p50_median'), 0)} / "
            f"{f(r.get('normal_client_lag_ms_p95_median'), 0)}",
            f"{f(r['get_world_latency_ms_p50'], 0)} / {f(r['get_world_latency_ms_p95'], 0)}",
            f"{f(r['dropped_messages_window_median'], 0)} / "
            f"{f(r['keyframes_sent_window_median'], 0)}",
            f(r["population_end_median"], 0),
        ])
    t1 = table(["map", "pop", "case", "rate", "ticks/s median (min-max)", "ticks/s via GET",
                "msg/s per client", "MB/s per client", "client lag ms p50 / p95",
                "GET /worlds ms p50 / p95", "dropped / keyframes (window)", "pop end"], rows)
    slow = []
    by = {(r["map"], r["population_config"], r["case"]): r for r in doc["summary"]}
    for (m, p, c), r in by.items():
        if c != "slow_1_plus_1":
            continue
        base = by.get((m, p, "clients_1"), {})
        slow.append([
            str(m), str(p), f(base.get("ticks_per_s_median")), f(r["ticks_per_s_median"]),
            f(r.get("normal_client_msgs_per_s_mean"), 0),
            f(r.get("normal_client_seq_gap_messages_mean"), 0),
            f(r.get("slow_client_msgs_per_s_mean")),
            f(r.get("slow_client_keyframes_received_mean")),
            f"{f(r.get('slow_client_lag_ms_p50_median'), 0)} / "
            f"{f(r.get('slow_client_lag_ms_max'), 0)}",
            f"{f(r['dropped_messages_window_median'], 0)} / "
            f"{f(r['keyframes_sent_window_median'], 0)}",
        ])
    t2 = table(["map", "pop", "ticks/s, 1 client", "ticks/s, 1 normal + 1 slow",
                "normal msg/s", "normal client seq gaps", "slow msg/s",
                "slow keyframes received", "slow lag ms p50 / max",
                "dropped / keyframes (window)"], slow)
    return f"{header(doc)}\n\n{t1}\n\nSlow client (sleeps 200 ms per message):\n\n{t2}"


def snapshot(doc: dict[str, Any]) -> str:
    rows, fmt_rows, enc_rows = [], [], []
    for r in doc["summary"]:
        key = [str(r["map"]), str(r["population_config"]), r["phase"]]
        rows.append(key + [
            f(r["population_end"]), kb(r["keyframe_bytes"]), kb(r["bytes_per_tick_mean"]),
            kb(r["bytes_per_tick_p95"]), kb(r["delta_bytes_per_tick_mean"]),
            kb(r["events_bytes_per_tick_mean"]),
            f(r["kbit_per_s_at_10hz"] / 1000, 2), f(r["kbit_per_s_at_30hz"] / 1000, 2),
            f(r["resources_full_fraction"] * 100, 0),
        ])
        fmt_rows.append(key + [f"{kb(r[x]['bytes_per_tick_mean'])} / "
                               f"{kb(r[x]['zlib6_bytes_per_tick_mean'])}" for x in FORMATS]
                        + [f(r["json_b64"]["zlib6_ratio"], 2),
                           kb(r["json_b64"]["pmd_stream_bytes_per_tick_mean"]),
                           f"{kb(r['json_b64']['keyframe_bytes'])} / "
                           f"{kb(r['msgpack_bin']['keyframe_bytes'])}"])
        enc_rows.append(key + [f"{f(r[x]['encode_ms_per_tick_mean'], 2)} / "
                               f"{f(r[x]['zlib6_ms_per_tick_mean'], 2)}" for x in FORMATS]
                        + [f(r["server_encode_ms_per_tick"], 2)])
    t1 = table(["map", "pop", "phase", "pop end", "keyframe KB", "KB/tick mean", "KB/tick p95",
                "delta KB/tick", "events KB/tick", "Mbit/s @10 t/s", "Mbit/s @30 t/s",
                "% deltas with full resources grid"], rows)
    t2 = table(["map", "pop", "phase"] + [f"{x} KB/tick raw / zlib6" for x in FORMATS]
               + ["json_b64 zlib6 ratio", "json_b64 deflate-stream KB/tick",
                  "keyframe KB json_b64 / msgpack_bin"], fmt_rows)
    t3 = table(["map", "pop", "phase"] + [f"{x} ms/tick encode / zlib6" for x in FORMATS]
               + ["server orjson ms/tick (hub)"], enc_rows)
    return (f"{header(doc)}\n\nKeyframe size and stream bandwidth (server format, one client, "
            f"before transport compression):\n\n{t1}\n\nPayload per tick by format "
            f"(raw / zlib level 6 per message):\n\n{t2}\n\nEncode cost per tick by format "
            f"(encode / zlib6 compress, ms):\n\n{t3}")


def events(doc: dict[str, Any]) -> str:
    s = doc["summary"]
    rows = []
    for name in ("fixture", "synthetic_10000", "synthetic_100000"):
        r = s[name]
        label = (f"fixture world map {r['map']} pop {r['population']}, {r['ticks']} ticks"
                 if name == "fixture" else f"synthetic batches of {r['batch_rows']:,} rows")
        rows.append([label, f(r["rows"]), f(r["rows_per_s_median"], 0),
                     f(r["append_only_rows_per_s_median"], 0),
                     f(r["flush_s_median"] * 1000, 0), f(r["event_bytes_per_row"], 2),
                     f(r["event_files"])])
    t1 = table(["workload", "rows", "rows/s incl. Parquet flush", "rows/s append only",
                "final flush ms", "bytes/row on disk (events)", "files"], rows)
    q = s["queries"]
    qrows = []
    for name, label in (("event_type_and_tick_range", "event_type='emit' + 10% tick range"),
                        ("tick_range_only", "10% tick range only"),
                        ("agent", "agent_id = 123 OR target_id = 123")):
        r = q[name]
        qrows.append([label, f(r["total_matches"]), f(r["cold_ms"]), f(r["warm_ms_median"]),
                      f(r["warm_ms_p95"])])
    t2 = table(["query (limit 500, count + page)", "matches", "cold ms", "warm ms median",
                "warm ms p95"], qrows)
    return (f"{header(doc)}\n\n{t1}\n\nDuckDB queries over {q['dataset_rows']:,} rows in "
            f"{q['dataset_files']} Parquet files:\n\n{t2}")


def branching(doc: dict[str, Any]) -> str:
    rows = [[str(r["map"]), str(r["population_config"]), f(r["population_end"]),
             f(r["checkpoint_ms_median"]), kb(r["size_bytes_on_disk_median"]),
             f(r["restore_ms_median"]), f(r["fork_ms_median"]), f(r["delete_fork_ms_median"]),
             f(r["restore_matches"]), f(r["fork_matches"]), str(r["repeats"])]
            for r in doc["summary"]]
    t = table(["map", "pop", "pop at ckpt", "checkpoint ms", "checkpoint KB on disk",
               "restore ms", "fork ms", "delete fork ms", "restore == ckpt keyframe",
               "fork == ckpt keyframe", "repeats"], rows)
    return f"{header(doc)}\n\nMedians over repeats, client-observed HTTP latency:\n\n{t}"


def mock_jax(doc: dict[str, Any]) -> str:
    rows = [[r["task"], r["policy"], str(r["map"]), str(r["population"]),
             f(r["ticks_per_s_median"]),
             ", ".join(f"{v:,.0f}" for v in r["ticks_per_s_all"]),
             f(r["first_init_s"], 2), f(r["checkpoint_s"] * 1000, 1),
             f"{r['checkpoint_bytes'] / 1000:,.1f}"] for r in doc["rows"]]
    t = table(["task", "policy", "map", "pop", "ticks/s median", "ticks/s runs",
               "first init s (JIT)", "checkpoint ms", "checkpoint KB"], rows)
    return (f"_{doc['data_label']} mock_jax data (Engineer 2's JAX mock gridworld). "
            f"`{doc['command']}`, seed {doc['seed']}, {doc['ticks_per_repeat']} ticks per repeat, "
            f"{doc['repeats']} repeats. One world per step through the HTTP API, no stream "
            f"clients._\n\n"
            f"_First init includes XLA compilation of reset/step for that env config; later "
            f"worlds with the same config reuse the compiled functions._\n\n{t}")


RENDER = {"mock_jax": ("mock_jax adapter throughput (bench_mock_jax.py)", mock_jax),
          "bench_ticks": ("Tick throughput (bench_ticks.py)", ticks),
          "bench_snapshot": ("Snapshot and stream bandwidth (bench_snapshot.py)", snapshot),
          "bench_events": ("Event store (bench_events.py)", events),
          "bench_branching": ("Checkpoints and branching (bench_branching.py)", branching)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=HERE / "results")
    args = ap.parse_args()
    docs = {}
    for p in sorted(args.results.glob("*.json")):
        d = json.loads(p.read_text())
        docs[d["benchmark"]] = d
    for name, (title, fn) in RENDER.items():
        if name in docs:
            print(f"### {title}\n\n{fn(docs[name])}\n")


if __name__ == "__main__":
    main()
