"""Analytics query/analysis latency vs number of events (SYNTHETIC data, this machine only).

Writes a SYNTHETIC store in the server layout for each size, then times read-only queries and
analyses from a fresh process. Usage:

    python benchmarks/emergence/bench_latency.py --sizes 1e5 1e6 1e7 \
        --out benchmarks/emergence/results/latency.json

Each size runs in its own subprocess so peak RSS is per size. Numbers are wall-clock seconds on
the machine that ran the script (recorded in the output); they are not projections.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

EVENTS_PER_EPISODE = 13.6  # approx. rows per communication episode incl. background/move rows


def build(n_events: int, data_dir: str, seed: int) -> dict:
    from mocks.analytics_fixtures import mixed

    t = time.perf_counter()
    bundle = mixed.generate_scaled(n_events, seed=seed)
    gen_s = time.perf_counter() - t
    t = time.perf_counter()
    src = bundle.write(data_dir)
    write_s = time.perf_counter() - t
    return {"source": src, "rows": bundle.events.height, "generate_s": gen_s, "write_s": write_s}


def measure(src: dict, max_full_rows: int = 3_000_000) -> dict:
    """Time read-only queries and analyses. Above ``max_full_rows`` the expensive
    permutation-based domain detectors are skipped (documented machine limit) and only the query
    layer plus the communication detector are measured."""
    import polars as pl

    from emergence import communication, features, pipeline
    from emergence.api import analyze
    from emergence.store import EventStore

    out: dict[str, float] = {}

    def timed(name, fn):
        t = time.perf_counter()
        try:
            r = fn()
        except (MemoryError, RuntimeError) as e:  # incl. AnalysisTooLarge: documented limits
            out[name] = float("nan")
            out[f"{name}__failed"] = f"{type(e).__name__}: {e}"[:160]
            return None
        out[name] = time.perf_counter() - t
        return r

    store = timed("open_store", lambda: EventStore.from_source(src))
    timed(
        "count_by_type_polars", lambda: store.scan("events").group_by("event_type").len().collect()
    )
    con = store.duckdb()
    timed(
        "count_by_type_duckdb",
        lambda: con.execute("select event_type, count(*) from events group by 1").fetchall(),
    )
    timed(
        "tick_histogram_duckdb",
        lambda: con.execute(
            "select tick // 100 as b, count(*) from events group by 1 order by 1"
        ).fetchall(),
    )
    timed(
        "agent_lookup_duckdb",
        lambda: con.execute(
            "select * from events where agent_id = 5 order by tick limit 1000"
        ).fetchall(),
    )
    timed("data_label", store.data_label)
    timed("extract_messages", lambda: features.messages(store))
    timed("extract_positions", lambda: features.positions(store, every=10))
    timed(
        "detect_candidate_signaling_protocol",
        lambda: communication.detect_candidate_signaling_protocol(store),
    )
    for mod in ("social", "economic", "technology", "culture", "genealogy"):
        try:
            m = __import__(f"emergence.{mod}", fromlist=["DETECTORS"])
        except ModuleNotFoundError:
            continue
        dets = getattr(m, "DETECTORS", ())
        for det in dets.values() if isinstance(dets, dict) else dets:
            fresh = EventStore.from_source(src)
            timed(f"{mod}.{det.__name__}", lambda d=det, s=fresh: d(s))
    fresh = EventStore.from_source(src)
    timed("pipeline_run_all_detectors", lambda: pipeline.run(fresh))
    timed("api_analyze_analytics", lambda: analyze("analytics", src))
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out["rows_read"] = int(store.scan("events").select(pl.len()).collect().item())
    return out


def child(n_events: int, seed: int, keep: str | None) -> dict:
    d = keep or tempfile.mkdtemp(prefix="bench_emergence_")
    try:
        info = build(n_events, d, seed)
        res = measure(info["source"])
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)
        return {
            "target_events": n_events,
            "rows": info["rows"],
            "generate_s": info["generate_s"],
            "write_s": info["write_s"],
            "parquet_mb": size / 2**20,
            **res,
        }
    finally:
        if keep is None:
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=float, default=[1e5, 1e6, 1e7])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/emergence/results/latency.json")
    ap.add_argument("--md", default="docs/analytics/benchmarks.md")
    ap.add_argument("--child", type=float, default=None)
    args = ap.parse_args()
    if args.child is not None:
        print(json.dumps(child(int(args.child), args.seed, None)))
        return
    rows = []
    for n in args.sizes:
        t = time.perf_counter()
        r = subprocess.run(
            [sys.executable, __file__, "--child", str(n), "--seed", str(args.seed)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            rows.append({"target_events": int(n), "error": r.stderr[-2000:]})
        else:
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
        rows[-1]["wall_s_total"] = time.perf_counter() - t
        print(json.dumps(rows[-1]), flush=True)
    meta = {
        "command": " ".join([os.path.relpath(sys.executable), *sys.argv]),
        "seed": args.seed,
        "data_label": "SYNTHETIC",
        "machine": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "date": time.strftime("%Y-%m-%d"),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"meta": meta, "results": rows}, fh, indent=1)
    with open(args.md, "w") as fh:
        fh.write(to_markdown(meta, rows))


def to_markdown(meta: dict, rows: list[dict]) -> str:
    ok = [r for r in rows if "error" not in r]
    keys = [k for k in ok[0] if k not in ("target_events",)] if ok else []
    head = ["metric"] + [f"{r['rows']:,} rows" for r in ok]
    lines = [
        "# Analytics latency vs events (SYNTHETIC store, measured)",
        "",
        "Generated by `benchmarks/emergence/bench_latency.py`; do not edit by hand.",
        "",
        f"- command: `{meta['command']}`",
        f"- seed: {meta['seed']}; data: SYNTHETIC mixed fixture store (server layout, 4 worlds)",
        f"- machine: {meta['machine']}; date: {meta['date']}",
        "- seconds of wall-clock time in a fresh process per size, unless the metric says MB/rows;"
        " CPU only, numbers are for this machine and are not projections.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for k in keys:
        cells = []
        for r in ok:
            v = r.get(k)
            if v is None:
                cells.append("")
            elif isinstance(v, bool | int):
                cells.append(f"{v:,}")
            elif isinstance(v, float):
                cells.append("failed" if v != v else f"{v:.3f}")
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    for r in rows:
        if "error" in r:
            lines += ["", f"Size {r['target_events']:,} failed: `{r['error'][-300:]}`"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
