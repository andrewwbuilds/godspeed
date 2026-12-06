"""Storage probe: append-only SimulationEvent log. All data is SYNTHETIC.

Generates SimulationEvent-shaped rows (contract columns plus extra `amount` and `data_label`
columns), appends them in per-flush batches to (1) hive-partitioned Parquet
(world_id=/tick_bucket=/part-*.parquet), (2) a native DuckDB table and (3) an indexed
SQLite table, then times representative analytics queries (median of repeats) in DuckDB
over Parquet, DuckDB native, Polars lazy and SQLite. DuckDB and Polars results are
materialized as Arrow/DataFrames; SQLite results as Python tuples (its native result
form). Also compacts the small Parquet files and checks DuckDB's cross-process locking.

Run:
  uv run --with numpy --with pyarrow --with duckdb --with polars \
      python docs/game/probes/storage_probe.py --seed 0 --rows 10000000 --out /tmp/storage_probe
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

TYPES = np.array(["move", "consume", "emit", "pickup", "give", "attack", "death"])
PROBS = np.array([0.60, 0.15, 0.12, 0.05, 0.04, 0.03, 0.01])
WORLDS = 8
TICKS = 50_000
BUCKET = 10_000
FLUSH_TICKS = 1_000
AGENTS = 5_000


def make_batch(rng: np.random.Generator, world: int, t0: int, n: int) -> pa.Table:
    tick = np.sort(rng.integers(t0, t0 + FLUSH_TICKS, n)).astype(np.int64)
    etype = TYPES[rng.choice(len(TYPES), n, p=PROBS)]
    agent = rng.integers(0, AGENTS, n).astype(np.int64)
    social = (etype == "give") | (etype == "attack")
    give = etype == "give"
    target = np.where(social, rng.integers(0, AGENTS, n), 0).astype(np.int64)
    amount = np.round(rng.gamma(2.0, 1.5, n), 2).astype(np.float32)
    payload = np.where(give, np.char.mod('{"amount": %.2f}', amount), "{}")
    loc = rng.integers(0, 256, (n, 2)).astype(np.float32).ravel()
    return pa.table(
        {
            "schema_version": pa.array(np.full(n, "0.1.0")),
            "world_id": pa.array(np.full(n, world, dtype=np.int32)),
            "tick": tick,
            "event_type": pa.array(etype),
            "agent_id": agent,
            "target_id": pa.array(target, mask=~social),
            "location": pa.FixedSizeListArray.from_arrays(pa.array(loc), 2),
            "payload": pa.array(payload),
            "amount": pa.array(amount, mask=~give),
            "data_label": pa.array(np.full(n, "SYNTHETIC")),
        }
    )


def to_sqlite_rows(t: pa.Table) -> list[tuple]:
    loc = t.column("location").combine_chunks().flatten().to_numpy().reshape(-1, 2)
    cols = [
        t.column(c).to_pylist()
        for c in ["world_id", "tick", "event_type", "agent_id", "target_id", "payload", "amount"]
    ]
    return list(zip(*cols, loc[:, 0].tolist(), loc[:, 1].tolist(), strict=True))


def median_time(fn: Callable[[], object], repeats: int) -> tuple[float, float, object]:
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return times[0], statistics.median(times), out


def build(args: argparse.Namespace, root: Path) -> dict[str, float]:
    rng = np.random.default_rng(args.seed)
    pq_dir, db_path, sl_path = root / "events", root / "events.duckdb", root / "events.sqlite"
    con = duckdb.connect(str(db_path))
    sl = sqlite3.connect(sl_path)
    sl.execute("PRAGMA journal_mode=WAL")
    sl.execute("PRAGMA synchronous=NORMAL")
    sl.execute(
        "CREATE TABLE events (world_id INT, tick INT, event_type TEXT, agent_id INT,"
        " target_id INT, payload TEXT, amount REAL, loc_r REAL, loc_c REAL)"
    )
    per_flush = args.rows // (WORLDS * (TICKS // FLUSH_TICKS))
    t = {"gen": 0.0, "parquet": 0.0, "duckdb": 0.0, "sqlite": 0.0, "rows": 0, "files": 0}
    for t0 in range(0, TICKS, FLUSH_TICKS):
        for w in range(WORLDS):
            s = time.perf_counter()
            batch = make_batch(rng, w, t0, per_flush)
            t["gen"] += time.perf_counter() - s
            s = time.perf_counter()
            part = pq_dir / f"world_id={w}" / f"tick_bucket={t0 // BUCKET}"
            part.mkdir(parents=True, exist_ok=True)
            tmp = part / f".part-{t0:07d}.parquet.tmp"
            pq.write_table(batch.drop_columns(["world_id"]), tmp, compression="zstd")
            tmp.rename(part / f"part-{t0:07d}.parquet")
            t["parquet"] += time.perf_counter() - s
            s = time.perf_counter()
            if t["rows"] == 0:
                con.execute("CREATE TABLE events AS SELECT * FROM batch")
            else:
                con.execute("INSERT INTO events SELECT * FROM batch")
            t["duckdb"] += time.perf_counter() - s
            s = time.perf_counter()
            sl.executemany("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?)", to_sqlite_rows(batch))
            sl.commit()
            t["sqlite"] += time.perf_counter() - s
            t["rows"] += batch.num_rows
            t["files"] += 1
    s = time.perf_counter()
    sl.execute("CREATE INDEX ix_type_tick ON events(event_type, world_id, tick)")
    sl.execute("CREATE INDEX ix_world_tick ON events(world_id, tick)")
    sl.execute("CREATE INDEX ix_agent ON events(world_id, agent_id, tick)")
    sl.execute("ANALYZE")
    sl.commit()
    t["sqlite_index"] = time.perf_counter() - s
    sl.close()
    con.close()
    t["per_flush"] = per_flush
    return t


def compact(root: Path) -> float:
    s = time.perf_counter()
    src, dst = root / "events", root / "events_compact"
    for part in sorted(src.glob("world_id=*/tick_bucket=*")):
        out = dst / part.relative_to(src)
        out.mkdir(parents=True, exist_ok=True)
        tbl = pq.read_table(sorted(part.glob("part-*.parquet")))
        pq.write_table(tbl, out / "part-0.parquet", compression="zstd", row_group_size=1 << 20)
    return time.perf_counter() - s


def lock_check(db_path: Path) -> list[str]:
    con = duckdb.connect(str(db_path))
    out = []
    for ro in (False, True):
        code = f"import duckdb; duckdb.connect({str(db_path)!r}, read_only={ro}); print('ok')"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        msg = (r.stdout.strip() or r.stderr.strip().splitlines()[-1])[:140]
        out.append(f"second process read_only={ro} while writer open -> {msg}")
    con.close()
    return out


def queries(root: Path, compacted: bool) -> dict[str, dict[str, Callable[[], object]]]:
    glob = str(root / ("events_compact" if compacted else "events") / "**" / "*.parquet")
    src = f"read_parquet('{glob}', hive_partitioning=true)"
    q = {
        "Q1 counts by type per 1k-tick window": (
            "SELECT world_id, tick // 1000 AS win, event_type, count(*) AS n FROM {s} GROUP BY ALL"
        ),
        "Q2 give aggregates per (agent,target), promoted column": (
            "SELECT world_id, agent_id, target_id, sum(amount) AS total, count(*) AS n FROM {s} "
            "WHERE event_type = 'give' GROUP BY ALL"
        ),
        "Q2j same, amount parsed from JSON payload": (
            "SELECT world_id, agent_id, target_id, "
            "sum(CAST(json_extract(payload, '$.amount') AS DOUBLE)) AS total, count(*) AS n "
            "FROM {s} WHERE event_type = 'give' GROUP BY ALL"
        ),
        "Q3 time-range scan (world 3, 1k ticks)": (
            "SELECT count(*) AS n, count(DISTINCT agent_id) AS agents FROM {s} "
            "WHERE world_id = 3 AND tick BETWEEN 20000 AND 20999"
        ),
        "Q4 one agent's history": (
            "SELECT tick, event_type FROM {s} WHERE world_id = 5 AND agent_id = 1234 ORDER BY tick"
        ),
    }
    lf = pl.scan_parquet(glob, hive_partitioning=True)
    gk = ["world_id", "agent_id", "target_id"]
    give = lf.filter(pl.col("event_type") == "give")
    amt_json = pl.col("payload").str.json_path_match("$.amount").cast(pl.Float64)
    polars_q = [
        lf.group_by("world_id", (pl.col("tick") // 1000).alias("win"), "event_type").len(),
        give.group_by(gk).agg(pl.col("amount").sum().alias("total"), pl.len().alias("n")),
        give.group_by(gk).agg(amt_json.sum().alias("total"), pl.len().alias("n")),
        lf.filter((pl.col("world_id") == 3) & pl.col("tick").is_between(20000, 20999)).select(
            pl.len().alias("n"), pl.col("agent_id").n_unique().alias("agents")
        ),
        lf.filter((pl.col("world_id") == 5) & (pl.col("agent_id") == 1234))
        .select("tick", "event_type")
        .sort("tick"),
    ]
    ddb = duckdb.connect()
    nat = duckdb.connect(str(root / "events.duckdb"), read_only=True)
    sl = sqlite3.connect(root / "events.sqlite")
    tag = " (compacted)" if compacted else " (small files)"
    out: dict[str, dict[str, Callable[[], object]]] = {}
    for (name, sql), plq in zip(q.items(), polars_q, strict=True):
        engines = {
            "duckdb/parquet" + tag: lambda sql=sql: (
                ddb.sql(sql.format(s=src)).to_arrow_table().num_rows
            ),
            "polars lazy" + tag: lambda plq=plq: plq.collect().height,
        }
        if not compacted:
            sl_sql = sql.replace("GROUP BY ALL", "GROUP BY 1, 2, 3").replace("//", "/")
            engines["duckdb native table"] = lambda sql=sql: (
                nat.sql(sql.format(s="events")).to_arrow_table().num_rows
            )
            engines["sqlite indexed"] = lambda s2=sl_sql: len(
                sl.execute(s2.format(s="events")).fetchall()
            )
        out[name] = engines
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=10_000_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="/tmp/storage_probe")
    args = ap.parse_args()
    root = Path(args.out)
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    libs = ["numpy", "pyarrow", "duckdb", "polars"]
    print("DATA: SYNTHETIC. python", platform.python_version(), "sqlite", sqlite3.sqlite_version)
    print("versions:", {lib: version(lib) for lib in libs})
    print(
        f"seed={args.seed} rows={args.rows:,} worlds={WORLDS} ticks={TICKS} "
        f"flush_every={FLUSH_TICKS} ticks repeats={args.repeats}"
    )

    b = build(args, root)
    n = b["rows"]
    print(f"\n## Batched appends: {n:,} rows in {b['files']} flushes of {b['per_flush']:,} rows\n")
    print("| sink | total s | rows/s |")
    print("|---|---:|---:|")
    print(f"| (generation, numpy) | {b['gen']:.1f} | {n / b['gen']:,.0f} |")
    for k in ("parquet", "duckdb", "sqlite"):
        print(f"| {k} | {b[k]:.1f} | {n / b[k]:,.0f} |")
    print(f"| sqlite CREATE INDEX x3 + ANALYZE (after load) | {b['sqlite_index']:.1f} | |")
    ct = compact(root)
    sizes = {
        "parquet small files": sum(p.stat().st_size for p in (root / "events").rglob("*.parquet")),
        "parquet compacted": sum(
            p.stat().st_size for p in (root / "events_compact").rglob("*.parquet")
        ),
        "duckdb file": (root / "events.duckdb").stat().st_size,
        "sqlite file (with indexes)": (root / "events.sqlite").stat().st_size,
    }
    print(f"\ncompaction into one file per partition: {ct:.1f} s")
    print("\n| store | MB on disk |\n|---|---:|")
    for k, v in sizes.items():
        print(f"| {k} | {v / 1e6:,.0f} |")
    print("\n## DuckDB cross-process locking\n")
    for line in lock_check(root / "events.duckdb"):
        print("-", line)

    print("\n## Queries (seconds; first run and median of repeats; result rows)\n")
    print("| query | engine | first s | median s | rows |")
    print("|---|---|---:|---:|---:|")
    for compacted in (False, True):
        for qname, engines in queries(root, compacted).items():
            for ename, fn in engines.items():
                first, med, rows = median_time(fn, args.repeats)
                print(f"| {qname} | {ename} | {first:.3f} | {med:.3f} | {rows:,} |")


if __name__ == "__main__":
    main()
