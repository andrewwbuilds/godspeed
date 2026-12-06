"""Append-only Parquet event store with a DuckDB query layer.

Layout (Hive-style partitions; one writer per branch, never rewritten)::

    <root>/world=<world_id>/branch=<branch_id>/<table>/part-<n>.parquet

Tables use the contract schemas in ``contracts/schemas.py`` (contract columns first, exact
types) plus extra columns ``branch_id, experiment_id, data_label, mock, source`` and, for
interventions, ``intervention_id, requested_tick``. Run metadata (seed, config hash, sim and
policy versions, parent checkpoint) goes into the Parquet key-value metadata of every file.

Rows are buffered per branch and handed to one background writer thread, so the simulation
worker never blocks on disk I/O. ``flush()`` waits until everything buffered is durable.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import queue
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from contracts import schemas as cs
from server.adapters.base import BirthBatch, EventBatch, RenderState

TABLES = {
    "events": "SimulationEvent",
    "births": "BirthEvent",
    "interventions": "WorldIntervention",
    "snapshots": "WorldSnapshot",
}
EXTRA_COLUMNS: dict[str, pa.DataType] = {
    "branch_id": pa.string(),
    "experiment_id": pa.string(),
    "data_label": pa.string(),
    "mock": pa.bool_(),
    "source": pa.string(),
}
INTERVENTION_EXTRA = {"intervention_id": pa.string(), "requested_tick": pa.int64()}


@dataclasses.dataclass(frozen=True)
class BranchMeta:
    world_id: int
    branch_id: str
    experiment_id: str | None
    data_label: str
    mock: bool
    source: str
    kv: Mapping[str, str]


def _schema(table: str) -> pa.Schema:
    s = cs.SCHEMAS[TABLES[table]]
    extras = dict(EXTRA_COLUMNS)
    if table == "interventions":
        extras.update(INTERVENTION_EXTRA)
    for name, dtype in extras.items():
        s = s.append(pa.field(name, dtype))
    return s


SCHEMAS = {t: _schema(t) for t in TABLES}


def _location(row: np.ndarray, col: np.ndarray) -> pa.Array:
    flat = np.stack([row, col], axis=1).astype(np.float32).ravel()
    mask = np.isnan(row)
    arr = pa.FixedSizeListArray.from_arrays(pa.array(np.nan_to_num(flat)), 2)
    if mask.any():
        arr = pa.FixedSizeListArray.from_arrays(
            pa.array(np.nan_to_num(flat)), 2, mask=pa.array(mask)
        )
    return arr


def _nullable_ids(a: np.ndarray) -> pa.Array:
    a = np.asarray(a, np.int64)
    return pa.array(a, type=pa.int64(), mask=a < 0)


class BranchWriter:
    """Buffers rows for one (world, branch) and hands full batches to the writer thread."""

    def __init__(self, store: EventStore, meta: BranchMeta, flush_rows: int):
        self.store = store
        self.meta = meta
        self.flush_rows = max(1, flush_rows)
        self.dir = store.root / f"world={meta.world_id}" / f"branch={meta.branch_id}"
        self._buf: dict[str, list[pa.Table]] = {t: [] for t in TABLES}
        self._rows: dict[str, int] = dict.fromkeys(TABLES, 0)
        self._part: dict[str, int] = {}
        for t in TABLES:
            existing = sorted((self.dir / t).glob("part-*.parquet"))
            self._part[t] = int(existing[-1].stem.split("-")[1]) + 1 if existing else 0
        self.rows_written: dict[str, int] = dict.fromkeys(TABLES, 0)
        self._lock = threading.Lock()

    def _extras(self, n: int) -> dict[str, pa.Array]:
        m = self.meta
        return {
            "branch_id": pa.array([m.branch_id] * n, pa.string()),
            "experiment_id": pa.array([m.experiment_id] * n, pa.string()),
            "data_label": pa.array([m.data_label] * n, pa.string()),
            "mock": pa.array([m.mock] * n, pa.bool_()),
            "source": pa.array([m.source] * n, pa.string()),
        }

    def append_events(self, ev: EventBatch) -> None:
        n = len(ev)
        if not n:
            return
        cols = {
            "schema_version": pa.array([cs.SCHEMA_VERSION] * n, pa.string()),
            "world_id": pa.array(np.full(n, self.meta.world_id, np.int32)),
            "tick": pa.array(ev.tick.astype(np.int64)),
            "event_type": pa.array(ev.event_type, pa.string()),
            "agent_id": _nullable_ids(ev.agent_id),
            "target_id": _nullable_ids(ev.target_id),
            "location": _location(ev.row, ev.col),
            "payload": pa.array(ev.payload, pa.string()),
            **self._extras(n),
        }
        self._add("events", pa.Table.from_pydict(cols, schema=SCHEMAS["events"]))

    def append_births(self, b: BirthBatch) -> None:
        n = len(b)
        if not n:
            return
        cols = {
            "schema_version": pa.array([cs.SCHEMA_VERSION] * n, pa.string()),
            "world_id": pa.array(np.full(n, self.meta.world_id, np.int32)),
            "tick": pa.array(b.tick.astype(np.int64)),
            "parent_id": _nullable_ids(b.parent_id),
            "offspring_id": pa.array(b.offspring_id.astype(np.int64)),
            "parent_genome_id": _nullable_ids(b.parent_genome_id),
            "offspring_slot": pa.array(b.offspring_slot.astype(np.int32)),
            **self._extras(n),
        }
        self._add("births", pa.Table.from_pydict(cols, schema=SCHEMAS["births"]))

    def append_intervention(self, rec: Mapping[str, Any]) -> None:
        row = {
            "world_id": self.meta.world_id,
            "scheduled_tick": int(rec["applied_tick"]),
            "intervention_type": rec["intervention_type"],
            "region": list(rec["region"]) if rec.get("region") is not None else None,
            "parameters": json.dumps(dict(rec["parameters"]), sort_keys=True),
            "branch_id": self.meta.branch_id,
            "experiment_id": self.meta.experiment_id,
            "data_label": self.meta.data_label,
            "mock": self.meta.mock,
            "source": self.meta.source,
            "intervention_id": rec["intervention_id"],
            "requested_tick": rec.get("requested_tick"),
        }
        self._add(
            "interventions", cs.to_table("WorldIntervention", [row], _extra_types("interventions"))
        )

    def append_snapshot(self, rs: RenderState) -> None:
        """Stores the render view; resources are dequantised (precision = resource_scale)."""
        scale = rs.resource_scale if rs.resource_scale is not None else np.ones(
            rs.resources.shape[0], np.float32)
        res = rs.resources.astype(np.float32) * scale[:, None, None]
        row = {
            "world_id": self.meta.world_id,
            "tick": rs.tick,
            "terrain": rs.terrain.astype(np.int32).tolist(),
            "resources": np.moveaxis(res, 0, -1).astype(np.float32).tolist(),
            "agent_ids": rs.agent_ids.astype(np.int64).tolist(),
            "agent_positions": rs.agent_pos.astype(np.float32).tolist(),
            "agent_visual_states": rs.agent_visual.astype(np.float32).tolist(),
            "object_states": rs.objects.astype(np.float32).tolist(),
            "population": rs.population,
            "branch_id": self.meta.branch_id,
            "experiment_id": self.meta.experiment_id,
            "data_label": self.meta.data_label,
            "mock": self.meta.mock,
            "source": self.meta.source,
        }
        self._add("snapshots", cs.to_table("WorldSnapshot", [row], _extra_types("snapshots")))
        self.flush_table("snapshots")

    def _add(self, table: str, t: pa.Table) -> None:
        with self._lock:
            self._buf[table].append(t)
            self._rows[table] += t.num_rows
            full = self._rows[table] >= self.flush_rows
        if full:
            self.flush_table(table)

    def flush_table(self, table: str) -> concurrent.futures.Future | None:
        with self._lock:
            parts, self._buf[table] = self._buf[table], []
            if not parts:
                return None
            n = self._rows[table]
            self._rows[table] = 0
            idx = self._part[table]
            self._part[table] += 1
            self.rows_written[table] += n
        path = self.dir / table / f"part-{idx:06d}.parquet"
        return self.store._submit(TABLES[table], pa.concat_tables(parts), path, self.meta.kv)

    def flush(self, wait: bool = True) -> None:
        futs = [f for f in (self.flush_table(t) for t in TABLES) if f is not None]
        if wait:
            self.store.wait_idle()
            for f in futs:
                f.result()


def _extra_types(table: str) -> dict[str, pa.DataType]:
    base = cs.SCHEMAS[TABLES[table]].names
    return {f.name: f.type for f in SCHEMAS[table] if f.name not in base}


class EventStore:
    """Owns the writer thread and answers DuckDB queries over the partitioned files."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue = queue.Queue()
        self._pending = 0
        self._cv = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="eventstore-writer", daemon=True)
        self._thread.start()
        self.bytes_written = 0
        self.files_written = 0

    def open_branch(self, meta: BranchMeta, flush_rows: int) -> BranchWriter:
        return BranchWriter(self, meta, flush_rows)

    def _submit(self, kind: str, table: pa.Table, path: Path, kv: Mapping[str, str]):
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._cv:
            self._pending += 1
        self._q.put((kind, table, path, kv, fut))
        return fut

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            kind, table, path, kv, fut = item
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".parquet.tmp")
                cs.write_table(kind, table, str(tmp), kv)
                tmp.replace(path)
                self.bytes_written += path.stat().st_size
                self.files_written += 1
                fut.set_result(path)
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)
            finally:
                with self._cv:
                    self._pending -= 1
                    self._cv.notify_all()

    def wait_idle(self, timeout: float | None = 30.0) -> None:
        with self._cv:
            self._cv.wait_for(lambda: self._pending == 0, timeout=timeout)

    def close(self) -> None:
        self.wait_idle()
        self._q.put(None)
        self._thread.join(timeout=5)

    def files(self, table: str, world_id: int, branch_id: str) -> list[Path]:
        d = self.root / f"world={world_id}" / f"branch={branch_id}" / table
        return sorted(d.glob("part-*.parquet"))

    def _source_sql(
        self, table: str, segments: Sequence[tuple[int, str, int | None]]
    ) -> tuple[str, list[Any]] | None:
        """UNION ALL over (world, branch, max_tick) segments; max_tick bounds ancestor rows."""
        parts, params = [], []
        tick_col = "scheduled_tick" if table == "interventions" else "tick"
        for world_id, branch_id, max_tick in segments:
            files = [str(p) for p in self.files(table, world_id, branch_id)]
            if not files:
                continue
            sql = "SELECT * FROM read_parquet(?, union_by_name=true, hive_partitioning=false)"
            params.append(files)
            if max_tick is not None:
                sql += f" WHERE {tick_col} <= ?"
                params.append(int(max_tick))
            parts.append(sql)
        if not parts:
            return None
        return " UNION ALL BY NAME ".join(f"({p})" for p in parts), params

    def query(
        self,
        table: str,
        segments: Sequence[tuple[int, str, int | None]],
        where: Sequence[tuple[str, Sequence[Any]]] = (),
        order: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        src = self._source_sql(table, segments)
        if src is None:
            return [], 0
        base, params = src
        clauses = [c for c, _ in where]
        wparams = [v for _, vs in where for v in vs]
        wsql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        tick_col = "scheduled_tick" if table == "interventions" else "tick"
        order = order or f"{tick_col}, branch_id"
        con = duckdb.connect()
        try:
            total = con.execute(
                f"SELECT count(*) FROM ({base}) s{wsql}", params + wparams
            ).fetchone()[0]
            sql = f"SELECT * FROM ({base}) s{wsql} ORDER BY {order}"
            qp = params + wparams
            if limit is not None:
                sql += " LIMIT ? OFFSET ?"
                qp += [int(limit), int(offset)]
            cur = con.execute(sql, qp)
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
        finally:
            con.close()
        return rows, int(total)

    def export(
        self,
        table: str,
        segments: Sequence[tuple[int, str, int | None]],
        fmt: str,
        dest: Path,
        where: Sequence[tuple[str, Sequence[Any]]] = (),
    ) -> Path | None:
        src = self._source_sql(table, segments)
        if src is None:
            return None
        base, params = src
        clauses = [c for c, _ in where]
        wsql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params = params + [v for _, vs in where for v in vs]
        opts = {"csv": "FORMAT csv, HEADER true", "parquet": "FORMAT parquet",
                "json": "FORMAT json, ARRAY true"}[fmt]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tick_col = "scheduled_tick" if table == "interventions" else "tick"
        select = f"SELECT * FROM ({base}) s{wsql} ORDER BY {tick_col}"
        if fmt == "csv" and table in ("events", "snapshots"):
            select = f"SELECT * REPLACE (CAST(location AS VARCHAR) AS location) FROM ({select})" \
                if table == "events" else select
        con = duckdb.connect()
        try:
            con.execute(f"COPY ({select}) TO '{dest.as_posix()}' ({opts})", params)
        finally:
            con.close()
        return dest
