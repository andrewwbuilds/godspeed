"""Read-only access to the run-time event store written by the server (GODS-6).

Layout (owned by the server; emergence/ never writes it)::

    <data_dir>/events/world=<int>/branch=<str>/<table>/part-*.parquet
    <data_dir>/branches/<branch_id>.json        # run metadata (seed, config hash, versions)

Tables: ``events`` (SimulationEvent), ``births`` (BirthEvent), ``interventions``
(WorldIntervention), ``snapshots`` (WorldSnapshot). Columns are exactly ``contracts/schemas.py``
plus ``branch_id``, ``experiment_id``, ``data_label`` (REAL|SYNTHETIC), ``mock`` (bool) and
``source``. Run metadata is also in the Parquet key-value metadata.

The store is lazy (Polars ``scan_parquet``) and exposes a DuckDB connection for ad-hoc SQL.
"""

from __future__ import annotations

import glob as _glob
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl
import pyarrow.parquet as pq

from emergence.evidence import DataLabel, Provenance, combine_labels

TABLE_CONTRACTS = {
    "events": "SimulationEvent",
    "births": "BirthEvent",
    "interventions": "WorldIntervention",
    "snapshots": "WorldSnapshot",
}
EXTRA_COLUMNS = ("branch_id", "experiment_id", "data_label", "mock", "source")
_META_KEYS = (
    "seed",
    "config_hash",
    "sim_version",
    "policy_version",
    "run_id",
    "experiment_id",
    "schema_version",
    "data_label",
    "source",
)


class StoreError(RuntimeError):
    pass


def _label_of(data_label: str | None, mock: bool | None) -> DataLabel:
    if mock:
        return DataLabel.MOCK
    if data_label is None:
        return DataLabel.UNLABELED
    try:
        return DataLabel(str(data_label).upper())
    except ValueError:
        return DataLabel.UNLABELED


@dataclass
class EventStore:
    """Handle over one or more worlds/branches of an event store.

    Construct with :meth:`open` (server layout) or :meth:`from_frames` (in-memory, for tests).
    ``world_id``/``branch_id`` restrict every query; ``None`` means all.
    """

    files: Mapping[str, Sequence[str]] = field(default_factory=dict)
    frames: Mapping[str, pl.DataFrame] = field(default_factory=dict)
    world_id: int | None = None
    branch_id: str | None = None
    data_dir: str | None = None
    declared_label: str | None = None
    allow_mixed_labels: bool = False
    segments: tuple[tuple[int, str, int | None], ...] | None = None
    _cache: dict[str, pl.DataFrame] = field(default_factory=dict, repr=False)
    _memo: dict[Any, Any] = field(default_factory=dict, repr=False)

    def memo(self, key: Any, fn):
        """Cache a derived result on this read-only handle (e.g. shared sub-analyses)."""
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    # construction -------------------------------------------------------------------------
    @classmethod
    def open(
        cls,
        data_dir: str,
        world_id: int | None = None,
        branch_id: str | None = None,
        tables: Mapping[str, str | Sequence[str]] | None = None,
        data_label: str | None = None,
        allow_mixed_labels: bool = False,
        segments: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
    ) -> EventStore:
        files: dict[str, list[str]] = {}
        w = "*" if world_id is None else str(int(world_id))
        b = "*" if branch_id is None else str(branch_id)
        for name in TABLE_CONTRACTS:
            spec = tables.get(name) if tables else None
            if spec is None:
                spec = os.path.join(
                    data_dir, "events", f"world={w}", f"branch={b}", name, "*.parquet"
                )
            patterns = [spec] if isinstance(spec, str) else list(spec)
            found: list[str] = []
            for pattern in patterns:
                if not os.path.isabs(pattern):
                    pattern = os.path.join(data_dir, pattern)
                found += _glob.glob(pattern, recursive=True)
            files[name] = sorted(set(found))
        segs = None
        if segments:
            segs = tuple(
                (int(x["world_id"]), str(x["branch_id"]), x.get("max_tick"))
                if isinstance(x, Mapping)
                else (int(x[0]), str(x[1]), x[2])
                for x in segments
            )
        return cls(
            files=files,
            world_id=world_id,
            branch_id=branch_id,
            data_dir=data_dir,
            declared_label=data_label,
            allow_mixed_labels=allow_mixed_labels,
            segments=segs,
        )

    @classmethod
    def from_source(cls, source: Mapping[str, Any]) -> EventStore:
        """Build from the server source dict: data_dir, world_id, branch_id, tables, data_label."""
        return cls.open(
            source["data_dir"],
            world_id=source.get("world_id"),
            branch_id=source.get("branch_id"),
            tables=source.get("tables"),
            data_label="MOCK" if source.get("mock") else source.get("data_label"),
            segments=source.get("segments"),
        )

    @classmethod
    def from_frames(cls, world_id: int | None = None, **frames: pl.DataFrame) -> EventStore:
        return cls(frames=frames, world_id=world_id)

    # queries ------------------------------------------------------------------------------
    def has(self, table: str) -> bool:
        return bool(self.files.get(table)) or table in self.frames

    def scan(self, table: str) -> pl.LazyFrame:
        if table in self.frames:
            lf = self.frames[table].lazy()
        elif self.files.get(table):
            lf = pl.scan_parquet(list(self.files[table]), hive_partitioning=False)
        else:
            raise StoreError(f"table {table!r} not present in store")
        cols = lf.collect_schema().names()
        if self.segments and "branch_id" in cols:
            tick = "scheduled_tick" if "scheduled_tick" in cols else "tick"
            cond = pl.lit(False)
            for w, b, max_tick in self.segments:
                c = (pl.col("world_id") == w) & (pl.col("branch_id") == b)
                if max_tick is not None:
                    c = c & (pl.col(tick) <= int(max_tick))
                cond = cond | c
            lf = lf.filter(cond)
            if self.world_id is not None:
                lf = lf.with_columns(pl.lit(self.world_id, pl.Int32).alias("world_id"))
            return lf
        if self.world_id is not None and "world_id" in cols:
            lf = lf.filter(pl.col("world_id") == self.world_id)
        if self.branch_id is not None and "branch_id" in cols:
            lf = lf.filter(pl.col("branch_id") == self.branch_id)
        return lf

    def table(self, table: str) -> pl.DataFrame:
        if table not in self._cache:
            self._cache[table] = self.scan(table).collect()
        return self._cache[table]

    def events(
        self,
        event_types: Iterable[str] | None = None,
        tick_range: tuple[int, int] | None = None,
    ) -> pl.DataFrame:
        lf = self.scan("events")
        if event_types is not None:
            lf = lf.filter(pl.col("event_type").is_in(list(event_types)))
        if tick_range is not None:
            lf = lf.filter(pl.col("tick").is_between(tick_range[0], tick_range[1], closed="left"))
        return lf.collect()

    def births(self) -> pl.DataFrame:
        return self.table("births") if self.has("births") else _empty_births()

    def world_ids(self) -> list[int]:
        if not self.has("events"):
            return []
        return sorted(
            self.scan("events").select(pl.col("world_id").unique()).collect()["world_id"].to_list()
        )

    def tick_range(self) -> tuple[int, int] | None:
        if not self.has("events"):
            return None
        r = (
            self.scan("events")
            .select(pl.col("tick").min().alias("a"), pl.col("tick").max().alias("b"))
            .collect()
        )
        if r["a"][0] is None:
            return None
        return int(r["a"][0]), int(r["b"][0]) + 1

    def duckdb(self):
        """DuckDB connection with one view per available table (read-only over Parquet)."""
        import duckdb

        con = duckdb.connect()
        for name in TABLE_CONTRACTS:
            if name in self.frames or (self.segments and self.has(name)):
                con.register(name, self.scan(name).collect().to_arrow())
            elif self.files.get(name):
                paths = ", ".join("'" + p.replace("'", "''") + "'" for p in self.files[name])
                where = []
                if self.world_id is not None:
                    where.append(f"world_id = {int(self.world_id)}")
                if self.branch_id is not None:
                    where.append("branch_id = '" + str(self.branch_id).replace("'", "''") + "'")
                clause = (" WHERE " + " AND ".join(where)) if where else ""
                con.execute(
                    f"CREATE VIEW {name} AS SELECT * FROM read_parquet([{paths}],"
                    f" hive_partitioning=false, union_by_name=true){clause}"
                )
        return con

    # labels and provenance ------------------------------------------------------------------
    def data_label(self) -> DataLabel:
        """Label of all data behind this handle; raises on REAL mixed with non-REAL."""
        labels: set[DataLabel] = set()
        for name in TABLE_CONTRACTS:
            if not self.has(name):
                continue
            lf = self.scan(name)
            cols = lf.collect_schema().names()
            sel = []
            if "data_label" in cols:
                sel.append(pl.col("data_label"))
            if "mock" in cols:
                sel.append(pl.col("mock"))
            if not sel:
                labels.add(_label_of(self._meta_label(name), None))
                continue
            combos = lf.select(sel).unique().collect()
            for row in combos.iter_rows(named=True):
                labels.add(_label_of(row.get("data_label"), row.get("mock")))
        if self.declared_label:
            labels.add(_label_of(self.declared_label, None))
        if (
            DataLabel.REAL in labels
            and len(labels - {DataLabel.REAL}) > 0
            and not self.allow_mixed_labels
        ):
            raise StoreError(f"refusing to mix REAL with {sorted(x.value for x in labels)}")
        return combine_labels(labels) if labels else DataLabel.UNLABELED

    def _meta_label(self, table: str) -> str | None:
        files = self.files.get(table) or ()
        if not files:
            return None
        md = pq.read_schema(files[0]).metadata or {}
        v = md.get(b"data_label")
        return v.decode() if v else None

    def run_metadata(self) -> dict[str, Any]:
        """Merge Parquet KV metadata of the first events file with branches/<id>.json."""
        meta: dict[str, Any] = {}
        files = self.files.get("events") or ()
        if files:
            md = pq.read_schema(files[0]).metadata or {}
            for k in _META_KEYS:
                v = md.get(k.encode())
                if v is not None:
                    meta[k] = v.decode()
        if self.data_dir and self.branch_id is not None:
            p = os.path.join(self.data_dir, "branches", f"{self.branch_id}.json")
            if os.path.exists(p):
                with open(p) as fh:
                    meta.update(json.load(fh))
        return meta

    def provenance(self, world_ids: Sequence[int] | None = None, **extra: Any) -> Provenance:
        meta = self.run_metadata()
        ev = self.scan("events") if self.has("events") else None
        branch = self.branch_id
        experiment = meta.get("experiment_id")
        if ev is not None:
            cols = ev.collect_schema().names()
            if branch is None and "branch_id" in cols:
                bs = ev.select(pl.col("branch_id").unique()).collect()["branch_id"].to_list()
                branch = ",".join(sorted(str(x) for x in bs if x is not None)) or None
            if experiment is None and "experiment_id" in cols:
                es = (
                    ev.select(pl.col("experiment_id").unique()).collect()["experiment_id"].to_list()
                )
                experiment = ",".join(sorted(str(x) for x in es if x is not None)) or None
        seeds = extra.pop("seeds", None)
        if seeds is None and meta.get("seed") is not None:
            seeds = tuple(int(s) for s in str(meta["seed"]).split(",") if s.strip())
        return Provenance(
            world_ids=tuple(
                int(w) for w in (world_ids if world_ids is not None else self.world_ids())
            ),
            tick_range=extra.pop("tick_range", None) or self.tick_range(),
            branch_id=branch,
            experiment_id=experiment,
            run_ids=tuple(str(meta["run_id"]).split(",")) if meta.get("run_id") else (),
            seeds=tuple(seeds or ()),
            config_hash=meta.get("config_hash"),
            sim_version=meta.get("sim_version"),
            policy_version=meta.get("policy_version"),
            schema_version=meta.get("schema_version"),
            source=meta.get("source"),
            **extra,
        )


def _empty_births() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "world_id": pl.Int32,
            "tick": pl.Int64,
            "parent_id": pl.Int64,
            "offspring_id": pl.Int64,
            "parent_genome_id": pl.Int64,
            "offspring_slot": pl.Int32,
        }
    )
