"""Shared machinery for SYNTHETIC analytics fixtures.

Every fixture is a :class:`FixtureBundle`: contract-typed event tables plus the planted ground
truth and generator parameters. Data are labeled ``data_label = "SYNTHETIC"`` in every row and in
the Parquet key-value metadata, and :meth:`FixtureBundle.write` produces exactly the server's
event-store layout (GODS-6)::

    <data_dir>/events/world=<int>/branch=<str>/<table>/part-0.parquet
    <data_dir>/branches/<branch_id>.json

so the analytics reader path is exercised end to end. None of this is simulation output.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from contracts import schemas as cs

DATA_LABEL = "SYNTHETIC"
SOURCE = "mocks.analytics_fixtures"
EXTRA_SCHEMA = {
    "branch_id": pa.string(),
    "experiment_id": pa.string(),
    "data_label": pa.string(),
    "mock": pa.bool_(),
    "source": pa.string(),
}
_TABLE_KIND = {
    "events": "SimulationEvent",
    "births": "BirthEvent",
    "interventions": "WorldIntervention",
    "snapshots": "WorldSnapshot",
}


def payload_json(cols: Mapping[str, Any], n: int) -> pl.Series:
    """Vectorized flat-JSON payload strings with sorted keys (matches contracts encode_payload).

    Values may be numpy arrays/lists (numeric or string) or scalars.
    """
    if not cols:
        return pl.Series("payload", ["{}"] * n, dtype=pl.Utf8)
    parts: list[pl.Expr] = []
    frame: dict[str, Any] = {}
    for i, key in enumerate(sorted(cols)):
        v = cols[key]
        arr = np.asarray(v) if not np.isscalar(v) else np.full(n, v)
        name = f"c{i}"
        if arr.dtype.kind in "US O".replace(" ", ""):
            frame[name] = pl.Series(arr.astype(str))
            val = pl.lit('"') + pl.col(name) + pl.lit('"')
        elif arr.dtype.kind == "f":
            frame[name] = pl.Series(arr.astype(np.float64))
            val = pl.col(name).cast(pl.Utf8)
        elif arr.dtype.kind == "b":
            frame[name] = pl.Series(arr.astype(bool))
            val = pl.when(pl.col(name)).then(pl.lit("true")).otherwise(pl.lit("false"))
        else:
            frame[name] = pl.Series(arr.astype(np.int64))
            val = pl.col(name).cast(pl.Utf8)
        sep = "{" if i == 0 else ", "
        parts += [pl.lit(f'{sep}"{key}": '), val]
    parts.append(pl.lit("}"))
    df = pl.DataFrame(frame)
    return df.select(pl.concat_str(parts).alias("payload"))["payload"]


def make_events(
    world_id,
    tick,
    event_type,
    agent_id=None,
    target_id=None,
    row=None,
    col=None,
    payload: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Build SimulationEvent rows from arrays (scalars broadcast)."""
    tick = np.asarray(tick, dtype=np.int64).ravel()
    n = tick.size

    def bc(v, dtype):
        if v is None:
            return pl.Series([None] * n, dtype=dtype)
        a = np.asarray(v)
        if a.ndim == 0:
            a = np.full(n, a)
        return pl.Series(a).cast(dtype)

    if row is not None and col is not None:
        r = np.broadcast_to(np.asarray(row, dtype=np.float32), (n,))
        c = np.broadcast_to(np.asarray(col, dtype=np.float32), (n,))
        loc = pl.Series("location", np.stack([r, c], 1)).cast(pl.Array(pl.Float32, 2))
    else:
        loc = pl.Series("location", [None] * n, dtype=pl.Array(pl.Float32, 2))
    return pl.DataFrame(
        {
            "world_id": bc(world_id, pl.Int32),
            "tick": pl.Series(tick),
            "event_type": bc(event_type, pl.Utf8),
            "agent_id": bc(agent_id, pl.Int64),
            "target_id": bc(target_id, pl.Int64),
            "location": loc,
            "payload": payload_json(payload or {}, n),
        }
    )


def concat_events(frames: list[pl.DataFrame]) -> pl.DataFrame:
    frames = [f for f in frames if f.height]
    if not frames:
        return make_events([], [], [], payload={}).head(0)
    return pl.concat(frames, how="vertical").sort(["world_id", "tick"], maintain_order=True)


def make_births(
    world_id, tick, parent_id, offspring_id, parent_genome_id=None, offspring_slot=None
) -> pl.DataFrame:
    offspring_id = np.asarray(offspring_id, dtype=np.int64)
    n = offspring_id.size

    def bc(v, dtype, default=None):
        if v is None:
            return pl.Series([default] * n, dtype=dtype)
        a = np.asarray(v, dtype=object if dtype in (pl.Int64,) else None)
        if a.ndim == 0:
            a = np.full(n, a)
        return pl.Series(
            [
                None if (x is None or (isinstance(x, float) and np.isnan(x))) else x
                for x in a.tolist()
            ],
            dtype=dtype,
        )

    return pl.DataFrame(
        {
            "world_id": bc(world_id, pl.Int32),
            "tick": bc(tick, pl.Int64),
            "parent_id": bc(parent_id, pl.Int64),
            "offspring_id": pl.Series(offspring_id),
            "parent_genome_id": bc(parent_genome_id, pl.Int64),
            "offspring_slot": bc(
                offspring_slot if offspring_slot is not None else offspring_id % 1024, pl.Int32
            ),
        }
    )


def _with_extras(df: pl.DataFrame, branch_id: str, experiment_id: str) -> pl.DataFrame:
    return df.with_columns(
        pl.lit(branch_id).alias("branch_id"),
        pl.lit(experiment_id).alias("experiment_id"),
        pl.lit(DATA_LABEL).alias("data_label"),
        pl.lit(False).alias("mock"),
        pl.lit(SOURCE).alias("source"),
    )


def to_arrow(kind_table: str, df: pl.DataFrame) -> pa.Table:
    """Contract-typed Arrow table (contract columns in order, then extras), validated."""
    kind = _TABLE_KIND[kind_table]
    base = cs.SCHEMAS[kind]
    df = df.with_columns(pl.lit(cs.SCHEMA_VERSION).alias("schema_version"))
    t = df.to_arrow()
    arrays, fields = [], []
    for f in base:
        col = t.column(f.name)
        col = col.cast(f.type) if col.type != f.type else col
        arrays.append(col)
        fields.append(pa.field(f.name, f.type, nullable=f.nullable))
    for name, typ in EXTRA_SCHEMA.items():
        if name in t.column_names:
            arrays.append(t.column(name).cast(typ))
            fields.append(pa.field(name, typ))
    out = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    cs.validate_table(kind, out)
    return out


@dataclass
class FixtureBundle:
    """A SYNTHETIC dataset with planted ground truth (or a matched null)."""

    name: str
    variant: str  # "planted" or "null:<which>"
    seed: int
    params: dict[str, Any]
    truth: dict[str, Any]
    events: pl.DataFrame
    births: pl.DataFrame | None = None
    branch_id: str = "fixture"
    experiment_id: str = "synthetic-fixture"
    data_label: str = field(default=DATA_LABEL, init=False)

    @property
    def is_null(self) -> bool:
        return self.variant.startswith("null")

    def metadata(self) -> dict[str, str]:
        return {
            "data_label": DATA_LABEL,
            "source": SOURCE,
            "fixture": self.name,
            "variant": self.variant,
            "seed": str(self.seed),
            "config_hash": self.config_hash(),
            "run_id": f"{self.name}:{self.variant}:{self.seed}",
            "experiment_id": self.experiment_id,
            "sim_version": "synthetic-fixture",
            "policy_version": "none",
        }

    def config_hash(self) -> str:
        import hashlib

        key = json.dumps(
            {"name": self.name, "variant": self.variant, "seed": self.seed, "params": self.params},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def frames(self) -> dict[str, pl.DataFrame]:
        out = {"events": _with_extras(self.events, self.branch_id, self.experiment_id)}
        if self.births is not None:
            out["births"] = _with_extras(self.births, self.branch_id, self.experiment_id)
        return out

    def arrow_tables(self) -> dict[str, pa.Table]:
        return {k: to_arrow(k, v) for k, v in self.frames().items()}

    def store(self):
        """In-memory EventStore over the same contract-typed tables write() would produce."""
        from emergence.store import EventStore

        return EventStore.from_frames(
            **{k: pl.from_arrow(v) for k, v in self.arrow_tables().items()}
        )

    def write(self, data_dir: str) -> dict[str, Any]:
        """Write the server layout; returns the server-style ``source`` dict (all worlds)."""
        meta = {k.encode(): v.encode() for k, v in self.metadata().items()}
        for table_name, t in self.arrow_tables().items():
            md = dict(t.schema.metadata or {})
            md.update(
                {
                    b"contract": _TABLE_KIND[table_name].encode(),
                    b"schema_version": cs.SCHEMA_VERSION.encode(),
                }
            )
            md.update(meta)
            worlds = np.unique(t.column("world_id").to_numpy())
            wcol = t.column("world_id").to_numpy()
            for w in worlds:
                d = os.path.join(
                    data_dir, "events", f"world={int(w)}", f"branch={self.branch_id}", table_name
                )
                os.makedirs(d, exist_ok=True)
                sub = t.filter(pa.array(wcol == w))
                pq.write_table(sub.replace_schema_metadata(md), os.path.join(d, "part-0.parquet"))
        os.makedirs(os.path.join(data_dir, "branches"), exist_ok=True)
        with open(os.path.join(data_dir, "branches", f"{self.branch_id}.json"), "w") as fh:
            json.dump({**self.metadata(), "params": self.params}, fh, sort_keys=True, default=str)
        return {
            "data_dir": data_dir,
            "world_id": None,
            "branch_id": self.branch_id,
            "tables": None,
            "data_label": DATA_LABEL,
        }


def rng_for(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng([seed, *keys])
