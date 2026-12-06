"""Identity allocation, lineage table, extinction tracking and Parquet export.

Everything on device is fixed-shape so it can live inside jit/scan:
``allocate_ids`` hands out never-reused ids with a cumsum over a mask,
``LineageTable`` is a preallocated column store with a write cursor, and
``LineageTracker`` keeps per-lineage alive counts and extinction ticks.

A *lineage* is the clade descending from one founder; ``lineage_id`` is the
founder's lineage index in [0, max_lineages).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from contracts.config import SCHEMA_VERSION
from learning.evolution.inheritance import REGIMES, LineageRecord

BIRTH_EVENT_FIELDS = ("parent_id", "offspring_id", "parent_genome_id", "offspring_slot")


@struct.dataclass
class IdCounters:
    next_agent_id: jax.Array
    next_genome_id: jax.Array
    next_family_id: jax.Array

    @classmethod
    def start(cls, agent: int = 0, genome: int = 0, family: int = 0) -> IdCounters:
        return cls(*(jnp.asarray(v, jnp.int32) for v in (agent, genome, family)))


def allocate_ids(next_id: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Unique consecutive ids for True entries of mask (-1 elsewhere) and the advanced counter."""
    mask = mask.astype(jnp.int32)
    ids = next_id + jnp.cumsum(mask) - 1
    return jnp.where(mask > 0, ids, -1).astype(jnp.int32), (next_id + mask.sum()).astype(jnp.int32)


RECORD_FIELDS = tuple(LineageRecord.__dataclass_fields__.keys())


@struct.dataclass
class LineageTable:
    """Append-only birth log with fixed capacity; rows past capacity are counted in ``dropped``."""

    columns: dict
    traits: jax.Array
    size: jax.Array
    dropped: jax.Array

    @classmethod
    def empty(cls, capacity: int, num_traits: int) -> LineageTable:
        cols = {f: jnp.full((capacity,), -1, jnp.int32) for f in RECORD_FIELDS}
        cols["reseeded"] = jnp.zeros((capacity,), jnp.bool_)
        return cls(
            columns=cols,
            traits=jnp.zeros((capacity, num_traits), jnp.float32),
            size=jnp.asarray(0, jnp.int32),
            dropped=jnp.asarray(0, jnp.int32),
        )

    @property
    def capacity(self) -> int:
        return self.traits.shape[0]


def append_records(
    table: LineageTable, records: LineageRecord, traits: jax.Array, mask: jax.Array
) -> LineageTable:
    """Append the rows of a batched record where mask is True, in batch order."""
    capacity = table.capacity
    mask = mask.astype(jnp.bool_)
    pos = table.size + jnp.cumsum(mask.astype(jnp.int32)) - 1
    keep = mask & (pos < capacity)
    idx = jnp.where(keep, pos, capacity)
    cols = {
        f: table.columns[f]
        .at[idx]
        .set(getattr(records, f).astype(table.columns[f].dtype), mode="drop")
        for f in RECORD_FIELDS
    }
    n_new = mask.sum().astype(jnp.int32)
    n_kept = keep.sum().astype(jnp.int32)
    return LineageTable(
        columns=cols,
        traits=table.traits.at[idx].set(traits, mode="drop"),
        size=table.size + n_kept,
        dropped=table.dropped + n_new - n_kept,
    )


@struct.dataclass
class LineageTracker:
    alive_count: jax.Array
    ever_alive: jax.Array
    extinct_tick: jax.Array

    @classmethod
    def empty(cls, max_lineages: int) -> LineageTracker:
        return cls(
            alive_count=jnp.zeros((max_lineages,), jnp.int32),
            ever_alive=jnp.zeros((max_lineages,), jnp.bool_),
            extinct_tick=jnp.full((max_lineages,), -1, jnp.int32),
        )


def lineage_counts(lineage_id: jax.Array, alive: jax.Array, max_lineages: int) -> jax.Array:
    """Alive members per lineage; a leading world axis is kept ([..., A] -> [..., max_lineages])."""
    lid = lineage_id.reshape(-1, lineage_id.shape[-1])
    al = alive.reshape(-1, alive.shape[-1]).astype(jnp.int32)
    seg = jnp.where(al > 0, lid, max_lineages).astype(jnp.int32)
    onehot = jax.nn.one_hot(seg, max_lineages + 1, dtype=jnp.int32) * al[..., None]
    counts = jnp.sum(onehot, axis=-2)[..., :max_lineages]
    return counts.reshape(lineage_id.shape[:-1] + (max_lineages,))


def update_lineages(
    tracker: LineageTracker, lineage_id: jax.Array, alive: jax.Array, tick
) -> tuple[LineageTracker, jax.Array]:
    """Recount alive members per lineage; return tracker and lineages extinct this tick."""
    max_lineages = tracker.alive_count.shape[-1]
    counts = lineage_counts(lineage_id, alive, max_lineages)
    ever = tracker.ever_alive | (counts > 0)
    newly_extinct = ever & (counts == 0) & (tracker.extinct_tick < 0)
    revived = (counts > 0) & (tracker.extinct_tick >= 0)
    extinct_tick = jnp.where(newly_extinct, jnp.asarray(tick, jnp.int32), tracker.extinct_tick)
    extinct_tick = jnp.where(revived, -1, extinct_tick)
    return LineageTracker(
        alive_count=counts, ever_alive=ever, extinct_tick=extinct_tick
    ), newly_extinct


def surviving_lineages(tracker: LineageTracker) -> jax.Array:
    return (tracker.alive_count > 0).sum(axis=-1)


LINEAGE_EXTRA_COLUMNS = (
    ("offspring_genome_id", "int64"),
    ("family_id", "int32"),
    ("generation", "int32"),
    ("lineage_id", "int32"),
    ("regime", "string"),
    ("reseeded", "bool"),
)


def lineage_extra_columns(trait_names) -> dict:
    """Non-contract columns appended after the BirthEvent columns."""
    import pyarrow as pa

    cols = {name: getattr(pa, "bool_" if t == "bool" else t)() for name, t in LINEAGE_EXTRA_COLUMNS}
    cols.update({f"trait_{n}": pa.float32() for n in trait_names})
    return cols


def table_to_arrow(table: LineageTable, trait_names):
    """Host-side export of the filled rows as a contract BirthEvent table plus lineage columns.

    Founders (no parent) have null ``parent_id`` / ``parent_genome_id`` and regime "founder".
    """
    import pyarrow as pa

    from contracts.schemas import BIRTH_EVENT_SCHEMA

    n = int(table.size)
    c = {k: np.asarray(v)[:n] for k, v in table.columns.items()}
    traits = np.asarray(table.traits)[:n]
    no_parent = c["parent_id"] < 0
    data = {
        "schema_version": pa.array([SCHEMA_VERSION] * n, pa.string()),
        "world_id": pa.array(c["world_id"], pa.int32()),
        "tick": pa.array(c["birth_tick"].astype(np.int64), pa.int64()),
        "parent_id": pa.array(c["parent_id"].astype(np.int64), pa.int64(), mask=no_parent),
        "offspring_id": pa.array(c["agent_id"].astype(np.int64), pa.int64()),
        "parent_genome_id": pa.array(
            c["parent_genome_id"].astype(np.int64), pa.int64(), mask=c["parent_genome_id"] < 0
        ),
        "offspring_slot": pa.array(c["slot"], pa.int32()),
        "offspring_genome_id": pa.array(c["genome_id"].astype(np.int64), pa.int64()),
        "family_id": pa.array(c["family_id"], pa.int32()),
        "generation": pa.array(c["generation"], pa.int32()),
        "lineage_id": pa.array(c["lineage_id"], pa.int32()),
        "regime": pa.array(
            [REGIMES[int(r)] if 0 <= int(r) < len(REGIMES) else "founder" for r in c["regime"]],
            pa.string(),
        ),
        "reseeded": pa.array(c["reseeded"].astype(bool), pa.bool_()),
    }
    for i, name in enumerate(trait_names):
        data[f"trait_{name}"] = pa.array(traits[:, i].astype(np.float32), pa.float32())
    schema = BIRTH_EVENT_SCHEMA
    for name, dtype in lineage_extra_columns(trait_names).items():
        schema = schema.append(pa.field(name, dtype))
    return pa.Table.from_pydict(data, schema=schema)


def write_lineage_parquet(table: LineageTable, path, trait_names) -> None:
    """Validated against the contract BirthEvent schema (extra columns allowed)."""
    from contracts.schemas import write_table

    write_table(
        "BirthEvent",
        table_to_arrow(table, trait_names),
        str(path),
        metadata={"extension": "learning.evolution.lineage"},
    )


def read_lineage_parquet(path):
    from contracts.schemas import read_table

    return read_table("BirthEvent", str(path))
