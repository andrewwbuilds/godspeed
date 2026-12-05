"""Parquet (pyarrow) schemas for events exchanged with Engineers 1 and 3 (schema 0.1.0).

PROPOSAL from Engineer 2, awaiting review by Engineers 1 and 3.

Conventions:
- ``payload`` / ``parameters`` are flat dicts serialized as a JSON object string.
- ids are int64 and nullable where an entity may be absent.
- 2D locations are ``fixed_size_list<float32, 2>`` as (row, col) in world cells.
- Every file carries ``schema_version`` as a column and in the Parquet key-value metadata.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from contracts.config import SCHEMA_VERSION

LOCATION = pa.list_(pa.float32(), 2)

SIMULATION_EVENT_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("world_id", pa.int32(), nullable=False),
        pa.field("tick", pa.int64(), nullable=False),
        pa.field("event_type", pa.string(), nullable=False),
        pa.field("agent_id", pa.int64(), nullable=True),
        pa.field("target_id", pa.int64(), nullable=True),
        pa.field("location", LOCATION, nullable=True),
        pa.field("payload", pa.string(), nullable=False),
    ],
    metadata={"contract": "SimulationEvent", "schema_version": SCHEMA_VERSION},
)

BIRTH_EVENT_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("world_id", pa.int32(), nullable=False),
        pa.field("tick", pa.int64(), nullable=False),
        pa.field("parent_id", pa.int64(), nullable=True),
        pa.field("offspring_id", pa.int64(), nullable=False),
        pa.field("parent_genome_id", pa.int64(), nullable=True),
        pa.field("offspring_slot", pa.int32(), nullable=False),
    ],
    metadata={"contract": "BirthEvent", "schema_version": SCHEMA_VERSION},
)

WORLD_SNAPSHOT_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("world_id", pa.int32(), nullable=False),
        pa.field("tick", pa.int64(), nullable=False),
        pa.field("terrain", pa.list_(pa.list_(pa.int32())), nullable=False),
        pa.field("resources", pa.list_(pa.list_(pa.list_(pa.float32()))), nullable=False),
        pa.field("agent_ids", pa.list_(pa.int64()), nullable=False),
        pa.field("agent_positions", pa.list_(LOCATION), nullable=False),
        pa.field("agent_visual_states", pa.list_(pa.list_(pa.float32())), nullable=False),
        pa.field("object_states", pa.list_(pa.list_(pa.float32())), nullable=False),
        pa.field("population", pa.int32(), nullable=False),
    ],
    metadata={"contract": "WorldSnapshot", "schema_version": SCHEMA_VERSION},
)

WORLD_INTERVENTION_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("world_id", pa.int32(), nullable=False),
        pa.field("scheduled_tick", pa.int64(), nullable=False),
        pa.field("intervention_type", pa.string(), nullable=False),
        pa.field("region", pa.list_(pa.int32(), 4), nullable=True),
        pa.field("parameters", pa.string(), nullable=False),
    ],
    metadata={"contract": "WorldIntervention", "schema_version": SCHEMA_VERSION},
)

TRAINING_METRIC_SCHEMA = pa.schema(
    [
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("seed", pa.int64(), nullable=False),
        pa.field("world_id", pa.int32(), nullable=True),
        pa.field("update_step", pa.int64(), nullable=False),
        pa.field("env_steps", pa.int64(), nullable=False),
        pa.field("wall_time_s", pa.float64(), nullable=False),
        pa.field("metric", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=False),
        pa.field("data_label", pa.string(), nullable=False),
    ],
    metadata={"contract": "TrainingMetric", "schema_version": SCHEMA_VERSION},
)

SCHEMAS: dict[str, pa.Schema] = {
    "SimulationEvent": SIMULATION_EVENT_SCHEMA,
    "BirthEvent": BIRTH_EVENT_SCHEMA,
    "WorldSnapshot": WORLD_SNAPSHOT_SCHEMA,
    "WorldIntervention": WORLD_INTERVENTION_SCHEMA,
    "TrainingMetric": TRAINING_METRIC_SCHEMA,
}


def encode_payload(payload: Mapping[str, Any] | None) -> str:
    """Serialize a flat dict (scalar values only) to the JSON payload string."""
    payload = dict(payload or {})
    for k, v in payload.items():
        if isinstance(v, Mapping | list | tuple):
            raise ValueError(f"payload must be flat; key {k!r} holds a {type(v).__name__}")
    return json.dumps(payload, sort_keys=True, default=float)


def decode_payload(text: str) -> dict[str, Any]:
    return json.loads(text)


def to_table(
    kind: str, rows: Sequence[Mapping[str, Any]], extra_columns: Mapping[str, pa.DataType] = ()
) -> pa.Table:
    """Build a table for contract ``kind`` from row dicts. ``schema_version`` is filled in.

    ``extra_columns`` appends non-contract columns (e.g. ``data_label``) after the contract ones.
    """
    base = SCHEMAS[kind]
    schema = base
    for name, dtype in dict(extra_columns).items():
        schema = schema.append(pa.field(name, dtype))
    filled = [{"schema_version": SCHEMA_VERSION, **r} for r in rows]
    return pa.Table.from_pylist(filled, schema=schema)


def validate_table(kind: str, table: pa.Table) -> None:
    """Contract columns must be present with exact types; extra columns are allowed."""
    base = SCHEMAS[kind]
    for field in base:
        if field.name not in table.schema.names:
            raise ValueError(f"{kind}: missing column {field.name!r}")
        actual = table.schema.field(field.name).type
        if actual != field.type:
            raise ValueError(f"{kind}.{field.name}: type {actual}, expected {field.type}")
        if not field.nullable and table.column(field.name).null_count:
            raise ValueError(f"{kind}.{field.name}: nulls in non-nullable column")
    versions = set(table.column("schema_version").to_pylist())
    if versions - {SCHEMA_VERSION}:
        raise ValueError(f"{kind}: unexpected schema_version values {versions}")


def write_table(
    kind: str, table: pa.Table, path: str, metadata: Mapping[str, str] | None = None
) -> None:
    validate_table(kind, table)
    meta = dict(table.schema.metadata or {})
    meta.update({b"contract": kind.encode(), b"schema_version": SCHEMA_VERSION.encode()})
    for k, v in dict(metadata or {}).items():
        meta[k.encode()] = str(v).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)


def read_table(kind: str, path: str) -> pa.Table:
    table = pq.read_table(path)
    validate_table(kind, table)
    return table
