"""Behavioural feature extraction from raw events (Polars, vectorized).

Stage 2 of the pipeline: raw SimulationEvent/BirthEvent rows -> tidy feature tables. Nothing here
interprets behaviour; it only reshapes logged events.
"""

from __future__ import annotations

import polars as pl

from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary


def payload_field(key: str, dtype: pl.DataType = pl.Int64, alias: str | None = None) -> pl.Expr:
    """Extract one key of the flat JSON ``payload`` column, vectorized."""
    return (
        pl.col("payload")
        .str.json_path_match(f"$.{key}")
        .cast(dtype, strict=False)
        .alias(alias or key)
    )


def with_xy(df: pl.DataFrame) -> pl.DataFrame:
    """Split the ``location`` fixed-size list into float ``row``/``col`` columns."""
    if "location" not in df.columns:
        return df
    loc = pl.col("location")
    if isinstance(df.schema["location"], pl.Array):
        r, c = loc.arr.get(0, null_on_oob=True), loc.arr.get(1, null_on_oob=True)
    else:
        r, c = loc.list.get(0, null_on_oob=True), loc.list.get(1, null_on_oob=True)
    return df.with_columns(r.cast(pl.Float64).alias("row"), c.cast(pl.Float64).alias("col"))


def positions(store: EventStore, every: int = 1) -> pl.DataFrame:
    """Agent positions over time from every event that has an agent and a location.

    Returns (world_id, tick, agent_id, row, col), one row per agent per tick (last event wins),
    subsampled to ticks divisible by ``every``.
    """
    lf = store.scan("events").filter(
        pl.col("agent_id").is_not_null() & pl.col("location").is_not_null()
    )
    if every > 1:
        lf = lf.filter(pl.col("tick") % every == 0)
    df = lf.select("world_id", "tick", "agent_id", "location").collect()
    df = with_xy(df).drop("location")
    return df.unique(["world_id", "tick", "agent_id"], keep="last", maintain_order=True).sort(
        ["world_id", "tick", "agent_id"]
    )


def messages(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Emissions: (world_id, tick, sender, symbol, row, col)."""
    df = with_xy(store.events([vocab.emit]))
    cols = [
        "world_id",
        "tick",
        pl.col("agent_id").alias("sender"),
        payload_field(vocab.symbol_key, alias="symbol"),
    ]
    cols += [c for c in ("row", "col") if c in df.columns]
    return df.select(cols).sort(["world_id", "tick", "sender"])


def receptions(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Receptions: (world_id, tick, receiver, sender, symbol)."""
    df = store.events([vocab.receive])
    return df.select(
        "world_id",
        "tick",
        pl.col("agent_id").alias("receiver"),
        pl.col("target_id").alias("sender"),
        payload_field(vocab.symbol_key, alias="symbol"),
    ).sort(["world_id", "tick", "receiver"])


def actions(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, key: str | None = None
) -> pl.DataFrame:
    """Behavioural actions: (world_id, tick, agent_id, action) with ``action`` as a string."""
    df = store.events([vocab.action])
    return df.select(
        "world_id",
        "tick",
        "agent_id",
        payload_field(key or vocab.action_key, pl.Utf8, alias="action"),
    ).sort(["world_id", "tick", "agent_id"])


def contexts(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Analyst-side context features: (world_id, tick, agent_id, name, value)."""
    df = store.events([vocab.context])
    return df.select(
        "world_id",
        "tick",
        "agent_id",
        payload_field(vocab.context_name_key, pl.Utf8, alias="name"),
        payload_field(vocab.context_value_key, pl.Int64, alias="value"),
    )


def transfers(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """(world_id, tick, giver, recipient, item, amount, row, col)."""
    df = with_xy(store.events([vocab.give]))
    cols = [
        "world_id",
        "tick",
        pl.col("agent_id").alias("giver"),
        pl.col("target_id").alias("recipient"),
        payload_field(vocab.item_key, pl.Utf8, alias="item"),
        payload_field(vocab.amount_key, pl.Float64, alias="amount"),
    ]
    cols += [c for c in ("row", "col") if c in df.columns]
    return df.select(cols).sort(["world_id", "tick"])


def activities(store: EventStore, event_types, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Generic per-agent activity rows with item/amount and position."""
    df = with_xy(store.events(list(event_types)))
    cols = [
        "world_id",
        "tick",
        "agent_id",
        "event_type",
        payload_field(vocab.item_key, pl.Utf8, alias="item"),
        payload_field(vocab.amount_key, pl.Float64, alias="amount"),
    ]
    cols += [c for c in ("row", "col") if c in df.columns]
    return df.select(cols)


def policy_assignments(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """(world_id, tick, agent_id, policy_id) where the simulation logs policy assignments."""
    df = store.events([vocab.policy_assign])
    return df.select(
        "world_id", "tick", "agent_id", payload_field(vocab.policy_key, pl.Utf8, alias="policy_id")
    )


def deaths(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    return store.events([vocab.death]).select("world_id", "tick", "agent_id")
