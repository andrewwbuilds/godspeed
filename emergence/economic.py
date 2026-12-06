"""Economic analytics (Engineer 3 brief, section 16).

Descriptive metrics over logged production (``harvest``/``pickup``), consumption, transfers
(``give``), storage (``drop`` then later ``pickup``) and positions, plus detectors for the four
distinctions the brief asks for:

1. unilateral transfer vs reciprocal exchange -> :func:`detect_reciprocal_exchange`
   (returns B->A within a window after A->B, against a spatially matched null in which each
   transfer's recipient is redrawn among agents co-located with the giver at that tick);
2. geographic coincidence vs specialization -> :func:`detect_specialization`
   (agent-item dependence of production beyond region x time strata);
3. accumulation vs onward flow -> :func:`pass_through_flow`, descriptive only and labeled
   "pass-through item flow" (never a medium of exchange claim) with an item-shuffle null;
4. repeated movement vs recurring transfer sites -> :func:`route_recurrence`, descriptive.

Every number is per independent world; tests combine worlds with Fisher's method. Metrics
that need events the store does not contain are reported as unavailable (None), never as 0.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from emergence import stats as S
from emergence.evidence import Finding
from emergence.features import activities, transfers
from emergence.social import (
    colocated_with,
    json_safe,
    make_finding,
    per_world,
    position_grids,
    region_of,
    split_ticks,
)
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

DOMAIN = "economic"


def _has_events(store: EventStore, names: Sequence[str]) -> bool:
    if not store.has("events"):
        return False
    return (
        store.scan("events")
        .filter(pl.col("event_type").is_in(list(names)))
        .head(1)
        .collect()
        .height
        > 0
    )


def _acts(store: EventStore, names: Sequence[str], vocab: Vocabulary) -> pl.DataFrame:
    df = activities(store, names, vocab)
    return df.with_columns(pl.col("amount").fill_null(1.0))


# ---------------------------------------------------------------------------------------------
# descriptive metrics
def production(store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame | None:
    """(world_id, agent_id, source, item, n, amount) for ``produce`` and ``pickup`` events."""
    names = [vocab.produce, vocab.pickup]
    if not _has_events(store, names):
        return None
    return (
        _acts(store, names, vocab)
        .group_by(
            ["world_id", "agent_id", pl.col("event_type").alias("source"), "item"],
            maintain_order=True,
        )
        .agg(pl.len().alias("n"), pl.col("amount").sum())
        .sort(["world_id", "agent_id", "source", "item"])
    )


def consumption(store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame | None:
    """(world_id, agent_id, item, n, amount) for ``consume`` events; None if none logged."""
    if not _has_events(store, [vocab.consume]):
        return None
    return (
        _acts(store, [vocab.consume], vocab)
        .group_by(["world_id", "agent_id", "item"], maintain_order=True)
        .agg(pl.len().alias("n"), pl.col("amount").sum())
        .sort(["world_id", "agent_id", "item"])
    )


def transfer_volume(store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame | None:
    """Per world: transfers, amount, distinct givers/recipients/directed pairs; None if none."""
    tr = transfers(store, vocab)
    if tr.height == 0:
        return None
    return (
        tr.with_columns(pl.col("amount").fill_null(1.0))
        .group_by("world_id", maintain_order=True)
        .agg(
            pl.len().alias("n_transfers"),
            pl.col("amount").sum().alias("amount"),
            pl.col("giver").n_unique().alias("n_givers"),
            pl.col("recipient").n_unique().alias("n_recipients"),
            pl.struct("giver", "recipient").n_unique().alias("n_pairs"),
            pl.col("item").n_unique().alias("n_items"),
        )
        .sort("world_id")
    )


def transfer_recurrence(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB
) -> pl.DataFrame | None:
    """Per world: share of transfers on a directed pair that already transferred before."""
    tr = transfers(store, vocab)
    if tr.height == 0:
        return None
    tr = tr.with_columns(
        (pl.int_range(pl.len()).over(["world_id", "giver", "recipient"]) > 0).alias("repeat")
    )
    pairs = tr.group_by(["world_id", "giver", "recipient"], maintain_order=True).len("k")
    return (
        tr.group_by("world_id", maintain_order=True)
        .agg(pl.len().alias("n_transfers"), pl.col("repeat").mean().alias("repeat_share"))
        .join(
            pairs.group_by("world_id", maintain_order=True).agg(
                pl.len().alias("n_pairs"), (pl.col("k") > 1).sum().alias("n_repeat_pairs")
            ),
            on="world_id",
        )
        .sort("world_id")
    )


def _time_pairs(t: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (k, j) with 0 < t[j] - t[k] <= window for ``t`` sorted ascending."""
    lo = np.searchsorted(t, t, side="right")
    hi = np.searchsorted(t, t + window, side="right")
    cnt = hi - lo
    k = np.repeat(np.arange(t.size), cnt)
    start = np.repeat(lo - np.cumsum(np.concatenate([[0], cnt[:-1]])), cnt)
    return k, start + np.arange(k.size)


def _returned(
    giver: np.ndarray, recip: np.ndarray, k: np.ndarray, j: np.ndarray, m: int
) -> np.ndarray:
    """[P, M] bool: transfer k (giver_k -> recip_k) is followed by a reverse transfer j.

    ``recip`` may be [M] or [P, M]; candidate pairs (k, j) are already time-filtered.
    """
    recip = np.atleast_2d(recip)
    p = recip.shape[0]
    hit = (recip[:, k] == giver[j][None, :]) & (recip[:, j] == giver[k][None, :])
    out = np.zeros(p * m, dtype=np.int64)
    rows = np.broadcast_to(np.arange(p)[:, None] * m, hit.shape)
    np.add.at(out, (rows + k[None, :])[hit], 1)
    return out.reshape(p, m) > 0


def reciprocal_exchange_rate(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    window: int = 5,
    require_different_item: bool = False,
) -> pl.DataFrame | None:
    """Per world: share of transfers A->B at t followed by a transfer B->A in (t, t + window]."""
    tr = transfers(store, vocab)
    if tr.height == 0:
        return None
    rows = []
    for w, df in per_world(tr.sort(["world_id", "tick"])):
        t = df["tick"].to_numpy()
        g = df["giver"].to_numpy()
        r = df["recipient"].to_numpy()
        k, j = _time_pairs(t, window)
        if require_different_item:
            it = df["item"].to_numpy()
            keep = it[k] != it[j]
            k, j = k[keep], j[keep]
        ret = _returned(g, r, k, j, t.size)[0]
        rows.append({"world_id": w, "n_transfers": int(t.size), "return_rate": float(ret.mean())})
    return pl.DataFrame(rows)


def _entropy_rows(counts: np.ndarray) -> np.ndarray:
    tot = counts.sum(1, keepdims=True)
    p = np.divide(counts, tot, out=np.zeros(counts.shape), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.where(p > 0, p * np.log2(p), 0.0)).sum(1)


def activity_specialization(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    event_types: Sequence[str] | None = None,
    by: str = "item",
) -> pl.DataFrame | None:
    """Per agent: activity count, plug-in entropy (bits) of its profile, normalized entropy
    (divided by log2 of the number of categories in the world) and dominant-category share.

    ``by="item"`` profiles what an agent produces (default event types: ``produce``);
    ``by="event_type"`` profiles which activities it performs.
    """
    if event_types is None:
        event_types = (
            [vocab.produce]
            if by == "item"
            else [
                vocab.produce,
                vocab.pickup,
                vocab.drop,
                vocab.consume,
                vocab.give,
            ]
        )
    if not _has_events(store, event_types):
        return None
    df = activities(store, event_types, vocab).with_columns(pl.col(by).cast(pl.Utf8).alias("cat"))
    out = []
    for w, d in per_world(df.drop_nulls("cat")):
        agents, ai = np.unique(d["agent_id"].to_numpy(), return_inverse=True)
        cats, ci = np.unique(d["cat"].to_numpy(), return_inverse=True)
        c = np.zeros((agents.size, cats.size))
        np.add.at(c, (ai, ci), 1)
        h = _entropy_rows(c)
        out.append(
            pl.DataFrame(
                {
                    "world_id": np.full(agents.size, w),
                    "agent_id": agents,
                    "n": c.sum(1).astype(np.int64),
                    "entropy_bits": h,
                    "normalized_entropy": h / np.log2(cats.size) if cats.size > 1 else h * 0,
                    "dominant_share": c.max(1) / c.sum(1),
                }
            )
        )
    return pl.concat(out) if out else None


def geographic_dependence(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB, region_size: float = 10.0
) -> pl.DataFrame | None:
    """Per world: I(region; item) of production (bits, Miller-Madow) and the share of each
    item's production that comes from its top region (mean over items)."""
    if not _has_events(store, [vocab.produce]):
        return None
    df = activities(store, [vocab.produce], vocab).drop_nulls(["row", "col", "item"])
    rows = []
    for w, d in per_world(df):
        reg = region_of(d["row"].to_numpy(), d["col"].to_numpy(), region_size)
        item = d["item"].to_numpy()
        ct = pl.DataFrame({"r": reg, "i": item}).group_by(["i", "r"], maintain_order=True).len("n")
        top = ct.group_by("i", maintain_order=True).agg(
            (pl.col("n").max() / pl.col("n").sum()).alias("s")
        )
        rows.append(
            {
                "world_id": w,
                "n_production": int(d.height),
                "n_regions": int(np.unique(reg).size),
                "region_item_mi_bits": S.mutual_information(reg, item),
                "top_region_share": float(top["s"].mean()),
            }
        )
    return pl.DataFrame(rows)


def storage(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB, max_delay: int | None = None
) -> pl.DataFrame | None:
    """Per world: drops followed by a later pickup of the same item at the same location.

    Each drop is matched to the first later pickup at its cell (``max_delay`` caps the gap).
    Reports retrieved share, share retrieved by the dropping agent, and median delay.
    """
    if not _has_events(store, [vocab.drop]) or not _has_events(store, [vocab.pickup]):
        return None
    a = activities(store, [vocab.drop, vocab.pickup], vocab).drop_nulls(["row", "col"])
    a = a.with_columns(pl.col("item").fill_null(""))
    key = ["world_id", "item", "row", "col"]
    drops = a.filter(pl.col("event_type") == vocab.drop).sort("tick")
    picks = (
        a.filter(pl.col("event_type") == vocab.pickup)
        .select(*key, pl.col("tick").alias("pick_tick"), pl.col("agent_id").alias("picker"))
        .sort("pick_tick")
    )
    matched = drops.with_columns((pl.col("tick") + 1).alias("t1")).join_asof(
        picks,
        left_on="t1",
        right_on="pick_tick",
        by=key,
        strategy="forward",
        tolerance=None if max_delay is None else max_delay - 1,
        check_sortedness=False,
    )
    matched = matched.with_columns((pl.col("pick_tick") - pl.col("tick")).alias("delay"))
    return (
        matched.group_by("world_id", maintain_order=True)
        .agg(
            pl.len().alias("n_drops"),
            pl.col("pick_tick").is_not_null().mean().alias("retrieved_share"),
            (pl.col("picker") == pl.col("agent_id"))
            .fill_null(False)
            .mean()
            .alias("self_retrieved_share"),
            pl.col("delay").median().alias("median_delay"),
        )
        .sort("world_id")
    )


def concentration(store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame | None:
    """Per world: Gini of estimated holdings and of transfer receipts.

    Holdings are estimated from logged flows: produce + pickup + received - given - consumed -
    dropped (clipped at 0); this is a flow-based estimate, not an inventory snapshot. A Gini is
    None when its inputs were not logged.
    """
    names = [vocab.produce, vocab.pickup, vocab.consume, vocab.drop]
    tr = transfers(store, vocab)
    if not _has_events(store, names) and tr.height == 0:
        return None
    sign = {vocab.produce: 1.0, vocab.pickup: 1.0, vocab.consume: -1.0, vocab.drop: -1.0}
    a = _acts(store, names, vocab).select(
        "world_id",
        "agent_id",
        (
            pl.col("amount") * pl.col("event_type").replace_strict(sign, return_dtype=pl.Float64)
        ).alias("d"),
    )
    tr = tr.with_columns(pl.col("amount").fill_null(1.0))
    flows = pl.concat(
        [
            a,
            tr.select(
                "world_id", pl.col("recipient").alias("agent_id"), pl.col("amount").alias("d")
            ),
            tr.select(
                "world_id", pl.col("giver").alias("agent_id"), (-pl.col("amount")).alias("d")
            ),
        ]
    )
    hold = flows.group_by(["world_id", "agent_id"], maintain_order=True).agg(
        pl.col("d").sum().clip(0).alias("h")
    )
    rec = tr.group_by(["world_id", "recipient"], maintain_order=True).agg(
        pl.col("amount").sum().alias("x")
    )
    rows = []
    for w, d in per_world(hold):
        rw = rec.filter(pl.col("world_id") == w)
        rows.append(
            {
                "world_id": w,
                "n_agents": d.height,
                "holdings_gini": S.gini(d["h"].to_numpy()),
                "receipts_gini": S.gini(rw["x"].to_numpy()) if rw.height else None,
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "world_id": pl.Int64,
            "n_agents": pl.Int64,
            "holdings_gini": pl.Float64,
            "receipts_gini": pl.Float64,
        },
    )


def productivity(store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame | None:
    """Per agent: production amount per active tick (first to last tick at which the agent is
    the acting ``agent_id`` of any event, inclusive)."""
    if not _has_events(store, [vocab.produce]):
        return None
    span = (
        store.scan("events")
        .filter(pl.col("agent_id").is_not_null())
        .group_by(["world_id", "agent_id"], maintain_order=True)
        .agg((pl.col("tick").max() - pl.col("tick").min() + 1).alias("active_ticks"))
        .collect()
    )
    prod = (
        _acts(store, [vocab.produce], vocab)
        .group_by(["world_id", "agent_id"], maintain_order=True)
        .agg(pl.col("amount").sum().alias("produced"))
    )
    return (
        span.join(prod, on=["world_id", "agent_id"], how="left")
        .with_columns(pl.col("produced").fill_null(0.0))
        .with_columns((pl.col("produced") / pl.col("active_ticks")).alias("per_tick"))
        .sort(["world_id", "agent_id"])
    )


def sustainability(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB, n_windows: int = 4
) -> dict[str, Any]:
    """Production vs consumption per world and time window.

    Returns ``{"status": "unavailable", ...}`` when production or consumption is not logged
    (absence of data is not reported as zero).
    """
    missing = [n for n in (vocab.produce, vocab.consume) if not _has_events(store, [n])]
    if missing:
        return {"status": "unavailable", "reason": f"no {', '.join(missing)} events logged"}
    tr = store.tick_range()
    a = _acts(store, [vocab.produce, vocab.consume], vocab)
    rows = []
    for t0, t1 in split_ticks(tr[0], tr[1], n_windows):
        s = (
            a.filter(pl.col("tick").is_between(t0, t1, closed="left"))
            .group_by(["world_id", "event_type"], maintain_order=True)
            .agg(pl.col("amount").sum())
        )
        for w in sorted(set(a["world_id"].to_list())):
            sw = s.filter(pl.col("world_id") == w)
            get = dict(zip(sw["event_type"].to_list(), sw["amount"].to_list(), strict=True))
            p, c = get.get(vocab.produce, 0.0), get.get(vocab.consume, 0.0)
            rows.append(
                {
                    "world_id": int(w),
                    "tick_start": t0,
                    "tick_end": t1,
                    "produced": p,
                    "consumed": c,
                    "production_consumption_ratio": p / c if c > 0 else None,
                }
            )
    return {"status": "ok", "windows": rows}


def pass_through_flow(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    window: int = 10,
    n_perm: int = 199,
    seed: int = 0,
) -> dict[str, Any]:
    """Pass-through item flow: an item received by B from A and given onward by B to a third
    agent C != A, same item, within ``window`` ticks.

    Descriptive (no Finding). Per world: pass-through share of received transfers, the
    consumption share (received item consumed by B within ``window``), the number of distinct
    upstream/downstream partners of agents that pass items on, and an item-shuffle null
    (item labels permuted across transfers, keeping who gave to whom and when) with a
    per-world permutation p-value and their Fisher combination over worlds. This measures
    onward flow only; it is not evidence of any medium-of-exchange function.
    """
    tr = transfers(store, vocab)
    if tr.height == 0:
        return {"status": "unavailable", "reason": "no transfer events logged"}
    cons = _acts(store, [vocab.consume], vocab) if _has_events(store, [vocab.consume]) else None
    rng = np.random.default_rng(seed)
    rows, ps = [], []
    for w, df in per_world(tr.sort(["world_id", "tick"])):
        df = df.with_row_index("k")
        inn = df.select("k", "tick", pl.col("giver").alias("a"), pl.col("recipient").alias("b"))
        out = df.select(
            pl.col("k").alias("j"),
            pl.col("tick").alias("tl"),
            pl.col("giver").alias("b"),
            pl.col("recipient").alias("c"),
        )
        pairs = inn.join(out, on="b").filter(
            (pl.col("tl") > pl.col("tick"))
            & (pl.col("tl") <= pl.col("tick") + window)
            & (pl.col("c") != pl.col("a"))
        )
        _, item = np.unique(df["item"].fill_null("").to_numpy(), return_inverse=True)
        k = pairs["k"].to_numpy().astype(np.int64)
        j = pairs["j"].to_numpy().astype(np.int64)
        m = df.height

        def share(it: np.ndarray, k=k, j=j, m=m) -> np.ndarray:
            it = np.atleast_2d(it)
            hit = it[:, k] == it[:, j]
            cnt = np.zeros(it.shape[0] * m, dtype=np.int64)
            rows_ = np.broadcast_to(np.arange(it.shape[0])[:, None] * m, hit.shape)
            np.add.at(cnt, (rows_ + k[None, :])[hit], 1)
            return (cnt.reshape(it.shape[0], m) > 0).mean(1)

        obs = float(share(item)[0])
        null = share(item[S.permutation_indices(m, n_perm, rng)])
        p = S.permutation_pvalue(obs, null)
        ps.append(p)
        passed = (
            pairs.join(pl.DataFrame({"k": np.arange(m, dtype=np.uint32), "it": item}), on="k")
            .join(pl.DataFrame({"j": np.arange(m, dtype=np.uint32), "itl": item}), on="j")
            .filter(pl.col("it") == pl.col("itl"))
        )
        partners = passed.group_by("b", maintain_order=True).agg(
            pl.col("a").n_unique().alias("up"), pl.col("c").n_unique().alias("down")
        )
        consumed = None
        if cons is not None:
            cw = cons.filter(pl.col("world_id") == w).select(
                pl.col("agent_id").alias("b"),
                pl.col("item").alias("item"),
                pl.col("tick").alias("tc"),
            )
            rec = df.select("k", "tick", pl.col("recipient").alias("b"), "item")
            hit = rec.join(cw, on=["b", "item"]).filter(
                (pl.col("tc") >= pl.col("tick")) & (pl.col("tc") <= pl.col("tick") + window)
            )
            consumed = hit["k"].n_unique() / m
        rows.append(
            {
                "world_id": w,
                "n_transfers": m,
                "pass_through_share": obs,
                "null_mean": float(null.mean()),
                "p_value": p,
                "consumed_share": consumed,
                "n_pass_through_agents": partners.height,
                "mean_upstream_partners": float(partners["up"].mean()) if partners.height else None,
                "mean_downstream_partners": float(partners["down"].mean())
                if partners.height
                else None,
            }
        )
    return {
        "status": "ok",
        "label": "pass-through item flow (descriptive)",
        "null_model": "item labels permuted across transfers",
        "window": window,
        "per_world": rows,
        "combined_p_value": S.fisher_combine(ps),
        "n_units": len(ps),
    }


def route_recurrence(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    region_size: float = 10.0,
    min_trips: int = 3,
) -> pl.DataFrame | None:
    """Recurrent movement between transfer sites (descriptive).

    For each agent, the regions of its consecutive transfer events (as giver or recipient,
    at the event location) define trips; a recurrent route is an unordered region pair the
    agent travels between at least ``min_trips`` times, which by construction has transfers at
    both endpoints. Repeated movement without transfers at the endpoints does not count.
    """
    tr = transfers(store, vocab)
    if tr.height == 0 or "row" not in tr.columns:
        return None
    tr = tr.drop_nulls(["row", "col"])
    ev = pl.concat(
        [
            tr.select("world_id", "tick", pl.col("giver").alias("agent_id"), "row", "col"),
            tr.select("world_id", "tick", pl.col("recipient").alias("agent_id"), "row", "col"),
        ]
    ).sort(["world_id", "agent_id", "tick"])
    ev = ev.with_columns(
        pl.Series("reg", region_of(ev["row"].to_numpy(), ev["col"].to_numpy(), region_size))
    ).with_columns(pl.col("reg").shift(1).over(["world_id", "agent_id"]).alias("prev"))
    trips = ev.filter(pl.col("prev").is_not_null() & (pl.col("prev") != pl.col("reg")))
    trips = trips.with_columns(
        pl.min_horizontal("prev", "reg").alias("r1"), pl.max_horizontal("prev", "reg").alias("r2")
    )
    routes = trips.group_by(["world_id", "agent_id", "r1", "r2"], maintain_order=True).len("trips")
    rec = routes.filter(pl.col("trips") >= min_trips)
    worlds = pl.DataFrame(
        {"world_id": sorted(set(tr["world_id"].to_list()))}, schema={"world_id": pl.Int32}
    )
    agg = rec.group_by("world_id", maintain_order=True).agg(
        pl.col("agent_id").n_unique().alias("n_agents_with_routes"),
        pl.len().alias("n_recurrent_routes"),
        pl.col("trips").mean().alias("mean_trips_per_route"),
    )
    tot = trips.group_by("world_id", maintain_order=True).agg(pl.len().alias("n_trips"))
    return (
        worlds.join(tot, on="world_id", how="left")
        .join(agg, on="world_id", how="left")
        .with_columns(
            pl.col("n_trips").fill_null(0),
            pl.col("n_agents_with_routes").fill_null(0),
            pl.col("n_recurrent_routes").fill_null(0),
        )
        .sort("world_id")
    )


# ---------------------------------------------------------------------------------------------
# detectors
def detect_reciprocal_exchange(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    window: int = 5,
    radius: float = 2.0,
    max_stale: int = 5,
    require_different_item: bool = False,
    min_transfers: int = 20,
) -> Finding | None:
    """Are transfers returned more often than spatial co-location alone predicts?

    Statistic per world: share of transfers A->B at tick t followed by a transfer B->A in
    (t, t + ``window``] (optionally of a different item). Spatially matched null: each
    transfer keeps its giver, tick and item, and its recipient is redrawn uniformly among the
    agents within ``radius`` of the giver at that tick, so agents that stay close and give to
    whoever is nearby produce the same raw return rate in the null. Transfers whose recipient
    was not within ``radius`` are held fixed.
    """
    tr = transfers(store, vocab)
    if tr.height == 0:
        return None
    grids = position_grids(store, max_stale=max_stale)
    if not grids:
        return None
    rng = np.random.default_rng(seed)
    observed, nulls, worlds, rows = [], [], [], []
    for w, df in per_world(tr.sort(["world_id", "tick"])):
        g = grids.get(w)
        if g is None or df.height < min_transfers:
            continue
        t = df["tick"].to_numpy()
        gi = g.agent_index(df["giver"].to_numpy())
        ri = g.agent_index(df["recipient"].to_numpy())
        if (gi < 0).any() or (ri < 0).any():
            keep = (gi >= 0) & (ri >= 0)
            t, gi, ri, df = t[keep], gi[keep], ri[keep], df.filter(pl.Series(keep))
        m = t.size
        if m < min_transfers:
            continue
        pool = colocated_with(g, g.tick_index(t), gi, radius)
        n_pool = pool.sum(1)
        testable = pool[np.arange(m), ri] & (n_pool > 0)
        k, j = _time_pairs(t, window)
        if require_different_item:
            it = df["item"].fill_null("").to_numpy()
            sel = it[k] != it[j]
            k, j = k[sel], j[sel]
        possible_k = np.where(testable[k], pool[k, gi[j]], ri[k] == gi[j])
        possible_j = np.where(testable[j], pool[j, gi[k]], ri[j] == gi[k])
        sel = possible_k & possible_j
        k, j = k[sel], j[sel]
        obs = float(_returned(gi, ri, k, j, m)[0].mean())
        order = np.argsort(~pool, axis=1, kind="stable")
        u = (rng.random((n_perm, m)) * np.maximum(n_pool, 1)).astype(np.int64)
        draw = order[np.arange(m)[None, :], u]
        rnull = np.where(testable[None, :], draw, ri[None, :])
        null = _returned(gi, rnull, k, j, m).mean(1)
        observed.append(obs)
        nulls.append(null)
        worlds.append(w)
        rows.append(
            {
                "world_id": w,
                "n_transfers": int(m),
                "n_spatially_matched": int(testable.sum()),
                "return_rate": obs,
                "null_return_rate_mean": float(null.mean()),
                "mean_colocated_agents": float(n_pool.mean()),
            }
        )
    if not worlds:
        return None
    test = S.world_permutation_test(
        "return rate vs spatially matched recipients",
        f"share of transfers A->B followed by B->A within {window} ticks",
        f"recipient redrawn among agents within radius {radius} of the giver at the same tick",
        observed,
        nulls,
        alpha=alpha,
    )
    return make_finding(
        store,
        domain=DOMAIN,
        kind="reciprocal_exchange",
        claim=(
            f"Transfers are returned (B->A within {window} ticks of A->B) more often than "
            "co-location predicts (reciprocal exchange pattern)"
        ),
        tests=[test],
        world_ids=worlds,
        metrics={"per_world": rows, "window": window, "radius": radius},
        limitations=[
            "radius must match the physical transfer range",
            "a return is any reverse transfer in the window, not a negotiated or conditional one",
        ],
        validation_hooks=(
            "return_block_intervention: prevent B from giving to A after A->B and measure "
            "whether A's later giving to B changes",
        ),
    )


def detect_specialization(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    region_size: float = 10.0,
    n_time_bins: int = 4,
    min_events: int = 30,
) -> Finding | None:
    """Do agents' production profiles depend on the agent beyond where and when they produce?

    Statistic per world: I(agent; item | region x time bin) of ``produce`` events (plug-in,
    bits). Null: agent labels permuted among production events within the same region x time
    bin, which keeps what is produced where and when (geographic coincidence) and destroys
    only agent-specific item preference. ``region_size`` must resolve the resource geography.
    """
    if not _has_events(store, [vocab.produce]):
        return None
    df = activities(store, [vocab.produce], vocab).drop_nulls(["row", "col", "item", "agent_id"])
    if df.height == 0:
        return None
    tr = store.tick_range()
    rng = np.random.default_rng(seed)
    observed, nulls, worlds, rows = [], [], [], []
    for w, d in per_world(df):
        if d.height < min_events:
            continue
        reg = region_of(d["row"].to_numpy(), d["col"].to_numpy(), region_size)
        tb = np.clip(
            ((d["tick"].to_numpy() - tr[0]) * n_time_bins) // max(tr[1] - tr[0], 1),
            0,
            n_time_bins - 1,
        )
        strata = reg * n_time_bins + tb
        agent = d["agent_id"].to_numpy()
        item = d["item"].to_numpy()
        obs, null, _ = S.cmi_permutation_test(agent, item, strata, n_perm, rng)
        _, ai = np.unique(agent, return_inverse=True)
        _, ii = np.unique(item, return_inverse=True)
        c = np.zeros((ai.max() + 1, ii.max() + 1))
        np.add.at(c, (ai, ii), 1)
        observed.append(obs)
        nulls.append(null)
        worlds.append(w)
        rows.append(
            {
                "world_id": w,
                "n_production": int(d.height),
                "n_agents": int(c.shape[0]),
                "n_strata": int(np.unique(strata).size),
                "cmi_bits": obs,
                "null_cmi_mean": float(null.mean()),
                "mean_agent_entropy_bits": float(_entropy_rows(c).mean()),
                "production_gini": S.gini(c.sum(1)),
            }
        )
    if not worlds:
        return None
    test = S.world_permutation_test(
        "agent-item dependence beyond region and time",
        "I(agent; item | region x time bin) of production events (bits)",
        f"agent labels permuted within region (side {region_size}) x time bin strata",
        observed,
        nulls,
        alpha=alpha,
    )
    return make_finding(
        store,
        domain=DOMAIN,
        kind="specialization",
        claim=(
            "Agents' production profiles are more concentrated than where and when they "
            "produce explains (activity specialization pattern)"
        ),
        tests=[test],
        world_ids=worlds,
        metrics={"per_world": rows, "region_size": region_size, "n_time_bins": n_time_bins},
        limitations=[
            "resource heterogeneity finer than region_size can mimic specialization",
            "no division-of-labour benefit is tested; profile concentration only",
        ],
        validation_hooks=(
            "resource_swap_intervention: move resources between regions and test whether "
            "agents keep their production profile",
        ),
    )


# ---------------------------------------------------------------------------------------------
# endpoint summary
DETECTORS = {
    "reciprocal_exchange": detect_reciprocal_exchange,
    "specialization": detect_specialization,
}


def _frame_or_unavailable(df: pl.DataFrame | None) -> Any:
    return {"status": "unavailable"} if df is None else {"status": "ok", "rows": df.to_dicts()}


def summary(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB, seed: int = 0
) -> dict[str, Any]:
    """Strictly JSON-serializable economic summary for a server endpoint.

    Analyses whose events are not logged are ``{"status": "unavailable"}``, never zeros.
    """
    spec = activity_specialization(store, vocab=vocab)
    spec_world = (
        None
        if spec is None
        else spec.group_by("world_id", maintain_order=True)
        .agg(
            pl.len().alias("n_agents"),
            pl.col("normalized_entropy").mean().alias("mean_normalized_entropy"),
            pl.col("n")
            .map_batches(lambda s: pl.Series([S.gini(s.to_numpy())]))
            .first()
            .alias("activity_gini"),
        )
        .sort("world_id")
    )
    findings = {}
    for name, fn in DETECTORS.items():
        f = fn(store, vocab=vocab, seed=seed) if store.has("events") else None
        findings[name] = {"status": "unavailable"} if f is None else {"status": "ok", **f.to_dict()}
    return json_safe(
        {
            "domain": DOMAIN,
            "data_label": store.data_label().value,
            "n_worlds": len(store.world_ids()),
            "transfer_volume": _frame_or_unavailable(transfer_volume(store, vocab=vocab)),
            "recurrence": _frame_or_unavailable(transfer_recurrence(store, vocab=vocab)),
            "reciprocal_returns": _frame_or_unavailable(
                reciprocal_exchange_rate(store, vocab=vocab)
            ),
            "specialization": _frame_or_unavailable(spec_world),
            "geography": _frame_or_unavailable(geographic_dependence(store, vocab=vocab)),
            "storage": _frame_or_unavailable(storage(store, vocab=vocab)),
            "concentration": _frame_or_unavailable(concentration(store, vocab=vocab)),
            "productivity": _frame_or_unavailable(
                None
                if (pr := productivity(store, vocab=vocab)) is None
                else pr.group_by("world_id", maintain_order=True)
                .agg(pl.col("per_tick").mean().alias("mean_per_tick"), pl.len().alias("n_agents"))
                .sort("world_id")
            ),
            "sustainability": sustainability(store, vocab=vocab),
            "pass_through": pass_through_flow(store, vocab=vocab, seed=seed),
            "routes": _frame_or_unavailable(route_recurrence(store, vocab=vocab)),
            "findings": findings,
        }
    )
