"""Genealogy: parent/offspring structure, lineages and extinctions from logged births and deaths.

Everything here is an observed fact (``BirthEvent`` rows and ``death`` events), not an inference.
Agents are keyed by ``(world_id, agent_id)`` because ids may repeat across worlds. The tree is
built once into flat numpy arrays:

* ``parent``: dense index of the parent node, ``-1`` for a lineage founder (a birth row with a
  null ``parent_id``, or an agent that appears only as a parent);
* ``root`` and ``generation``: found by pointer jumping (vectorized, ``O(log depth)`` passes),
  so a million agents is a handful of array operations;
* children: CSR arrays for vectorized descendant expansion.

A lineage is the set of agents sharing a founder (``root``). It is extinct when every member has
a logged death; its extinction tick is the last such death. Members without a logged death are
treated as alive. The store's world/branch filter selects which worlds and branch are read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from emergence.evidence import EventRef, EvidenceLevel, Finding, Outcome
from emergence.features import deaths
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

NO_TICK = np.iinfo(np.int64).min


class GenealogyError(ValueError):
    """The logged parent map is not a forest (e.g. contains a cycle)."""


def _none(x) -> int | None:
    return None if x == NO_TICK else int(x)


def _nullable(a: np.ndarray) -> pl.Series:
    return pl.Series(a).set(pl.Series(a == NO_TICK), None)


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenate ``arange(s, s + c)`` for every (s, c), vectorized."""
    counts = counts.astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.cumsum(counts)
    offs = np.repeat(starts.astype(np.int64) - (ends - counts), counts)
    return np.arange(total, dtype=np.int64) + offs


def pointer_jump(parent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Root index and depth of every node of a forest given ``parent`` (``-1`` = root).

    List ranking by pointer jumping: about ``log2(max depth)`` vectorized rounds. Raises
    :class:`GenealogyError` when the parent map contains a cycle.
    """
    parent = np.asarray(parent, dtype=np.int64)
    n = parent.size
    idx = np.arange(n, dtype=np.int64)
    ptr = np.where(parent >= 0, parent, idx)
    dist = (parent >= 0).astype(np.int64)
    for _ in range(int(np.ceil(np.log2(max(n, 2)))) + 2):
        nxt = ptr[ptr]
        if np.array_equal(nxt, ptr):
            break
        dist = dist + dist[ptr]
        ptr = nxt
    if n and (not np.array_equal(ptr[ptr], ptr) or np.any(parent[ptr] >= 0)):
        raise GenealogyError("parent map contains a cycle")
    return ptr, dist


def _lookup(world: np.ndarray, agent: np.ndarray, qw, qa) -> np.ndarray:
    """Index of every (qw, qa) among the nodes (world, agent); -1 when absent."""
    nodes = pl.DataFrame(
        {"w": world, "a": agent, "i": np.arange(world.size, dtype=np.int64)},
        schema={"w": pl.Int64, "a": pl.Int64, "i": pl.Int64},
    )
    q = pl.DataFrame(
        {"w": np.asarray(qw, dtype=np.int64), "a": np.asarray(qa, dtype=np.int64)},
        schema={"w": pl.Int64, "a": pl.Int64},
    )
    out = q.join(nodes, on=["w", "a"], how="left", maintain_order="left")["i"]
    return out.fill_null(-1).to_numpy().astype(np.int64)


@dataclass
class Genealogy:
    """Flat-array genealogy of every agent with a birth row or a logged child."""

    world: np.ndarray
    agent: np.ndarray
    parent: np.ndarray
    birth_tick: np.ndarray  # NO_TICK when the agent has no birth row
    death_tick: np.ndarray  # NO_TICK when no death was logged
    root: np.ndarray
    generation: np.ndarray
    child_ptr: np.ndarray
    child_idx: np.ndarray
    end_tick: int | None  # last observed tick of the store (inclusive)
    death_event: str = "death"

    # construction ---------------------------------------------------------------------------
    @classmethod
    def from_frames(
        cls,
        births: pl.DataFrame,
        death_rows: pl.DataFrame | None = None,
        end_tick: int | None = None,
        death_event: str = "death",
    ) -> Genealogy:
        b = (
            births.select(
                pl.col("world_id").cast(pl.Int64),
                pl.col("tick").cast(pl.Int64),
                pl.col("parent_id").cast(pl.Int64),
                pl.col("offspring_id").cast(pl.Int64).alias("agent_id"),
            )
            .sort(["world_id", "tick"], maintain_order=True)
            .unique(["world_id", "agent_id"], keep="first", maintain_order=True)
        )
        parents_only = (
            b.filter(pl.col("parent_id").is_not_null())
            .select("world_id", pl.col("parent_id").alias("agent_id"))
            .unique()
            .join(b.select("world_id", "agent_id"), on=["world_id", "agent_id"], how="anti")
            .with_columns(
                pl.lit(None, pl.Int64).alias("tick"), pl.lit(None, pl.Int64).alias("parent_id")
            )
            .select(b.columns)
        )
        nodes = pl.concat([b, parents_only]).sort(["world_id", "agent_id"])
        world = nodes["world_id"].to_numpy().astype(np.int64)
        agent = nodes["agent_id"].to_numpy().astype(np.int64)
        birth = nodes["tick"].fill_null(NO_TICK).to_numpy().astype(np.int64)
        has_parent = nodes["parent_id"].is_not_null().to_numpy()
        parent = np.full(world.size, -1, dtype=np.int64)
        if has_parent.any():
            pid = nodes["parent_id"].drop_nulls().to_numpy().astype(np.int64)
            parent[has_parent] = _lookup(world, agent, world[has_parent], pid)
        if np.any(parent == np.arange(world.size)):
            raise GenealogyError("an agent is logged as its own parent")
        root, gen = pointer_jump(parent)
        death = np.full(world.size, NO_TICK, dtype=np.int64)
        if death_rows is not None and death_rows.height:
            d = death_rows.group_by("world_id", "agent_id").agg(pl.col("tick").min())
            di = _lookup(world, agent, d["world_id"].to_numpy(), d["agent_id"].to_numpy())
            ok = di >= 0
            death[di[ok]] = d["tick"].to_numpy().astype(np.int64)[ok]
        has_p = parent >= 0
        order = np.argsort(parent[has_p], kind="stable")
        child_idx = np.flatnonzero(has_p)[order]
        child_ptr = np.zeros(world.size + 1, dtype=np.int64)
        np.cumsum(np.bincount(parent[has_p], minlength=world.size), out=child_ptr[1:])
        return cls(
            world,
            agent,
            parent,
            birth,
            death,
            root,
            gen,
            child_ptr,
            child_idx,
            end_tick,
            death_event,
        )

    # node queries -----------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.world.size)

    def index(self, world_id: int, agent_id: int) -> int:
        i = int(self.indices([world_id], [agent_id])[0])
        if i < 0:
            raise KeyError(f"agent {agent_id} not in the genealogy of world {world_id}")
        return i

    def indices(self, world_ids, agent_ids) -> np.ndarray:
        """Vectorized lookup; ``-1`` for unknown agents."""
        return _lookup(self.world, self.agent, world_ids, agent_ids)

    def _ids(self, idx: np.ndarray) -> list[int]:
        return [int(x) for x in self.agent[idx]]

    def children_idx(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        starts = self.child_ptr[idx]
        return self.child_idx[_ranges(starts, self.child_ptr[idx + 1] - starts)]

    def parent_of(self, world_id: int, agent_id: int) -> int | None:
        p = self.parent[self.index(world_id, agent_id)]
        return None if p < 0 else int(self.agent[p])

    def children(self, world_id: int, agent_id: int) -> list[int]:
        return sorted(self._ids(self.children_idx([self.index(world_id, agent_id)])))

    def ancestors_idx(self, i: int) -> np.ndarray:
        out = []
        p = self.parent[i]
        while p >= 0:
            out.append(p)
            p = self.parent[p]
        return np.asarray(out, dtype=np.int64)

    def ancestors(self, world_id: int, agent_id: int) -> list[int]:
        """Ancestors nearest first (parent, grandparent, ..., founder)."""
        return self._ids(self.ancestors_idx(self.index(world_id, agent_id)))

    def descendants_idx(self, i: int, max_depth: int | None = None) -> np.ndarray:
        out = []
        frontier = np.array([i], dtype=np.int64)
        depth = 0
        while frontier.size and (max_depth is None or depth < max_depth):
            frontier = self.children_idx(frontier)
            out.append(frontier)
            depth += 1
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def descendants(self, world_id: int, agent_id: int, max_depth: int | None = None) -> list[int]:
        return sorted(self._ids(self.descendants_idx(self.index(world_id, agent_id), max_depth)))

    def root_of(self, world_id: int, agent_id: int) -> int:
        return int(self.agent[self.root[self.index(world_id, agent_id)]])

    def generation_of(self, world_id: int, agent_id: int) -> int:
        return int(self.generation[self.index(world_id, agent_id)])

    def descendant_counts(self) -> np.ndarray:
        """Descendants (any depth) of every node: one vectorized pass per generation level."""
        cnt = np.zeros(self.n, dtype=np.int64)
        if not self.n:
            return cnt
        order = np.argsort(-self.generation, kind="stable")
        bounds = np.flatnonzero(np.diff(self.generation[order])) + 1
        for level in np.split(order, bounds):
            p = self.parent[level]
            m = p >= 0
            np.add.at(cnt, p[m], cnt[level[m]] + 1)
        return cnt

    def alive_at(self, tick: int) -> np.ndarray:
        """Born at or before ``tick`` (founders without a birth row count as born) and not dead
        at or before it."""
        born = (self.birth_tick == NO_TICK) | (self.birth_tick <= tick)
        not_dead = (self.death_tick == NO_TICK) | (self.death_tick > tick)
        return born & not_dead

    # tables ---------------------------------------------------------------------------------
    def agents_frame(self) -> pl.DataFrame:
        """One row per agent: ids, parent, root, generation, birth/death tick, descendants."""
        par = np.where(self.parent >= 0, self.agent[np.maximum(self.parent, 0)], NO_TICK)
        return pl.DataFrame(
            {
                "world_id": self.world,
                "agent_id": self.agent,
                "parent_id": _nullable(par),
                "root_id": self.agent[self.root],
                "generation": self.generation,
                "birth_tick": _nullable(self.birth_tick),
                "death_tick": _nullable(self.death_tick),
                "n_descendants": self.descendant_counts(),
            }
        )

    def lineages(self) -> pl.DataFrame:
        """Per lineage: size, living at end, founding tick, extinction, persistence.

        ``persistence`` = (extinction tick, or the store's last tick while extant) minus the
        founding tick (earliest logged birth in the lineage; null if no member has a birth row).
        """
        dead = self.death_tick != NO_TICK
        df = pl.DataFrame(
            {
                "world_id": self.world,
                "root_id": self.agent[self.root],
                "agent_id": self.agent,
                "gen": self.generation,
                "birth": _nullable(self.birth_tick),
                "death": _nullable(self.death_tick),
                "dead": dead,
            },
            schema={
                "world_id": pl.Int64,
                "root_id": pl.Int64,
                "agent_id": pl.Int64,
                "gen": pl.Int64,
                "birth": pl.Int64,
                "death": pl.Int64,
                "dead": pl.Boolean,
            },
        )
        end = pl.lit(self.end_tick, pl.Int64) if self.end_tick is not None else pl.col("last")
        out = (
            df.group_by("world_id", "root_id")
            .agg(
                pl.len().cast(pl.Int64).alias("size"),
                (~pl.col("dead")).sum().cast(pl.Int64).alias("living"),
                pl.col("gen").max().alias("max_generation"),
                pl.col("birth").min().alias("founding_tick"),
                pl.col("dead").all().alias("extinct"),
                pl.col("death").max().alias("last"),
                pl.col("agent_id")
                .sort_by("death", descending=True, nulls_last=True)
                .first()
                .alias("last_agent"),
            )
            .with_columns(
                pl.when(pl.col("extinct")).then(pl.col("last")).alias("extinction_tick"),
                pl.when(pl.col("extinct")).then(pl.col("last_agent")).alias("last_death_agent"),
            )
            .with_columns(
                (pl.coalesce(pl.col("extinction_tick"), end) - pl.col("founding_tick")).alias(
                    "persistence"
                )
            )
        )
        return out.select(
            "world_id",
            "root_id",
            "size",
            "living",
            "max_generation",
            "founding_tick",
            "extinct",
            "extinction_tick",
            "last_death_agent",
            "persistence",
        ).sort(["world_id", "size", "root_id"], descending=[False, True, False])

    def lineage_sizes_over_time(
        self, ticks: Sequence[int] | None = None, top_k: int | None = 20, n_points: int = 50
    ) -> pl.DataFrame:
        """Living and ever-born members per lineage on a tick grid (long format).

        Only the ``top_k`` largest lineages per world are returned (``None`` = all). Founders
        without a birth row count from the first grid tick.
        """
        schema = {
            "world_id": pl.Int64,
            "root_id": pl.Int64,
            "tick": pl.Int64,
            "living": pl.Int64,
            "ever_born": pl.Int64,
        }
        if not self.n:
            return pl.DataFrame(schema=schema)
        if ticks is None:
            bt = self.birth_tick[self.birth_tick != NO_TICK]
            dt = self.death_tick[self.death_tick != NO_TICK]
            known = np.concatenate([bt, dt])
            lo = int(known.min()) if known.size else 0
            hi = self.end_tick if self.end_tick is not None else int(known.max(initial=0))
            ticks = np.linspace(lo, hi, n_points).round().astype(np.int64)
        grid = np.unique(np.asarray(ticks, dtype=np.int64))
        g = grid.size
        lin, inv = np.unique(np.stack([self.world, self.root], 1), axis=0, return_inverse=True)
        inv = inv.ravel()
        sizes = np.bincount(inv)
        order = np.lexsort((-sizes, lin[:, 0]))
        if top_k is None:
            sel = order
        else:
            w_sorted = lin[order, 0]
            rank = np.arange(order.size) - np.searchsorted(w_sorted, w_sorted, side="left")
            sel = order[rank < top_k]
        remap = np.full(lin.shape[0], -1, dtype=np.int64)
        remap[sel] = np.arange(sel.size)
        m = remap[inv] >= 0
        row = remap[inv[m]]
        bt = self.birth_tick[m]
        dt = self.death_tick[m]
        b = np.where(bt == NO_TICK, 0, np.searchsorted(grid, bt, side="left"))
        d = np.where(dt == NO_TICK, g, np.searchsorted(grid, dt, side="left"))
        born = np.zeros((sel.size, g + 1), dtype=np.int64)
        np.add.at(born, (row, b), 1)
        died = np.zeros((sel.size, g + 1), dtype=np.int64)
        np.add.at(died, (row, d), 1)
        born = np.cumsum(born, axis=1)[:, :g]
        living = born - np.cumsum(died, axis=1)[:, :g]
        return pl.DataFrame(
            {
                "world_id": np.repeat(lin[sel, 0], g),
                "root_id": np.repeat(self.agent[lin[sel, 1]], g),
                "tick": np.tile(grid, sel.size),
                "living": living.ravel(),
                "ever_born": born.ravel(),
            },
            schema=schema,
        )

    def living_per_lineage(self, tick: int) -> pl.DataFrame:
        """Living members of every lineage at ``tick``."""
        return (
            pl.DataFrame(
                {"world_id": self.world, "root_id": self.agent[self.root], "a": self.alive_at(tick)}
            )
            .group_by("world_id", "root_id")
            .agg(pl.col("a").sum().cast(pl.Int64).alias("living"))
            .sort(["world_id", "root_id"])
        )

    # explorer -------------------------------------------------------------------------------
    def select(
        self,
        world_id: int | None = None,
        agent_id: int | None = None,
        lineage: int | None = None,
        generation: int | tuple[int, int] | None = None,
        depth: int | None = None,
    ) -> np.ndarray:
        """Node indices matching every given filter.

        ``agent_id`` selects that agent with its ancestors and its descendants (up to ``depth``
        generations below it); ``lineage`` selects every member of the lineage founded by that
        agent; ``generation`` is one value or an inclusive ``(lo, hi)`` range.
        """
        mask = np.ones(self.n, dtype=bool)
        if world_id is not None:
            mask &= self.world == int(world_id)
        if agent_id is not None:
            if world_id is None:
                ws = np.unique(self.world[self.agent == int(agent_id)])
                if ws.size != 1:
                    raise KeyError(f"agent {agent_id} is unknown or ambiguous without world_id")
                world_id = int(ws[0])
            i = self.index(int(world_id), int(agent_id))
            part = np.zeros(self.n, dtype=bool)
            part[i] = True
            part[self.ancestors_idx(i)] = True
            part[self.descendants_idx(i, depth)] = True
            mask &= part
        if lineage is not None:
            mask &= self.agent[self.root] == int(lineage)
        if generation is not None:
            lo, hi = (generation, generation) if np.isscalar(generation) else generation
            mask &= (self.generation >= lo) & (self.generation <= hi)
        return np.flatnonzero(mask)

    def tree(self, *, max_nodes: int = 5000, **filters: Any) -> dict[str, Any]:
        """JSON-safe ``{"nodes": [...], "edges": [...]}`` for the genealogy explorer.

        Filters are those of :meth:`select`. Past ``max_nodes`` the shallowest generations are
        kept and ``truncated`` is set. Edges run parent -> child within the returned nodes.
        """
        idx = self.select(**filters)
        n_matching = int(idx.size)
        idx = idx[np.lexsort((self.agent[idx], self.generation[idx], self.world[idx]))]
        truncated = idx.size > max_nodes
        idx = np.sort(idx[:max_nodes])
        desc = self.descendant_counts()
        nkids = np.diff(self.child_ptr)

        def key(i: int) -> str:
            return f"{int(self.world[i])}:{int(self.agent[i])}"

        nodes = [
            {
                "id": key(i),
                "world_id": int(self.world[i]),
                "agent_id": int(self.agent[i]),
                "parent_id": None if self.parent[i] < 0 else int(self.agent[self.parent[i]]),
                "root_id": int(self.agent[self.root[i]]),
                "generation": int(self.generation[i]),
                "birth_tick": _none(self.birth_tick[i]),
                "death_tick": _none(self.death_tick[i]),
                "alive_at_end": bool(self.death_tick[i] == NO_TICK),
                "n_children": int(nkids[i]),
                "n_descendants": int(desc[i]),
            }
            for i in idx.tolist()
        ]
        inset = np.zeros(self.n, dtype=bool)
        inset[idx] = True
        e = idx[self.parent[idx] >= 0]
        e = e[inset[self.parent[e]]]
        edges = [{"source": key(int(self.parent[c])), "target": key(c)} for c in e.tolist()]
        return {
            "nodes": nodes,
            "edges": edges,
            "n_matching": n_matching,
            "truncated": bool(truncated),
            "end_tick": self.end_tick,
        }


def build(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> Genealogy | None:
    """Genealogy of every world in ``store``; ``None`` when no birth rows are logged."""
    births = store.births()
    if births.height == 0:
        return None
    d = deaths(store, vocab) if store.has("events") else None
    tr = store.tick_range()
    end = tr[1] - 1 if tr else None
    bmax = births["tick"].max()
    if bmax is not None:
        end = int(bmax) if end is None else max(end, int(bmax))
    return Genealogy.from_frames(births, d, end_tick=end, death_event=vocab.death)


def extinction_findings(
    g: Genealogy, store: EventStore, max_findings: int | None = 50
) -> list[Finding]:
    """One observed-event Finding per extinct lineage, referencing its last recorded death."""
    lin = g.lineages().filter(pl.col("extinct")).sort(["world_id", "extinction_tick", "root_id"])
    if max_findings is not None:
        lin = lin.head(max_findings)
    if lin.height == 0:
        return []
    label = store.data_label()
    out = []
    for r in lin.iter_rows(named=True):
        w, t = int(r["world_id"]), int(r["extinction_tick"])
        start = r["founding_tick"] if r["founding_tick"] is not None else t
        out.append(
            Finding(
                domain="genealogy",
                kind="lineage_extinction",
                claim=(
                    f"Lineage founded by agent {r['root_id']} in world {w} has no living members"
                    f" after tick {t}: all {r['size']} recorded members have a logged death."
                ),
                evidence_level=EvidenceLevel.OBSERVED_EVENT,
                outcome=Outcome.DETECTED,
                data_label=label,
                provenance=store.provenance([w], tick_range=(int(start), t + 1)),
                events=(EventRef(w, t, g.death_event, agent_id=int(r["last_death_agent"])),),
                metrics={
                    "root_id": int(r["root_id"]),
                    "size": int(r["size"]),
                    "max_generation": int(r["max_generation"]),
                    "founding_tick": r["founding_tick"],
                    "extinction_tick": t,
                    "persistence": r["persistence"],
                },
                limitations=(
                    "Extinction is relative to logged deaths: members without a logged death are "
                    "treated as alive.",
                ),
            )
        )
    return out


def summary(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    seed: int = 0,
    top_k: int = 20,
    max_findings: int = 20,
) -> dict[str, Any]:
    """JSON-safe genealogy overview for a server endpoint (``seed`` unused: nothing is random)."""
    del seed
    g = build(store, vocab)
    if g is None:
        return {"domain": "genealogy", "status": "unavailable", "reason": "no birth events"}
    lin = g.lineages()
    per_world = (
        g.agents_frame()
        .group_by("world_id")
        .agg(
            pl.len().cast(pl.Int64).alias("n_agents"),
            pl.col("parent_id").is_null().sum().cast(pl.Int64).alias("n_founders"),
            pl.col("generation").max().alias("max_generation"),
            pl.col("death_tick").is_null().sum().cast(pl.Int64).alias("living_at_end"),
        )
        .join(
            lin.group_by("world_id").agg(
                pl.len().cast(pl.Int64).alias("n_lineages"),
                pl.col("extinct").sum().cast(pl.Int64).alias("n_extinct"),
            ),
            on="world_id",
        )
        .sort("world_id")
    )
    top = lin.group_by("world_id", maintain_order=True).head(top_k)
    return {
        "domain": "genealogy",
        "status": "ok",
        "data_label": store.data_label().value,
        "evidence_level": EvidenceLevel.OBSERVED_EVENT.value,
        "n_agents": g.n,
        "end_tick": g.end_tick,
        "worlds": per_world.to_dicts(),
        "lineages": top.to_dicts(),
        "findings": [f.to_dict() for f in extinction_findings(g, store, max_findings)],
    }


def detect_lineage_extinctions(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB, max_findings: int = 10, **_: Any
) -> list[Finding] | None:
    """Pipeline adapter: observed-event extinction findings, or None without birth data."""
    g = build(store, vocab)
    if g is None:
        return None
    return extinction_findings(g, store, max_findings=max_findings)


DETECTORS = (detect_lineage_extinctions,)
