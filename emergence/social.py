"""Social organization analytics (Engineer 3 brief, section 15).

Interaction graphs on persistent agent ids, community structure, reciprocity, centrality,
persistence/migration across time windows, attribute assortativity and temporal evolution, plus
candidate detectors that report :class:`~emergence.evidence.Finding` records.

Edges come from logged events only (``vocab`` maps names):

* ``give``: giver -> recipient, ``receive``: sender -> receiver (communication),
  ``attack`` and ``manipulate``: actor -> target (events without a target agent are ignored);
* ``proximity``: repeated co-location, i.e. a pair within Euclidean ``radius`` for at least
  ``min_ticks`` position samples (positions are the ``location`` column of any agent event).

Wording rules: clustering of interactions is reported as "community structure", never as an
alliance; a node with high degree/betweenness/eigenvector score is reported as having "high
centrality", never as a leader. Modularity against a configuration model is *not* evidence of
structure beyond proximity: agents that interact only with whoever is nearby produce modular
graphs whenever they are spatially clustered. :func:`detect_community_beyond_proximity` is the
test that controls for co-location exposure.

Experimental unit: the independent world. Every test computes one statistic and one null
distribution per world and combines worlds with Fisher's method
(:func:`emergence.stats.world_permutation_test`).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import polars as pl

from emergence import stats as S
from emergence.evidence import EvidenceLevel, Finding, Outcome, StatTest
from emergence.features import positions
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

DOMAIN = "social"
INTERACTION_KINDS = ("give", "receive", "attack", "manipulate")
SINGLE_WORLD = "single world: n_units = 1, nothing is replicated across independent worlds"
_EDGE_SCHEMA = {
    "world_id": pl.Int32,
    "tick": pl.Int64,
    "src": pl.Int64,
    "dst": pl.Int64,
    "kind": pl.Utf8,
}
_BLOCK = 4096


def _single_thread_blas():
    """Batched LAPACK on small matrices is slower with BLAS threads (and oversubscribes under
    parallel test workers); limit to one thread when threadpoolctl is available."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover
        return contextlib.nullcontext()
    return threadpool_limits(1, user_api="blas")


# ---------------------------------------------------------------------------------------------
# shared helpers (also used by emergence.economic)
def json_safe(x: Any) -> Any:
    """Recursively convert to strictly JSON-serializable values (non-finite floats -> None)."""
    if isinstance(x, Mapping):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [json_safe(v) for v in x]
    if isinstance(x, pl.DataFrame):
        return json_safe(x.to_dicts())
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def make_finding(
    store: EventStore,
    *,
    domain: str,
    kind: str,
    claim: str,
    tests: Sequence[StatTest],
    world_ids: Sequence[int],
    metrics: Mapping[str, Any],
    limitations: Sequence[str] = (),
    validation_hooks: Sequence[str] = (),
) -> Finding:
    """Statistical-pattern Finding whose outcome is DETECTED iff every attached test passes."""
    detected = bool(tests) and all(t.significant for t in tests)
    lim = list(limitations)
    if len(world_ids) == 1:
        lim.append(SINGLE_WORLD)
    return Finding(
        domain=domain,
        kind=kind,
        claim=claim if detected else f"Not detected: {claim[0].lower()}{claim[1:]}",
        evidence_level=EvidenceLevel.STATISTICAL_PATTERN,
        outcome=Outcome.DETECTED if detected else Outcome.NOT_DETECTED,
        data_label=store.data_label(),
        provenance=store.provenance(list(world_ids)),
        tests=tuple(tests),
        metrics=json_safe(dict(metrics)),
        limitations=tuple(lim),
        validation_hooks=tuple(validation_hooks),
    )


@dataclass(frozen=True)
class PositionGrid:
    """Dense positions of one world: ``xy[t, n]`` is agent ``agents[n]`` at tick ``ticks[t]``.

    Missing samples are forward-filled for at most ``max_stale`` ticks, then NaN (unknown).
    """

    world_id: int
    ticks: np.ndarray
    agents: np.ndarray
    xy: np.ndarray

    def tick_index(self, ticks) -> np.ndarray:
        """Index of the latest sampled tick <= each tick (-1 when none)."""
        return np.searchsorted(self.ticks, np.asarray(ticks), side="right") - 1

    def agent_index(self, ids) -> np.ndarray:
        """Dense index of each agent id (-1 when the agent has no position)."""
        ids = np.asarray(ids, dtype=np.int64)
        if self.agents.size == 0:
            return np.full(ids.shape, -1, dtype=np.int64)
        i = np.clip(np.searchsorted(self.agents, ids), 0, self.agents.size - 1)
        return np.where(self.agents[i] == ids, i, -1)


class AnalysisTooLarge(RuntimeError):
    """The store's time × agent extent exceeds what a dense exposure grid can hold.

    Raised instead of exhausting memory; the API reports the analysis as unavailable.
    """


MAX_GRID_CELLS = 40_000_000  # ~0.6 GB for the [ticks, agents, 2] float64 position grid


def position_grids(
    store: EventStore, *, max_stale: int = 5, every: int = 1
) -> dict[int, PositionGrid]:
    """Per-world :class:`PositionGrid` from every agent event that carries a location."""
    if not store.has("events"):
        return {}
    pos = positions(store, every=every)
    out: dict[int, PositionGrid] = {}
    for (w,), df in pos.partition_by("world_id", as_dict=True, maintain_order=True).items():
        t = df["tick"].to_numpy()
        a = df["agent_id"].to_numpy()
        ticks = np.unique(t)
        agents = np.unique(a)
        ti = np.searchsorted(ticks, t)
        ai = np.searchsorted(agents, a)
        if ticks.size * agents.size > MAX_GRID_CELLS:
            raise AnalysisTooLarge(
                f"exposure grid needs {ticks.size} ticks x {agents.size} agents "
                f"({ticks.size * agents.size:,} cells > {MAX_GRID_CELLS:,}); analyze a shorter "
                "tick window, or a branch with fewer agents"
            )
        xy = np.full((ticks.size, agents.size, 2), np.nan)
        xy[ti, ai, 0] = df["row"].to_numpy()
        xy[ti, ai, 1] = df["col"].to_numpy()
        valid = ~np.isnan(xy[..., 0])
        last = np.where(valid, np.arange(ticks.size)[:, None], -1)
        last = np.maximum.accumulate(last, axis=0)
        safe = np.clip(last, 0, None)
        filled = xy[safe, np.arange(agents.size)[None, :]]
        stale = (last < 0) | (ticks[:, None] - ticks[safe] > max_stale)
        filled[stale] = np.nan
        out[int(w)] = PositionGrid(int(w), ticks, agents, filled)
    return out


def colocated_with(
    grid: PositionGrid, tick_idx: np.ndarray, who: np.ndarray, radius: float
) -> np.ndarray:
    """[M, N] mask: agents within ``radius`` of agent ``who[m]`` at grid tick ``tick_idx[m]``.

    Excludes the agent itself and agents with unknown positions; rows with an invalid tick or
    agent index are all False.
    """
    tick_idx = np.asarray(tick_idx, dtype=np.int64)
    who = np.asarray(who, dtype=np.int64)
    m, n = tick_idx.size, grid.agents.size
    out = np.zeros((m, n), dtype=bool)
    if n == 0:
        return out
    ok = (tick_idx >= 0) & (who >= 0)
    r2 = float(radius) ** 2
    for s in range(0, m, _BLOCK):
        sl = slice(s, s + _BLOCK)
        ti, wi, okb = np.clip(tick_idx[sl], 0, None), np.clip(who[sl], 0, None), ok[sl]
        rows = np.arange(ti.size)
        p = grid.xy[ti]
        me = p[rows, wi]
        with np.errstate(invalid="ignore"):
            blk = ((p - me[:, None, :]) ** 2).sum(-1) <= r2
        blk[rows, wi] = False
        blk &= okb[:, None]
        out[sl] = blk
    return out


def exposure_matrix(
    grid: PositionGrid, radius: float, tick_range: tuple[int, int] | None = None
) -> np.ndarray:
    """[N, N] number of sampled ticks each pair spent within ``radius`` (co-location exposure)."""
    sel = np.arange(grid.ticks.size)
    if tick_range is not None:
        sel = sel[(grid.ticks >= tick_range[0]) & (grid.ticks < tick_range[1])]
    n = grid.agents.size
    out = np.zeros((n, n), dtype=np.int64)
    r2 = float(radius) ** 2
    step = max(1, _BLOCK * 64 // max(n * n, 1))
    for s in range(0, sel.size, step):
        p = grid.xy[sel[s : s + step]]
        with np.errstate(invalid="ignore"):
            d = ((p[:, :, None, :] - p[:, None, :, :]) ** 2).sum(-1) <= r2
        out += d.sum(0)
    np.fill_diagonal(out, 0)
    return out


def region_of(row, col, region_size: float) -> np.ndarray:
    """Integer code of the square region (side ``region_size``) containing each position."""
    r = np.floor(np.asarray(row, dtype=np.float64) / region_size).astype(np.int64)
    c = np.floor(np.asarray(col, dtype=np.float64) / region_size).astype(np.int64)
    return r * 1_000_003 + c


def exposure_matched_same_label(
    grid: PositionGrid,
    src: np.ndarray,
    dst: np.ndarray,
    ticks: np.ndarray,
    label: np.ndarray,
    radius: float,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, int]:
    """Same-label interaction fraction and its exposure-matched partner-resampling null.

    ``label[n]`` is the label of ``grid.agents[n]`` (-1 = unlabeled, never "same"). Each
    interaction keeps its source and tick; under the null its partner is redrawn uniformly among
    agents within ``radius`` of the source at that tick (the latest position sample <= tick).
    Interactions whose actual partner was not within ``radius`` are held fixed. The null of the
    same-label count is a sum of independent Bernoulli(q_m) draws, sampled exactly.

    Returns (observed fraction, [n_perm] null fractions, number of resampled interactions).
    """
    label = np.asarray(label, dtype=np.int64)
    si = grid.agent_index(src)
    di = grid.agent_index(dst)
    m = si.size
    if m == 0:
        return float("nan"), np.full(n_perm, np.nan), 0
    pool = colocated_with(grid, grid.tick_index(ticks), si, radius)
    ls = np.where(si >= 0, label[np.clip(si, 0, None)], -1)
    ld = np.where(di >= 0, label[np.clip(di, 0, None)], -1)
    same_obs = (ls >= 0) & (ls == ld)
    in_pool = (di >= 0) & pool[np.arange(m), np.clip(di, 0, None)]
    n_pool = pool.sum(1)
    q = (pool & (label[None, :] == ls[:, None]) & (ls >= 0)[:, None]).sum(1) / np.maximum(n_pool, 1)
    testable = in_pool & (n_pool > 0)
    fixed = int(same_obs[~testable].sum())
    draws = rng.random((n_perm, int(testable.sum()))) < q[testable][None, :]
    return float(same_obs.mean()), (fixed + draws.sum(1)) / m, int(testable.sum())


def split_ticks(t0: int, t1: int, n: int) -> list[tuple[int, int]]:
    """``n`` contiguous half-open windows covering [t0, t1)."""
    edges = np.linspace(t0, t1, n + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


# ---------------------------------------------------------------------------------------------
# events and graphs
def interaction_events(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    kinds: Sequence[str] = INTERACTION_KINDS,
    tick_range: tuple[int, int] | None = None,
) -> pl.DataFrame:
    """Directed interaction events (world_id, tick, src, dst, kind).

    ``kinds`` are Vocabulary attribute names (``give``, ``receive``, ``attack``,
    ``manipulate``) or raw event types. ``receive`` is flipped so that src is the sender.
    Events without a target agent and self-interactions are dropped.
    """
    if not store.has("events"):
        return pl.DataFrame(schema=_EDGE_SCHEMA)
    names = {getattr(vocab, k, k): k for k in kinds}
    df = store.events(list(names), tick_range).filter(
        pl.col("agent_id").is_not_null()
        & pl.col("target_id").is_not_null()
        & (pl.col("agent_id") != pl.col("target_id"))
    )
    is_recv = pl.col("event_type") == vocab.receive
    return df.select(
        pl.col("world_id").cast(pl.Int32),
        pl.col("tick").cast(pl.Int64),
        pl.when(is_recv)
        .then(pl.col("target_id"))
        .otherwise(pl.col("agent_id"))
        .cast(pl.Int64)
        .alias("src"),
        pl.when(is_recv)
        .then(pl.col("agent_id"))
        .otherwise(pl.col("target_id"))
        .cast(pl.Int64)
        .alias("dst"),
        pl.col("event_type").replace_strict(names, return_dtype=pl.Utf8).alias("kind"),
    ).sort(["world_id", "tick"], maintain_order=True)


def proximity_edges(
    store: EventStore,
    *,
    radius: float = 2.0,
    min_ticks: int = 5,
    max_stale: int = 5,
    tick_range: tuple[int, int] | None = None,
) -> pl.DataFrame:
    """Repeated proximity: (world_id, a, b, ticks) for pairs (a < b) co-located >= min_ticks."""
    rows: list[pl.DataFrame] = []
    for w, g in position_grids(store, max_stale=max_stale).items():
        e = exposure_matrix(g, radius, tick_range)
        a, b = np.nonzero(np.triu(e >= min_ticks, 1))
        rows.append(
            pl.DataFrame(
                {
                    "world_id": pl.Series(np.full(a.size, w), dtype=pl.Int32),
                    "a": pl.Series(g.agents[a], dtype=pl.Int64),
                    "b": pl.Series(g.agents[b], dtype=pl.Int64),
                    "ticks": pl.Series(e[a, b], dtype=pl.Int64),
                }
            )
        )
    if not rows:
        return pl.DataFrame(
            schema={"world_id": pl.Int32, "a": pl.Int64, "b": pl.Int64, "ticks": pl.Int64}
        )
    return pl.concat(rows)


def interaction_graph(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    kinds: Sequence[str] = INTERACTION_KINDS,
    directed: bool = False,
    weighted: bool = True,
    tick_range: tuple[int, int] | None = None,
    proximity: tuple[float, int] | None = None,
    max_stale: int = 5,
) -> dict[int, nx.Graph]:
    """One NetworkX graph per world on persistent agent ids.

    Edge attributes: ``n_<kind>`` per interaction type (and ``n_proximity`` = co-located ticks
    when ``proximity=(radius, min_ticks)``), ``weight`` = their sum (1 when ``weighted=False``).
    Undirected graphs merge both directions. Every world with events gets a (possibly empty)
    graph.
    """
    ev = interaction_events(store, vocab=vocab, kinds=kinds, tick_range=tick_range)
    if not directed:
        ev = ev.with_columns(
            pl.min_horizontal("src", "dst").alias("src"),
            pl.max_horizontal("src", "dst").alias("dst"),
        )
    frames = [
        ev.group_by(["world_id", "src", "dst", "kind"], maintain_order=True)
        .len("n")
        .with_columns(
            pl.concat_str(pl.lit("n_"), pl.col("kind")).alias("kind"), pl.col("n").cast(pl.Int64)
        )
    ]
    if proximity is not None:
        pe = proximity_edges(
            store,
            radius=proximity[0],
            min_ticks=proximity[1],
            max_stale=max_stale,
            tick_range=tick_range,
        ).select(
            "world_id",
            pl.col("a").alias("src"),
            pl.col("b").alias("dst"),
            pl.lit("n_proximity").alias("kind"),
            pl.col("ticks").alias("n"),
        )
        if directed:
            pe = pl.concat([pe, pe.select("world_id", src="dst", dst="src", kind="kind", n="n")])
        frames.append(pe)
    allc = pl.concat(frames)
    graphs: dict[int, nx.Graph] = {
        int(w): nx.DiGraph() if directed else nx.Graph()
        for w in sorted(set(allc["world_id"].to_list()) | set(store.world_ids()))
    }
    if allc.height == 0:
        return graphs
    wide = allc.pivot(on="kind", index=["world_id", "src", "dst"], values="n").fill_null(0)
    kcols = sorted(c for c in wide.columns if c.startswith("n_"))
    wide = wide.with_columns(pl.sum_horizontal(kcols).alias("weight"))
    for (w,), df in wide.partition_by("world_id", as_dict=True).items():
        g = graphs[int(w)]
        for r in df.iter_rows(named=True):
            attrs = {k: int(r[k]) for k in kcols}
            attrs["weight"] = int(r["weight"]) if weighted else 1
            g.add_edge(int(r["src"]), int(r["dst"]), **attrs)
    return graphs


def undirected(g: nx.Graph, weight: str = "weight") -> nx.Graph:
    """Undirected copy summing the weights of both directions (graphs pass through)."""
    if not g.is_directed():
        return g
    h = nx.Graph()
    h.add_nodes_from(g.nodes)
    for u, v, d in g.edges(data=True):
        w = d.get(weight, 1)
        if h.has_edge(u, v):
            h[u][v][weight] += w
        else:
            h.add_edge(u, v, **{weight: w})
    return h


# ---------------------------------------------------------------------------------------------
# descriptive metrics
def detect_communities(
    g: nx.Graph,
    *,
    seed: int = 0,
    resolution: float = 1.0,
    weight: str = "weight",
    method: str = "leiden",
) -> dict[int, int]:
    """Community partition {agent_id: community} (largest community = 0; deterministic in seed).

    Default is Leiden (python-igraph + leidenalg), which guarantees connected communities
    (Traag, Waltman & van Eck 2019) -- a disconnected "community" drawn on the map would be a
    visible error. Louvain (networkx) is the fallback when igraph/leidenalg are unavailable and
    is reported as ``method="louvain"`` by :func:`community_method`.
    """
    h = undirected(g, weight)
    if h.number_of_edges() == 0:
        return {n: i for i, n in enumerate(sorted(h.nodes))}
    if method == "leiden":
        part = _leiden(h, seed=seed, resolution=resolution, weight=weight)
        if part is not None:
            return _relabel(part)
    comms = nx.community.louvain_communities(h, weight=weight, resolution=resolution, seed=seed)
    return _relabel({n: i for i, c in enumerate(comms) for n in c})


def community_method() -> str:
    """Which algorithm :func:`detect_communities` uses on this machine."""
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401

        return "leiden"
    except ImportError:
        return "louvain"


def _relabel(part: Mapping[Any, int]) -> dict[int, int]:
    groups: dict[int, list] = {}
    for n, c in part.items():
        groups.setdefault(c, []).append(n)
    order = sorted(groups.values(), key=lambda c: (-len(c), min(c)))
    return {n: i for i, c in enumerate(order) for n in c}


def _leiden(g: nx.Graph, *, seed: int, resolution: float, weight: str) -> dict[Any, int] | None:
    try:
        import igraph as ig
        import leidenalg
    except ImportError:  # pragma: no cover - optional dependency
        return None
    nodes = sorted(g.nodes)
    index = {n: i for i, n in enumerate(nodes)}
    edges = [(index[u], index[v]) for u, v in g.edges if u != v]
    if not edges:
        return None
    w = [float(g.edges[u, v].get(weight, 1.0)) for u, v in g.edges if u != v]
    graph = ig.Graph(n=len(nodes), edges=edges, directed=False)
    graph.es["weight"] = w
    part = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=w,
        resolution_parameter=resolution,
        seed=int(seed),
    )
    return {nodes[i]: int(c) for i, c in enumerate(part.membership)}


def modularity(g: nx.Graph, partition: Mapping[int, int], weight: str = "weight") -> float | None:
    """Newman modularity of ``partition`` (unlabeled nodes are singletons); None if no edges."""
    h = undirected(g, weight)
    if h.number_of_edges() == 0:
        return None
    groups: dict[Any, set] = {}
    for n in h.nodes:
        groups.setdefault(partition.get(n, ("single", n)), set()).add(n)
    return float(nx.community.modularity(h, list(groups.values()), weight=weight))


def weighted_reciprocity(w: np.ndarray) -> np.ndarray:
    """sum_ij min(w_ij, w_ji) / sum_ij w_ij over the last two axes (0 for an empty graph)."""
    w = np.asarray(w, dtype=np.float64)
    tot = w.sum((-2, -1))
    num = np.minimum(w, np.swapaxes(w, -1, -2)).sum((-2, -1))
    return np.divide(num, tot, out=np.zeros_like(tot), where=tot > 0)


def reciprocity(g: nx.Graph, weight: str = "weight") -> dict[str, float | None]:
    """Edge reciprocity (share of directed edges whose reverse exists) and weighted reciprocity."""
    if not g.is_directed() or g.number_of_edges() == 0:
        return {"edge_reciprocity": None, "weighted_reciprocity": None}
    w = nx.to_numpy_array(g, nodelist=sorted(g.nodes), weight=weight)
    return {
        "edge_reciprocity": float(nx.reciprocity(g)),
        "weighted_reciprocity": float(weighted_reciprocity(w)),
    }


def centrality(g: nx.Graph, weight: str = "weight") -> pl.DataFrame:
    """Per-agent degree, strength, betweenness (distance = 1/weight) and eigenvector centrality.

    Descriptive only: a high score is reported as "high centrality", never as leadership.
    """
    schema = {
        "agent_id": pl.Int64,
        "degree": pl.Int64,
        "strength": pl.Float64,
        "betweenness": pl.Float64,
        "eigenvector": pl.Float64,
    }
    if g.number_of_nodes() == 0:
        return pl.DataFrame(schema=schema)
    h = g.copy()
    for _, _, d in h.edges(data=True):
        d["_dist"] = 1.0 / max(float(d.get(weight, 1.0)), 1e-12)
    bc = nx.betweenness_centrality(h, weight="_dist")
    try:
        ev = nx.eigenvector_centrality_numpy(undirected(g, weight), weight=weight)
    except (nx.NetworkXException, ValueError, TypeError, ArithmeticError):
        ev = {}
    nodes = sorted(g.nodes)
    return pl.DataFrame(
        {
            "agent_id": nodes,
            "degree": [int(g.degree(n)) for n in nodes],
            "strength": [float(g.degree(n, weight=weight)) for n in nodes],
            "betweenness": [float(bc[n]) for n in nodes],
            "eigenvector": [float(abs(ev[n])) if n in ev else None for n in nodes],
        },
        schema=schema,
    ).sort(["eigenvector", "agent_id"], descending=[True, False], nulls_last=True)


def match_partitions(p1: Mapping[int, int], p2: Mapping[int, int]) -> dict[str, Any]:
    """Best-match Jaccard between consecutive partitions and agent migration.

    ``persistence`` is the size-weighted mean over communities of ``p1`` of the best Jaccard
    overlap with any community of ``p2``; an agent present in both partitions *migrates* when
    its ``p2`` community is not the best match of its ``p1`` community.
    """
    if not p1 or not p2:
        return {"persistence": None, "n_agents_both": 0, "n_migrated": 0, "migration_rate": None}
    a1, c1 = np.array(list(p1)), np.array(list(p1.values()))
    a2, c2 = np.array(list(p2)), np.array(list(p2.values()))
    _, c1 = np.unique(c1, return_inverse=True)
    _, c2 = np.unique(c2, return_inverse=True)
    s1, s2 = np.bincount(c1), np.bincount(c2)
    common, i1, i2 = np.intersect1d(a1, a2, return_indices=True)
    inter = np.zeros((s1.size, s2.size))
    np.add.at(inter, (c1[i1], c2[i2]), 1)
    jac = inter / (s1[:, None] + s2[None, :] - inter)
    match = jac.argmax(1)
    migrated = int((match[c1[i1]] != c2[i2]).sum())
    return {
        "persistence": float((jac.max(1) * s1).sum() / s1.sum()),
        "n_agents_both": int(common.size),
        "n_migrated": migrated,
        "migration_rate": migrated / common.size if common.size else None,
    }


def community_persistence(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    kinds: Sequence[str] = INTERACTION_KINDS,
    n_windows: int = 4,
    seed: int = 0,
    resolution: float = 1.0,
) -> pl.DataFrame:
    """Community persistence and migration between consecutive time windows, per world."""
    schema = {
        "world_id": pl.Int64,
        "window_start": pl.Int64,
        "next_start": pl.Int64,
        "persistence": pl.Float64,
        "n_agents_both": pl.Int64,
        "n_migrated": pl.Int64,
        "migration_rate": pl.Float64,
    }
    tr = store.tick_range()
    if tr is None:
        return pl.DataFrame(schema=schema)
    parts: dict[int, list] = {}
    for win in split_ticks(tr[0], tr[1], n_windows):
        for w, g in interaction_graph(store, vocab=vocab, kinds=kinds, tick_range=win).items():
            p = detect_communities(g, seed=seed, resolution=resolution)
            parts.setdefault(w, []).append((win, p))
    rows = []
    for w, ps in parts.items():
        for (wa, pa), (wb, pb) in zip(ps[:-1], ps[1:], strict=True):
            rows.append(
                {"world_id": w, "window_start": wa[0], "next_start": wb[0]}
                | match_partitions(pa, pb)
            )
    return pl.DataFrame(rows, schema=schema)


def _mixing_r(codes_u: np.ndarray, codes_v: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Newman's attribute assortativity for rows of endpoint label codes [P, E] (symmetrized)."""
    codes_u = np.atleast_2d(codes_u)
    codes_v = np.atleast_2d(codes_v)
    p = codes_u.shape[0]
    offs = (np.arange(p) * k * k)[:, None]
    ww = np.broadcast_to(np.asarray(w, dtype=np.float64), codes_u.shape)
    e = np.bincount(
        np.concatenate([codes_u * k + codes_v + offs, codes_v * k + codes_u + offs], 1).ravel(),
        weights=np.concatenate([ww, ww], 1).ravel(),
        minlength=p * k * k,
    ).reshape(p, k, k)
    e /= e.sum((1, 2), keepdims=True)
    a = e.sum(2)
    tr = np.trace(e, axis1=1, axis2=2)
    s = (a * a).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s < 1 - 1e-12, (tr - s) / (1 - s), np.nan)


def attribute_assortativity(
    g: nx.Graph, attribute: Mapping[int, Any], weight: str = "weight"
) -> float | None:
    """Weighted attribute (label) assortativity over edges whose endpoints are both labeled."""
    h = undirected(g, weight)
    e = [
        (u, v, d.get(weight, 1))
        for u, v, d in h.edges(data=True)
        if u in attribute and v in attribute
    ]
    if not e:
        return None
    labels, codes = np.unique(
        np.array([str(attribute[u]) for u, _, _ in e] + [str(attribute[v]) for _, v, _ in e]),
        return_inverse=True,
    )
    m = len(e)
    r = _mixing_r(codes[:m], codes[m:], np.array([x[2] for x in e], dtype=float), labels.size)
    return float(r[0]) if np.isfinite(r[0]) else None


def lineage_roots(store: EventStore) -> pl.DataFrame:
    """(world_id, agent_id, root_id): founding ancestor of every offspring in the births table.

    Parents that are never born in the table are roots; founders absent from births are not
    listed (callers treat an agent without a row as its own root).
    """
    b = store.births()
    schema = {"world_id": pl.Int64, "agent_id": pl.Int64, "root_id": pl.Int64}
    if b.height == 0:
        return pl.DataFrame(schema=schema)
    out = []
    for (w,), df in b.partition_by("world_id", as_dict=True).items():
        kid = df["offspring_id"].to_numpy().astype(np.int64)
        par = df["parent_id"].fill_null(-1).to_numpy().astype(np.int64)
        order = np.argsort(kid)
        kid, par = kid[order], par[order]
        root = np.where(par < 0, kid, par)
        for _ in range(64):
            j = np.clip(np.searchsorted(kid, root), 0, kid.size - 1)
            nxt = np.where((kid[j] == root) & (par[j] >= 0), par[j], root)
            if np.array_equal(nxt, root):
                break
            root = nxt
        out.append(
            pl.DataFrame({"world_id": np.full(kid.size, int(w)), "agent_id": kid, "root_id": root})
        )
    return pl.concat(out).cast(schema).sort(["world_id", "agent_id"])


def temporal_evolution(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    kinds: Sequence[str] = INTERACTION_KINDS,
    n_windows: int = 4,
    seed: int = 0,
) -> pl.DataFrame:
    """Graph metrics per world and time window (temporal network evolution)."""
    schema = {
        "world_id": pl.Int64,
        "tick_start": pl.Int64,
        "tick_end": pl.Int64,
        "n_agents": pl.Int64,
        "n_edges": pl.Int64,
        "n_interactions": pl.Int64,
        "density": pl.Float64,
        "mean_degree": pl.Float64,
        "modularity": pl.Float64,
        "n_communities": pl.Int64,
        "weighted_reciprocity": pl.Float64,
    }
    tr = store.tick_range()
    rows = []
    for win in split_ticks(tr[0], tr[1], n_windows) if tr else []:
        gs = interaction_graph(store, vocab=vocab, kinds=kinds, directed=True, tick_range=win)
        for w, g in gs.items():
            h = undirected(g)
            n = h.number_of_nodes()
            part = detect_communities(h, seed=seed)
            rows.append(
                {
                    "world_id": w,
                    "tick_start": win[0],
                    "tick_end": win[1],
                    "n_agents": n,
                    "n_edges": h.number_of_edges(),
                    "n_interactions": int(h.size(weight="weight")),
                    "density": nx.density(h) if n > 1 else None,
                    "mean_degree": 2 * h.number_of_edges() / n if n else None,
                    "modularity": modularity(h, part),
                    "n_communities": len(set(part.values())),
                    "weighted_reciprocity": reciprocity(g)["weighted_reciprocity"],
                }
            )
    return pl.DataFrame(rows, schema=schema)


# ---------------------------------------------------------------------------------------------
# null models
def shuffle_targets(src: np.ndarray, dst: np.ndarray, n_perm: int, rng) -> np.ndarray:
    """[n_perm, M] target permutations (directed configuration model of the event multigraph).

    Out- and in-strengths of every agent are preserved exactly. Self-loops created by the
    permutation are removed by random target swaps, which keep both strengths.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    m = src.size
    if m == 0:
        return np.empty((n_perm, 0), dtype=np.int64)
    out = np.ascontiguousarray(dst[S.permutation_indices(m, n_perm, rng)])
    if m < 2:
        return out
    flat = out.reshape(-1)
    srcf = np.tile(src, n_perm)
    for _ in range(50):
        bad = np.nonzero(flat == srcf)[0]
        if bad.size == 0:
            break
        j = (bad // m) * m + rng.integers(0, m, bad.size)
        ok = (flat[j] != srcf[bad]) & (flat[bad] != srcf[j]) & (j != bad) & ~np.isin(j, bad)
        _, first = np.unique(j, return_index=True)
        keep = np.zeros(bad.size, dtype=bool)
        keep[first] = True
        bad, j = bad[ok & keep], j[ok & keep]
        flat[bad], flat[j] = flat[j], flat[bad].copy()
    for pos in np.nonzero(flat == srcf)[0]:  # hard cases: swap within the row until it is clean
        row = (pos // m) * m
        val = flat[row : row + m]
        for _ in range(m * 4):
            k = int(rng.integers(0, m))
            c = pos - row
            if val[k] != srcf[pos] and val[c] != src[k]:
                val[c], val[k] = val[k], val[c]
                break
    return out


def erdos_renyi_events(n_nodes: int, m: int, n_perm: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """[n_perm, M] (src, dst) uniform over ordered pairs of distinct nodes (G(n, m) multigraph)."""
    a = rng.integers(0, n_nodes, (n_perm, m))
    b = (a + rng.integers(1, max(n_nodes, 2), (n_perm, m))) % max(n_nodes, 1)
    return a, b


def count_matrices(src: np.ndarray, dst: np.ndarray, n: int, symmetric: bool) -> np.ndarray:
    """[P, n, n] event counts from rows of dense (src, dst) indices; diagonal zeroed."""
    src = np.atleast_2d(src)
    dst = np.atleast_2d(dst)
    p = src.shape[0]
    offs = (np.arange(p) * n * n)[:, None]
    w = np.bincount((src * n + dst + offs).ravel(), minlength=p * n * n).reshape(p, n, n)
    w = w.astype(np.float64)
    if symmetric:
        w = w + np.swapaxes(w, 1, 2)
    idx = np.arange(n)
    w[:, idx, idx] = 0
    return w


def spectral_modularity(w: np.ndarray, max_bytes: int = 1 << 27) -> np.ndarray:
    """Modularity of the leading-eigenvector bisection (Newman 2006) for [..., N, N] weights.

    Batched and deterministic; 0 when the modularity matrix has no positive eigenvalue. Work is
    chunked over the leading axis so peak extra memory stays near ``max_bytes`` for large N
    (eigh is O(N^3) per matrix, so cost grows fast with the number of agents in a world).
    """
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == 2:
        return spectral_modularity(w[None], max_bytes)[0]
    p, n = w.shape[0], w.shape[-1]
    per = max(8, int(max_bytes // max(1, 8 * n * n)))
    out = np.empty(p, dtype=np.float64)
    for a in range(0, p, per):
        block = w[a : a + per]
        k = block.sum(-1)
        two_m = k.sum(-1)
        safe = np.where(two_m > 0, two_m, 1.0)
        b = block - k[..., :, None] * k[..., None, :] / safe[..., None, None]
        with _single_thread_blas():
            vals, vecs = np.linalg.eigh(b)
        sgn = np.where(vecs[..., :, -1] >= 0, 1.0, -1.0)
        q = np.einsum("...i,...ij,...j->...", sgn, b, sgn) / (2 * safe)
        out[a : a + per] = np.where((vals[..., -1] > 1e-9) & (two_m > 0), q, 0.0)
    return out


def _dense(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.unique(np.concatenate([df["src"].to_numpy(), df["dst"].to_numpy()]))
    return (
        ids,
        np.searchsorted(ids, df["src"].to_numpy()),
        np.searchsorted(ids, df["dst"].to_numpy()),
    )


def per_world(df: pl.DataFrame) -> list[tuple[int, pl.DataFrame]]:
    """[(world_id, rows)] sorted by world id."""
    if df.height == 0:
        return []
    parts = df.partition_by("world_id", as_dict=True, maintain_order=True)
    return sorted(((int(k[0]), v) for k, v in parts.items()), key=lambda x: x[0])


def _graph_from_pairs(df: pl.DataFrame) -> nx.Graph:
    g = nx.Graph()
    cnt = (
        df.select(
            pl.min_horizontal("src", "dst").alias("a"), pl.max_horizontal("src", "dst").alias("b")
        )
        .group_by(["a", "b"], maintain_order=True)
        .len("n")
    )
    g.add_weighted_edges_from(
        zip(cnt["a"].to_list(), cnt["b"].to_list(), cnt["n"].to_list(), strict=True)
    )
    return g


# ---------------------------------------------------------------------------------------------
# detectors
def detect_community_beyond_proximity(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    kinds: Sequence[str] = INTERACTION_KINDS,
    radius: float = 2.0,
    max_stale: int = 5,
    split: float = 0.5,
    resolution: float = 1.0,
    min_interactions: int = 20,
) -> Finding | None:
    """Do interactions stay within communities more than co-location exposure predicts?

    Cross-validated design per world: Louvain communities are detected on the interactions in
    the first ``split`` of the world's ticks (detection half). On the remaining ticks (test
    half) the statistic is the fraction of interactions whose two agents share a detected
    community. Exposure-matched null: each test-half interaction keeps its source agent and
    tick, and its partner is redrawn uniformly among the agents within ``radius`` of the
    source at that tick, so the null reproduces who could physically meet whom, and when.
    Interactions whose actual partner was not within ``radius`` are held fixed (counted
    identically in observed and null). Communities are detected once, so the null needs no
    re-detection per permutation.

    Calibrated when, absent social preference, partners are chosen among co-located agents
    independently of community; ``radius`` must match the physical interaction range.
    """
    ev = interaction_events(store, vocab=vocab, kinds=kinds)
    if ev.height == 0:
        return None
    grids = position_grids(store, max_stale=max_stale)
    if not grids:
        return None
    rng = np.random.default_rng(seed)
    observed, nulls, worlds, rows = [], [], [], []
    for w, df in per_world(ev):
        g = grids.get(w)
        if g is None:
            continue
        t = df["tick"].to_numpy()
        cut = int(np.floor(t.min() + split * (t.max() + 1 - t.min())))
        first, second = df.filter(pl.col("tick") < cut), df.filter(pl.col("tick") >= cut)
        if first.height < min_interactions or second.height < min_interactions:
            continue
        g1 = _graph_from_pairs(first)
        part = detect_communities(g1, seed=seed, resolution=resolution)
        comm = np.full(g.agents.size, -1, dtype=np.int64)
        known = g.agent_index(list(part))
        comm[known[known >= 0]] = np.array(list(part.values()))[known >= 0]
        obs, null, n_matched = exposure_matched_same_label(
            g,
            second["src"].to_numpy(),
            second["dst"].to_numpy(),
            second["tick"].to_numpy(),
            comm,
            radius,
            n_perm,
            rng,
        )
        observed.append(obs)
        nulls.append(null)
        worlds.append(w)
        rows.append(
            {
                "world_id": w,
                "split_tick": cut,
                "n_communities": len(set(part.values())),
                "detection_modularity": modularity(g1, part),
                "n_test_interactions": int(second.height),
                "n_exposure_matched": n_matched,
                "within_fraction": obs,
                "null_within_fraction_mean": float(null.mean()),
            }
        )
    if not worlds:
        return None
    test = S.world_permutation_test(
        "within-community interaction fraction (held-out half)",
        "fraction of test-half interactions within first-half communities",
        "exposure-matched partner resampling (partner redrawn among agents within radius "
        f"{radius} of the source at the same tick)",
        observed,
        nulls,
        alpha=alpha,
    )
    return make_finding(
        store,
        domain=DOMAIN,
        kind="community_beyond_proximity",
        claim=(
            "Interactions concentrate within previously detected communities more than "
            "co-location exposure predicts (community structure beyond proximity)"
        ),
        tests=[test],
        world_ids=worlds,
        metrics={"per_world": rows, "radius": radius, "split": split},
        limitations=[
            "radius must match the physical interaction range; if interaction probability "
            "decays with distance inside the radius, spatially clustered groups can still pass",
            "communities are detected on the first half only; drifting groups lower power",
            "association, not mechanism: the preference could stem from unlogged shared state",
        ],
        validation_hooks=(
            "relocation_intervention: randomize agent positions/home regions and retest",
            "partner_availability_control: hold co-location fixed and vary group membership",
        ),
    )


def detect_reciprocity(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    kinds: Sequence[str] = INTERACTION_KINDS,
    min_interactions: int = 20,
) -> Finding | None:
    """Are directed interactions more mutual than chance?

    Statistic per world: weighted reciprocity ``sum min(w_ij, w_ji) / sum w_ij``. Two nulls,
    both must be rejected: (1) directed configuration model (targets shuffled across events,
    in/out strengths kept); (2) direction shuffle (each event's direction a fair coin, the
    undirected pair multigraph kept). (1) alone fires on any pair clustering, including
    proximity-driven interaction; (2) controls for who interacts with whom.
    """
    ev = interaction_events(store, vocab=vocab, kinds=kinds)
    if ev.height == 0:
        return None
    rng = np.random.default_rng(seed)
    obs, n1, n2, worlds, rows = [], [], [], [], []
    for w, df in per_world(ev):
        if df.height < min_interactions:
            continue
        ids, s, d = _dense(df)
        n = ids.size
        wo = count_matrices(s, d, n, symmetric=False)
        r = float(weighted_reciprocity(wo)[0])
        nd = shuffle_targets(s, d, n_perm, rng)
        null1 = weighted_reciprocity(count_matrices(np.broadcast_to(s, nd.shape), nd, n, False))
        cnt = (wo[0] + wo[0].T)[np.triu_indices(n, 1)]
        cnt = cnt[cnt > 0].astype(np.int64)
        k = rng.binomial(cnt[None, :], 0.5, (n_perm, cnt.size))
        null2 = 2 * np.minimum(k, cnt[None, :] - k).sum(1) / cnt.sum()
        obs.append(r)
        n1.append(null1)
        n2.append(null2)
        worlds.append(w)
        nz = wo[0] > 0
        rows.append(
            {
                "world_id": w,
                "weighted_reciprocity": r,
                "edge_reciprocity": float((nz & nz.T).sum() / max(nz.sum(), 1)),
                "null_configuration_mean": float(null1.mean()),
                "null_direction_mean": float(null2.mean()),
                "n_interactions": int(df.height),
            }
        )
    if not worlds:
        return None
    stat = "weighted reciprocity sum(min(w_ij, w_ji)) / sum(w_ij)"
    t1 = S.world_permutation_test(
        "reciprocity vs directed configuration model",
        stat,
        "targets shuffled across events (in/out strengths preserved)",
        obs,
        n1,
        alpha=alpha,
    )
    t2 = S.world_permutation_test(
        "reciprocity vs direction shuffle",
        stat,
        "event directions randomized within each interacting pair",
        obs,
        n2,
        alpha=alpha,
    )
    return make_finding(
        store,
        domain=DOMAIN,
        kind="reciprocity",
        claim="Directed interactions are more mutual than chance given who interacts with whom",
        tests=[t1, t2],
        world_ids=worlds,
        metrics={"per_world": rows},
        limitations=[
            "time order is ignored: mutual flows need not be responses to each other",
            "pooled over interaction kinds unless `kinds` restricts them",
        ],
        validation_hooks=("response_block_intervention: suppress returns and retest",),
    )


def detect_modularity(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    kinds: Sequence[str] = INTERACTION_KINDS,
    null: str = "configuration",
    min_interactions: int = 20,
    max_agents: int = 800,
) -> Finding | None:
    """Is the interaction graph more modular than a random graph with the same strengths?

    Statistic per world: modularity of the leading-eigenvector bisection of the undirected
    weighted interaction graph (batched over permutations). ``null="configuration"`` shuffles
    targets across events (strengths kept); ``null="erdos_renyi"`` redraws every event
    uniformly among agent pairs. Louvain modularity is reported descriptively.

    This test SHOULD fire on proximity-only clustering: spatially clustered agents that
    interact with whoever is nearby form modular graphs. It is not evidence of community
    structure beyond proximity; use :func:`detect_community_beyond_proximity` for that.
    """
    if null not in ("configuration", "erdos_renyi"):
        raise ValueError("null must be 'configuration' or 'erdos_renyi'")
    ev = interaction_events(store, vocab=vocab, kinds=kinds)
    if ev.height == 0:
        return None
    rng = np.random.default_rng(seed)
    obs, nulls, worlds, rows = [], [], [], []
    for w, df in per_world(ev):
        if df.height < min_interactions:
            continue
        ids, s, d = _dense(df)
        n = ids.size
        if n > max_agents:  # O(n^3) per permutation: skip rather than stall the endpoint
            continue
        wo = count_matrices(s, d, n, symmetric=True)
        q = float(spectral_modularity(wo)[0])
        if null == "configuration":
            nd = shuffle_targets(s, d, n_perm, rng)
            ns = np.broadcast_to(s, nd.shape)
        else:
            ns, nd = erdos_renyi_events(n, s.size, n_perm, rng)
        qn = spectral_modularity(count_matrices(ns, nd, n, symmetric=True))
        g = _graph_from_pairs(df)
        part = detect_communities(g, seed=seed)
        obs.append(q)
        nulls.append(qn)
        worlds.append(w)
        rows.append(
            {
                "world_id": w,
                "spectral_modularity": q,
                "null_mean": float(qn.mean()),
                "louvain_modularity": modularity(g, part),
                "louvain_n_communities": len(set(part.values())),
                "n_agents": int(n),
            }
        )
    if not worlds:
        return None
    label = (
        "configuration model (targets shuffled, strengths preserved)"
        if null == "configuration"
        else "Erdos-Renyi G(n, m) multigraph"
    )
    test = S.world_permutation_test(
        f"modularity vs {null}",
        "leading-eigenvector bisection modularity",
        label,
        obs,
        nulls,
        alpha=alpha,
    )
    return make_finding(
        store,
        domain=DOMAIN,
        kind="modularity",
        claim=f"The interaction graph is more modular than a {label} null",
        tests=[test],
        world_ids=worlds,
        metrics={"per_world": rows, "null": null},
        limitations=[
            "does not control for spatial proximity or density: proximity-only interaction "
            "between spatially clustered agents also produces this pattern",
        ],
        validation_hooks=("detect_community_beyond_proximity", "relocation_intervention"),
    )


def _home_regions(store: EventStore, region_size: float) -> dict[int, dict[int, int]]:
    pos = positions(store)
    home: dict[int, dict[int, int]] = {}
    if pos.height == 0:
        return home
    med = pos.group_by(["world_id", "agent_id"], maintain_order=True).agg(
        pl.col("row").median(), pl.col("col").median()
    )
    reg = region_of(med["row"].to_numpy(), med["col"].to_numpy(), region_size)
    for w, a, r in zip(med["world_id"].to_list(), med["agent_id"].to_list(), reg, strict=True):
        home.setdefault(int(w), {})[int(a)] = int(r)
    return home


def detect_assortativity(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    kinds: Sequence[str] = INTERACTION_KINDS,
    attribute: Mapping[int, Mapping[int, Any]] | None = None,
    attribute_name: str = "lineage_root",
    null: str = "exposure",
    radius: float = 2.0,
    max_stale: int = 5,
    region_size: float | None = None,
    min_interactions: int = 20,
) -> Finding | None:
    """Do agents interact preferentially with agents sharing an attribute (default: lineage)?

    ``attribute`` maps world_id -> {agent_id: label}; by default each agent's lineage root from
    births (agents absent from births are their own root).

    ``null="exposure"`` (default, proximity-controlled): statistic = fraction of interactions
    between same-label agents; null = exposure-matched partner resampling (each interaction's
    partner redrawn among agents within ``radius`` of the source at that tick), so similar
    agents that merely live near each other do not pass. ``null="label_shuffle"``: statistic =
    Newman attribute assortativity; null = labels permuted among interacting agents (stratified
    by home region when ``region_size`` is set). The label shuffle does not control for
    time-varying co-location and fires on spatially sorted labels.
    """
    if null not in ("exposure", "label_shuffle"):
        raise ValueError("null must be 'exposure' or 'label_shuffle'")
    if attribute is None:
        lr = lineage_roots(store)
        if lr.height == 0:
            return None
        attribute = {
            int(w): dict(zip(df["agent_id"].to_list(), df["root_id"].to_list(), strict=True))
            for (w,), df in lr.partition_by("world_id", as_dict=True).items()
        }
    ev = interaction_events(store, vocab=vocab, kinds=kinds)
    if ev.height == 0:
        return None
    grids = position_grids(store, max_stale=max_stale) if null == "exposure" else {}
    if null == "exposure" and not grids:
        return None
    home = _home_regions(store, region_size) if region_size and null == "label_shuffle" else {}
    rng = np.random.default_rng(seed)
    obs, nulls, worlds, rows = [], [], [], []
    for w, df in per_world(ev):
        lab = attribute.get(w, {})
        if not lab or df.height < min_interactions:
            continue
        ids, s, d = _dense(df)
        lv, codes = np.unique(
            np.array([str(lab.get(int(i), int(i))) for i in ids]), return_inverse=True
        )
        ones = np.ones(s.size)
        r = float(_mixing_r(codes[s], codes[d], ones, lv.size)[0])
        row: dict[str, Any] = {"world_id": w, "assortativity": r, "n_labels": int(lv.size)}
        if null == "exposure":
            g = grids.get(w)
            if g is None:
                continue
            gl = np.full(g.agents.size, -1, dtype=np.int64)
            gi = g.agent_index(ids)
            gl[gi[gi >= 0]] = codes[gi >= 0]
            stat, nl, n_matched = exposure_matched_same_label(
                g,
                df["src"].to_numpy(),
                df["dst"].to_numpy(),
                df["tick"].to_numpy(),
                gl,
                radius,
                n_perm,
                rng,
            )
            row |= {"same_label_fraction": stat, "n_exposure_matched": n_matched}
        else:
            strata = None
            if w in home:
                strata = np.array([home[w].get(int(i), -1) for i in ids])
            pc = codes[S.permutation_indices(ids.size, n_perm, rng, strata)]
            stat = r
            nl = np.nan_to_num(_mixing_r(pc[:, s], pc[:, d], ones, lv.size), nan=0.0)
        if not np.isfinite(stat):
            continue
        obs.append(stat)
        nulls.append(nl)
        worlds.append(w)
        rows.append(row | {"null_mean": float(np.mean(nl))})
    if not worlds:
        return None
    if null == "exposure":
        stat_name = "fraction of interactions between same-label agents"
        nm = (
            "exposure-matched partner resampling (partner redrawn among agents within radius "
            f"{radius} of the source at the same tick)"
        )
        lim = ["radius must match the physical interaction range"]
    else:
        stat_name = "attribute assortativity coefficient (Newman)"
        nm = "labels permuted among agents" + (
            f" within home regions (side {region_size})" if region_size else ""
        )
        lim = ["label shuffle does not control for time-varying co-location of similar agents"]
    test = S.world_permutation_test(
        f"{attribute_name} assortativity", stat_name, nm, obs, nulls, alpha=alpha
    )
    return make_finding(
        store,
        domain=DOMAIN,
        kind=f"assortativity:{attribute_name}",
        claim=f"Agents interact preferentially with agents sharing the same {attribute_name}",
        tests=[test],
        world_ids=worlds,
        metrics={"per_world": rows, "attribute": attribute_name, "null": null},
        limitations=lim,
        validation_hooks=("cross_fostering_intervention: reassign lineage at birth and retest",),
    )


# ---------------------------------------------------------------------------------------------
# endpoint summary
DETECTORS = {
    "community_beyond_proximity": detect_community_beyond_proximity,
    "reciprocity": detect_reciprocity,
    "modularity": detect_modularity,
    "assortativity": detect_assortativity,
}


def summary(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    seed: int = 0,
    n_windows: int = 4,
    top_k: int = 5,
) -> dict[str, Any]:
    """Strictly JSON-serializable social summary for a server endpoint.

    Unavailable analyses are reported as ``{"status": "unavailable"}`` or None, never 0.
    """
    has_ev = store.has("events")
    graphs = interaction_graph(store, vocab=vocab, directed=True) if has_ev else {}
    worlds = []
    for w, g in graphs.items():
        h = undirected(g)
        part = detect_communities(h, seed=seed)
        worlds.append(
            {
                "world_id": w,
                "n_agents": h.number_of_nodes(),
                "n_edges": h.number_of_edges(),
                "n_interactions": int(h.size(weight="weight")),
                "n_communities": len(set(part.values())),
                "modularity": modularity(h, part),
                **reciprocity(g),
                "high_centrality_agents": centrality(h).head(top_k),
            }
        )
    findings = {}
    for name, fn in DETECTORS.items():
        f = fn(store, vocab=vocab, seed=seed) if has_ev else None
        findings[name] = {"status": "unavailable"} if f is None else {"status": "ok", **f.to_dict()}
    return json_safe(
        {
            "domain": DOMAIN,
            "data_label": store.data_label().value,
            "n_worlds": len(graphs),
            "worlds": worlds,
            "persistence": community_persistence(
                store, vocab=vocab, n_windows=n_windows, seed=seed
            ),
            "temporal": temporal_evolution(store, vocab=vocab, n_windows=n_windows, seed=seed),
            "findings": findings,
            "wording": "high centrality is descriptive (not leadership); communities are "
            "interaction clusters, not evidence of affiliation",
        }
    )
