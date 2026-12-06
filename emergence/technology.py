"""Assemblies (§17): multi-part structures built from logged ``attach``/``detach`` events.

Stage 1 is purely descriptive: per-assembly graphs (parts are nodes labelled with their part type,
attachments are edges), canonical design ids, duplicates, structural complexity, persistence,
construction sequences and recurrence across independent worlds. Stage 2 has two detectors:

* :func:`detect_recurring_designs`: do multi-part designs recur more often than chance? Null:
  part-type labels shuffled across every part in the world, which keeps each assembly's graph
  structure and the world's type frequencies (small designs that recur by chance do not count).
* :func:`detect_functional_association`: do assemblies of a recurring design have higher ``use``
  yield than same-size assemblies of other designs? Null: design labels permuted across
  assemblies of the same part count within each world.

Recurring designs are reported as "recurring multi-part assemblies"; a yield difference is a
"functional association". Neither is called anything stronger: a functional claim needs a
controlled with/without intervention (e.g. removing the assembly), which these detectors list as
validation hooks. A design is the assembly graph in its *built state*: the state right after its
last ``attach`` event (later ``detach`` events end its lifetime).

Canonical design ids: Weisfeiler-Lehman hash (networkx, node attribute = part type) refined by an
exact isomorphism check inside each hash bucket, so two assemblies share a design id iff their
typed graphs are isomorphic. If a bucket holds several isomorphism classes the id gets a ``.k``
suffix numbered by first occurrence (stable within one analysis, not across stores).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import networkx as nx
import numpy as np
import polars as pl
from networkx.algorithms.isomorphism import categorical_node_match

from emergence import stats
from emergence.evidence import EvidenceLevel, Finding, Outcome
from emergence.features import payload_field
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

WL_ITERATIONS = 3
_NODE_MATCH = categorical_node_match("type", None)


# ---------------------------------------------------------------------------------------------
# canonical form of one typed graph
def design_graph(edges: Sequence[tuple[Any, Any, Any, Any]]) -> nx.Graph:
    """Typed undirected graph from ``(part_u, part_v, type_u, type_v)`` tuples."""
    g = nx.Graph()
    for u, v, tu, tv in edges:
        g.add_node(u, type=str(tu))
        g.add_node(v, type=str(tv))
        g.add_edge(u, v)
    return g


def wl_hash(g: nx.Graph, iterations: int = WL_ITERATIONS) -> str:
    """Weisfeiler-Lehman hash with part types as node labels (invariant to part ids)."""
    return nx.weisfeiler_lehman_graph_hash(g, node_attr="type", iterations=iterations)


def canonical_design_ids(graphs: Sequence[nx.Graph]) -> list[str]:
    """Exact design ids: WL hash buckets split into isomorphism classes (typed, exact)."""
    hashes = [wl_hash(g) for g in graphs]
    reps: dict[str, list[nx.Graph]] = {}
    cls = []
    for g, h in zip(graphs, hashes, strict=True):
        bucket = reps.setdefault(h, [])
        for k, r in enumerate(bucket):
            if nx.is_isomorphic(g, r, node_match=_NODE_MATCH):
                cls.append(k)
                break
        else:
            bucket.append(g)
            cls.append(len(bucket) - 1)
    return [h if len(reps[h]) == 1 else f"{h}.{k}" for h, k in zip(hashes, cls, strict=True)]


def complexity(g: nx.Graph) -> dict[str, int]:
    """Parts, distinct part types, edges, components and independent cycles (E - V + C)."""
    v, e = g.number_of_nodes(), g.number_of_edges()
    c = nx.number_connected_components(g) if v else 0
    return {
        "n_parts": v,
        "n_types": len({d["type"] for _, d in g.nodes(data=True)}),
        "n_edges": e,
        "n_components": c,
        "n_cycles": e - v + c,
    }


def sequence_signature(steps: Sequence[tuple[Any, Any, Any, Any]]) -> tuple[str, list[str]]:
    """Part-id-free signature of a construction sequence.

    Each attach step becomes ``"<type>-<type>/<new parts>"`` (types sorted; new parts = how many
    of the two parts were not yet in the assembly). Returns (16-hex hash, step tokens).
    """
    seen: set[Any] = set()
    toks = []
    for u, v, tu, tv in steps:
        new = int(u not in seen) + int(v not in seen)
        seen.update((u, v))
        a, b = sorted((str(tu), str(tv)))
        toks.append(f"{a}-{b}/{new}")
    return hashlib.sha1("|".join(toks).encode()).hexdigest()[:16], toks


# ---------------------------------------------------------------------------------------------
# event extraction
def assembly_events(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Attach/detach rows in log order with normalized edge keys (``u < v``) and part types."""
    df = store.events([vocab.attach, vocab.detach])
    if df.height == 0:
        return pl.DataFrame()
    df = (
        df.sort(["world_id", "tick"], maintain_order=True)
        .with_row_index("seq")
        .select(
            pl.col("world_id").cast(pl.Int64),
            "tick",
            "seq",
            "agent_id",
            (pl.col("event_type") == vocab.attach).alias("is_attach"),
            payload_field(vocab.assembly_key, alias="assembly_id"),
            payload_field(vocab.part_a_key, alias="a"),
            payload_field(vocab.part_b_key, alias="b"),
            payload_field(vocab.type_a_key, pl.Utf8, alias="ta"),
            payload_field(vocab.type_b_key, pl.Utf8, alias="tb"),
        )
        .drop_nulls(["assembly_id", "a", "b"])
    )
    swap = pl.col("a") > pl.col("b")
    return df.with_columns(
        pl.when(swap).then(pl.col("b")).otherwise(pl.col("a")).alias("u"),
        pl.when(swap).then(pl.col("a")).otherwise(pl.col("b")).alias("v"),
        pl.when(swap).then(pl.col("tb")).otherwise(pl.col("ta")).alias("tu"),
        pl.when(swap).then(pl.col("ta")).otherwise(pl.col("tb")).alias("tv"),
    )


def _present_edges(ev: pl.DataFrame) -> pl.DataFrame:
    """Edges whose last event (in log order) is an attach."""
    return (
        ev.sort("seq")
        .group_by("world_id", "assembly_id", "u", "v")
        .agg(pl.col("is_attach").last(), pl.col("tu").last(), pl.col("tv").last())
        .filter(pl.col("is_attach"))
        .drop("is_attach")
    )


def assembly_state(
    store: EventStore, tick: int | None = None, vocab: Vocabulary = DEFAULT_VOCAB
) -> pl.DataFrame:
    """Edges present at ``tick`` (inclusive; ``None`` = end of log): replay attach adds an edge,
    detach removes it. Columns: world_id, assembly_id, u, v, tu, tv."""
    ev = assembly_events(store, vocab)
    if ev.height == 0:
        return pl.DataFrame()
    if tick is not None:
        ev = ev.filter(pl.col("tick") <= tick)
    return _present_edges(ev).sort(["world_id", "assembly_id", "u", "v"])


def _built(ev: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(per-assembly timing table, built-state edges) from :func:`assembly_events` output."""
    att = ev.filter(pl.col("is_attach"))
    info = att.group_by("world_id", "assembly_id").agg(
        pl.col("seq").max().alias("built_seq"),
        pl.col("tick").min().alias("first_tick"),
        pl.col("tick").max().alias("built_tick"),
        pl.col("agent_id").sort_by("seq").first().alias("builder"),
        pl.len().alias("n_attach"),
    )
    j = ev.join(info.select("world_id", "assembly_id", "built_seq"), on=["world_id", "assembly_id"])
    edges = _present_edges(j.filter(pl.col("seq") <= pl.col("built_seq")))
    ends = (
        j.filter(~pl.col("is_attach") & (pl.col("seq") > pl.col("built_seq")))
        .group_by("world_id", "assembly_id")
        .agg(pl.col("tick").min().alias("end_tick"))
    )
    info = info.join(ends, on=["world_id", "assembly_id"], how="left")
    return info, edges


def _groups(df: pl.DataFrame, keys: list[str]) -> list[tuple[tuple, pl.DataFrame]]:
    if df.height == 0:
        return []
    return [
        (k, part)
        for k, part in df.sort([*keys, "seq"] if "seq" in df.columns else keys).group_by(
            keys, maintain_order=True
        )
    ]


def assemblies(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, with_sequences: bool = True
) -> pl.DataFrame:
    """One row per assembly in its built state.

    Columns: world_id, assembly_id, builder, first_tick, built_tick, end_tick (first detach after
    the built state, null if never), lifetime (end or last observed tick minus first attach),
    censored (no detach observed), n_attach, complexity columns, wl_hash, design_id,
    seq_signature.
    """
    ev = assembly_events(store, vocab)
    if ev.height == 0:
        return pl.DataFrame()
    info, edges = _built(ev)
    tr = store.tick_range()
    last_tick = (tr[1] - 1) if tr else None
    rows = []
    graphs = []
    built_seq = dict(
        zip(
            zip(info["world_id"].to_list(), info["assembly_id"].to_list(), strict=True),
            info["built_seq"].to_list(),
            strict=True,
        )
    )
    attaches = {}
    if with_sequences:
        att = ev.filter(pl.col("is_attach"))
        for (w, a), part in _groups(att, ["world_id", "assembly_id"]):
            bs = built_seq[(w, a)]
            p = part.filter(pl.col("seq") <= bs)
            attaches[(w, a)] = list(
                zip(
                    p["a"].to_list(),
                    p["b"].to_list(),
                    p["ta"].to_list(),
                    p["tb"].to_list(),
                    strict=True,
                )
            )
    for (w, a), part in _groups(edges, ["world_id", "assembly_id"]):
        g = design_graph(
            zip(
                part["u"].to_list(),
                part["v"].to_list(),
                part["tu"].to_list(),
                part["tv"].to_list(),
                strict=True,
            )
        )
        graphs.append(g)
        row = {"world_id": w, "assembly_id": a, **complexity(g), "wl_hash": wl_hash(g)}
        if with_sequences:
            row["seq_signature"] = sequence_signature(attaches[(w, a)])[0]
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    ids = canonical_design_ids(graphs)
    for r, d in zip(rows, ids, strict=True):
        r["design_id"] = d
    out = pl.DataFrame(rows).join(info.drop("built_seq"), on=["world_id", "assembly_id"])
    end = pl.coalesce(pl.col("end_tick"), pl.lit(last_tick, pl.Int64))
    return out.with_columns(
        (end - pl.col("first_tick")).alias("lifetime"),
        pl.col("end_tick").is_null().alias("censored"),
    ).sort(["world_id", "assembly_id"])


def design_recurrence(asm: pl.DataFrame, min_parts: int = 3) -> pl.DataFrame:
    """Per design: assemblies, worlds, recurrence within/across worlds and mean lifetime."""
    if asm.height == 0:
        return pl.DataFrame()
    a = asm.filter(pl.col("n_parts") >= min_parts)
    per_world = a.group_by("design_id", "world_id").agg(pl.len().alias("k"))
    rec = per_world.group_by("design_id").agg(
        pl.col("k").sum().alias("n_assemblies"),
        pl.col("world_id").n_unique().alias("n_worlds"),
        pl.col("k").max().alias("max_per_world"),
        pl.col("world_id").sort().alias("worlds"),
    )
    shape = a.group_by("design_id").agg(
        pl.col("n_parts").first(),
        pl.col("n_types").first(),
        pl.col("n_edges").first(),
        pl.col("n_cycles").first(),
        pl.col("lifetime").mean().alias("mean_lifetime"),
        pl.col("seq_signature").n_unique().alias("n_build_sequences")
        if "seq_signature" in a.columns
        else pl.lit(None).alias("n_build_sequences"),
    )
    return (
        rec.join(shape, on="design_id")
        .with_columns(
            (pl.col("max_per_world") >= 2).alias("recurring"),
            (pl.col("n_worlds") >= 2).alias("cross_world"),
        )
        .sort(["n_assemblies", "design_id"], descending=[True, False])
    )


def duplicates(asm: pl.DataFrame, min_parts: int = 1) -> pl.DataFrame:
    """Groups of >= 2 assemblies with the same exact design within a world."""
    if asm.height == 0:
        return pl.DataFrame()
    return (
        asm.filter(pl.col("n_parts") >= min_parts)
        .group_by("world_id", "design_id")
        .agg(pl.col("assembly_id").sort().alias("assembly_ids"), pl.len().alias("n"))
        .filter(pl.col("n") >= 2)
        .sort(["world_id", "n", "design_id"], descending=[False, True, False])
    )


# ---------------------------------------------------------------------------------------------
# vectorized WL signatures for permutation nulls
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_GOLD = np.uint64(0x9E3779B97F4A7C15)


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer, elementwise on uint64 (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        z = x + _GOLD
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


def wl_signatures(
    labels: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    node_graph: np.ndarray,
    iterations: int = WL_ITERATIONS,
) -> np.ndarray:
    """64-bit WL signatures of many small graphs for many label vectors at once.

    ``labels`` is ``[P, n]`` (int part-type codes per node, one row per permutation); ``src``,
    ``dst`` list every edge in both directions; ``node_graph`` maps nodes to graphs (sorted, every
    node has degree >= 1). Same WL refinement as :func:`wl_hash` but with random 64-bit hashing of
    neighbour multisets, so equal signatures mean WL-equivalent graphs up to a ~2^-64 collision
    rate. Returns ``[P, n_graphs]`` uint64.
    """
    labels = np.atleast_2d(labels)
    order = np.argsort(dst, kind="stable")
    s_src, s_dst = src[order], dst[order]
    seg = np.flatnonzero(np.r_[True, s_dst[1:] != s_dst[:-1]])
    gstart = np.flatnonzero(np.r_[True, node_graph[1:] != node_graph[:-1]])
    h = _mix(labels.astype(np.uint64) + np.uint64(1))
    with np.errstate(over="ignore"):
        sig = np.add.reduceat(_mix(h ^ np.uint64(11)), gstart, axis=1)
        for it in range(iterations):
            nb = np.add.reduceat(h[:, s_src], seg, axis=1)
            h = _mix(h * np.uint64(0x100000001B3) ^ _mix(nb + np.uint64(it + 2)))
            sig = sig + _mix(np.add.reduceat(h, gstart, axis=1) + np.uint64(it + 101))
    return sig


def _n_duplicates(sig: np.ndarray) -> np.ndarray:
    s = np.sort(sig, axis=1)
    return s.shape[1] - 1 - np.count_nonzero(np.diff(s, axis=1), axis=1)


def _world_graph_arrays(edges: pl.DataFrame, keep: pl.DataFrame):
    """Node/edge arrays for one world's eligible assemblies (built state)."""
    e = edges.join(keep, on=["world_id", "assembly_id"]).sort(["assembly_id", "u", "v"])
    nodes = (
        pl.concat(
            [
                e.select("assembly_id", pl.col("u").alias("p"), pl.col("tu").alias("t")),
                e.select("assembly_id", pl.col("v").alias("p"), pl.col("tv").alias("t")),
            ]
        )
        .unique(["assembly_id", "p"], keep="last", maintain_order=True)
        .sort(["assembly_id", "p"])
        .with_row_index("i")
    )
    ni = nodes.select("assembly_id", "p", "i")
    e = e.join(ni.rename({"p": "u", "i": "iu"}), on=["assembly_id", "u"]).join(
        ni.rename({"p": "v", "i": "iv"}), on=["assembly_id", "v"]
    )
    iu = e["iu"].to_numpy().astype(np.int64)
    iv = e["iv"].to_numpy().astype(np.int64)
    src = np.concatenate([iu, iv])
    dst = np.concatenate([iv, iu])
    _, graph = np.unique(nodes["assembly_id"].to_numpy(), return_inverse=True)
    types, _ = stats.encode(nodes["t"].fill_null("").to_numpy().astype(str))
    return types, src, dst, graph.ravel()


# ---------------------------------------------------------------------------------------------
# detectors
def _limitations(n_worlds: int, extra: Sequence[str]) -> tuple[str, ...]:
    lim = list(extra)
    if n_worlds == 1:
        lim.append("single world: no replication across independent worlds")
    return tuple(lim)


def detect_recurring_designs(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    min_parts: int = 3,
    top_k: int = 10,
) -> Finding | None:
    """Do multi-part designs (>= ``min_parts`` parts) recur more than chance?

    Statistic per world: number of duplicate assemblies (assemblies minus distinct WL-equivalent
    designs) in the built state. Null: part types shuffled across all parts of the eligible
    assemblies in the world (structure and type frequencies kept). Worlds combined by Fisher.
    """
    ev = assembly_events(store, vocab)
    if ev.height == 0 or not ev["is_attach"].any():
        return None
    _, edges = _built(ev)
    sizes = (
        pl.concat(
            [
                edges.select("world_id", "assembly_id", pl.col("u").alias("p")),
                edges.select("world_id", "assembly_id", pl.col("v").alias("p")),
            ]
        )
        .group_by("world_id", "assembly_id")
        .agg(pl.col("p").n_unique().alias("n_parts"))
    )
    keep = sizes.filter(pl.col("n_parts") >= min_parts).select("world_id", "assembly_id")
    rng = np.random.default_rng(seed)
    worlds = sorted(store.world_ids())
    obs, nulls, used, per_world = [], [], [], []
    for w in worlds:
        kw = keep.filter(pl.col("world_id") == w)
        if kw.height < 2:
            continue
        types, src, dst, graph = _world_graph_arrays(edges.filter(pl.col("world_id") == w), kw)
        perm = stats.permutation_indices(types.size, n_perm, rng)
        o = int(_n_duplicates(wl_signatures(types[None, :], src, dst, graph))[0])
        nl = _n_duplicates(wl_signatures(types[perm], src, dst, graph)).astype(np.float64)
        obs.append(float(o))
        nulls.append(nl)
        used.append(w)
        per_world.append(
            {
                "world_id": w,
                "n_assemblies": kw.height,
                "duplicates": o,
                "null_mean": float(nl.mean()),
                "null_p95": float(np.quantile(nl, 0.95)),
            }
        )
    null_model = (
        "part-type labels shuffled across all parts of the world's assemblies "
        f"(graph structure and type frequencies kept; assemblies >= {min_parts} parts)"
    )
    test = stats.world_permutation_test(
        "per-world label permutation, Fisher-combined",
        "duplicate assemblies (WL-equivalent built designs)",
        null_model,
        obs,
        nulls,
        alpha=alpha,
    )
    asm = assemblies(store, vocab, with_sequences=False)
    rec = design_recurrence(asm, min_parts)
    detected = bool(used) and test.significant
    top = rec.head(top_k).drop("worlds").to_dicts() if rec.height else []
    return Finding(
        domain="assembly",
        kind="recurring_designs",
        claim=(
            f"Multi-part assembly designs (>= {min_parts} parts) recur more often than expected "
            "when part types are shuffled within each world (recurring multi-part assemblies)."
        ),
        evidence_level=EvidenceLevel.STATISTICAL_PATTERN,
        outcome=Outcome.DETECTED if detected else Outcome.NOT_DETECTED,
        data_label=store.data_label(),
        provenance=store.provenance(used or worlds),
        tests=(test,),
        metrics=_clean(
            {
                "per_world": per_world,
                "n_designs": rec.height,
                "n_recurring_designs": int(rec["recurring"].sum()) if rec.height else 0,
                "n_cross_world_designs": int(rec["cross_world"].sum()) if rec.height else 0,
                "top_designs": top,
            }
        ),
        limitations=_limitations(
            len(used),
            [
                "Recurrence shows repeated construction of the same typed structure, not "
                "function, intent or transmission between builders.",
                "Designs are compared in their built state (after the last attach); the test "
                "statistic uses WL-equivalence (reported design ids use exact isomorphism).",
            ],
        ),
        validation_hooks=("independent_world_replication", "naive_builder_isolation"),
    )


def uses(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """'use' events: (world_id, tick, agent_id, assembly_id, yield)."""
    df = store.events([vocab.use])
    return df.select(
        pl.col("world_id").cast(pl.Int64),
        "tick",
        "agent_id",
        payload_field(vocab.assembly_key, alias="assembly_id"),
        payload_field(vocab.yield_key, pl.Float64, alias="yield"),
    ).drop_nulls(["assembly_id", "yield"])


def detect_functional_association(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    min_parts: int = 3,
    min_count: int = 2,
) -> Finding | None:
    """Do assemblies of a recurring design yield more on use than same-size assemblies without it?

    Per world: each used assembly's mean ``use`` yield; for every recurring design (>=
    ``min_count`` used assemblies, >= ``min_parts`` parts) the difference between its mean and the
    mean of other assemblies with the same part count; statistic = max over designs. Null: design
    labels permuted across assemblies within part-count strata (size-matched), which also
    accounts for testing several designs. Worlds combined by Fisher.
    """
    u = uses(store, vocab)
    if u.height == 0:
        return None
    asm = assemblies(store, vocab, with_sequences=False)
    if asm.height == 0:
        return None
    per_asm = (
        u.group_by("world_id", "assembly_id")
        .agg(pl.col("yield").mean().alias("y"), pl.len().alias("n_uses"))
        .join(
            asm.select("world_id", "assembly_id", "design_id", "n_parts"),
            on=["world_id", "assembly_id"],
        )
        .filter(pl.col("n_parts") >= min_parts)
        .sort(["world_id", "assembly_id"])
    )
    rng = np.random.default_rng(seed)
    worlds = sorted(store.world_ids())
    obs, nulls, used, per_world = [], [], [], []
    for w in worlds:
        d = per_asm.filter(pl.col("world_id") == w)
        if d.height < 3:
            continue
        y = d["y"].to_numpy()
        design, _ = stats.encode(d["design_id"].to_numpy().astype(str))
        size = d["n_parts"].to_numpy()
        counts = np.bincount(design)
        cands = []
        for k in np.flatnonzero(counts >= min_count):
            same = size == size[design == k][0]
            if np.count_nonzero(same) - counts[k] >= 1:
                cands.append((k, same))
        if not cands:
            continue
        perm = stats.permutation_indices(design.size, n_perm, rng, size)
        labs = np.vstack([design[None, :], design[perm]])
        best = np.full(labs.shape[0], -np.inf)
        best_k, best_diff = None, -np.inf
        for k, same in cands:
            m = labs == k
            o = same[None, :] & ~m
            diff = (m * y).sum(1) / m.sum(1) - (o * y).sum(1) / o.sum(1)
            if diff[0] > best_diff:
                best_k, best_diff = k, diff[0]
            best = np.maximum(best, diff)
        obs.append(float(best[0]))
        nulls.append(best[1:])
        used.append(w)
        dnames = np.unique(d["design_id"].to_numpy().astype(str))
        per_world.append(
            {
                "world_id": w,
                "n_used_assemblies": d.height,
                "n_candidate_designs": len(cands),
                "best_design": str(dnames[best_k]),
                "best_yield_difference": float(best_diff),
                "null_mean": float(best[1:].mean()),
            }
        )
    test = stats.world_permutation_test(
        "per-world size-stratified design-label permutation, Fisher-combined",
        "max over recurring designs of mean use yield minus same-size others",
        "design labels permuted across assemblies with the same part count (per world)",
        obs,
        nulls,
        alpha=alpha,
    )
    detected = bool(used) and test.significant
    return Finding(
        domain="assembly",
        kind="functional_association",
        claim=(
            "Assemblies of a recurring multi-part design show higher use yield than same-size "
            "assemblies of other designs (functional association, not a validated function)."
        ),
        evidence_level=EvidenceLevel.STATISTICAL_PATTERN,
        outcome=Outcome.DETECTED if detected else Outcome.NOT_DETECTED,
        data_label=store.data_label(),
        provenance=store.provenance(used or worlds),
        tests=(test,),
        metrics=_clean({"per_world": per_world}),
        limitations=_limitations(
            len(used),
            [
                "Observational: users who pick a design may differ in skill or location "
                "(builder/user and environment confounds are not controlled).",
                "Yield is the logged 'use' payload; assemblies without use events are excluded.",
            ],
        ),
        validation_hooks=("assembly_removal", "design_swap_with_matched_control"),
    )


# ---------------------------------------------------------------------------------------------
def _clean(x: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def summary(
    store: EventStore, *, vocab: Vocabulary = DEFAULT_VOCAB, seed: int = 0, top_k: int = 20
) -> dict[str, Any]:
    """JSON-safe assembly overview (descriptive tables plus both detectors' findings)."""
    asm = assemblies(store, vocab)
    if asm.height == 0:
        return {"domain": "assembly", "status": "unavailable", "reason": "no attach events"}
    rec = design_recurrence(asm, min_parts=1)
    per_world = (
        asm.group_by("world_id")
        .agg(
            pl.len().alias("n_assemblies"),
            pl.col("design_id").n_unique().alias("n_designs"),
            pl.col("n_parts").mean().alias("mean_parts"),
            pl.col("n_parts").max().alias("max_parts"),
            pl.col("n_cycles").mean().alias("mean_cycles"),
            pl.col("lifetime").median().alias("median_lifetime"),
            pl.col("censored").mean().alias("frac_censored"),
        )
        .sort("world_id")
    )
    findings = [
        f
        for f in (
            detect_recurring_designs(store, vocab=vocab, seed=seed),
            detect_functional_association(store, vocab=vocab, seed=seed),
        )
        if f is not None
    ]
    return _clean(
        {
            "domain": "assembly",
            "status": "ok",
            "data_label": store.data_label().value,
            "n_assemblies": asm.height,
            "worlds": per_world.to_dicts(),
            "designs": rec.head(top_k).to_dicts(),
            "duplicates": duplicates(asm).head(top_k).to_dicts(),
            "findings": [f.to_dict() for f in findings],
            "unavailable": [] if len(findings) == 2 else ["functional_association"],
        }
    )


DETECTORS = (detect_recurring_designs, detect_functional_association)
