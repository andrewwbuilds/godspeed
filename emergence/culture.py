"""Behavioural variants, their spread, behavioural diversity and behavioural clusters (§18, §23).

Descriptive layer: action-frequency profiles, pairwise behavioural similarity, diversity, variant
adoption times/curves/rates, contacts (co-location or logged interaction), putative transmission
paths (most recent prior-adopter contact) and the share of adoptions across lineage or region
lines, and behavioural clustering of agents (KMeans or agglomerative, k by silhouette).

Detector :func:`detect_social_transmission` (NBDA-style, after Franz & Nunn 2009 / Hoppitt &
Laland 2013): adoption of variant X = the first tick an agent performs X. For every adopter at
its adoption tick we count its contacts with agents that had already adopted, inside the
preceding ``window`` ticks, and subtract the mean of the same count over the agents still at
risk (not yet adopted) at that tick. Statistic = mean over adopters. Null: adoption times
permuted among agents *within strata* (region of the agent = shared environment, policy_id =
shared weights, lineage root = shared genes; configurable), so a pattern explained by any of those
does not count. Worlds are the units (Fisher-combined).

Wording: a detection is "adoption follows contact beyond the stratified null (candidate social
transmission)". Stronger labels need a controlled founder-removal / naive-agent experiment, for
which :class:`FounderRemovalSpec` and :func:`evaluate_founder_removal` are the interface
(executed by Engineer 2; nothing is simulated here).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from emergence import genealogy, stats
from emergence.evidence import (
    EffectSize,
    EvidenceLevel,
    ExperimentResult,
    Finding,
    Outcome,
    Unit,
    benjamini_hochberg,
)
from emergence.features import actions, policy_assignments, positions
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

DEFAULT_STRATA = ("region", "policy", "lineage")


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


# ---------------------------------------------------------------------------------------------
# behavioural profiles, similarity, diversity
def action_counts(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Long table (world_id, agent_id, action, n)."""
    a = actions(store, vocab).drop_nulls(["agent_id", "action"])
    return (
        a.group_by("world_id", "agent_id", "action")
        .agg(pl.len().alias("n"))
        .sort(["world_id", "agent_id", "action"])
    )


def profile_matrix(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    world_id: int | None = None,
    exclude: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Normalized action histograms: (world_ids [n], agent_ids [n], actions [k], P [n, k])."""
    c = action_counts(store, vocab).filter(~pl.col("action").is_in(list(exclude)))
    if world_id is not None:
        c = c.filter(pl.col("world_id") == world_id)
    if c.height == 0:
        return np.zeros(0, int), np.zeros(0, int), [], np.zeros((0, 0))
    wide = c.pivot(on="action", index=["world_id", "agent_id"], values="n").fill_null(0)
    wide = wide.sort(["world_id", "agent_id"])
    acts = sorted(x for x in wide.columns if x not in ("world_id", "agent_id"))
    m = wide.select(acts).to_numpy().astype(np.float64)
    m = m / np.maximum(m.sum(1, keepdims=True), 1.0)
    return wide["world_id"].to_numpy(), wide["agent_id"].to_numpy(), acts, m


def _js_matrix(p: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence (bits) between rows of p, vectorized."""
    a = p[:, None, :]
    b = p[None, :, :]
    m = 0.5 * (a + b)

    def kl(x, y):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / np.where(y > 0, y, 1)), 0.0)
        return t.sum(-1)

    return 0.5 * kl(a, m) + 0.5 * kl(b, m)


def behavioural_similarity(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, world_id: int | None = None
) -> dict[str, Any]:
    """Pairwise similarity of action profiles: 1 - Jensen-Shannon divergence (bits, in [0, 1]).

    Returns agents, actions and the similarity matrix (for one world) plus the mean off-diagonal
    similarity per world.
    """
    w, a, acts, p = profile_matrix(store, vocab, world_id)
    out: dict[str, Any] = {"actions": acts, "per_world": []}
    for wid in np.unique(w):
        m = w == wid
        s = 1.0 - _js_matrix(p[m])
        n = int(m.sum())
        off = s[~np.eye(n, dtype=bool)]
        out["per_world"].append(
            {
                "world_id": int(wid),
                "n_agents": n,
                "mean_similarity": float(off.mean()) if n > 1 else None,
            }
        )
        if world_id is not None:
            out["agent_ids"] = [int(x) for x in a[m]]
            out["similarity"] = np.round(s, 6).tolist()
    return _clean(out)


def behavioural_diversity(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> pl.DataFrame:
    """Per world: action types, population entropy (bits, Miller-Madow), mean individual entropy
    and mean pairwise Jensen-Shannon divergence between agents (between-agent diversity)."""
    c = action_counts(store, vocab)
    rows = []
    for w in sorted(c["world_id"].unique().to_list()):
        cw = c.filter(pl.col("world_id") == w)
        pop = cw.group_by("action").agg(pl.col("n").sum())["n"].to_numpy()
        _, _, _, p = profile_matrix(store, vocab, w)
        ind = [stats.entropy(row * 1.0, "none") for row in p]
        js = _js_matrix(p)
        n = p.shape[0]
        rows.append(
            {
                "world_id": int(w),
                "n_agents": n,
                "n_action_types": int(pop.size),
                "population_entropy_bits": stats.entropy(pop),
                "mean_individual_entropy_bits": float(np.mean(ind)) if ind else None,
                "mean_pairwise_js_bits": float(js[~np.eye(n, dtype=bool)].mean())
                if n > 1
                else None,
            }
        )
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# clustering (§23)
def behavioural_clusters(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    *,
    k_range: tuple[int, int] = (2, 8),
    method: str = "kmeans",
    per_world: bool = True,
    exclude: Sequence[str] = (),
    seed: int = 0,
    weak_silhouette: float = 0.25,
) -> dict[str, Any]:
    """Cluster agents by normalized action-type histograms; k chosen by mean silhouette.

    ``method``: 'kmeans' (scikit-learn KMeans, n_init=10) or 'agglomerative' (Ward). Returns per
    group (world, or all worlds pooled) the chosen k, silhouette per k and labels. A best
    silhouette below ``weak_silhouette`` is flagged ``weak_structure`` (rule of thumb from
    Kaufman & Rousseeuw): clusters are then descriptive partitions, not distinct types.
    """
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import silhouette_score

    w, a, acts, p = profile_matrix(store, vocab, exclude=exclude)
    groups = (
        [(int(x), w == x) for x in np.unique(w)] if per_world else [(None, np.ones(w.size, bool))]
    )
    out = []
    for gid, m in groups:
        x = p[m]
        n = x.shape[0]
        ks = [k for k in range(k_range[0], k_range[1] + 1) if 2 <= k < n]
        n_distinct = np.unique(x, axis=0).shape[0]
        scores, labels = {}, {}
        for k in ks:
            if k > n_distinct:
                break
            if method == "kmeans":
                lab = KMeans(k, n_init=10, random_state=seed).fit_predict(x)
            elif method == "agglomerative":
                lab = AgglomerativeClustering(k, linkage="ward").fit_predict(x)
            else:
                raise ValueError(f"unknown method {method!r}")
            if np.unique(lab).size < 2:
                continue
            scores[k] = float(silhouette_score(x, lab))
            labels[k] = lab
        best = max(scores, key=scores.get) if scores else None
        out.append(
            {
                "world_id": gid,
                "n_agents": n,
                "k": best,
                "silhouette": scores.get(best) if best else None,
                "silhouette_by_k": {str(k): v for k, v in scores.items()},
                "weak_structure": best is None or scores[best] < weak_silhouette,
                "agent_world_ids": [int(v) for v in w[m]],
                "agent_ids": [int(v) for v in a[m]],
                "labels": [int(v) for v in labels[best]] if best else [0] * n,
                "centroids": (
                    [np.round(x[labels[best] == c].mean(0), 6).tolist() for c in range(best)]
                    if best
                    else []
                ),
            }
        )
    return _clean({"method": method, "actions": acts, "groups": out})


# ---------------------------------------------------------------------------------------------
# variants and adoption
def adoption_times(
    store: EventStore, variant: str, vocab: Vocabulary = DEFAULT_VOCAB
) -> pl.DataFrame:
    """(world_id, agent_id, adoption_tick) for every agent with actions; null = never adopted."""
    a = actions(store, vocab).drop_nulls(["agent_id"])
    first = (
        a.filter(pl.col("action") == variant)
        .group_by("world_id", "agent_id")
        .agg(pl.col("tick").min().alias("adoption_tick"))
    )
    agents = a.select("world_id", "agent_id").unique()
    return agents.join(first, on=["world_id", "agent_id"], how="left").sort(
        ["world_id", "agent_id"]
    )


def adoption_curve(
    store: EventStore, variant: str, vocab: Vocabulary = DEFAULT_VOCAB, n_points: int = 50
) -> pl.DataFrame:
    """Cumulative adopters and adopter fraction on a tick grid, per world."""
    at = adoption_times(store, variant, vocab)
    tr = store.tick_range() or (0, 1)
    grid = np.unique(np.linspace(tr[0], tr[1] - 1, n_points).round().astype(np.int64))
    rows = []
    for w in sorted(at["world_id"].unique().to_list()):
        t = at.filter(pl.col("world_id") == w)["adoption_tick"].drop_nulls().to_numpy()
        n = at.filter(pl.col("world_id") == w).height
        k = np.searchsorted(np.sort(t), grid, side="right")
        rows.append(pl.DataFrame({"world_id": w, "tick": grid, "n_adopters": k, "frac": k / n}))
    return pl.concat(rows) if rows else pl.DataFrame()


def adoption_summary(
    store: EventStore, variant: str, vocab: Vocabulary = DEFAULT_VOCAB
) -> pl.DataFrame:
    """Per world: adopters, adoption rate, ticks to 10/50/90 % of eventual adopters, spread."""
    at = adoption_times(store, variant, vocab)
    return (
        at.group_by("world_id")
        .agg(
            pl.len().alias("n_agents"),
            pl.col("adoption_tick").count().alias("n_adopters"),
            pl.col("adoption_tick").min().alias("first_tick"),
            pl.col("adoption_tick").quantile(0.1, "nearest").alias("t10"),
            pl.col("adoption_tick").quantile(0.5, "nearest").alias("t50"),
            pl.col("adoption_tick").quantile(0.9, "nearest").alias("t90"),
        )
        .with_columns(
            (pl.col("n_adopters") / pl.col("n_agents")).alias("adoption_rate"),
            (pl.col("t90") - pl.col("t10")).alias("spread_ticks"),
        )
        .sort("world_id")
    )


def candidate_variants(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    min_adopters: int = 5,
    max_initial_frac: float = 0.5,
    initial_window: int = 20,
) -> list[str]:
    """Actions that spread: >= ``min_adopters`` adopters in some world and fewer than
    ``max_initial_frac`` of them adopting within ``initial_window`` ticks of the world's start.
    Ordered by total adopters."""
    a = actions(store, vocab).drop_nulls(["agent_id", "action"])
    if a.height == 0:
        return []
    start = a.group_by("world_id").agg(pl.col("tick").min().alias("t0"))
    first = (
        a.group_by("world_id", "agent_id", "action")
        .agg(pl.col("tick").min())
        .join(start, on="world_id")
    )
    s = (
        first.group_by("world_id", "action")
        .agg(
            pl.len().alias("n"),
            ((pl.col("tick") - pl.col("t0")) < initial_window).mean().alias("early"),
        )
        .filter((pl.col("n") >= min_adopters) & (pl.col("early") < max_initial_frac))
        .group_by("action")
        .agg(pl.col("n").sum())
        .sort(["n", "action"], descending=[True, False])
    )
    return s["action"].to_list()


# ---------------------------------------------------------------------------------------------
# contacts and strata
def contacts(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    radius: float | None = 1.0,
    contact_events: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Directed contacts (world_id, tick, ego, partner), both directions of every contact.

    Co-location: two agents with positions at the same tick within Euclidean ``radius`` (grid
    binning, vectorized). Interaction: any of ``contact_events`` (default give/attack/manipulate)
    with an agent and a target.
    """
    ev_types = (
        [vocab.give, vocab.attack, vocab.manipulate] if contact_events is None else contact_events
    )
    parts = []
    if ev_types:
        it = store.events(list(ev_types)).drop_nulls(["agent_id", "target_id"])
        it = it.select(
            pl.col("world_id").cast(pl.Int64),
            "tick",
            pl.col("agent_id").alias("ego"),
            pl.col("target_id").alias("partner"),
        ).filter(pl.col("ego") != pl.col("partner"))
        parts += [
            it,
            it.select(
                "world_id", "tick", pl.col("partner").alias("ego"), pl.col("ego").alias("partner")
            ),
        ]
    if radius is not None and radius > 0:
        pos = positions(store).with_columns(
            pl.col("world_id").cast(pl.Int64),
            (pl.col("row") / radius).floor().cast(pl.Int64).alias("cx"),
            (pl.col("col") / radius).floor().cast(pl.Int64).alias("cy"),
        )
        other = pos.select(
            "world_id",
            "tick",
            pl.col("agent_id").alias("partner"),
            pl.col("row").alias("r2"),
            pl.col("col").alias("c2"),
            "cx",
            "cy",
        )
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                shifted = other.with_columns(pl.col("cx") + dx, pl.col("cy") + dy)
                j = pos.join(shifted, on=["world_id", "tick", "cx", "cy"]).filter(
                    (pl.col("agent_id") != pl.col("partner"))
                    & (
                        (pl.col("row") - pl.col("r2")) ** 2 + (pl.col("col") - pl.col("c2")) ** 2
                        <= radius * radius
                    )
                )
                parts.append(
                    j.select("world_id", "tick", pl.col("agent_id").alias("ego"), "partner")
                )
    parts = [
        p.with_columns(pl.col("ego").cast(pl.Int64), pl.col("partner").cast(pl.Int64))
        for p in parts
        if p.height
    ]
    if not parts:
        return pl.DataFrame(
            schema={"world_id": pl.Int64, "tick": pl.Int64, "ego": pl.Int64, "partner": pl.Int64}
        )
    return pl.concat(parts).sort(["world_id", "tick", "ego", "partner"])


def agent_strata(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, region_size: float = 32.0
) -> pl.DataFrame:
    """Per agent with actions: region (modal grid cell of size ``region_size``), policy_id (last
    'policy_assign'; 'none' if absent) and lineage root (from births; the agent itself when it is
    not in the genealogy, 'none' for all when no births are logged)."""
    agents = (
        actions(store, vocab)
        .drop_nulls(["agent_id"])
        .select(pl.col("world_id").cast(pl.Int64), "agent_id")
        .unique()
    )
    pos = positions(store)
    if pos.height:
        reg = (
            pos.with_columns(
                pl.col("world_id").cast(pl.Int64),
                (
                    (pl.col("row") / region_size).floor().cast(pl.Int64).cast(pl.Utf8)
                    + "_"
                    + (pl.col("col") / region_size).floor().cast(pl.Int64).cast(pl.Utf8)
                ).alias("region"),
            )
            .group_by("world_id", "agent_id", "region")
            .agg(pl.len().alias("n"))
            .sort(["n", "region"], descending=[True, False])
            .group_by("world_id", "agent_id")
            .agg(pl.col("region").first())
        )
        agents = agents.join(reg, on=["world_id", "agent_id"], how="left")
    else:
        agents = agents.with_columns(pl.lit(None, pl.Utf8).alias("region"))
    pa = policy_assignments(store, vocab)
    if pa.height:
        pol = (
            pa.sort("tick")
            .group_by("world_id", "agent_id")
            .agg(pl.col("policy_id").last())
            .with_columns(pl.col("world_id").cast(pl.Int64))
        )
        agents = agents.join(pol, on=["world_id", "agent_id"], how="left")
    else:
        agents = agents.with_columns(pl.lit(None, pl.Utf8).alias("policy_id"))
    g = genealogy.build(store, vocab)
    if g is not None:
        roots = pl.DataFrame(
            {"world_id": g.world, "agent_id": g.agent, "lineage": g.agent[g.root]},
            schema={"world_id": pl.Int64, "agent_id": pl.Int64, "lineage": pl.Int64},
        )
        agents = agents.join(roots, on=["world_id", "agent_id"], how="left").with_columns(
            pl.coalesce(pl.col("lineage"), pl.col("agent_id")).cast(pl.Utf8).alias("lineage")
        )
    else:
        agents = agents.with_columns(pl.lit(None, pl.Utf8).alias("lineage"))
    return (
        agents.with_columns(
            pl.col("region").fill_null("none"),
            pl.col("policy_id").fill_null("none").alias("policy"),
            pl.col("lineage").fill_null("none"),
        )
        .select("world_id", "agent_id", "region", "policy", "lineage")
        .sort(["world_id", "agent_id"])
    )


def transmission_paths(
    store: EventStore,
    variant: str,
    vocab: Vocabulary = DEFAULT_VOCAB,
    window: int = 20,
    radius: float | None = 1.0,
    contact_events: Sequence[str] | None = None,
    region_size: float = 32.0,
) -> pl.DataFrame:
    """Per adopter: prior-adopter contacts in the window and the putative source (most recent
    such contact), with whether the source shares the adopter's lineage / region / policy.

    Putative sources are descriptive (who was contacted last), not inferred transmitters.
    """
    at = adoption_times(store, variant, vocab).with_columns(pl.col("world_id").cast(pl.Int64))
    c = contacts(store, vocab, radius, contact_events)
    st = agent_strata(store, vocab, region_size)
    ad = at.drop_nulls("adoption_tick")
    j = (
        c.join(ad.rename({"agent_id": "ego", "adoption_tick": "a_ego"}), on=["world_id", "ego"])
        .join(
            ad.rename({"agent_id": "partner", "adoption_tick": "a_par"}),
            on=["world_id", "partner"],
        )
        .filter(
            (pl.col("tick") < pl.col("a_ego"))
            & (pl.col("tick") >= pl.col("a_ego") - window)
            & (pl.col("a_par") < pl.col("tick"))
        )
    )
    src = (
        j.sort("tick")
        .group_by("world_id", "ego")
        .agg(pl.len().alias("n_adopter_contacts"), pl.col("partner").last().alias("source"))
    )
    s1 = st.rename({"agent_id": "ego"})
    s2 = st.rename(
        {"agent_id": "source", "region": "s_region", "policy": "s_policy", "lineage": "s_lineage"}
    )
    out = (
        ad.rename({"agent_id": "ego"})
        .join(src, on=["world_id", "ego"], how="left")
        .join(s1, on=["world_id", "ego"], how="left")
        .join(s2, on=["world_id", "source"], how="left")
        .with_columns(
            pl.col("n_adopter_contacts").fill_null(0),
            (pl.col("lineage") == pl.col("s_lineage")).alias("same_lineage"),
            (pl.col("region") == pl.col("s_region")).alias("same_region"),
            (pl.col("policy") == pl.col("s_policy")).alias("same_policy"),
        )
    )
    return out.select(
        "world_id",
        pl.col("ego").alias("agent_id"),
        "adoption_tick",
        "n_adopter_contacts",
        "source",
        "same_lineage",
        "same_region",
        "same_policy",
    ).sort(["world_id", "adoption_tick", "agent_id"])


def transfer_shares(paths: pl.DataFrame) -> pl.DataFrame:
    """Per world: adopters, share with a prior-adopter contact, and among those the share whose
    putative source is in another lineage (lineage-independent transfer) or another region
    (cross-population transmission)."""
    return (
        paths.group_by("world_id")
        .agg(
            pl.len().alias("n_adopters"),
            (pl.col("n_adopter_contacts") > 0).mean().alias("frac_with_adopter_contact"),
            (~pl.col("same_lineage"))
            .filter(pl.col("source").is_not_null())
            .mean()
            .alias("frac_cross_lineage"),
            (~pl.col("same_region"))
            .filter(pl.col("source").is_not_null())
            .mean()
            .alias("frac_cross_region"),
        )
        .sort("world_id")
    )


# ---------------------------------------------------------------------------------------------
# NBDA-style statistic, vectorized over permutations
def nbda_statistic(
    adopt: np.ndarray,
    c_tick: np.ndarray,
    c_ego: np.ndarray,
    c_par: np.ndarray,
    n_ticks: int,
    window: int,
    max_cells: int = 20_000_000,
) -> np.ndarray:
    """Mean over adopters of (own prior-adopter contacts in the window before adoption) minus
    (mean of the same count over agents still at risk at that tick).

    ``adopt`` is ``[R, n]`` adoption ticks (``>= n_ticks`` = never), one row per labelling;
    contacts are directed (ego counts contact with partner) with ticks in ``[0, n_ticks)``. A
    contact counts when the partner adopted strictly before the contact tick. Returns ``[R]``
    (NaN where no adopter has a non-empty risk set).
    """
    adopt = np.atleast_2d(adopt)
    r_all, n = adopt.shape
    t1 = n_ticks + 1
    chunk = max(1, int(max_cells // max(1, n * t1 + n * n)))
    out = np.empty(r_all, dtype=np.float64)
    for s in range(0, r_all, chunk):
        a = adopt[s : s + chunk]
        r = a.shape[0]
        valid = a[:, c_par] < c_tick[None, :]
        key = (np.arange(r)[:, None] * t1 + c_tick[None, :] + 1) * n + c_ego[None, :]
        cnt = np.bincount(key[valid], minlength=r * t1 * n).reshape(r, t1, n)
        cum = np.cumsum(cnt, axis=1)  # cum[r, t, k] = k's counted contacts with tick < t
        at = np.minimum(a, n_ticks)
        lo = np.maximum(at - window, 0)
        rows = np.arange(r)[:, None]
        c = (cum[rows, at] - cum[rows, lo]).astype(np.float64)  # c[r, i, k]: k's count, i's window
        risk = a[:, None, :] > a[:, :, None]
        n_risk = risk.sum(2)
        mean_risk = (c * risk).sum(2) / np.maximum(n_risk, 1)
        own = np.diagonal(c, axis1=1, axis2=2)
        ok = (a < n_ticks) & (n_risk > 0)
        d = np.where(ok, own - mean_risk, 0.0)
        k = ok.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s : s + r] = np.where(k > 0, d.sum(1) / k, np.nan)
    return out


def detect_social_transmission(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    variant: str | None = None,
    window: int = 20,
    strata: Sequence[str] = DEFAULT_STRATA,
    contact_radius: float | None = 1.0,
    contact_events: Sequence[str] | None = None,
    region_size: float = 32.0,
    min_adopters: int = 3,
) -> Finding | None:
    """Does adoption of ``variant`` follow prior contact with adopters beyond what the strata
    (region, shared policy weights, lineage) explain? See the module docstring.

    ``variant=None`` picks the top :func:`candidate_variants` entry. Returns None when there are
    no action events or no variant to test.
    """
    acts = actions(store, vocab)
    if acts.height == 0:
        return None
    if variant is None:
        cands = candidate_variants(store, vocab)
        if not cands:
            return None
        variant = cands[0]
    bad = set(strata) - set(DEFAULT_STRATA)
    if bad:
        raise ValueError(f"unknown strata {sorted(bad)}; choose from {DEFAULT_STRATA}")
    at = adoption_times(store, variant, vocab).with_columns(pl.col("world_id").cast(pl.Int64))
    st = agent_strata(store, vocab, region_size)
    at = at.join(st, on=["world_id", "agent_id"], how="left")
    con = contacts(store, vocab, contact_radius, contact_events)
    rng = np.random.default_rng(seed)
    worlds = sorted(store.world_ids())
    obs, nulls, used, per_world = [], [], [], []
    for w in worlds:
        aw = at.filter(pl.col("world_id") == w)
        n = aw.height
        n_adopt = int(aw["adoption_tick"].is_not_null().sum())
        if n < 3 or n_adopt < min_adopters or n_adopt == n:
            continue
        ids = aw["agent_id"].to_numpy()
        t0 = int(acts.filter(pl.col("world_id") == w)["tick"].min())
        t_end = int(acts.filter(pl.col("world_id") == w)["tick"].max())
        n_ticks = t_end - t0 + 1
        a = aw["adoption_tick"].fill_null(t_end + 1).to_numpy().astype(np.int64) - t0
        cw = con.filter(pl.col("world_id") == w)
        ego = np.searchsorted(ids, cw["ego"].to_numpy())
        par = np.searchsorted(ids, cw["partner"].to_numpy())
        ct = cw["tick"].to_numpy().astype(np.int64) - t0
        keep = (ego < n) & (par < n) & (ct >= 0) & (ct < n_ticks)
        keep &= (ids[np.minimum(ego, n - 1)] == cw["ego"].to_numpy()) & (
            ids[np.minimum(par, n - 1)] == cw["partner"].to_numpy()
        )
        ego, par, ct = ego[keep], par[keep], ct[keep]
        if strata:
            key = aw.select(pl.concat_str([pl.col(s) for s in strata], separator="|"))
            strat = key.to_series().to_numpy().astype(str)
        else:
            strat = np.zeros(n, dtype=np.int64)
        perm = stats.permutation_indices(n, n_perm, rng, strat)
        labs = np.vstack([a[None, :], a[perm]])
        vals = nbda_statistic(labs, ct, ego, par, n_ticks, window)
        if not np.isfinite(vals[0]):
            continue
        null = np.where(np.isfinite(vals[1:]), vals[1:], -np.inf)
        obs.append(float(vals[0]))
        nulls.append(null)
        used.append(w)
        codes, k = stats.encode(strat)
        sizes = np.bincount(codes, minlength=k)
        per_world.append(
            {
                "world_id": w,
                "n_agents": n,
                "n_adopters": n_adopt,
                "n_contacts": int(ct.size),
                "statistic": float(vals[0]),
                "null_mean": float(np.mean(vals[1:][np.isfinite(vals[1:])]))
                if np.isfinite(vals[1:]).any()
                else None,
                "n_strata": int(k),
                "mean_stratum_size": float(n / k),
                "frac_agents_in_singleton_strata": float(np.sum(sizes[codes] == 1) / n),
            }
        )
    label = ", ".join(strata) if strata else "no"
    test = stats.world_permutation_test(
        "per-world stratified permutation of adoption times, Fisher-combined",
        f"mean excess prior-adopter contacts in the {window} ticks before adoption vs at-risk",
        f"adoption times permuted among agents within strata ({label}); contacts fixed",
        obs,
        nulls,
        alpha=alpha,
    )
    detected = bool(used) and test.significant
    lim = [
        "Contact = co-location within the radius or a logged interaction; unlogged channels "
        "(e.g. observation at a distance) are missed.",
        f"Stratification controls only for {label} strata; other shared causes of adoption "
        "timing are not excluded.",
        "Observational: a controlled founder-removal / naive-agent experiment is required "
        "before any stronger claim.",
    ]
    if per_world and np.mean([p["frac_agents_in_singleton_strata"] for p in per_world]) > 0.5:
        lim.append("most agents are alone in their stratum: the stratified test has little power")
    if len(used) == 1:
        lim.append("single world: no replication across independent worlds")
    return Finding(
        domain="social_learning",
        kind="social_transmission",
        claim=(
            f"Adoption of '{variant}' follows contact with prior adopters beyond the stratified "
            f"null ({label} strata) (candidate social transmission)."
        ),
        evidence_level=EvidenceLevel.STATISTICAL_PATTERN,
        outcome=Outcome.DETECTED if detected else Outcome.NOT_DETECTED,
        data_label=store.data_label(),
        provenance=store.provenance(used or worlds),
        tests=(test,),
        metrics=_clean(
            {
                "variant": variant,
                "window": window,
                "strata": list(strata),
                "contact_radius": contact_radius,
                "per_world": per_world,
            }
        ),
        limitations=tuple(lim),
        validation_hooks=("founder_removal", "naive_agent_introduction", "contact_blocking"),
    )


# ---------------------------------------------------------------------------------------------
# founder removal / naive agents: interface for a controlled experiment run by Engineer 2
@dataclasses.dataclass(frozen=True)
class FounderRemovalSpec:
    """Controlled experiment that would promote a social-transmission pattern.

    Treatment: at ``removal_tick`` remove the current adopters of ``variant`` (the founders /
    demonstrators) and introduce ``n_naive`` naive agents (fresh, never exposed, same policy
    initialization as the population). Control: remove the same number of randomly chosen
    non-adopters and introduce the same naive agents. Each arm needs ``n_runs_per_arm``
    independent runs (worlds/seeds), randomized to arm. Metric: retention = share of agents
    active in ``[removal_tick, removal_tick + horizon)`` that perform the variant at least once in
    that window (removed agents excluded). Executed by the simulation/learning side; analytics
    only evaluates the logged runs with :func:`evaluate_founder_removal`.
    """

    variant: str
    removal_tick: int
    horizon: int
    n_naive: int = 0
    n_runs_per_arm: int = 10
    treatment: str = "founder_removal"
    control: str = "random_nonadopter_removal_matched_count"
    executed_by: str = "engineer2"

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["metric"] = "retention: share of active non-removed agents performing the variant"
        d["unit"] = Unit.RUN.value
        return d


def founder_removal_template(variant: str) -> dict[str, Any]:
    """Unfilled :class:`FounderRemovalSpec` for ``variant`` (ticks chosen by the experimenter)."""
    d = FounderRemovalSpec(variant, removal_tick=0, horizon=0).to_dict()
    d.update(removal_tick=None, horizon=None, status="not executed: needs a controlled experiment")
    return d


def retention(
    store: EventStore,
    variant: str,
    start_tick: int,
    end_tick: int | None = None,
    exclude: Sequence[int] = (),
    vocab: Vocabulary = DEFAULT_VOCAB,
) -> float | None:
    """Share of agents acting in ``[start_tick, end_tick)`` (minus ``exclude``) who perform
    ``variant`` at least once there; None if nobody acts."""
    a = actions(store, vocab).filter(
        (pl.col("tick") >= start_tick)
        & (pl.col("tick") < (end_tick if end_tick is not None else 2**62))
        & ~pl.col("agent_id").is_in(list(exclude))
    )
    if a.height == 0:
        return None
    per = a.group_by("world_id", "agent_id").agg((pl.col("action") == variant).any().alias("x"))
    return float(per["x"].mean())


def evaluate_founder_removal(
    treatment: Sequence[EventStore],
    control: Sequence[EventStore],
    spec: FounderRemovalSpec,
    *,
    removed_treatment: Sequence[Sequence[int]] | None = None,
    removed_control: Sequence[Sequence[int]] | None = None,
    n_perm: int = 9999,
    seed: int = 0,
    alpha: float = 0.05,
    randomized: bool = True,
    experiment_id: str | None = None,
    vocab: Vocabulary = DEFAULT_VOCAB,
) -> ExperimentResult:
    """Two-arm comparison of retention over independent runs (one store per run).

    Effect = Hedges g (treatment - control); p = two-sided permutation test over runs. Attach the
    result to a detected social-transmission Finding with :func:`emergence.evidence.promote`.
    """
    end = spec.removal_tick + spec.horizon

    def arm(stores, removed):
        vals = []
        for i, s in enumerate(stores):
            ex = removed[i] if removed is not None else ()
            v = retention(s, spec.variant, spec.removal_tick, end, ex, vocab)
            if v is not None:
                vals.append(v)
        return np.asarray(vals, dtype=np.float64)

    t = arm(treatment, removed_treatment)
    c = arm(control, removed_control)
    g = stats.hedges_g(t, c) if t.size >= 2 and c.size >= 2 else EffectSize("Hedges g", 0.0)
    p = stats.two_sample_permutation(t, c, n_perm=n_perm, seed=seed) if t.size and c.size else 1.0
    return ExperimentResult(
        intervention=spec.treatment,
        control=spec.control,
        metric=f"retention of '{spec.variant}' in [{spec.removal_tick}, {end})",
        n_treatment=int(t.size),
        n_control=int(c.size),
        effect_size=g,
        p_value=float(p),
        test="two-sample permutation over independent runs (two-sided)",
        alpha=alpha,
        randomized=randomized,
        executed_by=spec.executed_by,
        experiment_id=experiment_id,
        unit=Unit.RUN,
        notes=f"treatment mean {t.mean() if t.size else None}, control mean "
        f"{c.mean() if c.size else None}",
    )


# ---------------------------------------------------------------------------------------------
def summary(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    seed: int = 0,
    max_variants: int = 3,
    region_size: float = 32.0,
) -> dict[str, Any]:
    """JSON-safe behaviour/variant overview: diversity, clusters, candidate variants with their
    adoption summaries and transmission findings (BH-adjusted across variants)."""
    if actions(store, vocab).height == 0:
        return {"domain": "social_learning", "status": "unavailable", "reason": "no action events"}
    variants = candidate_variants(store, vocab)[:max_variants]
    findings = [
        f
        for f in (
            detect_social_transmission(
                store, vocab=vocab, seed=seed, variant=v, region_size=region_size
            )
            for v in variants
        )
        if f is not None
    ]
    if len(findings) > 1:
        findings = benjamini_hochberg(findings)
    var = []
    for v in variants:
        paths = transmission_paths(store, v, vocab, region_size=region_size)
        var.append(
            {
                "variant": v,
                "adoption": adoption_summary(store, v, vocab).to_dicts(),
                "transfer": transfer_shares(paths).to_dicts(),
            }
        )
    clusters = behavioural_clusters(store, vocab, seed=seed, exclude=variants)
    for g in clusters["groups"]:
        g.pop("centroids", None)
    return _clean(
        {
            "domain": "social_learning",
            "status": "ok",
            "data_label": store.data_label().value,
            "diversity": behavioural_diversity(store, vocab).to_dicts(),
            "similarity": behavioural_similarity(store, vocab)["per_world"],
            "clusters": clusters,
            "variants": var,
            "findings": [f.to_dict() for f in findings],
            "founder_removal_template": founder_removal_template(variants[0]) if variants else None,
        }
    )


DETECTORS = (detect_social_transmission,)
