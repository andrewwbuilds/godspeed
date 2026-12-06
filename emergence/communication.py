"""Communication analysis (brief §14).

Descriptive statistics (symbol frequencies, entropy, conditional distributions, sender-receiver
graphs, response latency, temporal dependence, cross-population comparison) and three candidate
detectors with explicit null models:

* :func:`detect_symbol_context_association` -- I(symbol; sender context) vs a sender-stratified
  symbol permutation. An association alone is not communication.
* :func:`detect_information_beyond_own_observation` -- I(symbol; receiver response | receiver's
  own view) vs a conditional permutation (symbols shuffled within strata of the receiver's own
  view). This is the test that symbols carry information the receiver could not get itself.
* :func:`detect_candidate_signaling_protocol` -- both of the above. The result is labeled a
  "candidate signaling protocol"; only a controlled channel intervention (removal / shuffle /
  substitution / delay vs randomized control, executed by the simulation/learning side, see
  :mod:`emergence.interventions`) can promote it.

Contexts are analyst-side features of authoritative world state around an agent (``context``
events, or any table with ``world_id, tick, agent_id, value``), never agents' private memory.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from emergence import features as F
from emergence import stats as S
from emergence.evidence import DataLabel, EvidenceLevel, Finding, Outcome, StatTest
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

DOMAIN = "communication"
HOOKS = ("channel_removal", "symbol_shuffle", "symbol_substitution", "delayed_delivery")
SINGLE_WORLD = "single world: describes this world only; generalization needs independent worlds"


# ---------------------------------------------------------------------------------------------
# feature tables
def _context_table(store: EventStore, vocab: Vocabulary, name: str | None) -> pl.DataFrame:
    ctx = F.contexts(store, vocab)
    if name is not None:
        ctx = ctx.filter(pl.col("name") == name)
    return ctx.select("world_id", "tick", "agent_id", "value").sort("tick")


def emissions_with_context(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, context_name: str | None = "local"
) -> pl.DataFrame:
    """Emissions joined to the sender's latest context at or before the emission tick."""
    msgs = F.messages(store, vocab).sort("tick")
    ctx = _context_table(store, vocab, context_name)
    if msgs.is_empty() or ctx.is_empty():
        return msgs.with_columns(pl.lit(None, pl.Int64).alias("context")).head(0)
    j = msgs.join_asof(
        ctx.rename({"agent_id": "sender", "value": "context", "tick": "ctx_tick"}),
        left_on="tick",
        right_on="ctx_tick",
        by=["world_id", "sender"],
        strategy="backward",
        check_sortedness=False,
    )
    return j.filter(pl.col("context").is_not_null()).drop("ctx_tick")


def receptions_from_range(
    store: EventStore, radius: float, vocab: Vocabulary = DEFAULT_VOCAB
) -> pl.DataFrame:
    """Fallback when no ``receive`` events are logged: every agent within Chebyshev ``radius``
    of the sender at the emission tick counts as a receiver."""
    msgs = F.messages(store, vocab)
    pos = F.positions(store)
    if msgs.is_empty() or pos.is_empty():
        return pl.DataFrame(
            schema={
                "world_id": pl.Int32,
                "tick": pl.Int64,
                "receiver": pl.Int64,
                "sender": pl.Int64,
                "symbol": pl.Int64,
            }
        )
    j = msgs.join(
        pos.rename({"agent_id": "receiver", "row": "r_row", "col": "r_col"}),
        on=["world_id", "tick"],
    )
    j = j.filter(
        (pl.col("receiver") != pl.col("sender"))
        & (
            pl.max_horizontal(
                (pl.col("row") - pl.col("r_row")).abs(), (pl.col("col") - pl.col("r_col")).abs()
            )
            <= radius
        )
    )
    return j.select("world_id", "tick", "receiver", "sender", "symbol")


def reception_responses(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    context_name: str | None = "local",
    window: int = 5,
    range_radius: float | None = None,
) -> pl.DataFrame:
    """One row per reception: symbol, sender context, the receiver's own context, and the
    receiver's first action within ``window`` ticks after reception (``response``/``latency``)."""
    rec = F.receptions(store, vocab)
    if rec.is_empty() and range_radius is not None:
        rec = receptions_from_range(store, range_radius, vocab)
    if rec.is_empty():
        return rec
    rec = rec.sort("tick")
    ctx = _context_table(store, vocab, context_name)
    out = rec.join_asof(
        ctx.rename({"agent_id": "receiver", "value": "own_context", "tick": "_t1"}),
        left_on="tick",
        right_on="_t1",
        by=["world_id", "receiver"],
        strategy="backward",
        check_sortedness=False,
    ).join_asof(
        ctx.rename({"agent_id": "sender", "value": "sender_context", "tick": "_t2"}),
        left_on="tick",
        right_on="_t2",
        by=["world_id", "sender"],
        strategy="backward",
        check_sortedness=False,
    )
    act = F.actions(store, vocab).rename({"agent_id": "receiver", "tick": "act_tick"})
    act = act.with_columns((pl.col("act_tick") - 1).alias("_key")).sort("_key")
    out = out.sort("tick").join_asof(
        act,
        left_on="tick",
        right_on="_key",
        by=["world_id", "receiver"],
        strategy="forward",
        check_sortedness=False,
    )
    out = out.with_columns((pl.col("act_tick") - pl.col("tick")).alias("latency"))
    out = out.with_columns(
        pl.when(pl.col("latency") <= window)
        .then(pl.col("action"))
        .otherwise(None)
        .alias("response"),
        pl.when(pl.col("latency") <= window)
        .then(pl.col("latency"))
        .otherwise(None)
        .alias("latency"),
    )
    return out.select(
        "world_id",
        "tick",
        "receiver",
        "sender",
        "symbol",
        "sender_context",
        "own_context",
        "response",
        "latency",
    )


# ---------------------------------------------------------------------------------------------
# descriptive statistics
def symbol_statistics(store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB) -> dict[str, Any]:
    msgs = F.messages(store, vocab)
    per_world = {}
    for (w,), g in msgs.group_by(["world_id"], maintain_order=True):
        counts = g["symbol"].value_counts().sort("symbol")
        per_world[int(w)] = {
            "n_messages": g.height,
            "n_senders": g["sender"].n_unique(),
            "frequencies": dict(
                zip(map(str, counts["symbol"].to_list()), counts["count"].to_list(), strict=True)
            ),
            "entropy_bits_mm": S.entropy(counts["count"].to_numpy()),
            "entropy_bits_plugin": S.entropy(counts["count"].to_numpy(), "none"),
        }
    return {"n_messages": msgs.height, "per_world": per_world}


def conditional_distributions(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, context_name: str | None = "local"
) -> dict[str, Any]:
    """p(symbol | context) per world, plus each world's modal symbol per context."""
    em = emissions_with_context(store, vocab, context_name)
    out: dict[str, Any] = {}
    for (w,), g in em.group_by(["world_id"], maintain_order=True):
        tab = g.group_by(["context", "symbol"]).len().sort(["context", "symbol"])
        tot = tab.group_by("context").agg(pl.col("len").sum().alias("n"))
        tab = tab.join(tot, on="context").with_columns((pl.col("len") / pl.col("n")).alias("p"))
        dist: dict[str, dict[str, float]] = {}
        for r in tab.iter_rows(named=True):
            dist.setdefault(str(r["context"]), {})[str(r["symbol"])] = float(r["p"])
        modal = {c: max(d, key=d.get) for c, d in dist.items()}
        out[str(int(w))] = {"p_symbol_given_context": dist, "modal_symbol": modal}
    return out


def sender_receiver_graph(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, top: int = 200
) -> dict[str, Any]:
    rec = F.receptions(store, vocab)
    if rec.is_empty():
        return {"edges": [], "n_edges": 0}
    e = rec.group_by(["world_id", "sender", "receiver"]).len().sort("len", descending=True)
    deg = rec.group_by(["world_id", "sender"]).agg(
        pl.col("receiver").n_unique().alias("out_degree")
    )
    return {
        "n_edges": e.height,
        "edges": [
            {
                "world_id": int(r["world_id"]),
                "sender": int(r["sender"]),
                "receiver": int(r["receiver"]),
                "count": int(r["len"]),
            }
            for r in e.head(top).iter_rows(named=True)
        ],
        "mean_out_degree": float(deg["out_degree"].mean()),
    }


def response_latency(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, window: int = 5, seed: int = 0
) -> dict[str, Any]:
    """Latency from reception to the receiver's next action, versus the latency from random
    ticks to that agent's next action (baseline action rate)."""
    rr = reception_responses(store, vocab, None, window=10**9)
    act = F.actions(store, vocab)
    if rr.is_empty() or act.is_empty():
        return {"status": "unavailable"}
    rng = np.random.default_rng(seed)
    lo, hi = int(act["tick"].min()), int(act["tick"].max())
    base = (
        rr.select("world_id", "receiver")
        .with_columns(pl.Series("tick", rng.integers(lo, hi + 1, rr.height), dtype=pl.Int64))
        .sort("tick")
    )
    a2 = (
        act.rename({"agent_id": "receiver", "tick": "act_tick"})
        .with_columns((pl.col("act_tick") - 1).alias("_key"))
        .sort("_key")
    )
    b = base.join_asof(
        a2,
        left_on="tick",
        right_on="_key",
        by=["world_id", "receiver"],
        strategy="forward",
        check_sortedness=False,
    )
    bl = (b["act_tick"] - b["tick"]).drop_nulls().to_numpy()
    lat = rr["latency"].drop_nulls().to_numpy()
    return {
        "median_latency": float(np.median(lat)) if lat.size else None,
        "median_baseline_latency": float(np.median(bl)) if bl.size else None,
        "fraction_response_within_window": float(np.mean(lat <= window)) if lat.size else None,
        "baseline_fraction_within_window": float(np.mean(bl <= window)) if bl.size else None,
        "window": window,
    }


def temporal_dependence(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, n_perm: int = 199, seed: int = 0
) -> dict[str, Any]:
    """I(s_t; s_t+1) over consecutive emissions of the same sender, vs a within-sender shuffle."""
    msgs = F.messages(store, vocab).sort(["world_id", "sender", "tick"])
    rng = np.random.default_rng(seed)
    obs, nulls, worlds = [], [], []
    for (w,), g in msgs.group_by(["world_id"], maintain_order=True):
        s = g["symbol"].to_numpy()
        snd = g["sender"].to_numpy()
        same = snd[1:] == snd[:-1]
        if same.sum() < 10:
            continue
        a, b = s[:-1][same], s[1:][same]
        o, null, _ = S.mi_permutation_test(a, b, n_perm, rng, strata=snd[:-1][same])
        obs.append(o)
        nulls.append(null)
        worlds.append(int(w))
    if not obs:
        return {"status": "unavailable"}
    t = S.world_permutation_test(
        "bigram MI permutation", "I(s_t; s_t+1) bits", "within-sender shuffle", obs, nulls
    )
    return {
        "worlds": worlds,
        "mean_bigram_mi": float(np.mean(obs)),
        "p_value": t.p_value,
        "effect_size_z": t.effect_size.value if t.effect_size else None,
    }


def cross_population(
    store: EventStore, vocab: Vocabulary = DEFAULT_VOCAB, context_name: str | None = "local"
) -> dict[str, Any]:
    """Pairwise Jensen-Shannon divergence of symbol distributions and agreement of modal
    context->symbol conventions between worlds (independent populations)."""
    msgs = F.messages(store, vocab)
    worlds = sorted(msgs["world_id"].unique().to_list())
    if len(worlds) < 2:
        return {"status": "unavailable", "reason": "needs >= 2 worlds"}
    V = int(msgs["symbol"].max()) + 1
    dists = {
        w: np.bincount(msgs.filter(pl.col("world_id") == w)["symbol"].to_numpy(), minlength=V)
        for w in worlds
    }
    cond = conditional_distributions(store, vocab, context_name)
    pairs = []
    for i, a in enumerate(worlds):
        for b in worlds[i + 1 :]:
            ma = cond.get(str(a), {}).get("modal_symbol", {})
            mb = cond.get(str(b), {}).get("modal_symbol", {})
            common = set(ma) & set(mb)
            agree = float(np.mean([ma[c] == mb[c] for c in common])) if common else None
            pairs.append(
                {
                    "world_a": int(a),
                    "world_b": int(b),
                    "jsd_symbols_bits": S.jensen_shannon(dists[a] + 1e-12, dists[b] + 1e-12),
                    "modal_convention_agreement": agree,
                }
            )
    return {"pairs": pairs}


# ---------------------------------------------------------------------------------------------
# detectors
def _finding(store, kind, claim, tests, metrics, worlds, limitations=(), decision_rule="all"):
    detected = (
        all(t.significant for t in tests)
        if decision_rule == "all"
        else any(t.significant for t in tests)
    )
    lim = list(limitations)
    if len(worlds) == 1:
        lim.append(SINGLE_WORLD)
    label = store.data_label()
    if label is not DataLabel.REAL:
        lim.append(f"data are {label.value}; not a simulation result")
    return Finding(
        domain=DOMAIN,
        kind=kind,
        claim=claim,
        evidence_level=EvidenceLevel.STATISTICAL_PATTERN,
        outcome=Outcome.DETECTED if detected else Outcome.NOT_DETECTED,
        data_label=label,
        provenance=store.provenance(worlds),
        tests=tuple(tests),
        metrics=metrics,
        limitations=tuple(lim),
        validation_hooks=HOOKS,
        decision_rule=decision_rule,
    )


def _association_test(em: pl.DataFrame, alpha, n_perm, seed, min_messages, stratify_by_sender):
    rng = np.random.default_rng([seed, 1])
    obs, nulls, worlds, mi_mm = [], [], [], []
    for (w,), g in em.group_by(["world_id"], maintain_order=True):
        if g.height < min_messages:
            continue
        s, c = g["symbol"].to_numpy(), g["context"].to_numpy()
        strata = g["sender"].to_numpy() if stratify_by_sender else None
        o, null, _ = S.mi_permutation_test(s, c, n_perm, rng, strata=strata)
        obs.append(o)
        nulls.append(null)
        worlds.append(int(w))
        mi_mm.append(S.mutual_information(s, c))
    if not worlds:
        return None
    null_name = "symbols permuted within sender" if stratify_by_sender else "symbols permuted"
    t = S.world_permutation_test(
        "MI permutation test, Fisher-combined over worlds",
        "I(symbol; sender context) bits (plug-in)",
        null_name,
        obs,
        nulls,
        alpha,
    )
    return (
        t,
        worlds,
        {
            "mi_bits_miller_madow_by_world": dict(zip(map(str, worlds), mi_mm, strict=True)),
            "mi_bits_excess_over_null": S.excess_over_null(obs, nulls).value,
        },
    )


def _beyond_own_test(rr: pl.DataFrame, alpha, n_perm, seed, min_messages):
    rng = np.random.default_rng([seed, 2])
    rr = rr.drop_nulls(["response", "own_context", "symbol"])
    obs, nulls, worlds, marg = [], [], [], []
    for (w,), g in rr.group_by(["world_id"], maintain_order=True):
        if g.height < min_messages:
            continue
        s, a, z = g["symbol"].to_numpy(), g["response"].to_numpy(), g["own_context"].to_numpy()
        o, null, _ = S.cmi_permutation_test(s, a, z, n_perm, rng)
        obs.append(o)
        nulls.append(null)
        worlds.append(int(w))
        marg.append(S.mutual_information(s, a))
    if not worlds:
        return None
    t = S.world_permutation_test(
        "conditional MI permutation test, Fisher-combined over worlds",
        "I(symbol; receiver response | receiver own context) bits",
        "symbols permuted within strata of the receiver's own context",
        obs,
        nulls,
        alpha,
    )
    return (
        t,
        worlds,
        {
            "cmi_bits_by_world": dict(zip(map(str, worlds), obs, strict=True)),
            "marginal_mi_symbol_response_mm": dict(zip(map(str, worlds), marg, strict=True)),
        },
    )


def detect_symbol_context_association(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    context_name: str | None = "local",
    min_messages: int = 20,
    stratify_by_sender: bool = True,
) -> Finding | None:
    key = ("comm.assoc", vocab, alpha, n_perm, seed, context_name, min_messages, stratify_by_sender)
    r = store.memo(
        key,
        lambda: _association_test(
            emissions_with_context(store, vocab, context_name),
            alpha,
            n_perm,
            seed,
            min_messages,
            stratify_by_sender,
        ),
    )
    if r is None:
        return None
    t, worlds, m = r
    return _finding(
        store,
        "symbol_context_association",
        "symbol choice is statistically associated with the sender's local context",
        [t],
        m,
        worlds,
        limitations=("association only: says nothing about whether receivers use the symbols",),
    )


def detect_information_beyond_own_observation(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    context_name: str | None = "local",
    window: int = 5,
    min_messages: int = 20,
    range_radius: float | None = None,
) -> Finding | None:
    def compute():
        rr = reception_responses(store, vocab, context_name, window, range_radius)
        return None if rr.is_empty() else _beyond_own_test(rr, alpha, n_perm, seed, min_messages)

    key = (
        "comm.beyond",
        vocab,
        alpha,
        n_perm,
        seed,
        context_name,
        window,
        min_messages,
        range_radius,
    )
    r = store.memo(key, compute)
    if r is None:
        return None
    t, worlds, m = r
    return _finding(
        store,
        "information_beyond_own_observation",
        "received symbols predict receiver responses beyond the receiver's own local context",
        [t],
        m,
        worlds,
        limitations=(
            "observational: unmeasured shared causes of symbol and response remain possible",
            "own context is an analyst-side feature; unlogged receiver perception is uncontrolled",
        ),
    )


def detect_candidate_signaling_protocol(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    context_name: str | None = "local",
    window: int = 5,
    min_messages: int = 20,
    range_radius: float | None = None,
) -> Finding | None:
    a = detect_symbol_context_association(
        store,
        vocab=vocab,
        alpha=alpha,
        n_perm=n_perm,
        seed=seed,
        context_name=context_name,
        min_messages=min_messages,
    )
    b = detect_information_beyond_own_observation(
        store,
        vocab=vocab,
        alpha=alpha,
        n_perm=n_perm,
        seed=seed,
        context_name=context_name,
        window=window,
        min_messages=min_messages,
        range_radius=range_radius,
    )
    if a is None or b is None:
        return None
    worlds = sorted(set(a.provenance.world_ids) | set(b.provenance.world_ids))
    tests: list[StatTest] = [a.tests[0], b.tests[0]]
    return _finding(
        store,
        "candidate_signaling_protocol",
        "candidate signaling protocol: symbols carry sender context and change receiver responses "
        "beyond the receiver's own observation",
        tests,
        {**a.metrics, **b.metrics},
        worlds,
        limitations=(
            "candidate only: requires channel removal/shuffle/substitution/delay versus "
            "randomized control (executed by the simulation/learning side) to validate",
        ),
    )


DETECTORS = (
    detect_symbol_context_association,
    detect_information_beyond_own_observation,
    detect_candidate_signaling_protocol,
)


def summary(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    seed: int = 0,
    alpha: float = 0.05,
    n_perm: int = 199,
    context_name: str | None = "local",
) -> dict[str, Any]:
    if not store.has("events") or F.messages(store, vocab).is_empty():
        return {"status": "unavailable", "reason": "no emission events in store"}
    findings = [d(store, vocab=vocab, seed=seed, alpha=alpha, n_perm=n_perm) for d in DETECTORS]
    return {
        "status": "ok",
        "data_label": store.data_label().value,
        "symbols": symbol_statistics(store, vocab),
        "conditional": conditional_distributions(store, vocab, context_name),
        "sender_receiver_graph": sender_receiver_graph(store, vocab),
        "response_latency": response_latency(store, vocab, seed=seed),
        "temporal": temporal_dependence(store, vocab, seed=seed),
        "cross_population": cross_population(store, vocab, context_name),
        "findings": [f.to_dict() for f in findings if f is not None],
    }
