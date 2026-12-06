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
    # a receiver acts at the same tick it has the delivered signal in hand (contract: a symbol
    # emitted at t is delivered at t+1 and enters the policy at t+1), so latency 0 is a response
    act = act.with_columns(pl.col("act_tick").alias("_key")).sort("_key")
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


def _sender_series(store: EventStore, vocab: Vocabulary) -> dict[int, dict[int, np.ndarray]]:
    """{world_id: {sender: symbols in tick order}} for senders with >= 2 emissions."""
    msgs = F.messages(store, vocab).sort(["world_id", "sender", "tick"])
    out: dict[int, dict[int, np.ndarray]] = {}
    for (w, s), g in msgs.group_by(["world_id", "sender"], maintain_order=True):
        sym = g["symbol"].to_numpy()
        if sym.size >= 3:
            out.setdefault(int(w), {})[int(s)] = sym
    return out


def _pair_mi(r: np.ndarray, ksym: int = 17) -> float:
    """Plug-in I(s_t; s_t+1) in bits for one contiguous sequence."""
    m = r.size - 1
    if m < 2:
        return 0.0
    joint = np.bincount(r[:m] * ksym + r[1 : m + 1], minlength=ksym * ksym).reshape(ksym, ksym)
    jx, jy = joint.sum(1), joint.sum(0)
    n = joint.sum()
    val = S._xlogx(joint).sum() - S._xlogx(jx).sum() - S._xlogx(jy).sum() + n * np.log(n)
    return float(val / n / np.log(2.0))


def _bigram_mi(
    series: dict[int, np.ndarray],
    windows: dict[int, tuple[int, int]] | None = None,
    ksym: int = 17,
) -> float:
    """Mean over senders of I(s_t; s_t+1) in bits (equal weight per sender).

    Taking the mean of per-sender tables instead of pooling every sender into one table keeps the
    statistic comparable between the observed segment and shifted segments: pooling mixes senders
    that sit at different phases of their own sequences, which biases the pooled plug-in MI.
    ``windows[sender] = (start, length)`` restricts that sender to a contiguous segment of its
    (cyclically indexed) series, so the observed segment and the surrogates are the same kind of
    object: a contiguous stretch of the same process with no artificial join inside the span.
    """
    vals = []
    for s, v in series.items():
        n = v.size
        if windows is None:
            r = v
        else:
            start, length = windows[s]
            r = v[(np.arange(start, start + length)) % n]
        if r.size >= 3:
            vals.append(_pair_mi(r, ksym))
    return float(np.mean(vals)) if vals else 0.0


def sequential_null(
    series: dict[int, np.ndarray],
    n_perm: int,
    rng: np.random.Generator,
    null: str,
    window_frac: float = 0.5,
) -> tuple[float, np.ndarray]:
    """Observed bigram MI and its null distribution under a sequence-preserving null.

    ``null="circular"``: the statistic is computed on a contiguous window of ``window_frac`` of
    each sender's series; the null re-computes it on same-length windows at non-wrapping circular
    shifts, so the observed window is one of the surrogate family and the null is calibrated even
    for strongly persistent chains (methods.md §A2.2).

    ``null="block"``: the same, with shifts restricted to whole blocks of
    ``4 x integrated autocorrelation time``.

    ``null="iid"``: i.i.d. shuffle of each sender's whole series -- the Exp 2 pre-registered null.
    It destroys autocorrelation, and its false positive rate on independent persistent chains is
    ~1.0; it is computed for comparison and reporting, never as the primary test.
    """
    if null == "iid":
        obs = _bigram_mi(series)
        null_vals = np.empty(n_perm, dtype=np.float64)
        for i in range(n_perm):
            null_vals[i] = _bigram_mi({s: v[rng.permutation(v.size)] for s, v in series.items()})
        return obs, null_vals
    length = {s: max(3, int(round(window_frac * v.size))) for s, v in series.items()}
    obs = _bigram_mi(series, {s: (0, length[s]) for s in series})
    null_vals = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        windows = {}
        for s, v in series.items():
            n = v.size
            slack = max(1, n - length[s])
            if null == "block":
                block = int(max(2, 4 * S.integrated_autocorr_time(v)))
                k = int(rng.integers(1, max(1, slack // block) + 1)) * block
            else:
                k = int(rng.integers(1, slack + 1))
            windows[s] = (k % n, length[s])
        null_vals[i] = _bigram_mi(series, windows)
    return obs, null_vals


def detect_sequential_dependence(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    null: str = "circular",
    min_senders: int = 1,
) -> Finding | None:
    """Is the emitted-symbol sequence temporally dependent (bigram structure) beyond a
    sequence-preserving null?

    Statistic per world: I(s_t; s_t+1) pooled over senders. The default null is a circular shift
    of each sender's series, which preserves the symbol marginals and the autocorrelation; with
    the i.i.d. shuffle (``null="iid"``) the false positive rate on independent autocorrelated
    series is ~1.0 (measured, docs/analytics/calibration.md), so that null is reported for
    comparison only. Temporal dependence alone is not communication.
    """
    if null not in ("circular", "block", "iid"):
        raise ValueError("null must be 'circular', 'block' or 'iid'")
    worlds = _sender_series(store, vocab)
    rng = np.random.default_rng([seed, 7])
    obs, nulls, used, per_world = [], [], [], []
    for w, series in worlds.items():
        if len(series) < min_senders:
            continue
        o, nv = sequential_null(series, n_perm, rng, null)
        obs.append(o)
        nulls.append(nv)
        used.append(w)
        icfs = [float(np.mean(v[1:] == v[:-1]) if v.size > 1 else 0.0) for v in series.values()]
        per_world.append(
            {
                "world_id": w,
                "n_senders": len(series),
                "bigram_mi_bits": o,
                "null_mean_bits": float(nv.mean()),
                "mean_symbol_self_repeat_rate": float(np.mean(icfs)),
                "mean_autocorrelation_time": float(
                    np.mean([S.integrated_autocorr_time(v) for v in series.values()])
                ),
            }
        )
    if not used:
        return None
    label = {
        "circular": "circular shift of each sender's series",
        "block": "contiguous block permutation (4 x autocorrelation time)",
        "iid": "i.i.d. shuffle (Exp 2 pre-registered null; invalid under autocorrelation)",
    }
    test = S.world_permutation_test(
        f"bigram MI permutation ({null} null)",
        "I(s_t; s_t+1) bits",
        label[null],
        obs,
        nulls,
        alpha=alpha,
    )
    lim = [
        "temporal dependence is not communication: a repeating symbol carries no information "
        "about any context on its own",
    ]
    if null == "iid":
        lim.append(
            "the i.i.d. shuffle destroys autocorrelation and is invalid for persistent series: "
            "its false positive rate on independent persistent chains is ~1.0"
        )
    else:
        lim.append(
            f"the {null} null is liberal on strongly persistent series (measured FPR 0.09-0.14 at "
            "alpha 0.05 for mean run lengths 10-50, vs 1.0 for the i.i.d. shuffle): read the "
            "p-value as a screening value, and the effective sample is the number of independent "
            "windows, not the number of ticks"
        )
    if len(used) == 1:
        lim.append("single world: no replication across independent worlds")
    return Finding(
        domain=DOMAIN,
        kind="sequential_dependence",
        claim="emitted symbols are temporally dependent beyond a sequence-preserving null",
        evidence_level=EvidenceLevel.STATISTICAL_PATTERN,
        outcome=Outcome.DETECTED if test.significant else Outcome.NOT_DETECTED,
        data_label=store.data_label(),
        provenance=store.provenance(used),
        tests=(test,),
        metrics={"per_world": per_world, "null": null},
        limitations=tuple(lim),
        validation_hooks=(),
    )


def temporal_dependence(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    n_perm: int = 199,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Sequential structure under both nulls, with the Exp 2 i.i.d. null for comparison.

    The primary test is the circular-shift null. When the two nulls disagree the world is flagged
    ``autocorrelation_sensitive`` (docs/analytics/methods.md §A2.2).
    """
    circ = detect_sequential_dependence(
        store, vocab=vocab, alpha=alpha, n_perm=n_perm, seed=seed, null="circular"
    )
    iid = detect_sequential_dependence(
        store, vocab=vocab, alpha=alpha, n_perm=n_perm, seed=seed, null="iid"
    )
    if circ is None:
        return {"status": "unavailable"}
    out = {
        "circular_null": circ.to_dict(),
        "iid_null": iid.to_dict() if iid else None,
        "autocorrelation_sensitive": bool(iid is not None and iid.outcome is not circ.outcome),
        "mean_bigram_mi_bits": float(
            np.mean([w["bigram_mi_bits"] for w in circ.metrics["per_world"]])
        ),
        "mean_autocorrelation_time": float(
            np.mean([w["mean_autocorrelation_time"] for w in circ.metrics["per_world"]])
        ),
    }
    return out


def cue_measures(
    store: EventStore,
    vocab: Vocabulary = DEFAULT_VOCAB,
    context_name: str | None = "local",
    window: int = 5,
    routine_symbols: int = 2,
) -> dict[str, Any]:
    """Per-world cue statistics, reported together because each alone is misleading.

    * ``speaker_entropy_bits`` -- H(m) over emitted symbols (Miller-Madow). One-step CIC is
      bounded by this: a confident, well-communicating population that always uses one symbol
      scores ~0 even with perfect listening, so CIC is never shown without it.
    * ``listening_mi_bits`` (IC) -- I(m_t; receiver action). Context-independent listening only:
      a truthful speaker with a context-dependent listener gives IC ~ 0.
    * ``cic_one_step_bits`` -- the observational (event-only) one-step CIC estimator. With
      discrete logged events, p(a|m) and p(m) are estimated from the same co-occurrences that IC
      uses, so this estimator is numerically identical to IC; the counterfactual CIC of Lowe et
      al. (re-evaluate the listener over all 17 symbols) needs the frozen policy and is computed
      by the learning harness (``requires_policy_reevaluation: true``).
    * ``cic_given_own_context_bits`` -- the same quantity conditioned on the receiver's own
      observation, the part of the response not explainable by what the receiver saw.
    * ``n_samples``, ``n_cells``, ``samples_per_cell`` -- the undersampling gate: below 1 sample
      per cell nothing is reported (methods.md §A1.3).
    * ``routine_symbol_share`` -- share of emissions taken by the ``routine_symbols`` most common
      symbols; the higher it is, the smaller the CIC ceiling.
    """
    em = emissions_with_context(store, vocab, context_name)
    rr = reception_responses(store, vocab, context_name, window)
    per_world: dict[str, Any] = {}
    for (w,), g in em.group_by(["world_id"], maintain_order=True):
        counts = np.bincount(g["symbol"].to_numpy(), minlength=17)
        n = int(counts.sum())
        n_cells = int(np.count_nonzero(counts))
        top = np.sort(counts)[::-1][:routine_symbols].sum()
        per_world[str(int(w))] = {
            "n_samples": n,
            "n_cells": n_cells,
            "samples_per_cell": n / max(1, n_cells),
            "speaker_entropy_bits": S.entropy(counts),
            "speaker_entropy_bits_plugin": S.entropy(counts, "none"),
            "routine_symbol_share": float(top / n) if n else None,
            "reportable": bool(n and n / max(1, n_cells) >= 1.0),
        }
    if not rr.is_empty():
        rrd = rr.drop_nulls(["response", "own_context", "symbol"])
        for (w,), g in rrd.group_by(["world_id"], maintain_order=True):
            m = g["symbol"].to_numpy()
            a = g["response"].to_numpy()
            z = g["own_context"].to_numpy()
            cells = np.unique(m).size * np.unique(a).size
            ic = S.mutual_information(m, a)
            cic_cond = S.conditional_mutual_information(m, a, z)
            row = per_world.setdefault(str(int(w)), {})
            row.update(
                {
                    "listening_mi_bits": ic,
                    "cic_one_step_bits": ic,
                    "cic_given_own_context_bits": cic_cond,
                    "n_responded": int(g.height),
                    "response_cells": int(cells),
                    "samples_per_response_cell": float(g.height / max(1, cells)),
                    "cic_ceiling_bits": row.get("speaker_entropy_bits"),
                }
            )
    return {
        "status": "ok" if per_world else "unavailable",
        "estimator": "Miller-Madow (headline), plug-in reported alongside",
        "cic_note": "one-step CIC from logged events equals IC; counterfactual CIC over all 17 "
        "symbols requires the frozen policy (learning harness)",
        "requires_policy_reevaluation": True,
        "per_world": per_world,
        "aggregate": {
            k: float(np.mean([v[k] for v in per_world.values() if v.get(k) is not None]))
            for k in ("speaker_entropy_bits", "listening_mi_bits", "cic_given_own_context_bits")
            if any(v.get(k) is not None for v in per_world.values())
        },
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
# null selection (Exp 2 amendment v1, docs/analytics/exp2_amendment_v1.md)
NULL_CHOICES = ("episode", "circular", "block", "iid")


def choose_null(n_obs: int, tau_hat: float, n_episodes: int, prefer: str | None = None) -> str:
    """Pick the per-run null for a message-vs-outcome statistic, before any run is inspected.

    * episodes >= 2  -> ``episode`` (N1): exchangeable evaluation episodes, exact under H0,
      within-episode autocorrelation preserved, effective sample = number of episodes.
    * single episode, T >= 10 * tau_hat -> ``circular`` (N2, whole-run shift).
    * otherwise ``None`` (no admissible null): the analysis is reported unavailable rather than
      given a p-value that cannot be trusted.
    """
    if prefer in (NULL_CHOICES if prefer else ()):
        if prefer == "episode" and n_episodes >= 2:
            return "episode"
        if prefer in ("circular", "block") and n_obs >= 10 * max(1.0, tau_hat):
            return prefer
        if prefer == "iid":
            # the pre-registered i.i.d. permutation is never admissible as a primary test; it is
            # only ever computed as a labelled diagnostic, so fall through to the real rules
            pass
    if n_episodes >= 2:
        return "episode"
    if n_obs >= 10 * max(1.0, tau_hat):
        return "circular"
    return ""


def _shift_series(v: np.ndarray, k: int) -> np.ndarray:
    return np.roll(v, int(k))


def _n_episodes(ticks: np.ndarray, episode_ticks: int | None) -> int:
    """Episodes spanned by the observations: (max tick - min tick) // episode_ticks + 1."""
    if not episode_ticks or ticks.size == 0:
        return 1
    return int((int(ticks.max()) - int(ticks.min())) // int(episode_ticks)) + 1


def _episode_ids(g: pl.DataFrame, episode_ticks: int | None) -> np.ndarray | None:
    if episode_ticks is None:
        return None
    return S.episode_labels(g["tick"].to_numpy(), int(episode_ticks))


def _world_null_mi(
    g: pl.DataFrame,
    n_perm: int,
    rng: np.random.Generator,
    null: str,
    episode_ticks: int | None,
) -> tuple[float, np.ndarray, int]:
    """Observed I(x;y) and its null distribution for one world under ``null``.

    Returns (observed, null values, n_episodes).
    """
    x = g["symbol"].to_numpy()
    y = g["context"].to_numpy()
    stat = lambda a, b: S.mutual_information(a, b)  # noqa: E731
    if null == "episode":
        ep = _episode_ids(g, episode_ticks)
        if ep is None:
            raise ValueError("episode null needs episode_ticks")
        obs, nv, _, k = S.episode_permutation_test(x, y, ep, n_perm, rng, stat)
        return obs, nv, k
    if null == "circular":
        obs = float(S.mutual_information(x, y))
        n = x.size
        lo, hi = max(1, n // 10), max(2, (9 * n) // 10)
        shifts = rng.integers(lo, hi, n_perm)
        nv = np.array([S.mutual_information(_shift_series(x, k), y) for k in shifts])
        return obs, nv, 0
    if null == "block":
        obs = float(S.mutual_information(x, y))
        n = x.size
        tau = S.geyer_tau(x)
        block = int(max(np.ceil(10 * tau), 8))
        nv = np.empty(n_perm)
        for i in range(n_perm):
            idx = S.block_permutation_indices(n, 1, rng, block)[0]
            nv[i] = S.mutual_information(x[idx], y)
        return obs, nv, 0
    obs = float(S.mutual_information(x, y))
    nv = np.array([S.mutual_information(rng.permutation(x), y) for _ in range(n_perm)])
    return obs, nv, 0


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


def _association_test(
    em: pl.DataFrame,
    alpha,
    n_perm,
    seed,
    min_messages,
    stratify_by_sender,
    episode_ticks=None,
    null: str | None = None,
):
    """Per-world I(symbol; sender context) tests with the amendment's null selection."""
    rng = np.random.default_rng([seed, 1])
    obs, nulls, worlds, mi_mm, meta = [], [], [], [], []
    for (w,), g in em.group_by(["world_id"], maintain_order=True):
        if g.height < min_messages:
            continue
        tau = S.geyer_tau(g["symbol"].to_numpy())
        n_ep = _n_episodes(g["tick"].to_numpy(), episode_ticks)
        chosen = choose_null(g.height, tau, n_ep, prefer=null)
        if not chosen or chosen == "iid":
            meta.append(
                {
                    "world_id": int(w),
                    "null": chosen or None,
                    "admissible": False,
                    "tau_hat": tau,
                    "n_episodes": n_ep,
                    "n_samples": g.height,
                }
            )
            continue
        o, nv, k = _world_null_mi(g, n_perm, rng, chosen, episode_ticks)
        obs.append(o)
        nulls.append(nv)
        worlds.append(int(w))
        mi_mm.append(S.mutual_information(g["symbol"].to_numpy(), g["context"].to_numpy()))
        meta.append(
            {
                "world_id": int(w),
                "null": chosen,
                "admissible": True,
                "tau_hat": tau,
                "n_episodes": k,
                "n_samples": g.height,
            }
        )
    if not worlds:
        return None
    null_name = {
        "episode": "episode-level permutation: episodes' symbols paired with other episodes' "
        "contexts, tick-aligned (Exp 2 amendment v1, N1)",
        "circular": "circular shift of the whole message series (Exp 2 amendment v1, N2; admitted "
        "only because T >= 10 tau_hat)",
        "block": "contiguous block permutation with L = ceil(10 tau_hat) (Exp 2 amendment v1, N3)",
        "iid": "i.i.d. shuffle (Exp 2 pre-registered null; diagnostic only)",
    }[
        meta[0]["null"]
        if len(meta) == 1
        else max(
            (m["null"] for m in meta if m["null"]),
            key=lambda x: sum(1 for m in meta if m["null"] == x),
        )
    ]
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
            "null_per_world": meta,
        },
    )


def _beyond_own_test(
    rr: pl.DataFrame, alpha, n_perm, seed, min_messages, episode_ticks=None, null: str | None = None
):
    rng = np.random.default_rng([seed, 2])
    rr = rr.drop_nulls(["response", "own_context", "symbol"])
    obs, nulls, worlds, marg, meta = [], [], [], [], []
    for (w,), g in rr.group_by(["world_id"], maintain_order=True):
        if g.height < min_messages:
            continue
        m = g["symbol"].to_numpy()
        a = g["response"].to_numpy()
        z = g["own_context"].to_numpy()
        tau = S.geyer_tau(m)
        n_ep = _n_episodes(g["tick"].to_numpy(), episode_ticks)
        chosen = choose_null(m.size, tau, n_ep, prefer=null)
        if not chosen or chosen == "iid":
            meta.append(
                {
                    "world_id": int(w),
                    "null": chosen or None,
                    "admissible": False,
                    "tau_hat": tau,
                    "n_episodes": n_ep,
                    "n_samples": m.size,
                }
            )
            continue
        if chosen == "episode":
            ep = S.episode_labels(g["tick"].to_numpy(), int(episode_ticks))
            lab, k = S.encode(ep)
            ms = [m[lab == e] for e in range(k)]
            as_ = [a[lab == e] for e in range(k)]
            zs = [z[lab == e] for e in range(k)]
            stat = lambda x, y, c: S.conditional_mutual_information(x, y, c)  # noqa: E731
            o = float(np.mean([stat(ms[i], as_[i], zs[i]) for i in range(k)]))
            nv = np.empty(n_perm)
            for b in range(n_perm):
                perm = rng.permutation(k)
                while k > 1 and np.array_equal(perm, np.arange(k)):
                    perm = rng.permutation(k)
                vals = []
                for i in range(k):
                    x = ms[i]
                    j = perm[i]
                    n = min(x.size, as_[j].size, zs[j].size)
                    if n >= 2:
                        vals.append(stat(x[:n], as_[j][:n], zs[j][:n]))
                nv[b] = float(np.mean(vals)) if vals else np.nan
            nv = nv[np.isfinite(nv)]
            n_eps = k
        elif chosen == "circular":
            o, nv, _ = S.cmi_permutation_test(m, a, z, n_perm, rng)
            n_eps = 0
        else:  # block: permute symbols in contiguous blocks, keep context aligned
            o = float(S.conditional_mutual_information(m, a, z))
            block = int(max(np.ceil(10 * tau), 8))
            nv = np.empty(n_perm)
            for b in range(n_perm):
                idx = S.block_permutation_indices(m.size, 1, rng, block)[0]
                nv[b] = S.conditional_mutual_information(m[idx], a, z)
            n_eps = 0
        obs.append(o)
        nulls.append(nv)
        worlds.append(int(w))
        marg.append(S.mutual_information(m, a))
        meta.append(
            {
                "world_id": int(w),
                "null": chosen,
                "admissible": True,
                "tau_hat": tau,
                "n_episodes": n_eps,
                "n_samples": m.size,
            }
        )
    if not worlds:
        return None
    chosen = max(
        (mm["null"] for mm in meta if mm["null"]),
        key=lambda x: sum(1 for mm in meta if mm["null"] == x),
    )
    null_names = {
        "episode": "episode-level permutation of symbols against other episodes' responses and "
        "own contexts (Exp 2 amendment v1, N1)",
        "circular": "circular shift of the symbol series (Exp 2 amendment v1, N2; admitted only "
        "because T >= 10 tau_hat)",
        "block": "contiguous block permutation, L = ceil(10 tau_hat) (Exp 2 amendment v1, N3)",
    }
    t = S.world_permutation_test(
        "conditional MI permutation test, Fisher-combined over worlds",
        "I(symbol; receiver response | receiver own context) bits",
        null_names[chosen],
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
            "null_per_world": meta,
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
    episode_ticks: int | None = None,
    null: str | None = None,
) -> Finding | None:
    key = (
        "comm.assoc",
        vocab,
        alpha,
        n_perm,
        seed,
        context_name,
        min_messages,
        stratify_by_sender,
        episode_ticks,
        null,
    )
    r = store.memo(
        key,
        lambda: _association_test(
            emissions_with_context(store, vocab, context_name),
            alpha,
            n_perm,
            seed,
            min_messages,
            stratify_by_sender,
            episode_ticks,
            null,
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
    episode_ticks: int | None = None,
    null: str | None = None,
) -> Finding | None:
    def compute():
        rr = reception_responses(store, vocab, context_name, window, range_radius)
        if rr.is_empty():
            return None
        return _beyond_own_test(rr, alpha, n_perm, seed, min_messages, episode_ticks, null)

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
        episode_ticks,
        null,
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
    episode_ticks: int | None = None,
    null: str | None = None,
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
    detect_sequential_dependence,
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
        "cue": cue_measures(store, vocab, context_name),
        "cross_population": cross_population(store, vocab, context_name),
        "findings": [f.to_dict() for f in findings if f is not None],
    }
