"""Civilization complexity dashboard (brief §19): a gameplay index, not a scientific definition.

Ten dimensions, each independently inspectable: its definition, value in [0, 1], CI over
independent worlds, evidence level and source. A dimension without the data or analysis it needs
is reported ``unavailable`` (value ``None``), never zero. The optional composite is a transparent
weighted mean over *available* dimensions, reported with its coverage. Nothing here feeds rewards
or policies (emergence/ cannot import agent or learning code).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from emergence import features as F
from emergence import stats as S
from emergence.evidence import EvidenceLevel, Finding, Outcome
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

DISCLAIMER = "gameplay index, not a scientific definition"
DIMENSIONS = (
    "survival",
    "reproductive_viability",
    "communication_functionality",
    "social_organization",
    "economic_specialization",
    "technological_functionality",
    "cultural_retention",
    "environmental_resilience",
    "behavioral_diversity",
    "innovation",
)
DEFAULT_WEIGHTS: dict[str, float] = {d: 1.0 for d in DIMENSIONS}

# Detector-backed dimensions: value = fraction of worlds in which the finding's tests pass per
# world (all attached per-world p-values < alpha), with a Clopper-Pearson CI over worlds.
FINDING_DIMENSIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "communication_functionality": (("communication", "candidate_signaling_protocol"),),
    "social_organization": (("social", "community_beyond_proximity"),),
    "economic_specialization": (("economic", "specialization"),),
    "technological_functionality": (("assembly", "functional_association"),),
    "cultural_retention": (),  # needs a founder-removal experiment: see _cultural_retention
}


@dataclass
class Dimension:
    name: str
    definition: str
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    per_world: dict[int, float] = field(default_factory=dict)
    evidence_level: str | None = None
    source: str | None = None
    status: str = "unavailable"
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        def f(x):
            return None if x is None or not np.isfinite(x) else float(x)

        return {
            "name": self.name,
            "definition": self.definition,
            "status": self.status,
            "value": f(self.value),
            "ci95": [f(self.ci_low), f(self.ci_high)],
            "per_world": {str(k): f(v) for k, v in self.per_world.items()},
            "evidence_level": self.evidence_level,
            "source": self.source,
            "reason": self.reason,
        }


def _from_values(
    dim: Dimension, per_world: Mapping[int, float], level: str, source: str
) -> Dimension:
    vals = [v for v in per_world.values() if v is not None and np.isfinite(v)]
    if not vals:
        dim.reason = dim.reason or "no worlds with data"
        return dim
    m, lo, hi = S.mean_ci(vals)
    dim.value = float(np.clip(m, 0, 1))
    dim.ci_low = None if lo is None else float(np.clip(lo, 0, 1))
    dim.ci_high = None if hi is None else float(np.clip(hi, 0, 1))
    dim.per_world = dict(per_world)
    dim.evidence_level = level
    dim.source = source
    dim.status = "available"
    return dim


def _lifecycle(store: EventStore, vocab: Vocabulary) -> pl.DataFrame:
    """Per agent: first and last tick seen, whether a death was logged."""
    ev = store.scan("events").filter(pl.col("agent_id").is_not_null())
    life = ev.group_by(["world_id", "agent_id"]).agg(
        pl.col("tick").min().alias("first"),
        pl.col("tick").max().alias("last"),
        (pl.col("event_type") == vocab.death).any().alias("died"),
    )
    return life.collect()


def _survival(store, vocab) -> Dimension:
    d = Dimension(
        "survival",
        "fraction of agents ever observed that have no logged death by the "
        "world's last tick (observed events)",
    )
    deaths = F.deaths(store, vocab)
    if deaths.is_empty():
        d.reason = "no death events logged; survival cannot be distinguished from missing telemetry"
        return d
    life = _lifecycle(store, vocab)
    pw = {int(w): float(1 - g["died"].mean()) for (w,), g in life.group_by(["world_id"])}
    return _from_values(d, pw, EvidenceLevel.OBSERVED_EVENT.value, "events: death")


def _reproduction(store, vocab) -> Dimension:
    d = Dimension(
        "reproductive_viability",
        "births / (births + deaths) per world, 0.5 = replacement (observed events)",
    )
    b = store.births()
    deaths = F.deaths(store, vocab)
    if b.is_empty():
        d.reason = "no BirthEvent table"
        return d
    bw = b.group_by("world_id").len().rename({"len": "births"})
    dw = deaths.group_by("world_id").len().rename({"len": "deaths"})
    j = bw.join(dw, on="world_id", how="full", coalesce=True).fill_null(0)
    pw = {
        int(r["world_id"]): r["births"] / max(1, r["births"] + r["deaths"])
        for r in j.iter_rows(named=True)
    }
    return _from_values(d, pw, EvidenceLevel.OBSERVED_EVENT.value, "births + death events")


def _behavioral_diversity(store, vocab) -> Dimension:
    d = Dimension(
        "behavioral_diversity",
        "normalized entropy of the pooled action distribution "
        "(Miller-Madow, divided by log2 of the number of distinct actions)",
    )
    act = F.actions(store, vocab)
    if act.is_empty():
        d.reason = "no action events"
        return d
    pw = {}
    for (w,), g in act.group_by(["world_id"]):
        c = g["action"].value_counts()["count"].to_numpy()
        pw[int(w)] = S.entropy(c) / np.log2(len(c)) if len(c) > 1 else 0.0
    return _from_values(d, pw, "descriptive", "events: action")


def _finding_dimension(name: str, findings: Sequence[Finding], keys) -> Dimension:
    d = Dimension(
        name,
        "fraction of worlds in which the backing finding's tests pass per world "
        "(all per-world p < alpha); Clopper-Pearson CI over worlds",
    )
    hits = [f for f in findings if (f.domain, f.kind) in keys]
    if not hits:
        d.reason = "backing analysis unavailable for this store"
        return d
    f = hits[0]
    worlds = list(f.provenance.world_ids)
    if not f.tests or any(len(t.per_unit_p) != len(worlds) for t in f.tests):
        d.reason = "backing finding lacks per-world results"
        return d
    per = {w: float(all(t.per_unit_p[i] < t.alpha for t in f.tests)) for i, w in enumerate(worlds)}
    k = int(sum(per.values()))
    lo, hi = S.clopper_pearson(k, len(per))
    d.value, d.ci_low, d.ci_high = k / len(per), lo, hi
    d.per_world = per
    d.evidence_level = f.evidence_level.value
    d.source = f"finding {f.domain}/{f.kind} ({f.outcome.value})"
    d.status = "available"
    d.definition += f"; finding outcome across worlds: {f.outcome.value}"
    return d


def _cultural_retention(findings: Sequence[Finding]) -> Dimension:
    d = Dimension(
        "cultural_retention",
        "retention of a socially transmitted variant after founder "
        "removal; requires a controlled founder-removal experiment",
    )
    for f in findings:
        if (
            f.domain == "social_learning"
            and f.experiment is not None
            and f.outcome is Outcome.DETECTED
        ):
            d.value = 1.0 if f.experiment.significant else 0.0
            d.evidence_level = f.evidence_level.value
            d.source = f"experiment {f.experiment.intervention}"
            d.status = "available"
            return d
    d.reason = "no founder-removal experiment result attached"
    return d


def _resilience(store, vocab) -> Dimension:
    d = Dimension(
        "environmental_resilience",
        "living agents 200 ticks after each environmental "
        "intervention divided by living agents at the intervention tick (capped at 1)",
    )
    if not store.has("interventions"):
        d.reason = "no environmental interventions logged"
        return d
    iv = store.table("interventions")
    if iv.is_empty():
        d.reason = "no environmental interventions logged"
        return d
    life = _lifecycle(store, vocab)
    pw: dict[int, list[float]] = {}
    for r in iv.iter_rows(named=True):
        w, t0 = int(r["world_id"]), int(r["scheduled_tick"])
        g = life.filter(pl.col("world_id") == w)
        alive0 = g.filter((pl.col("first") <= t0) & (pl.col("last") >= t0)).height
        alive1 = g.filter((pl.col("first") <= t0 + 200) & (pl.col("last") >= t0 + 200)).height
        if alive0:
            pw.setdefault(w, []).append(min(1.0, alive1 / alive0))
    return _from_values(
        d,
        {w: float(np.mean(v)) for w, v in pw.items()},
        EvidenceLevel.OBSERVED_EVENT.value,
        "interventions + lifecycle",
    )


def _innovation(findings: Sequence[Finding]) -> Dimension:
    d = _finding_dimension("innovation", findings, {("assembly", "recurring_designs")})
    d.definition = (
        "fraction of worlds with recurring multi-part designs beyond the part-label shuffle null "
        "(per-world p < alpha); Clopper-Pearson CI over worlds"
    )
    return d


def dashboard(
    store: EventStore,
    findings: Sequence[Finding],
    weights: Mapping[str, float] | None = None,
    vocab: Vocabulary = DEFAULT_VOCAB,
) -> dict[str, Any]:
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    dims = [
        _survival(store, vocab),
        _reproduction(store, vocab),
        *(
            _finding_dimension(n, findings, set(FINDING_DIMENSIONS[n]))
            for n in (
                "communication_functionality",
                "social_organization",
                "economic_specialization",
                "technological_functionality",
            )
        ),
        _cultural_retention(findings),
        _resilience(store, vocab),
        _behavioral_diversity(store, vocab),
        _innovation(findings),
    ]
    avail = [d for d in dims if d.status == "available" and w.get(d.name, 0) > 0]
    composite: dict[str, Any] = {
        "label": DISCLAIMER,
        "weights": w,
        "coverage": len(avail) / len(dims),
        "missing": [d.name for d in dims if d.status != "available"],
        "value": None,
        "ci95": [None, None],
        "note": "weighted mean over available dimensions only; missing dimensions are excluded, "
        "not counted as zero; never used as a reward",
    }
    if avail:
        tot = sum(w[d.name] for d in avail)
        composite["value"] = float(sum(w[d.name] * d.value for d in avail) / tot)
        worlds = sorted(set().union(*[d.per_world.keys() for d in avail]))
        per_world = []
        for wid in worlds:
            parts = [(w[d.name], d.per_world[wid]) for d in avail if wid in d.per_world]
            if parts:
                per_world.append(sum(a * b for a, b in parts) / sum(a for a, _ in parts))
        _, lo, hi = S.mean_ci(per_world)
        composite["ci95"] = [lo, hi]
    return {
        "label": DISCLAIMER,
        "data_label": store.data_label().value,
        "dimensions": [d.to_dict() for d in dims],
        "composite": composite,
    }
