"""The emergence detection pipeline (brief §13).

    raw events (contracts Parquet, read-only)
      -> feature extraction (Polars)            emergence.features + per-domain extractors
      -> statistical / structural analysis      emergence.stats, domain modules
      -> candidate detection                    DETECTORS of each domain module
      -> multiple-comparison control            Benjamini-Hochberg across all tests of the run
      -> validation hooks                       intervention specs for detected candidates
      -> findings                               JSON-serializable Finding dicts

The pipeline has no write path and no import path to agents, learning or rewards.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from typing import Any

from emergence import interventions as I
from emergence.evidence import Finding, Outcome, benjamini_hochberg
from emergence.store import EventStore
from emergence.vocab import DEFAULT_VOCAB, Vocabulary

DOMAIN_MODULES = (
    "emergence.communication",
    "emergence.social",
    "emergence.economic",
    "emergence.technology",
    "emergence.culture",
    "emergence.genealogy",
)

_HOOK_SPECS = {
    "channel_removal": I.InterventionKind.CHANNEL_REMOVAL,
    "symbol_shuffle": I.InterventionKind.SYMBOL_SHUFFLE,
    "symbol_substitution": I.InterventionKind.SYMBOL_SUBSTITUTION,
    "delayed_delivery": I.InterventionKind.DELAYED_DELIVERY,
    "founder_removal": I.InterventionKind.FOUNDER_REMOVAL,
    "naive_agent_introduction": I.InterventionKind.NAIVE_AGENT_INTRODUCTION,
    "assembly_removal": I.InterventionKind.ASSEMBLY_REMOVAL,
    "partner_removal": I.InterventionKind.PARTNER_REMOVAL,
}


@dataclass
class PipelineResult:
    findings: list[Finding]
    validation_requests: list[dict[str, Any]] = field(default_factory=list)
    stage_seconds: dict[str, float] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    data_label: str = "UNLABELED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_label": self.data_label,
            "findings": [f.to_dict() for f in self.findings],
            "validation_requests": self.validation_requests,
            "stage_seconds": self.stage_seconds,
            "skipped": self.skipped,
            "multiple_comparisons": "Benjamini-Hochberg over every p-value in this run",
        }


def detectors(modules=DOMAIN_MODULES):
    out = []
    for name in modules:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        found = getattr(mod, "DETECTORS", ())
        out.extend(found.values() if isinstance(found, dict) else found)
    return out


def run(
    store: EventStore,
    *,
    vocab: Vocabulary = DEFAULT_VOCAB,
    alpha: float = 0.05,
    n_perm: int = 199,
    seed: int = 0,
    modules=DOMAIN_MODULES,
) -> PipelineResult:
    t0 = time.perf_counter()
    label = store.data_label().value
    stages = {"load": time.perf_counter() - t0}
    found: list[Finding] = []
    skipped: dict[str, str] = {}
    t1 = time.perf_counter()
    for det in detectors(modules):
        name = f"{det.__module__}.{det.__name__}"
        try:
            f = det(store, vocab=vocab, alpha=alpha, n_perm=n_perm, seed=seed)
        except Exception as e:  # one failing analysis must not hide the others
            skipped[name] = f"error: {type(e).__name__}: {e}"
            continue
        if f is None:
            skipped[name] = "unavailable: required events absent"
        elif isinstance(f, list | tuple):
            found.extend(f)
        else:
            found.append(f)
    stages["detect"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    found = benjamini_hochberg(found)
    stages["multiple_comparisons"] = time.perf_counter() - t2
    requests = []
    for f in found:
        if f.outcome is not Outcome.DETECTED:
            continue
        for hook in f.validation_hooks:
            kind = _HOOK_SPECS.get(hook)
            if kind is None:
                continue
            spec = I.InterventionSpec(
                kind, metric="to be chosen by experiment owner", finding_id=f.id, seed=seed
            )
            requests.append({"finding_id": f.id, "finding_kind": f.kind, **spec.to_dict()})
    stages["total"] = time.perf_counter() - t0
    return PipelineResult(found, requests, stages, skipped, label)
