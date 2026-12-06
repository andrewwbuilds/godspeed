"""Typed evidence records for every inferred emergence claim.

A :class:`Finding` is the only thing the analytics engine reports. It carries an explicit
evidence level, the statistics behind it, the null model it was tested against, the number of
independent units (worlds or runs, never agents), a data label and full provenance. The
constructor enforces the evidence ladder:

* ``observed_event``: a directly logged physical event; needs event references, no inference.
* ``statistical_pattern``: needs at least one :class:`StatTest` with a null model, a p-value or
  Bayes factor and ``n_units >= 1`` counted in worlds or runs.
* ``experimentally_validated``: additionally needs an attached :class:`ExperimentResult` from a
  controlled intervention (treatment vs randomized control, independent runs per arm). The only
  way to reach this level from a pattern is :func:`promote`.
* ``speculative``: an interpretation; allowed, but flagged and never counted as evidence.

Claim wording is policed: below ``experimentally_validated`` a claim may not use terms such as
"language", "alliance", "leader", "technology", "culture", "currency" or an unqualified
"protocol" (see :data:`RESTRICTED_TERMS`).
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA = "godspeed.emergence.finding/0.1.0"


class EvidenceLevel(enum.StrEnum):
    OBSERVED_EVENT = "observed_event"
    STATISTICAL_PATTERN = "statistical_pattern"
    EXPERIMENTALLY_VALIDATED = "experimentally_validated"
    SPECULATIVE = "speculative"


class DataLabel(enum.StrEnum):
    REAL = "REAL"
    SYNTHETIC = "SYNTHETIC"
    MOCK = "MOCK"
    UNLABELED = "UNLABELED"


class Outcome(enum.StrEnum):
    """Whether the tested pattern was detected. Negative results are reported, not dropped."""

    DETECTED = "detected"
    NOT_DETECTED = "not_detected"
    INCONCLUSIVE = "inconclusive"


class Unit(enum.StrEnum):
    """Independent experimental units. Agents are deliberately not a valid unit."""

    WORLD = "world"
    RUN = "run"


def combine_labels(labels: Sequence[DataLabel | str]) -> DataLabel:
    """Label of a result computed from several sources: anything non-REAL dominates REAL.

    Mixing SYNTHETIC with MOCK yields SYNTHETIC only if no MOCK is present; any MOCK yields MOCK;
    an UNLABELED source makes the result UNLABELED unless a SYNTHETIC/MOCK source is present.
    """
    s = {DataLabel(x) for x in labels}
    if not s:
        return DataLabel.UNLABELED
    for lab in (DataLabel.MOCK, DataLabel.SYNTHETIC, DataLabel.UNLABELED):
        if lab in s:
            return lab
    return DataLabel.REAL


RESTRICTED_TERMS: dict[str, str] = {
    r"\blanguages?\b": "language",
    r"\bwords?\b": "word",
    r"\bgrammar\b": "grammar",
    r"\balliances?\b": "alliance",
    r"\bfriend(?:s|ship|ships)?\b": "friendship",
    r"\bleaders?(?:ship)?\b": "leader",
    r"\btribes?\b": "tribe",
    r"\binstitutions?\b": "institution",
    r"\btechnolog(?:y|ies|ical)\b": "technology",
    r"\btools?\b": "tool",
    r"\binvent(?:ed|ion|ions|s)?\b": "invention",
    r"\bcultur(?:e|es|al)\b": "culture",
    r"\btraditions?\b": "tradition",
    r"\bcurrenc(?:y|ies)\b": "currency",
    r"\bmoney\b": "money",
    r"\btrade routes?\b": "trade route",
    r"\bmarkets?\b": "market",
    r"\bcivili[sz]ation\b": "civilization",
    r"(?<!candidate signaling )(?<!candidate signalling )\bprotocols?\b": "protocol",
}


class EvidenceError(ValueError):
    """A Finding violates the evidence model."""


def check_claim_wording(claim: str, level: EvidenceLevel) -> None:
    if level in (EvidenceLevel.EXPERIMENTALLY_VALIDATED, EvidenceLevel.SPECULATIVE):
        return
    low = claim.lower()
    for pattern, term in RESTRICTED_TERMS.items():
        if re.search(pattern, low):
            raise EvidenceError(
                f"claim uses restricted term {term!r} at evidence level {level.value}: {claim!r}"
            )


def _finite_or_none(x: float | None) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


@dataclasses.dataclass(frozen=True)
class EffectSize:
    name: str
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float = 0.95
    ci_method: str | None = None


@dataclasses.dataclass(frozen=True)
class StatTest:
    """One hypothesis test with its null model and independent-unit count."""

    test: str
    statistic_name: str
    statistic: float
    null_model: str
    n_units: int
    unit: Unit = Unit.WORLD
    p_value: float | None = None
    bayes_factor: float | None = None
    alpha: float = 0.05
    effect_size: EffectSize | None = None
    n_permutations: int | None = None
    alternative: str = "greater"
    correction: str | None = None
    p_adjusted: float | None = None
    per_unit_p: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit", Unit(self.unit))
        if self.n_units < 1:
            raise EvidenceError("n_units must be >= 1 independent worlds or runs")
        if self.p_value is None and self.bayes_factor is None:
            raise EvidenceError(f"{self.test}: needs a p_value or a bayes_factor")
        if self.p_value is not None and not (0.0 <= self.p_value <= 1.0):
            raise EvidenceError(f"{self.test}: p_value {self.p_value} outside [0, 1]")
        if not self.null_model:
            raise EvidenceError(f"{self.test}: null_model is required")
        if not 0 < self.alpha < 1:
            raise EvidenceError("alpha must be in (0, 1)")

    @property
    def p_for_decision(self) -> float | None:
        return self.p_adjusted if self.p_adjusted is not None else self.p_value

    @property
    def significant(self) -> bool:
        p = self.p_for_decision
        if p is not None:
            return p < self.alpha
        return self.bayes_factor is not None and self.bayes_factor >= 10.0


@dataclasses.dataclass(frozen=True)
class ExperimentResult:
    """Outcome of a controlled intervention executed by the simulation/learning side.

    ``treatment`` and ``control`` name the arms (e.g. ``"channel_removed"`` vs
    ``"randomized_control"``); ``n_treatment``/``n_control`` count independent runs per arm.
    """

    intervention: str
    control: str
    metric: str
    n_treatment: int
    n_control: int
    effect_size: EffectSize
    p_value: float
    test: str
    alpha: float = 0.05
    randomized: bool = True
    executed_by: str = "unspecified"
    experiment_id: str | None = None
    unit: Unit = Unit.RUN
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit", Unit(self.unit))
        if self.n_treatment < 2 or self.n_control < 2:
            raise EvidenceError("a controlled experiment needs >= 2 independent runs per arm")
        if not 0.0 <= self.p_value <= 1.0:
            raise EvidenceError("experiment p_value outside [0, 1]")

    @property
    def significant(self) -> bool:
        return self.randomized and self.p_value < self.alpha


@dataclasses.dataclass(frozen=True)
class EventRef:
    world_id: int
    tick: int
    event_type: str
    agent_id: int | None = None
    target_id: int | None = None


@dataclasses.dataclass(frozen=True)
class Provenance:
    world_ids: tuple[int, ...]
    tick_range: tuple[int, int] | None = None
    branch_id: str | None = None
    experiment_id: str | None = None
    run_ids: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()
    config_hash: str | None = None
    sim_version: str | None = None
    policy_version: str | None = None
    schema_version: str | None = None
    source: str | None = None
    analysis_version: str = SCHEMA


@dataclasses.dataclass(frozen=True)
class Finding:
    domain: str
    kind: str
    claim: str
    evidence_level: EvidenceLevel
    outcome: Outcome
    data_label: DataLabel
    provenance: Provenance
    tests: tuple[StatTest, ...] = ()
    experiment: ExperimentResult | None = None
    events: tuple[EventRef, ...] = ()
    metrics: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    validation_hooks: tuple[str, ...] = ()
    decision_rule: str = "all"

    def tests_pass(self, tests: Sequence[StatTest] | None = None) -> bool:
        ts = self.tests if tests is None else tests
        if not ts:
            return False
        sig = [t.significant for t in ts]
        return all(sig) if self.decision_rule == "all" else any(sig)

    def __post_init__(self) -> None:
        if self.decision_rule not in ("all", "any"):
            raise EvidenceError("decision_rule must be 'all' or 'any'")
        object.__setattr__(self, "evidence_level", EvidenceLevel(self.evidence_level))
        object.__setattr__(self, "outcome", Outcome(self.outcome))
        object.__setattr__(self, "data_label", DataLabel(self.data_label))
        object.__setattr__(self, "tests", tuple(self.tests))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        object.__setattr__(self, "validation_hooks", tuple(self.validation_hooks))
        lvl = self.evidence_level
        check_claim_wording(self.claim, lvl)
        if lvl is EvidenceLevel.OBSERVED_EVENT:
            if not self.events:
                raise EvidenceError("observed_event findings need at least one EventRef")
            if self.tests or self.experiment:
                raise EvidenceError("observed_event findings carry no inferential statistics")
        if lvl in (EvidenceLevel.STATISTICAL_PATTERN, EvidenceLevel.EXPERIMENTALLY_VALIDATED):
            if not self.tests:
                raise EvidenceError(f"{lvl.value} findings need at least one StatTest")
        if lvl is EvidenceLevel.EXPERIMENTALLY_VALIDATED:
            if self.experiment is None:
                raise EvidenceError(
                    "experimentally_validated requires an attached controlled ExperimentResult"
                )
            if not self.experiment.randomized:
                raise EvidenceError("experimentally_validated requires a randomized control arm")
            if self.outcome is Outcome.DETECTED and not self.experiment.significant:
                raise EvidenceError("experiment did not reject its null; cannot be validated")
        if self.outcome is Outcome.DETECTED and lvl is EvidenceLevel.STATISTICAL_PATTERN:
            if not self.tests_pass():
                raise EvidenceError(
                    f"a detected statistical_pattern needs its tests to pass ({self.decision_rule})"
                )

    @property
    def id(self) -> str:
        key = json.dumps(
            {
                "domain": self.domain,
                "kind": self.kind,
                "prov": dataclasses.asdict(self.provenance),
                "label": self.data_label.value,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = _jsonable(dataclasses.asdict(self))
        d["id"] = self.id
        d["schema"] = SCHEMA
        d["is_evidence"] = self.evidence_level is not EvidenceLevel.SPECULATIVE
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Finding:
        def eff(x):
            return None if x is None else EffectSize(**x)

        tests = tuple(
            StatTest(
                **{
                    **t,
                    "effect_size": eff(t.get("effect_size")),
                    "per_unit_p": tuple(t.get("per_unit_p", ())),
                }
            )
            for t in d.get("tests", ())
        )
        exp = d.get("experiment")
        if exp is not None:
            exp = ExperimentResult(**{**exp, "effect_size": EffectSize(**exp["effect_size"])})
        prov = dict(d["provenance"])
        for k in ("world_ids", "run_ids", "seeds"):
            prov[k] = tuple(prov.get(k, ()))
        if prov.get("tick_range") is not None:
            prov["tick_range"] = tuple(prov["tick_range"])
        return cls(
            domain=d["domain"],
            kind=d["kind"],
            claim=d["claim"],
            evidence_level=d["evidence_level"],
            outcome=d["outcome"],
            data_label=d["data_label"],
            provenance=Provenance(**prov),
            tests=tests,
            experiment=exp,
            events=tuple(EventRef(**e) for e in d.get("events", ())),
            metrics=d.get("metrics", {}),
            limitations=tuple(d.get("limitations", ())),
            validation_hooks=tuple(d.get("validation_hooks", ())),
            decision_rule=d.get("decision_rule", "all"),
        )


def _jsonable(x: Any) -> Any:
    if isinstance(x, enum.Enum):
        return x.value
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, float):
        return _finite_or_none(x)
    if hasattr(x, "item") and callable(x.item):  # numpy scalar
        return _jsonable(x.item())
    return x


def promote(finding: Finding, experiment: ExperimentResult, claim: str | None = None) -> Finding:
    """Attach a controlled experiment to a detected statistical pattern.

    Returns an ``experimentally_validated`` finding when the experiment rejects its null, and
    otherwise the original pattern with the (negative) experiment recorded in ``metrics``.
    """
    if finding.evidence_level is not EvidenceLevel.STATISTICAL_PATTERN:
        raise EvidenceError("only statistical_pattern findings can be promoted")
    if finding.outcome is not Outcome.DETECTED:
        raise EvidenceError("only detected patterns can be promoted")
    if not experiment.significant:
        return dataclasses.replace(
            finding,
            metrics={
                **finding.metrics,
                "failed_validation": _jsonable(dataclasses.asdict(experiment)),
            },
            limitations=finding.limitations
            + (f"controlled experiment {experiment.intervention!r} did not reject its null",),
        )
    return dataclasses.replace(
        finding,
        evidence_level=EvidenceLevel.EXPERIMENTALLY_VALIDATED,
        experiment=experiment,
        claim=claim or finding.claim,
    )


def benjamini_hochberg(findings: Sequence[Finding]) -> list[Finding]:
    """Adjust every p-value across a batch of findings (BH FDR) and re-derive outcomes."""
    flat: list[tuple[int, int, float]] = []
    for i, f in enumerate(findings):
        for j, t in enumerate(f.tests):
            if t.p_value is not None:
                flat.append((i, j, t.p_value))
    m = len(flat)
    if m == 0:
        return list(findings)
    order = sorted(range(m), key=lambda k: flat[k][2])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        k = order[rank - 1]
        running = min(running, flat[k][2] * m / rank)
        adj[k] = min(1.0, running)
    new_tests: dict[tuple[int, int], float] = {(i, j): adj[k] for k, (i, j, _) in enumerate(flat)}
    out = []
    for i, f in enumerate(findings):
        tests = tuple(
            dataclasses.replace(t, p_adjusted=new_tests[(i, j)], correction=f"BH(m={m})")
            if (i, j) in new_tests
            else t
            for j, t in enumerate(f.tests)
        )
        outcome = f.outcome
        if f.evidence_level is EvidenceLevel.STATISTICAL_PATTERN and outcome is Outcome.DETECTED:
            if not f.tests_pass(tests):
                outcome = Outcome.NOT_DETECTED
        out.append(dataclasses.replace(f, tests=tests, outcome=outcome))
    return out
