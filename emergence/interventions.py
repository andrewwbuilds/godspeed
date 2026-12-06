"""Validation hooks: specifications for controlled experiments and their evaluation.

The analytics engine never runs agents. It *specifies* the controlled interventions that could
promote a statistical pattern (channel removal, symbol shuffle, substitution, delayed delivery,
randomized control, founder removal, assembly removal ...), hands them to an executor owned by
the simulation/learning side (Engineers 1 and 2), and evaluates the per-run outcomes they return.
Only :func:`validate` -> :func:`emergence.evidence.promote` can raise a finding to
``experimentally_validated``.
"""

from __future__ import annotations

import enum
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from emergence import stats as S
from emergence.evidence import ExperimentResult, Finding, Unit, promote


class InterventionKind(enum.StrEnum):
    CHANNEL_REMOVAL = "channel_removal"
    SYMBOL_SHUFFLE = "symbol_shuffle"
    SYMBOL_SUBSTITUTION = "symbol_substitution"
    DELAYED_DELIVERY = "delayed_delivery"
    RANDOMIZED_CONTROL = "randomized_control"
    FOUNDER_REMOVAL = "founder_removal"
    NAIVE_AGENT_INTRODUCTION = "naive_agent_introduction"
    ASSEMBLY_REMOVAL = "assembly_removal"
    PARTNER_REMOVAL = "partner_removal"


@dataclass(frozen=True)
class InterventionSpec:
    """A request for a controlled experiment. Executed elsewhere; never by emergence/."""

    kind: InterventionKind
    metric: str
    finding_id: str | None = None
    control: InterventionKind = InterventionKind.RANDOMIZED_CONTROL
    n_runs_per_arm: int = 10
    alternative: str = "less"  # expected direction of treatment - control
    params: dict[str, Any] = field(default_factory=dict)
    region: tuple[int, int, int, int] | None = None
    scheduled_tick: int = 0
    seed: int = 0

    def to_world_intervention_rows(self, world_id: int) -> list[dict[str, Any]]:
        """Rows shaped like the WorldIntervention contract (``intervention_type`` vocabulary is
        owned by Engineers 1 and 3; these names are proposals prefixed ``analytics.``)."""
        rows = []
        for arm, kind in (("treatment", self.kind), ("control", self.control)):
            rows.append(
                {
                    "world_id": int(world_id),
                    "scheduled_tick": int(self.scheduled_tick),
                    "intervention_type": f"analytics.{kind.value}",
                    "region": list(self.region) if self.region else None,
                    "parameters": json.dumps(
                        {
                            "arm": arm,
                            "metric": self.metric,
                            "finding_id": self.finding_id or "",
                            "seed": self.seed,
                            **self.params,
                        },
                        sort_keys=True,
                    ),
                }
            )
        return rows

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["control"] = self.control.value
        return d


class InterventionExecutor(Protocol):
    """Implemented by the simulation/learning side. Returns one outcome per independent run."""

    def run(self, spec: InterventionSpec, arm: str) -> Sequence[float]: ...


def evaluate(
    spec: InterventionSpec,
    treatment: Sequence[float],
    control: Sequence[float],
    executed_by: str,
    alpha: float = 0.05,
    n_perm: int = 9999,
    experiment_id: str | None = None,
) -> ExperimentResult:
    """Two-arm comparison over independent runs: permutation test on the difference of means and
    Hedges' g with a normal-approximation CI."""
    p = S.two_sample_permutation(
        treatment, control, n_perm=n_perm, seed=spec.seed, alternative=spec.alternative
    )
    return ExperimentResult(
        intervention=spec.kind.value,
        control=spec.control.value,
        metric=spec.metric,
        n_treatment=len(treatment),
        n_control=len(control),
        effect_size=S.hedges_g(treatment, control),
        p_value=p,
        test=f"two-sample permutation on mean difference ({spec.alternative}), runs as units",
        alpha=alpha,
        randomized=True,
        executed_by=executed_by,
        experiment_id=experiment_id,
        unit=Unit.RUN,
    )


def validate(
    finding: Finding,
    spec: InterventionSpec,
    executor: InterventionExecutor,
    executed_by: str,
    alpha: float = 0.05,
) -> Finding:
    """Run both arms through ``executor`` and promote ``finding`` only if the treatment differs
    from the randomized control in the expected direction."""
    t = list(executor.run(spec, "treatment"))
    c = list(executor.run(spec, "control"))
    res = evaluate(spec, t, c, executed_by=executed_by, alpha=alpha)
    claim = None
    if finding.kind == "candidate_signaling_protocol":
        claim = (
            f"signaling protocol validated by {spec.kind.value} vs {spec.control.value}: "
            f"receiver {spec.metric} depends on the channel"
        )
    return promote(finding, res, claim=claim)


def communication_specs(
    finding: Finding, metric: str = "receiver_success", n_runs: int = 10, seed: int = 0
) -> list[InterventionSpec]:
    """The standard causal battery for a candidate signaling protocol."""
    base = dict(metric=metric, finding_id=finding.id, n_runs_per_arm=n_runs, seed=seed)
    return [
        InterventionSpec(InterventionKind.CHANNEL_REMOVAL, **base),
        InterventionSpec(InterventionKind.SYMBOL_SHUFFLE, **base),
        InterventionSpec(InterventionKind.SYMBOL_SUBSTITUTION, **base),
        InterventionSpec(InterventionKind.DELAYED_DELIVERY, params={"delay_ticks": 5}, **base),
    ]
