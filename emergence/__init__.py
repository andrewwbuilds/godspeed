"""GODSEED emergence analytics engine (Engineer 3).

Read-only analysis of logged simulation events. This package must never import from
``agents``, ``learning``, ``experiments`` or ``simulation`` and never writes to the event store:
its outputs cannot feed back into policies or rewards (see tests/emergence/test_boundary.py).
"""

from emergence.evidence import (
    DataLabel,
    EffectSize,
    EventRef,
    EvidenceError,
    EvidenceLevel,
    ExperimentResult,
    Finding,
    Outcome,
    Provenance,
    StatTest,
    Unit,
    benjamini_hochberg,
    promote,
)
from emergence.store import EventStore

__all__ = [
    "DataLabel",
    "EffectSize",
    "EventRef",
    "EventStore",
    "EvidenceError",
    "EvidenceLevel",
    "ExperimentResult",
    "Finding",
    "Outcome",
    "Provenance",
    "StatTest",
    "Unit",
    "benjamini_hochberg",
    "promote",
]
