"""Adapter protocols that isolate orchestration from the simulation and the policies.

The orchestrator (server/session.py) owns the tick loop, scheduling, streaming, storage and
checkpoint orchestration. It never reaches into simulation or learning internals: everything
goes through ``SimulationAdapter`` (authoritative world state, Engineer 1) and
``PolicyAdapter`` (neural policies, Engineer 2). Each owner serializes its own state.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

DataLabel = Literal["REAL", "SYNTHETIC"]


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    """One intervention parameter. ``kind`` is ``number``, ``integer`` or ``enum``."""

    kind: Literal["number", "integer", "enum"]
    description: str
    required: bool = True
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str | int, ...] = ()
    default: Any = None


@dataclasses.dataclass(frozen=True)
class InterventionSpec:
    """An intervention the simulation explicitly supports. Only declared ones are exposed."""

    intervention_type: str
    description: str
    region: Literal["required", "optional", "none"] = "optional"
    parameters: Mapping[str, ParamSpec] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class SimCapabilities:
    adapter: str
    sim_version: str
    mock: bool
    data_label: DataLabel
    observation_format: str
    interventions: tuple[InterventionSpec, ...] = ()
    supports_checkpoint: bool = True
    terrain_legend: Mapping[int, str] = dataclasses.field(default_factory=dict)
    resource_channels: tuple[str, ...] = ()
    agent_visual_fields: tuple[str, ...] = ()
    event_types: tuple[str, ...] = ()
    notes: str = ""

    def intervention(self, intervention_type: str) -> InterventionSpec | None:
        for spec in self.interventions:
            if spec.intervention_type == intervention_type:
                return spec
        return None


@dataclasses.dataclass
class EventBatch:
    """Columnar SimulationEvent rows for one or more ticks (contract column names)."""

    tick: np.ndarray
    event_type: list[str]
    agent_id: np.ndarray  # int64, -1 = null
    target_id: np.ndarray  # int64, -1 = null
    row: np.ndarray  # float32, nan = no location
    col: np.ndarray
    payload: list[str]

    def __len__(self) -> int:
        return len(self.event_type)

    @staticmethod
    def empty() -> EventBatch:
        return EventBatch(
            tick=np.zeros(0, np.int64),
            event_type=[],
            agent_id=np.zeros(0, np.int64),
            target_id=np.zeros(0, np.int64),
            row=np.zeros(0, np.float32),
            col=np.zeros(0, np.float32),
            payload=[],
        )

    @staticmethod
    def build(
        tick: int,
        event_type: str | Sequence[str],
        agent_id: Any = None,
        target_id: Any = None,
        row: Any = None,
        col: Any = None,
        payload: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
        n: int | None = None,
    ) -> EventBatch:
        """Vectorised constructor: scalars broadcast to ``n`` rows."""
        if n is None:
            for v in (agent_id, target_id, row, col):
                if v is not None and np.ndim(v) > 0:
                    n = len(v)
                    break
            else:
                n = 1
        types = [event_type] * n if isinstance(event_type, str) else list(event_type)

        def col_of(v, dtype, fill):
            if v is None:
                return np.full(n, fill, dtype)
            return np.broadcast_to(np.asarray(v, dtype), (n,)).copy()

        if payload is None:
            payloads = ["{}"] * n
        elif isinstance(payload, Mapping):
            payloads = [encode_payload(payload)] * n
        else:
            payloads = [encode_payload(p) for p in payload]
        return EventBatch(
            tick=np.full(n, tick, np.int64),
            event_type=types,
            agent_id=col_of(agent_id, np.int64, -1),
            target_id=col_of(target_id, np.int64, -1),
            row=col_of(row, np.float32, np.nan),
            col=col_of(col, np.float32, np.nan),
            payload=payloads,
        )

    @staticmethod
    def concat(batches: Sequence[EventBatch]) -> EventBatch:
        batches = [b for b in batches if len(b)]
        if not batches:
            return EventBatch.empty()
        if len(batches) == 1:
            return batches[0]
        return EventBatch(
            tick=np.concatenate([b.tick for b in batches]),
            event_type=[t for b in batches for t in b.event_type],
            agent_id=np.concatenate([b.agent_id for b in batches]),
            target_id=np.concatenate([b.target_id for b in batches]),
            row=np.concatenate([b.row for b in batches]),
            col=np.concatenate([b.col for b in batches]),
            payload=[p for b in batches for p in b.payload],
        )

    def select(self, mask: np.ndarray) -> EventBatch:
        idx = np.flatnonzero(mask)
        return EventBatch(
            tick=self.tick[idx],
            event_type=[self.event_type[i] for i in idx],
            agent_id=self.agent_id[idx],
            target_id=self.target_id[idx],
            row=self.row[idx],
            col=self.col[idx],
            payload=[self.payload[i] for i in idx],
        )


@dataclasses.dataclass
class BirthBatch:
    """Columnar BirthEvent rows (contract column names). ``-1`` encodes null ids."""

    tick: np.ndarray
    parent_id: np.ndarray
    offspring_id: np.ndarray
    parent_genome_id: np.ndarray
    offspring_slot: np.ndarray

    def __len__(self) -> int:
        return len(self.offspring_id)

    @staticmethod
    def empty() -> BirthBatch:
        z = np.zeros(0, np.int64)
        return BirthBatch(z, z, z, z, np.zeros(0, np.int32))

    @staticmethod
    def concat(batches: Sequence[BirthBatch]) -> BirthBatch:
        batches = [b for b in batches if len(b)]
        if not batches:
            return BirthBatch.empty()
        return BirthBatch(
            *[np.concatenate([getattr(b, f.name) for b in batches]) for f in
              dataclasses.fields(BirthBatch)]
        )


@dataclasses.dataclass
class RenderState:
    """Render view of the world at one tick. Never authoritative, never a checkpoint.

    ``resources`` is quantised to uint8 (0..255) per channel so that small continuous changes
    do not force full retransmission; the authoritative values live in the simulation.
    """

    tick: int
    terrain: np.ndarray  # uint8 [H, W]
    resources: np.ndarray  # uint8 [R, H, W]
    agent_ids: np.ndarray  # int64 [N], sorted ascending
    agent_pos: np.ndarray  # float32 [N, 2] (row, col)
    agent_visual: np.ndarray  # float32 [N, F]
    objects: np.ndarray  # float32 [K, Fo]
    resource_scale: np.ndarray | None = None  # float32 [R]: authoritative ~= quantised * scale

    @property
    def population(self) -> int:
        return int(len(self.agent_ids))


@dataclasses.dataclass
class TickResult:
    tick: int
    events: EventBatch
    births: BirthBatch


@dataclasses.dataclass(frozen=True)
class AppliedIntervention:
    """What the simulation actually did, recorded as an event for replay."""

    summary: Mapping[str, Any]
    events: EventBatch | None = None


@dataclasses.dataclass(frozen=True)
class StatePart:
    """One owner's contribution to a checkpoint (files inside its own sub-directory)."""

    owner: str
    version: str
    files: Mapping[str, str]  # relative path -> sha256
    rng: Mapping[str, Any] | None = None
    extra: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@runtime_checkable
class SimulationAdapter(Protocol):
    """Authoritative simulation boundary (Engineer 1 owns the real implementation).

    All methods are called from the world's worker thread only, never from the asyncio loop.
    ``tick`` counts completed steps. Interventions are applied by the orchestrator through
    ``apply_intervention`` at a tick boundary, before the step that leaves that tick.
    """

    def capabilities(self) -> SimCapabilities: ...

    def reset(self, seed: int) -> None: ...

    @property
    def tick(self) -> int: ...

    def observe(self) -> Any: ...

    def step(self, actions: Any) -> TickResult: ...

    def render_state(self) -> RenderState: ...

    def agent_info(self, agent_id: int) -> dict[str, Any] | None: ...

    def apply_intervention(
        self, intervention_type: str, region: tuple[int, int, int, int] | None,
        parameters: Mapping[str, Any],
    ) -> AppliedIntervention: ...

    def save_state(self, directory: Path) -> StatePart: ...

    def load_state(self, directory: Path, part: StatePart) -> None: ...


@dataclasses.dataclass(frozen=True)
class PolicyInfo:
    policy_id: str
    kind: Literal["baseline_random", "baseline_heuristic", "trained"]
    version: str
    observation_format: str
    supports_learning: bool
    is_baseline: bool
    notes: str = ""
    checkpoint_ref: str = ""
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@runtime_checkable
class PolicyAdapter(Protocol):
    """Policy boundary (Engineer 2's learning API). Frozen inference by default.

    ``act`` receives whatever ``SimulationAdapter.observe`` returned plus the agent ids that
    observation covers, and returns the actions ``SimulationAdapter.step`` consumes.
    Recurrent memory, parameters and optimizer state stay inside the adapter.
    """

    def info(self) -> PolicyInfo: ...

    def reset(self, seed: int) -> None: ...

    def act(self, observation: Any) -> Any: ...

    def set_learning(self, enabled: bool) -> None: ...

    def save_state(self, directory: Path) -> StatePart: ...

    def load_state(self, directory: Path, part: StatePart) -> None: ...


def encode_payload(payload: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(payload or {}), sort_keys=True, default=_json_default)


def _json_default(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(f"not JSON serialisable: {type(v).__name__}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_files(directory: Path) -> dict[str, str]:
    return {
        str(p.relative_to(directory)): sha256_file(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
