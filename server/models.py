"""Pydantic v2 API models (request bodies are strict: unknown fields are rejected)."""

from __future__ import annotations

import enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ScalarParam = float | int | str | bool


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunState(enum.StrEnum):
    created = "created"
    initializing = "initializing"
    running = "running"
    paused = "paused"
    stepping = "stepping"
    checkpointing = "checkpointing"
    restoring = "restoring"
    error = "error"


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class TelemetryConfig(Strict):
    movement: Literal["off", "sampled", "aggregated", "full"] = "aggregated"
    movement_every: int = Field(10, ge=1, le=100_000)
    snapshot_every: int = Field(0, ge=0, le=10_000_000, description="0 disables stored snapshots")
    flush_rows: int = Field(50_000, ge=1, le=10_000_000)


class WorldCreate(Strict):
    name: str | None = Field(None, max_length=200)
    adapter: Literal["fixture", "mock_jax", "engine1"] = "fixture"
    task: str | None = Field(
        None, pattern=r"^[a-z_]{1,64}$",
        description="mock_jax only: Engineer 2 mock task preset (default food_collection)",
    )
    policy: str = Field("random", pattern=r"^(random|heuristic|checkpoint:[\w./:-]{1,200})$")
    policy_mode: Literal["frozen", "continued_learning"] = "frozen"
    height: int = Field(64, ge=8, le=1024)
    width: int = Field(64, ge=8, le=1024)
    population: int = Field(64, ge=1, le=65_536)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    tick_rate_hz: float | None = Field(
        10.0, gt=0, le=10_000, description="Target ticks per second; null = as fast as possible"
    )
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    experiment_id: str | None = Field(None, max_length=100)
    initialize: bool = Field(False, description="Run initialization immediately after create")


class InterventionRequest(Strict):
    intervention_type: str = Field(..., min_length=1, max_length=100)
    region: tuple[int, int, int, int] | None = Field(
        None, description="(row0, col0, row1, col1), half-open; null = whole world"
    )
    parameters: dict[str, ScalarParam] = Field(default_factory=dict)
    scheduled_tick: int | None = Field(
        None, ge=0, description="Tick boundary to apply at; null = next tick boundary"
    )


class InterventionRecord(BaseModel):
    intervention_id: str
    world_id: int
    branch_id: str
    intervention_type: str
    region: tuple[int, int, int, int] | None
    parameters: dict[str, ScalarParam]
    requested_tick: int | None
    applied_tick: int | None = None
    status: Literal["pending", "applied", "failed"]
    submitted_at: float
    result: dict[str, Any] | None = None
    mock: bool
    data_label: str


class StepRequest(Strict):
    ticks: int = Field(1, ge=1, le=100_000)


class SpeedRequest(Strict):
    tick_rate_hz: float | None = Field(..., gt=0, le=10_000)


class CheckpointRequest(Strict):
    label: str | None = Field(None, max_length=200)


class RestoreRequest(Strict):
    checkpoint_id: str = Field(..., min_length=1, max_length=100)
    branch_name: str | None = Field(None, max_length=200)


class ForkRequest(Strict):
    checkpoint_id: str = Field(..., min_length=1, max_length=100)
    name: str | None = Field(None, max_length=200)
    branch_name: str | None = Field(None, max_length=200)
    policy_mode: Literal["frozen", "continued_learning"] | None = None
    tick_rate_hz: float | None = Field(None, gt=0, le=10_000)
    interventions: list[InterventionRequest] = Field(default_factory=list, max_length=100)


class ParamSpecOut(BaseModel):
    kind: str
    description: str
    required: bool
    minimum: float | None = None
    maximum: float | None = None
    choices: list[str | int] = Field(default_factory=list)
    default: Any = None


class InterventionSpecOut(BaseModel):
    intervention_type: str
    description: str
    region: str
    parameters: dict[str, ParamSpecOut]


class PolicyOut(BaseModel):
    policy_id: str
    kind: str
    version: str
    is_baseline: bool
    supports_learning: bool
    learning_enabled: bool
    notes: str
    checkpoint_ref: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CapabilitiesOut(BaseModel):
    adapter: str
    sim_version: str
    mock: bool
    data_label: str
    observation_format: str
    policy: PolicyOut | None = None
    supports_checkpoint: bool
    interventions: list[InterventionSpecOut]
    terrain_legend: dict[str, str]
    resource_channels: list[str]
    agent_visual_fields: list[str]
    event_types: list[str]
    notes: str


class WorldStats(BaseModel):
    ticks_total: int
    ticks_per_second: float
    last_tick_ms: float
    stream_clients: int
    stream_seq: int
    stream_messages: int
    stream_bytes: int
    dropped_messages: int
    keyframes_sent: int
    pending_interventions: int
    events_stored: int


class WorldInfo(BaseModel):
    world_id: int
    name: str | None
    branch_id: str
    state: RunState
    tick: int
    tick_rate_hz: float | None
    population: int | None
    adapter: str
    policy: str
    policy_mode: str
    seed: int
    config_hash: str
    experiment_id: str | None
    mock: bool
    data_label: str
    sim_version: str | None
    created_at: float
    error: str | None
    parent_checkpoint_id: str | None
    policy_info: PolicyOut | None = None
    stats: WorldStats


class WorldConfigOut(BaseModel):
    world_id: int
    config: WorldCreate
    config_hash: str
    capabilities: CapabilitiesOut | None
    policy: PolicyOut | None
    mock: bool
    data_label: str


class CheckpointInfo(BaseModel):
    checkpoint_id: str
    world_id: int
    branch_id: str
    tick: int
    label: str | None
    created_at: float
    size_bytes: int
    policy_mode: str
    mock: bool
    data_label: str
    manifest: dict[str, Any]


class BranchInfo(BaseModel):
    branch_id: str
    world_id: int
    name: str | None
    parent_branch_id: str | None
    parent_checkpoint_id: str | None
    fork_tick: int
    created_at: float
    experiment_id: str | None
    seed: int
    config_hash: str
    policy_mode: str
    checkpoints: list[str]
    interventions: list[dict[str, Any]]
    children: list[str]
    live: bool
    parent_deleted: bool = False
    mock: bool
    data_label: str


class DeletedResponse(BaseModel):
    deleted: str
    orphaned_children: list[str] = Field(default_factory=list)


class EventRow(BaseModel):
    world_id: int
    branch_id: str
    tick: int
    event_type: str
    agent_id: int | None
    target_id: int | None
    location: list[float] | None
    payload: dict[str, Any]
    data_label: str
    mock: bool


class EventsPage(BaseModel):
    world_id: int
    segments: list[dict[str, Any]]
    total: int
    limit: int
    offset: int
    rows: list[EventRow]
    mock: bool
    data_label: str


class HistoryPage(BaseModel):
    world_id: int
    table: str
    total: int
    rows: list[dict[str, Any]]
    segments: list[dict[str, Any]]
    mock: bool
    data_label: str


class AgentResponse(BaseModel):
    world_id: int
    branch_id: str
    tick: int
    agent: dict[str, Any]
    recent_events: list[dict[str, Any]]
    mock: bool
    data_label: str
    note: str = "Observable state only; no neural parameters or training internals."


class AnalyticsResponse(BaseModel):
    world_id: int
    branch_id: str
    kind: str
    status: Literal["ok", "unavailable", "error"]
    reason: str | None = None
    result: dict[str, Any] | None = None
    mock: bool
    data_label: str


class ArmSpec(Strict):
    name: str = Field(..., min_length=1, max_length=100)
    overrides: dict[str, ScalarParam] = Field(
        default_factory=dict,
        description="Overrides of WorldCreate scalar fields (height, width, population, policy, "
        "tick_rate_hz, policy_mode)",
    )
    interventions: list[InterventionRequest] = Field(default_factory=list, max_length=100)

    @field_validator("overrides")
    @classmethod
    def _allowed(cls, v: dict[str, ScalarParam]) -> dict[str, ScalarParam]:
        allowed = {"height", "width", "population", "policy", "tick_rate_hz", "policy_mode",
                   "adapter", "task"}
        bad = set(v) - allowed
        if bad:
            raise ValueError(f"unsupported override keys: {sorted(bad)}")
        return v


class ExperimentCreate(Strict):
    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = Field(None, max_length=5000)
    base: WorldCreate = Field(default_factory=WorldCreate)
    arms: list[ArmSpec] = Field(..., min_length=1, max_length=20)
    seeds: list[int] = Field(..., min_length=1, max_length=100)
    initialize: bool = False


class ExperimentArm(BaseModel):
    name: str
    overrides: dict[str, ScalarParam]
    interventions: list[InterventionRequest]
    world_ids: list[int]


class ExperimentInfo(BaseModel):
    experiment_id: str
    name: str
    description: str | None
    created_at: float
    seeds: list[int]
    arms: list[ExperimentArm]
    unit_of_analysis: str = "world (independent run); never individual agents"
    mock: bool
    data_label: str


class CheckpointStatus(BaseModel):
    path: str
    description: str
    present: bool


class AdapterStatus(BaseModel):
    available: bool
    mock: bool
    reason: str
    checkpoints: dict[str, CheckpointStatus] | None = None


class AdaptersResponse(BaseModel):
    adapters: dict[str, AdapterStatus]
    capabilities: dict[str, CapabilitiesOut]


class HealthResponse(BaseModel):
    status: str
    schema_version: str
    stream_schema_version: str
    worlds: int


# Stream message models (documentation + TS codegen; the hub encodes plain dicts).


class PackedArray(BaseModel):
    dtype: str
    shape: list[int]
    b64: str


class GridDelta(BaseModel):
    full: PackedArray | None = None
    cells: PackedArray | None = None
    values: PackedArray | None = None


class StreamAgents(BaseModel):
    ids: PackedArray
    pos: PackedArray
    visual: PackedArray


class StreamAgentsDelta(BaseModel):
    upsert: StreamAgents
    removed: PackedArray


class SnapshotPayload(BaseModel):
    status: dict[str, Any]
    population: int
    terrain: PackedArray
    resources: PackedArray
    agents: StreamAgents
    objects: PackedArray


class DeltaPayload(BaseModel):
    population: int
    agents: StreamAgentsDelta
    terrain: GridDelta | None
    resources: GridDelta | None


class StreamEventColumns(BaseModel):
    tick: list[int]
    event_type: list[str]
    agent_id: list[int | None]
    target_id: list[int | None]
    row: list[float | None]
    col: list[float | None]
    payload: list[str]


class StreamBirthColumns(BaseModel):
    tick: list[int]
    parent_id: list[int | None]
    offspring_id: list[int]
    offspring_slot: list[int]


class EventsPayload(BaseModel):
    events: StreamEventColumns
    births: StreamBirthColumns


class StatusPayload(BaseModel):
    status: dict[str, Any]


class StreamEnvelope(BaseModel):
    schema_version: str
    world_id: int
    branch_id: str
    seq: int
    tick: int
    server_time: float
    kind: Literal["snapshot", "delta", "events", "status"]
    mock: bool
    data_label: str
    payload: SnapshotPayload | DeltaPayload | EventsPayload | StatusPayload


class StreamClientMessage(BaseModel):
    type: Literal["resync", "ping"]
