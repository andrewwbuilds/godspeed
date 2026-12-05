"""GODSEED learning-side contracts, schema 0.1.0.

PROPOSAL from Engineer 2 (Neural Intelligence & Emergent Learning), awaiting review by
Engineer 1 (World Simulation) and Engineer 3 (Engine, Visualization & Analytics).
See contracts/README.md and contracts/CHANGELOG.md.
"""

from contracts.config import (
    DEFAULT_CONFIG,
    DIRECTION_DELTAS,
    DIRECTION_NONE,
    NO_MESSAGE,
    NO_TARGET,
    NUM_ACTION_TYPES,
    NUM_DIRECTIONS,
    NUM_SYMBOLS,
    SCHEMA_VERSION,
    SILENT,
    ActionType,
    ContractConfig,
    Direction,
)
from contracts.types import (
    ActionMask,
    AgentAction,
    Observation,
    StepInfo,
    action_spec,
    empty_step_info,
    noop_action,
    observation_spec,
    sentinel_action_mask,
    step_info_spec,
    zeros_observation,
)
from contracts.validation import (
    ContractError,
    action_is_valid,
    check_action,
    check_action_mask,
    check_observation,
    check_step_info,
)

__all__ = [
    "DEFAULT_CONFIG",
    "DIRECTION_DELTAS",
    "DIRECTION_NONE",
    "NO_MESSAGE",
    "NO_TARGET",
    "NUM_ACTION_TYPES",
    "NUM_DIRECTIONS",
    "NUM_SYMBOLS",
    "SCHEMA_VERSION",
    "SILENT",
    "ActionMask",
    "ActionType",
    "AgentAction",
    "ContractConfig",
    "ContractError",
    "Direction",
    "Observation",
    "StepInfo",
    "action_is_valid",
    "action_spec",
    "check_action",
    "check_action_mask",
    "check_observation",
    "check_step_info",
    "empty_step_info",
    "noop_action",
    "observation_spec",
    "sentinel_action_mask",
    "step_info_spec",
    "zeros_observation",
]
