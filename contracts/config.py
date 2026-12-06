"""Shape/dtype constants for the learning-side contract (CONTRACT_V0, schema 0.1.0).

PROPOSAL from Engineer 2, awaiting review by Engineers 1 and 3.
"""

from __future__ import annotations

import dataclasses
import enum

SCHEMA_VERSION = "0.2.0"

NUM_SYMBOLS = 16
NO_MESSAGE = 16
SILENT = 16
NUM_DIRECTIONS = 9
DIRECTION_NONE = 8
NUM_ACTION_TYPES = 12


class ActionType(enum.IntEnum):
    NOOP = 0
    MOVE = 1
    CONSUME = 2
    PICKUP = 3
    DROP = 4
    GIVE = 5
    ATTACK = 6
    MANIPULATE = 7
    # 0.2.0 (proposed by Engineer 1): primitives from the simulation spec, appended so
    # existing codes are unchanged.
    REST = 8
    REPRODUCE = 9
    WRITE = 10
    READ = 11


class Direction(enum.IntEnum):
    """Compass directions on a (row, col) grid; row grows southwards, col grows eastwards."""

    N = 0
    NE = 1
    E = 2
    SE = 3
    S = 4
    SW = 5
    W = 6
    NW = 7
    NONE = 8


DIRECTION_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (0, 0),
)


@dataclasses.dataclass(frozen=True)
class ContractConfig:
    """All contract sizes in one place. Defaults are CONTRACT_V0 defaults."""

    grid_size: int = 11
    grid_channels: int = 8
    bio_dim: int = 8
    inventory_dim: int = 8
    max_nearby_agents: int = 8
    agent_feature_dim: int = 16
    max_nearby_objects: int = 16
    object_feature_dim: int = 16
    max_received_signals: int = 8
    signal_feature_dim: int = 4
    num_symbols: int = NUM_SYMBOLS
    num_action_types: int = NUM_ACTION_TYPES
    num_directions: int = NUM_DIRECTIONS
    num_parameters: int = 4

    def __post_init__(self) -> None:
        if self.grid_size % 2 != 1:
            raise ValueError("grid_size must be odd so the agent sits at the centre cell")
        if self.num_symbols != NUM_SYMBOLS:
            raise ValueError("v0 fixes num_symbols=16 (sentinels NO_MESSAGE/SILENT = 16)")
        if self.num_action_types != NUM_ACTION_TYPES or self.num_directions != NUM_DIRECTIONS:
            raise ValueError("v0 fixes 12 action types and 9 directions")

    @property
    def view_radius(self) -> int:
        return self.grid_size // 2

    @property
    def num_targets(self) -> int:
        return self.max_nearby_agents + self.max_nearby_objects + 1

    @property
    def no_target(self) -> int:
        return self.max_nearby_agents + self.max_nearby_objects

    @property
    def num_emitted_symbols(self) -> int:
        return self.num_symbols + 1

    @property
    def no_message(self) -> int:
        return NO_MESSAGE

    @property
    def silent(self) -> int:
        return SILENT

    def target_is_agent(self, target_id: int) -> bool:
        return 0 <= target_id < self.max_nearby_agents

    def target_is_object(self, target_id: int) -> bool:
        return self.max_nearby_agents <= target_id < self.no_target

    def head_sizes(self) -> dict[str, int]:
        return {
            "action_type": self.num_action_types,
            "target_id": self.num_targets,
            "direction": self.num_directions,
            "parameter": self.num_parameters,
            "emitted_symbol": self.num_emitted_symbols,
        }


DEFAULT_CONFIG = ContractConfig()
NO_TARGET = DEFAULT_CONFIG.no_target
