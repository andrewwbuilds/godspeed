"""Static configuration of the modular recurrent actor-critic.

Observation and action sizes mirror CONTRACT_V0 (contracts/). Network widths are
hypotheses to benchmark, not fixed choices.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from contracts import NO_MESSAGE, NUM_SYMBOLS, SILENT, ContractConfig

__all__ = ["NO_MESSAGE", "NUM_SYMBOLS", "SILENT", "AgentConfig", "SMALL"]

ACTION_HEADS = ("action_type", "target_id", "direction", "parameter", "emitted_symbol")
CONDITIONAL_HEADS = ("target_id", "direction", "parameter")


@dataclasses.dataclass(frozen=True)
class AgentConfig:
    grid_size: int = 11
    grid_channels: int = 8
    bio_dim: int = 8
    inventory_dim: int = 8
    max_agents: int = 8
    agent_features: int = 16
    max_objects: int = 16
    object_features: int = 16
    max_signals: int = 8
    signal_features: int = 4

    num_action_types: int = 8
    num_directions: int = 9
    num_parameters: int = 4
    num_symbol_tokens: int = NUM_SYMBOLS + 1

    conv_channels: tuple[int, ...] = (16, 32, 32)
    conv_strides: tuple[int, ...] = (1, 2, 2)
    spatial_dim: int = 128
    bio_dim_hidden: int = 64
    entity_encoder: Literal["attention", "deepsets"] = "attention"
    entity_dim: int = 64
    entity_heads: int = 4
    comm_embed_dim: int = 16
    comm_dim: int = 32
    fusion_dim: int = 256
    hidden_size: int = 128
    recurrent: bool = True
    action_embed_dim: int = 16
    head_dim: int = 128
    critic: Literal["decentralized", "centralized"] = "decentralized"
    privileged_dim: int = 17

    @property
    def num_targets(self) -> int:
        return self.max_agents + self.max_objects + 1

    @property
    def no_target(self) -> int:
        return self.max_agents + self.max_objects

    def head_sizes(self) -> dict[str, int]:
        return {
            "action_type": self.num_action_types,
            "target_id": self.num_targets,
            "direction": self.num_directions,
            "parameter": self.num_parameters,
            "emitted_symbol": self.num_symbol_tokens,
        }

    def replace(self, **kwargs) -> AgentConfig:
        return dataclasses.replace(self, **kwargs)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_contract(cls, contract: ContractConfig, **overrides) -> AgentConfig:
        return cls(
            grid_size=contract.grid_size,
            grid_channels=contract.grid_channels,
            bio_dim=contract.bio_dim,
            inventory_dim=contract.inventory_dim,
            max_agents=contract.max_nearby_agents,
            agent_features=contract.agent_feature_dim,
            max_objects=contract.max_nearby_objects,
            object_features=contract.object_feature_dim,
            max_signals=contract.max_received_signals,
            signal_features=contract.signal_feature_dim,
            num_action_types=contract.num_action_types,
            num_directions=contract.num_directions,
            num_parameters=contract.num_parameters,
            num_symbol_tokens=contract.num_emitted_symbols,
            privileged_dim=contract.bio_dim + contract.inventory_dim + 1,
            **overrides,
        )

    def contract(self) -> ContractConfig:
        return ContractConfig(
            grid_size=self.grid_size,
            grid_channels=self.grid_channels,
            bio_dim=self.bio_dim,
            inventory_dim=self.inventory_dim,
            max_nearby_agents=self.max_agents,
            agent_feature_dim=self.agent_features,
            max_nearby_objects=self.max_objects,
            object_feature_dim=self.object_features,
            max_received_signals=self.max_signals,
            signal_feature_dim=self.signal_features,
            num_parameters=self.num_parameters,
        )

    @classmethod
    def from_dict(cls, d: dict) -> AgentConfig:
        d = dict(d)
        for k in ("conv_channels", "conv_strides"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


SMALL = AgentConfig(
    conv_channels=(8, 16, 16),
    spatial_dim=64,
    bio_dim_hidden=32,
    entity_dim=32,
    entity_heads=2,
    comm_dim=16,
    fusion_dim=128,
    hidden_size=64,
    head_dim=64,
)
