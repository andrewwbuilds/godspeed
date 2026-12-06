"""Training configuration. Defaults follow brief §7 and are hypotheses to sweep."""

from __future__ import annotations

import dataclasses
import json
from typing import Literal

from agents.config import AgentConfig

SharingMode = Literal["shared", "family", "independent"]
CommAblation = Literal["none", "zero", "shuffle", "remove"]
CommMode = Literal["learned", "random", "silent"]


@dataclasses.dataclass(frozen=True)
class RewardConfig:
    kind: Literal["survival", "alive_only", "potential_shaped", "homeostatic"] = "survival"
    survival_utility: float = 0.01
    energy_scale: float = 1.0
    energy_clip: float = 0.1
    death_penalty: float = 1.0
    homeostatic_setpoint: float = 0.8


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    """``num_slots`` must equal the environment's slot count A."""

    num_worlds: int = 16
    num_slots: int = 8
    rollout_len: int = 128
    seq_len: int = 32
    num_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    lr_schedule: Literal["constant", "linear"] = "constant"
    total_updates: int = 1000
    adam_eps: float = 1e-5
    clip_value: bool = True
    normalize_advantages: bool = True
    sharing: SharingMode = "shared"
    num_policies: int = 1
    comm_ablation: CommAblation = "none"
    comm_mode: CommMode = "learned"
    freeze_symbol_head: bool = False
    symbol_entropy_bonus: bool = True

    def __post_init__(self) -> None:
        if self.rollout_len % self.seq_len:
            raise ValueError("rollout_len must be a multiple of seq_len")
        if self.sharing == "shared" and self.num_policies != 1:
            raise ValueError("shared mode uses exactly one policy")
        if self.sharing == "independent" and self.num_policies != self.num_slots:
            raise ValueError(
                "independent mode uses one policy per slot (num_policies == num_slots)"
            )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    agent: AgentConfig = AgentConfig()
    ppo: PPOConfig = PPOConfig()
    reward: RewardConfig = RewardConfig()

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        return cls(
            agent=AgentConfig.from_dict(d.get("agent", {})),
            ppo=PPOConfig(**d.get("ppo", {})),
            reward=RewardConfig(**d.get("reward", {})),
        )

    def replace(self, **kwargs) -> TrainConfig:
        return dataclasses.replace(self, **kwargs)

    @classmethod
    def from_yaml(cls, path: str) -> TrainConfig:
        import yaml

        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})
