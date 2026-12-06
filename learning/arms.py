"""Experiment 2 channel arms: configuration plus loader, not forked code.

The six pre-registered arms (docs/learning/implementation_plan.md §3) differ only in fields of
:class:`learning.config.PPOConfig` and :class:`mocks.config.MockEnvConfig`:

======  ===================================  ==========================================
name    channel behaviour                    model
======  ===================================  ==========================================
no_comm          silent (nothing heard,        recurrent GRU-128, symbol head SILENT-only
                 nothing emitted)
random_messages  delivered symbols scrambled    recurrent GRU-128
                 to uniform draws
learned_ff       learned channel               feedforward core (no GRU)
learned_recurrent learned channel              recurrent GRU-128
oracle_messages  env writes the true patch     recurrent GRU-128
                 direction (privileged)
frozen_symbol_head learned channel, symbol    recurrent GRU-128, no gradient into the
                 head frozen at init           emitted_symbol head
======  ===================================  ==========================================

``oracle_messages`` is a PRIVILEGED UPPER REFERENCE baseline, never a learned result.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from learning.comm import ChannelMode
from learning.config import PPOConfig, RewardConfig, TrainConfig
from mocks.config import MockEnvConfig

ArmName = Literal[
    "no_comm",
    "random_messages",
    "learned_ff",
    "learned_recurrent",
    "oracle_messages",
    "frozen_symbol_head",
]


@dataclasses.dataclass(frozen=True)
class CommArm:
    name: str
    label: str
    recurrent: bool
    comm_mode: ChannelMode
    freeze_symbol_head: bool = False
    oracle_messages: bool = False
    privileged: bool = False
    description: str = ""


ARMS: dict[str, CommArm] = {
    "no_comm": CommArm(
        name="no_comm",
        label="(i) no communication",
        recurrent=True,
        comm_mode="silent",
        description="Channel removed in training and test; listeners hear nothing, "
        "the symbol head is masked to SILENT so nothing can be emitted.",
    ),
    "random_messages": CommArm(
        name="random_messages",
        label="(ii) random messages",
        recurrent=True,
        comm_mode="random",
        description="Scrambled-channel control: delivered symbols are uniform draws at the "
        "speakers' empirical emission rate; sender features are untouched.",
    ),
    "learned_ff": CommArm(
        name="learned_ff",
        label="(iii) learned, feedforward",
        recurrent=False,
        comm_mode="learned",
        description="Learned channel, feedforward core (no GRU).",
    ),
    "learned_recurrent": CommArm(
        name="learned_recurrent",
        label="(iv) learned, recurrent",
        recurrent=True,
        comm_mode="learned",
        description="Learned channel with GRU-128 memory; the primary arm.",
    ),
    "oracle_messages": CommArm(
        name="oracle_messages",
        label="(v) oracle messages (PRIVILEGED BASELINE)",
        recurrent=True,
        comm_mode="learned",
        oracle_messages=True,
        privileged=True,
        description="PRIVILEGED UPPER REFERENCE: the environment writes the true compass "
        "direction from each listener to the food patch into received_signals[0].",
    ),
    "frozen_symbol_head": CommArm(
        name="frozen_symbol_head",
        label="(vi) artifact control (frozen symbol head)",
        recurrent=True,
        comm_mode="learned",
        freeze_symbol_head=True,
        description="Learned channel, GRU-128, no gradient into the emitted_symbol head: "
        "speaker consistency can only be an architectural artifact.",
    ),
}

ARM_NAMES: tuple[str, ...] = tuple(ARMS)

#: Arms whose channel must be absent from the environment as well as the policy input.
NO_CHANNEL_ARMS = frozenset({"no_comm"})


def get_arm(name: str) -> CommArm:
    try:
        return ARMS[name]
    except KeyError:
        raise KeyError(f"unknown arm {name!r}; choose from {sorted(ARMS)}") from None


def env_config(name: str, cfg: MockEnvConfig) -> MockEnvConfig:
    """The environment side of an arm (speakers/oracle), leaving mock physics untouched."""
    if name not in ARMS:
        raise KeyError(f"unknown arm {name!r}")
    if name in NO_CHANNEL_ARMS:
        return dataclasses.replace(cfg, comm_enabled=False, oracle_messages=False)
    if ARMS[name].oracle_messages:
        return dataclasses.replace(cfg, comm_enabled=True, oracle_messages=True)
    return dataclasses.replace(cfg, comm_enabled=True, oracle_messages=False)


def train_config(
    name: str,
    *,
    num_worlds: int,
    num_slots: int,
    rollout_len: int = 128,
    seq_len: int = 32,
    num_epochs: int = 4,
    num_minibatches: int = 4,
    total_updates: int = 500,
    agent=None,
    reward: RewardConfig | None = None,
) -> TrainConfig:
    """Full training configuration for one arm; every other knob stays the brief's default."""
    from agents.config import AgentConfig

    arm = get_arm(name)
    base_agent = AgentConfig() if agent is None else agent
    return TrainConfig(
        agent=base_agent.replace(recurrent=arm.recurrent),
        ppo=PPOConfig(
            num_worlds=num_worlds,
            num_slots=num_slots,
            rollout_len=rollout_len,
            seq_len=seq_len,
            num_epochs=num_epochs,
            num_minibatches=num_minibatches,
            total_updates=total_updates,
            comm_mode=arm.comm_mode,
            freeze_symbol_head=arm.freeze_symbol_head,
            symbol_entropy_bonus=False,
        ),
        reward=RewardConfig() if reward is None else reward,
    )
