"""Pytrees for training state and recurrent trajectories."""

from __future__ import annotations

from typing import Any

import jax
from flax import struct

from contracts import AgentAction, Observation
from learning.config import TrainConfig


@struct.dataclass
class TrainingState:
    """Everything needed to resume learning (brief §18, learning part).

    params / opt_state carry a leading policy axis P. ``memory`` is the recurrent state
    per slot [W, A, H]; ``policy_id`` maps each slot to its policy; ``agent_id`` records
    which agent occupies each slot (-1 for empty). Counters are int32 (overflow at 2^31).
    """

    params: Any
    opt_state: Any
    memory: jax.Array
    policy_id: jax.Array
    agent_id: jax.Array
    update_step: jax.Array
    env_steps: jax.Array
    agent_steps: jax.Array
    nan_skips: jax.Array
    rng: jax.Array
    config: TrainConfig = struct.field(pytree_node=False)


@struct.dataclass
class Trajectory:
    """Time-major recurrent rollout [T, W, A, ...] plus the bootstrap tail.

    ``memory_in[t]`` is the recurrent state fed to the network at t *before* the reset
    flag ``reset[t]`` is applied, so re-running a chunk from ``memory_in[chunk_start]``
    with the stored resets reproduces the rollout exactly.
    """

    obs: Observation
    action: AgentAction
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    valid: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    reset: jax.Array
    memory_in: jax.Array
    bootstrap_value: jax.Array
    privileged: jax.Array
    policy_id: jax.Array
    last_value: jax.Array
    last_valid: jax.Array
    last_reset: jax.Array
