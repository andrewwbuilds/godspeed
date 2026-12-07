"""Learning engine API (brief §14).

    policy_state = initialize_policy(config, rng)
    actions, next_memory, policy_outputs = act(policy_state, observations, memory, rng)
    training_state, metrics = update(training_state, trajectories, rng)
    offspring = inherit(parent_genome, parent_policy, inheritance_config, rng)
    checkpoint = save_training_state(training_state, directory)
    training_state = restore_training_state(checkpoint)

Observations and memory are batched [W worlds, A slots, ...]. The policy state *is* the
TrainingState; ``freeze`` drops the optimizer for frozen-policy inference. Engineer 3 can
orchestrate sessions through these functions without touching network internals.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from contracts import AgentAction, Observation
from learning import checkpoint as _ckpt
from learning.comm import apply_channel, apply_comm_ablation, comm_gate
from learning.config import TrainConfig
from learning.policy import apply_policies, init_single, init_stacked
from learning.ppo import make_optimizer, ppo_update
from learning.types import TrainingState, Trajectory

__all__ = [
    "FrozenPolicy",
    "OnlineLearner",
    "act",
    "assign_policy",
    "default_policy_ids",
    "freeze",
    "inherit",
    "initialize_policy",
    "install_policy_params",
    "load_trajectories",
    "reinitialize_policies",
    "reset_memory",
    "restore_training_state",
    "save_trajectories",
    "save_training_state",
    "train_offline",
    "update",
]


def default_policy_ids(config: TrainConfig) -> jax.Array:
    ppo = config.ppo
    slots = jnp.arange(ppo.num_slots, dtype=jnp.int32)
    if ppo.sharing == "shared":
        ids = jnp.zeros_like(slots)
    else:
        ids = slots % ppo.num_policies
    return jnp.broadcast_to(ids, (ppo.num_worlds, ppo.num_slots))


@functools.partial(jax.jit, static_argnums=0)
def initialize_policy(config: TrainConfig, rng: jax.Array) -> TrainingState:
    """Fresh randomly initialized policies (no pretrained weights) and optimizer state."""
    ppo = config.ppo
    k_params, k_state = jax.random.split(rng)
    params = init_stacked(config.agent, k_params, ppo.num_policies)
    opt_state = jax.vmap(make_optimizer(ppo).init)(params)
    w, a = ppo.num_worlds, ppo.num_slots
    zero = jnp.zeros((), jnp.int32)
    return TrainingState(
        params=params,
        opt_state=opt_state,
        memory=jnp.zeros((w, a, config.agent.hidden_size), jnp.float32),
        policy_id=default_policy_ids(config),
        agent_id=jnp.full((w, a), -1, jnp.int32),
        update_step=zero,
        env_steps=zero,
        agent_steps=zero,
        nan_skips=zero,
        rng=k_state,
        config=config,
    )


@struct.dataclass
class FrozenPolicy:
    """Parameters and assignments only; ``update`` is not defined for it."""

    params: Any
    policy_id: jax.Array
    config: TrainConfig = struct.field(pytree_node=False)


def freeze(state: TrainingState) -> FrozenPolicy:
    return FrozenPolicy(params=state.params, policy_id=state.policy_id, config=state.config)


@functools.partial(jax.jit, static_argnames=("deterministic", "comm_ablation"))
def act(
    policy_state: TrainingState | FrozenPolicy,
    observations: Observation,
    memory: jax.Array,
    rng: jax.Array,
    reset: jax.Array | None = None,
    privileged: jax.Array | None = None,
    deterministic: bool = False,
    comm_ablation: str | None = None,
):
    """One decision for every slot. ``reset`` (default: none) zeroes the memory of slots
    whose occupant is new (born) before acting; dead slots should be ignored by callers.

    Returns (actions: AgentAction, next_memory, PolicyOutput with log_prob/entropy/value).
    """
    cfg = policy_state.config
    mode = comm_ablation or cfg.ppo.comm_ablation
    k_comm, k_act = jax.random.split(rng)
    obs = apply_channel(observations, cfg.ppo.comm_mode, k_comm)
    obs = apply_comm_ablation(obs, mode, k_comm)
    if reset is None:
        reset = jnp.zeros(memory.shape[:-1], bool)
    if cfg.agent.critic == "centralized" and privileged is None:
        privileged = jnp.zeros((*memory.shape[:-1], cfg.agent.privileged_dim), jnp.float32)
    next_memory, out = apply_policies(
        cfg.agent,
        cfg.ppo.sharing,
        policy_state.params,
        obs,
        memory,
        reset,
        policy_state.policy_id,
        k_act,
        comm_gate=comm_gate(mode, cfg.ppo.comm_mode),
        privileged=privileged if cfg.agent.critic == "centralized" else None,
        deterministic=deterministic,
    )
    return out.action, next_memory, out


@jax.jit
def update(training_state: TrainingState, trajectories: Trajectory, rng: jax.Array):
    """One PPO update (epochs x minibatches) on a recurrent trajectory batch."""
    return ppo_update(training_state, trajectories, rng)


def reset_memory(memory: jax.Array, mask: jax.Array, init: jax.Array | None = None) -> jax.Array:
    """Reset recurrent state where ``mask`` [W, A] is set, to zeros or to ``init``
    (e.g. an inherited initial state broadcastable to memory)."""
    fill = jnp.zeros_like(memory) if init is None else jnp.broadcast_to(init, memory.shape)
    return jnp.where(mask[..., None], fill, memory)


def assign_policy(state: TrainingState, slot_mask: jax.Array, policy_id: jax.Array | int):
    """Point the masked slots [W, A] at ``policy_id`` (family mode)."""
    if state.config.ppo.sharing == "independent":
        raise ValueError("independent mode binds policy i to slot i; reinitialize instead")
    pid = jnp.broadcast_to(jnp.asarray(policy_id, jnp.int32), state.policy_id.shape)
    return state.replace(policy_id=jnp.where(slot_mask, pid, state.policy_id))


def reinitialize_policies(state: TrainingState, policy_mask: jax.Array, rng: jax.Array):
    """Independent agent init: fresh random parameters and optimizer state for every
    policy index where ``policy_mask`` [P] is set; other policies are untouched."""
    cfg = state.config
    fresh = init_stacked(cfg.agent, rng, cfg.ppo.num_policies)
    fresh_opt = jax.vmap(make_optimizer(cfg.ppo).init)(fresh)

    def sel(new, old):
        m = policy_mask.reshape((-1,) + (1,) * (old.ndim - 1))
        return jnp.where(m, new, old)

    return state.replace(
        params=jax.tree.map(sel, fresh, state.params),
        opt_state=jax.tree.map(sel, fresh_opt, state.opt_state),
    )


def install_policy_params(state: TrainingState, policy_index: int, params: Any, reset_opt=True):
    """Write externally produced parameters (e.g. ``inherit`` offspring) into one policy
    index; optionally reset that policy's optimizer state."""
    new_params = jax.tree.map(lambda s, p: s.at[policy_index].set(p), state.params, params)
    opt_state = state.opt_state
    if reset_opt:
        fresh = make_optimizer(state.config.ppo).init(params)
        opt_state = jax.tree.map(lambda s, f: s.at[policy_index].set(f), opt_state, fresh)
    return state.replace(params=new_params, opt_state=opt_state)


def single_policy_params(config: TrainConfig, rng: jax.Array) -> Any:
    """Unstacked parameters of one freshly initialized policy (for inheritance code)."""
    return init_single(config.agent, rng)


def inherit(parent_genome, parent_policy, inheritance_config, rng, **kwargs):
    """Call site only: the implementation lives in learning.evolution (evolution thread).
    Install the result with ``install_policy_params(state, idx, offspring.params)`` and
    ``reset_memory(memory, slot_mask, offspring.carry)``."""
    from learning.evolution import inherit as _inherit

    return _inherit(parent_genome, parent_policy, inheritance_config, rng, **kwargs)


def save_training_state(training_state: TrainingState, directory: str) -> str:
    return _ckpt.save(training_state, directory)


def restore_training_state(checkpoint: str) -> TrainingState:
    return _ckpt.restore(checkpoint)


def train_offline(
    training_state: TrainingState, trajectories: list[Trajectory] | Trajectory, rng, passes=1
):
    """Run PPO updates on stored trajectories. PPO is on-policy: stored ``log_prob`` is the
    behaviour policy, and the clip objective only tolerates small policy drift, so this is
    meant for replaying recent on-policy batches (e.g. recorded by a remote session)."""
    batches = [trajectories] if isinstance(trajectories, Trajectory) else list(trajectories)
    metrics = None
    for _ in range(passes):
        for traj in batches:
            rng, k = jax.random.split(rng)
            training_state, metrics = update(training_state, traj, k)
    return training_state, metrics


def save_trajectories(traj: Trajectory, path: str) -> str:
    leaves, _ = jax.tree.flatten(traj)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez_compressed(path, *[np.asarray(x) for x in leaves])
    return path


def load_trajectories(path: str, like: Trajectory) -> Trajectory:
    """Load into the structure of ``like`` (any Trajectory with the same layout)."""
    _, treedef = jax.tree.flatten(like)
    with np.load(path) as f:
        leaves = [jnp.asarray(f[f"arr_{i}"]) for i in range(len(f.files))]
    return jax.tree.unflatten(treedef, leaves)


class OnlineLearner:
    """Online learning hook for an externally driven world loop (e.g. Engineer 3's session).

    Per tick: ``actions = learner.act(obs, info)``, step the simulation, then
    ``learner.observe(next_obs, next_info, final_obs)`` (``final_obs`` from an
    auto-resetting step). Every ``rollout_len`` ticks one PPO update runs
    with a bootstrap from the latest observation and its metrics are returned. One Python
    call per tick for all worlds and slots (never per agent). ``learning_enabled=False``
    keeps collecting nothing and acts with the current (frozen) parameters.
    """

    def __init__(self, state: TrainingState, rng: jax.Array, learning_enabled: bool = True):
        from learning.rollout import RolloutCollector

        self.state = state
        self.rng = rng
        self.learning_enabled = learning_enabled
        self.collector = RolloutCollector(state.config)

    def act(self, obs: Observation, info) -> AgentAction:
        self.rng, k = jax.random.split(self.rng)
        actions, self.state = self.collector.act(self.state, obs, info, k)
        return actions

    def observe(self, next_obs: Observation, next_info, final_obs=None) -> dict | None:
        self.rng, k_obs, k_fin, k_upd = jax.random.split(self.rng, 4)
        self.state = self.collector.observe(self.state, next_obs, next_info, k_obs, final_obs)
        if not self.learning_enabled:
            self.collector.records.clear()
            return None
        if self.collector.full():
            traj = self.collector.finish(self.state, k_fin)
            self.state, metrics = update(self.state, traj, k_upd)
            return metrics
        return None
