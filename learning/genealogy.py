"""Agent-id genealogy for the KIN REWARD (INDUCTIVE BIAS).

The learning side cannot see lineage ids: ``contracts.Observation`` carries neither an agent id
nor a lineage id, and ``contracts.StepInfo`` carries ``agent_id`` but no parent. The mock
gridworld does track ``parent_id`` in its own state, so :func:`advance_roots` is driven from
that field by :func:`learning.rollout.collect_rollout` — one mock-specific read, documented
here and in the rollout. Nothing about it reaches a policy's observation.

A *root* is the ``agent_id`` of the founder an agent descends from; a founder roots at itself.
The table is ``[num_worlds, capacity]`` int32 indexed by agent id (ids are unique within a world
and restart at every episode, so ``capacity = num_slots * (max_steps + 1)`` is safe).
"""

from __future__ import annotations

import jax.numpy as jnp


def empty_roots(num_worlds: int, capacity: int) -> jnp.ndarray:
    return jnp.zeros((num_worlds, capacity), jnp.int32)


def advance_roots(roots, parent_id, agent_id, episode_end):
    """Write each living agent's lineage root after a step.

    ``parent_id`` and ``agent_id`` are the post-step occupant fields [W, A]; ``episode_end``
    marks worlds that auto-reset on this tick (their ids restart, so their table is cleared
    before the new agents are written).
    """
    num_worlds, capacity = roots.shape
    base = jnp.where(episode_end[:, None], 0, roots)
    wi = jnp.broadcast_to(jnp.arange(num_worlds, dtype=jnp.int32)[:, None], agent_id.shape)
    idx = jnp.clip(agent_id, 0, capacity - 1)
    inherited = base[wi, jnp.clip(parent_id, 0, capacity - 1)]
    root = jnp.where(parent_id >= 0, inherited, agent_id)
    keep = agent_id >= 0
    return base.at[wi, idx].set(jnp.where(keep, root, base[wi, idx]))


def kin_of_slots(roots, agent_id):
    """[..., A] lineage root of the occupant of each slot (-1 for empty slots).

    ``agent_id`` may be ``[A]`` (one world) or ``[W, A]`` (roots then ``[1, capacity]`` or
    ``[W, capacity]``).
    """
    capacity = roots.shape[-1]
    idx = jnp.clip(agent_id, 0, capacity - 1)
    if idx.ndim == roots.ndim - 1:
        idx = idx[None]
    picked = jnp.take_along_axis(roots, idx, axis=-1)
    if picked.ndim == agent_id.ndim + 1:
        picked = picked[0]
    return jnp.where(agent_id >= 0, picked, -1)
