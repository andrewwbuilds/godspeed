"""HEURISTIC BASELINE (privileged information). NOT a learned policy.

Reads the true food map from the mock-env state (``EnvState.food``), including food that is
hidden from the agent's observation, computes a multi-source BFS distance field to the nearest
food over walkable cells (8-connected, matching MOVE), and greedily walks down it. On a food
cell it CONSUMEs. It never communicates (always SILENT) and ignores other agents. With
probability ``epsilon`` it takes a uniform-random valid action instead (breaks ties/deadlocks).

This exists only as a labelled upper reference for food collection. It hardcodes a survival
strategy, so by the project's science rules it must never be used in, or to shape, learned
agents.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from agents.baselines.random_policy import random_policy
from contracts.config import DIRECTION_DELTAS, DIRECTION_NONE, SILENT, ActionType
from contracts.types import AgentAction, Observation
from mocks.config import MockEnvConfig
from mocks.gridworld import EnvState

HEURISTIC_BASELINE = True
_DELTAS = jnp.array(DIRECTION_DELTAS[:8], jnp.int32)
_INF = 1e6


def _distance_field(food: jax.Array, walls: jax.Array) -> jax.Array:
    H, W = food.shape
    dist = jnp.where(food > 0, 0.0, _INF)

    def relax(_, d):
        p = jnp.pad(d, 1, constant_values=_INF)
        nb = jnp.stack(
            [p[1 + dr : 1 + dr + H, 1 + dc : 1 + dc + W] for dr, dc in DIRECTION_DELTAS[:8]]
        )
        return jnp.where(walls, _INF, jnp.minimum(d, nb.min(0) + 1.0))

    return jax.lax.fori_loop(0, H + W, relax, dist)


def _single_world(key, obs: Observation, state: EnvState, cfg: MockEnvConfig) -> AgentAction:
    H, W = cfg.height, cfg.width
    A = cfg.num_slots
    no_target = cfg.contract.no_target
    dist = _distance_field(state.food, state.walls)
    m = obs.action_mask
    move_ok = m.direction[:, ActionType.MOVE, :8] & m.action_type[:, ActionType.MOVE, None]
    nxt = state.pos[:, None, :] + _DELTAS[None]
    nxt = jnp.clip(nxt, 0, jnp.array([H - 1, W - 1]))
    nd = jnp.where(move_ok, dist[nxt[..., 0], nxt[..., 1]], _INF + 1)
    best = jnp.argmin(nd, axis=-1).astype(jnp.int32)
    here = dist[state.pos[:, 0], state.pos[:, 1]]
    on_food = (here == 0) & m.action_type[:, ActionType.CONSUME]
    can_move = jnp.min(nd, -1) < here
    at = jnp.where(
        on_food, ActionType.CONSUME, jnp.where(can_move, ActionType.MOVE, ActionType.NOOP)
    )
    greedy = AgentAction(
        action_type=at.astype(jnp.int32),
        target_id=jnp.full(A, no_target, jnp.int32),
        direction=jnp.where(at == ActionType.MOVE, best, DIRECTION_NONE).astype(jnp.int32),
        parameter=jnp.zeros(A, jnp.int32),
        emitted_symbol=jnp.full(A, SILENT, jnp.int32),
    )
    return greedy, random_policy(key, obs)


def heuristic_policy(
    key: jax.Array,
    obs: Observation,
    state: EnvState,
    cfg: MockEnvConfig,
    epsilon: float = 0.05,
) -> AgentAction:
    """HEURISTIC BASELINE. ``obs``/``state`` batched over worlds: ``[W, A, ...]``."""
    W_ = state.tick.shape[0]
    k_rand, k_eps = jax.random.split(key)
    greedy, rand = jax.vmap(lambda k, o, s: _single_world(k, o, s, cfg))(
        jax.random.split(k_rand, W_), obs, state
    )
    explore = jax.random.uniform(k_eps, greedy.action_type.shape) < epsilon
    return jax.tree.map(lambda r, g: jnp.where(explore, r, g), rand, greedy)
