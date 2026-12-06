"""Development policy fixtures: valid actions through the shared contract.

These are **development baselines for testing the physics**. They are not
emergent intelligence and must never be presented as such. Both operate only
on the agent's ``Observation`` (no privileged state).

* ``random_policy``: uniform over masked-valid action types, then over valid
  directions, parameters and targets given that type. Emits random symbols
  with probability 0.1.
* ``heuristic_policy``: a scripted forager that drinks or grazes when needy,
  walks toward visible vegetation, reproduces when physiologically ready, and
  otherwise wanders. It is a labelled baseline for ecology and population
  tests only.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from simulation import spec
from simulation.types import AgentAction, Observation

AT = spec.ActionType
D = spec.Direction
SC = spec.SpatialChannel


def _sample_masked(key, mask):
    logits = jnp.where(mask, 0.0, -1e9)
    return jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)


def random_policy(obs: Observation, rng: jax.Array) -> AgentAction:
    m = obs.action_mask
    a = m.action_type.shape[0]
    k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
    atype = _sample_masked(k1, m.action_type)
    rows = jnp.arange(a)
    dmask = m.direction[rows, atype]
    pmask = m.parameter[rows, atype]
    direction = _sample_masked(k2, dmask | ~dmask.any(-1, keepdims=True))
    param = _sample_masked(k3, pmask | ~pmask.any(-1, keepdims=True))
    tmask = m.target
    target = jnp.where(tmask.any(-1), _sample_masked(k4, tmask | ~tmask.any(-1, keepdims=True)),
                       spec.INVALID_ID)
    speak = jax.random.bernoulli(k5, 0.1, (a,))
    sym = jnp.where(speak, jax.random.randint(k6, (a,), 0, spec.NUM_SYMBOLS), spec.NO_SYMBOL)
    return AgentAction(atype, target.astype(jnp.int32), direction, param, sym.astype(jnp.int32))


def heuristic_policy(obs: Observation, rng: jax.Array) -> AgentAction:
    """Scripted forager (development baseline only)."""
    m = obs.action_mask
    bio = obs.biological_state
    a = bio.shape[0]
    grid = obs.spatial_grid
    v = grid.shape[1]
    c = v // 2
    k1, k2 = jax.random.split(rng)
    energy = bio[:, spec.BioFeature.ENERGY]
    hydration = bio[:, spec.BioFeature.HYDRATION]
    ready = bio[:, spec.BioFeature.REPRODUCTION_READY] > 0

    # Neighbour cells in Direction order HERE, FORWARD, RIGHT, BACK, LEFT.
    cells = jnp.array([[c, c], [c - 1, c], [c, c + 1], [c + 1, c], [c, c - 1]])
    nb = grid[:, cells[:, 0], cells[:, 1], :]  # [A, 5, C]
    water = (nb[..., SC.TERRAIN_DEEP_WATER] + nb[..., SC.TERRAIN_SHALLOW_WATER]) > 0
    food = (nb[..., SC.VEGETATION] + nb[..., SC.GROUND_FOOD]) > 0.05

    # Direction of the richest visible vegetation (by quadrant in the window).
    veg = grid[..., SC.VEGETATION] + grid[..., SC.GROUND_FOOD]
    fwd = veg[:, :c, :].sum((1, 2))
    back = veg[:, c + 1:, :].sum((1, 2))
    right = veg[:, :, c + 1:].sum((1, 2))
    left = veg[:, :, :c].sum((1, 2))
    wet = grid[..., SC.TERRAIN_SHALLOW_WATER] + grid[..., SC.TERRAIN_DEEP_WATER]
    wfwd = wet[:, :c, :].sum((1, 2))
    wback = wet[:, c + 1:, :].sum((1, 2))
    wright = wet[:, :, c + 1:].sum((1, 2))
    wleft = wet[:, :, :c].sum((1, 2))
    thirsty = hydration < energy
    score = jnp.where(thirsty[:, None],
                      jnp.stack([wfwd, wright, wback, wleft], -1),
                      jnp.stack([fwd, right, back, left], -1))
    score = score + 0.01 * jax.random.uniform(k1, score.shape)
    move_ok = m.direction[:, AT.MOVE, 1:]
    best_dir = (jnp.argmax(jnp.where(move_ok, score, -jnp.inf), -1) + 1).astype(jnp.int32)
    can_move = move_ok.any(-1)

    drink_dir = jnp.argmax(water, -1).astype(jnp.int32)
    graze_dir = jnp.argmax(food, -1).astype(jnp.int32)
    want_drink = (hydration < 0.6) & water.any(-1)
    want_eat = (energy < 0.8) & food.any(-1)

    atype = jnp.full((a,), AT.TURN, jnp.int32)
    direction = jnp.full((a,), D.RIGHT, jnp.int32)
    param = jnp.zeros((a,), jnp.int32)
    atype = jnp.where(can_move, AT.MOVE, atype)
    direction = jnp.where(can_move, best_dir, direction)
    atype = jnp.where(want_eat, AT.CONSUME, atype)
    direction = jnp.where(want_eat, graze_dir, direction)
    param = jnp.where(want_eat, 2, param)
    atype = jnp.where(want_drink, AT.CONSUME, atype)
    direction = jnp.where(want_drink, drink_dir, direction)
    param = jnp.where(want_drink, 3, param)
    repro = ready & m.action_type[:, AT.REPRODUCE]
    atype = jnp.where(repro, AT.REPRODUCE, atype)
    direction = jnp.where(repro, D.HERE, direction)
    del k2
    return AgentAction(
        atype, jnp.full((a,), spec.INVALID_ID, jnp.int32), direction, param,
        jnp.full((a,), spec.NO_SYMBOL, jnp.int32),
    )


def noop_actions(num_agents: int) -> AgentAction:
    z = jnp.zeros((num_agents,), jnp.int32)
    return AgentAction(z, z - 1, z, z, z + spec.NO_SYMBOL)


def make_actions(num_agents: int, **fields) -> AgentAction:
    """Build an AgentAction batch from per-field overrides (scalars or arrays)."""
    base = noop_actions(num_agents)._asdict()
    for k, v in fields.items():
        base[k] = jnp.broadcast_to(jnp.asarray(v, jnp.int32), (num_agents,))
    return AgentAction(**base)
