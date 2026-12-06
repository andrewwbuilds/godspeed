"""Structure-of-arrays world state.

Everything is a fixed-shape JAX array inside ``NamedTuple`` PyTrees. Shapes are
fully determined by ``WorldConfig``. Per-entity data is stored column-wise
(structure of arrays) for coalesced, vectorised access.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from simulation import spec

from .config import WorldConfig

I32 = jnp.int32
F32 = jnp.float32


class AgentState(NamedTuple):
    alive: jax.Array  # bool[A]
    agent_id: jax.Array  # int32[A] persistent id, INVALID_ID if never used
    parent_id: jax.Array  # int32[A]
    genome_id: jax.Array  # int32[A] reference managed by the learning engine
    generation: jax.Array  # int32[A]
    pos: jax.Array  # int32[A, 2] (row, col)
    orientation: jax.Array  # int32[A] spec.Orientation
    energy: jax.Array  # float32[A]
    hydration: jax.Array  # float32[A]
    health: jax.Array  # float32[A]
    age: jax.Array  # int32[A]
    body_temp: jax.Array  # float32[A]
    inventory: jax.Array  # float32[A, K] bulk units
    held_object: jax.Array  # int32[A] object slot or INVALID_ID
    traits: jax.Array  # float32[A, T] physical traits (bounded)
    birth_tick: jax.Array  # int32[A]
    death_tick: jax.Array  # int32[A] tick of the last death in this slot
    death_cause: jax.Array  # int32[A] cause of the last death in this slot
    cooldown: jax.Array  # int32[A] ticks until reproduction allowed
    signal: jax.Array  # int32[A] symbol emitted last tick (observable now)
    read_value: jax.Array  # int32[A] mark read last tick (0 = none)
    last_action_ok: jax.Array  # bool[A]


class ObjectState(NamedTuple):
    alive: jax.Array  # bool[O]
    pos: jax.Array  # int32[O, 2]; INVALID_ID when held
    material: jax.Array  # int32[O] spec.MaterialId
    geometry: jax.Array  # int32[O] spec.Geometry
    mass: jax.Array  # float32[O]
    durability: jax.Array  # float32[O]
    held_by: jax.Array  # int32[O] agent slot or INVALID_ID
    joints: jax.Array  # bool[O, 4] joint towards N, E, S, W neighbour


class HazardState(NamedTuple):
    active: jax.Array  # bool[Z]
    center: jax.Array  # int32[Z, 2]
    radius: jax.Array  # int32[Z]
    remaining: jax.Array  # int32[Z]
    intensity: jax.Array  # float32[Z]


class PendingInterventions(NamedTuple):
    valid: jax.Array  # bool[P]
    scheduled_tick: jax.Array  # int32[P]
    intervention_type: jax.Array  # int32[P]
    region: jax.Array  # int32[P, 4]
    parameters: jax.Array  # float32[P, NUM_INTERVENTION_PARAMS]


class Terrain(NamedTuple):
    """Static-ish geography (changes only through interventions)."""

    terrain: jax.Array  # int32[H, W] spec.TerrainType
    elevation: jax.Array  # float32[H, W] in [0, 1]
    base_temperature: jax.Array  # float32[H, W] annual mean, degrees
    moisture: jax.Array  # float32[H, W] in [0, 1]
    fertility: jax.Array  # float32[H, W] in [0, 1]
    temperature_offset: jax.Array  # float32[H, W] persistent intervention offset
    growth_phase: jax.Array  # float32[H, W] seasonal phase offset (radians)


class Resources(NamedTuple):
    vegetation: jax.Array  # float32[H, W] standing edible plants
    wood: jax.Array  # float32[H, W] harvestable wood
    stone: jax.Array  # float32[H, W] stone deposit
    ore: jax.Array  # float32[H, W] ore deposit
    ground: jax.Array  # float32[H, W, K] loose bulk items on the ground
    marks: jax.Array  # int32[H, W] written marks (0 = none, 1..NUM_PARAMETERS)


class WorldState(NamedTuple):
    world_id: jax.Array  # int32[]
    tick: jax.Array  # int32[]
    rng: jax.Array  # uint32[2] simulation RNG (legacy raw key)
    next_agent_id: jax.Array  # int32[]
    terrain: Terrain
    resources: Resources
    agents: AgentState
    objects: ObjectState
    hazards: HazardState
    interventions: PendingInterventions


def empty_agents(cfg: WorldConfig) -> AgentState:
    a = cfg.max_agents
    k = spec.NUM_ITEM_KINDS
    t = cfg.num_traits
    inv = spec.INVALID_ID
    return AgentState(
        alive=jnp.zeros((a,), bool),
        agent_id=jnp.full((a,), inv, I32),
        parent_id=jnp.full((a,), inv, I32),
        genome_id=jnp.full((a,), inv, I32),
        generation=jnp.zeros((a,), I32),
        pos=jnp.full((a, 2), inv, I32),
        orientation=jnp.zeros((a,), I32),
        energy=jnp.zeros((a,), F32),
        hydration=jnp.zeros((a,), F32),
        health=jnp.zeros((a,), F32),
        age=jnp.zeros((a,), I32),
        body_temp=jnp.full((a,), cfg.comfort_temperature, F32),
        inventory=jnp.zeros((a, k), F32),
        held_object=jnp.full((a,), inv, I32),
        traits=jnp.broadcast_to(jnp.asarray(cfg.trait_default, F32), (a, t)),
        birth_tick=jnp.full((a,), inv, I32),
        death_tick=jnp.full((a,), inv, I32),
        death_cause=jnp.zeros((a,), I32),
        cooldown=jnp.zeros((a,), I32),
        signal=jnp.full((a,), spec.NO_SYMBOL, I32),
        read_value=jnp.zeros((a,), I32),
        last_action_ok=jnp.zeros((a,), bool),
    )


def empty_objects(cfg: WorldConfig) -> ObjectState:
    o = cfg.max_objects
    inv = spec.INVALID_ID
    return ObjectState(
        alive=jnp.zeros((o,), bool),
        pos=jnp.full((o, 2), inv, I32),
        material=jnp.zeros((o,), I32),
        geometry=jnp.zeros((o,), I32),
        mass=jnp.zeros((o,), F32),
        durability=jnp.zeros((o,), F32),
        held_by=jnp.full((o,), inv, I32),
        joints=jnp.zeros((o, 4), bool),
    )


def empty_hazards(cfg: WorldConfig) -> HazardState:
    z = cfg.max_hazards
    return HazardState(
        active=jnp.zeros((z,), bool),
        center=jnp.zeros((z, 2), I32),
        radius=jnp.zeros((z,), I32),
        remaining=jnp.zeros((z,), I32),
        intensity=jnp.zeros((z,), F32),
    )


def empty_interventions(cfg: WorldConfig) -> PendingInterventions:
    p = cfg.max_pending_interventions
    return PendingInterventions(
        valid=jnp.zeros((p,), bool),
        scheduled_tick=jnp.zeros((p,), I32),
        intervention_type=jnp.zeros((p,), I32),
        region=jnp.zeros((p, 4), I32),
        parameters=jnp.zeros((p, spec.NUM_INTERVENTION_PARAMS), F32),
    )


# Absolute unit vectors (drow, dcol) for spec.Orientation N, E, S, W.
ORIENT_DELTA = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], I32)


def relative_to_absolute(orientation: jax.Array, direction: jax.Array) -> jax.Array:
    """Map a relative ``spec.Direction`` to an absolute orientation index.

    Returns -1 for ``Direction.HERE``.
    """
    # FORWARD=+0, RIGHT=+1, BACK=+2, LEFT=+3
    absolute = (orientation + direction - 1) % 4
    return jnp.where(direction == spec.Direction.HERE, -1, absolute)


def direction_delta(orientation: jax.Array, direction: jax.Array) -> jax.Array:
    """(drow, dcol) for a relative direction; (0, 0) for HERE."""
    absolute = relative_to_absolute(orientation, direction)
    delta = ORIENT_DELTA[jnp.clip(absolute, 0, 3)]
    return jnp.where((absolute >= 0)[..., None], delta, 0)


def in_bounds(cfg: WorldConfig, pos: jax.Array) -> jax.Array:
    return (pos[..., 0] >= 0) & (pos[..., 0] < cfg.height) & (pos[..., 1] >= 0) & (
        pos[..., 1] < cfg.width
    )


def clip_pos(cfg: WorldConfig, pos: jax.Array) -> jax.Array:
    return jnp.stack(
        [jnp.clip(pos[..., 0], 0, cfg.height - 1), jnp.clip(pos[..., 1], 0, cfg.width - 1)],
        axis=-1,
    )
