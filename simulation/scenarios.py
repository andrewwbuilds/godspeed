"""Hand-built controlled worlds for tests, debugging and learning experiments.

``flat_world`` builds a fully specified small world (no procedural noise) with
explicitly placed agents and objects. The named scenarios are controlled
environments where a physical behaviour *could* pay off for survival. None of
them scripts that behaviour; they only arrange the physics.

* ``river_crossing``: food only beyond a deep-water channel; wood is nearby.
  Floating objects (low-density material, plate geometry) can form a raft.
* ``cold_snap``: a cold, food-rich region. Objects with high thermal
  resistance placed next to an agent reduce exposure damage.
* ``hard_quarry``: ore that is slow to harvest by hand. Hard, sharp held
  objects multiply the harvest yield.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp

from simulation import spec

from .config import WorldConfig
from .state import (
    F32,
    I32,
    Resources,
    Terrain,
    WorldState,
    empty_agents,
    empty_hazards,
    empty_interventions,
    empty_objects,
)

T = spec.TerrainType


def small_config(**overrides) -> WorldConfig:
    """Small, stationary-climate config for unit tests."""
    base = dict(
        height=16, width=16, max_agents=8, initial_agents=2, max_objects=16,
        hazard_spawn_prob=0.0, seasonal_amplitude=0.0, diurnal_amplitude=0.0,
        equator_temperature=20.0, pole_temperature=20.0, lapse_rate=0.0,
        night_view_radius=5, enable_regrowth=False, num_rivers=0,
    )
    base.update(overrides)
    return WorldConfig(**base)


def flat_world(
    cfg: WorldConfig,
    agents: Sequence[tuple[int, int, int]] = (),
    objects: Sequence[tuple[int, int, int, int]] = (),
    terrain: jax.Array | None = None,
    vegetation: float = 0.0,
    seed: int = 0,
) -> WorldState:
    """Build a world state explicitly.

    agents:  (row, col, orientation) per agent, placed in slots 0..n-1.
    objects: (row, col, material, geometry) per object.
    terrain: optional int32[H, W] terrain codes (default all grassland).
    """
    h, w = cfg.height, cfg.width
    ter = jnp.full((h, w), T.GRASSLAND, I32) if terrain is None else jnp.asarray(terrain, I32)
    land = (ter != T.DEEP_WATER) & (ter != T.SHALLOW_WATER)
    terrain_state = Terrain(
        terrain=ter,
        elevation=jnp.full((h, w), 0.5, F32),
        base_temperature=jnp.full((h, w), cfg.equator_temperature, F32),
        moisture=jnp.full((h, w), 0.5, F32),
        fertility=jnp.where(land, 1.0, 0.0).astype(F32),
        temperature_offset=jnp.zeros((h, w), F32),
        growth_phase=jnp.zeros((h, w), F32),
    )
    resources = Resources(
        vegetation=jnp.where(land, vegetation, 0.0).astype(F32),
        wood=jnp.where(ter == T.FOREST, cfg.wood_capacity, 0.0).astype(F32),
        stone=jnp.where(ter == T.MOUNTAIN, cfg.stone_deposit, 0.0).astype(F32),
        ore=jnp.zeros((h, w), F32),
        ground=jnp.zeros((h, w, spec.NUM_ITEM_KINDS), F32),
        marks=jnp.zeros((h, w), I32),
    )
    ag = empty_agents(cfg)
    for i, (r, c, o) in enumerate(agents):
        ag = ag._replace(
            alive=ag.alive.at[i].set(True),
            agent_id=ag.agent_id.at[i].set(i),
            genome_id=ag.genome_id.at[i].set(i),
            pos=ag.pos.at[i].set(jnp.array([r, c], I32)),
            orientation=ag.orientation.at[i].set(o),
            energy=ag.energy.at[i].set(cfg.initial_energy),
            hydration=ag.hydration.at[i].set(cfg.initial_hydration),
            health=ag.health.at[i].set(cfg.max_health),
            age=ag.age.at[i].set(cfg.maturity_age),
            birth_tick=ag.birth_tick.at[i].set(0),
        )
    ob = empty_objects(cfg)
    strength = cfg.materials.strength
    for j, (r, c, m, g) in enumerate(objects):
        ob = ob._replace(
            alive=ob.alive.at[j].set(True),
            pos=ob.pos.at[j].set(jnp.array([r, c], I32)),
            material=ob.material.at[j].set(m),
            geometry=ob.geometry.at[j].set(g),
            mass=ob.mass.at[j].set(cfg.form_amount),
            durability=ob.durability.at[j].set(
                cfg.durability_per_strength * strength[m] * cfg.form_amount),
        )
    return WorldState(
        world_id=jnp.asarray(cfg.world_id, I32),
        tick=jnp.asarray(0, I32),
        rng=jax.random.PRNGKey(seed),
        next_agent_id=jnp.asarray(len(agents), I32),
        terrain=terrain_state,
        resources=resources,
        agents=ag,
        objects=ob,
        hazards=empty_hazards(cfg),
        interventions=empty_interventions(cfg),
    )


def river_crossing(cfg: WorldConfig | None = None, seed: int = 0):
    cfg = cfg or small_config(height=16, width=24, max_agents=16, initial_agents=4,
                             max_objects=32, enable_regrowth=True)
    h, w = cfg.height, cfg.width
    cols = jnp.arange(w)[None, :]
    ter = jnp.full((h, w), T.GRASSLAND, I32)
    ter = jnp.where((cols >= w // 2 - 1) & (cols <= w // 2), T.DEEP_WATER, ter)
    ter = jnp.where(cols < 3, T.FOREST, ter)
    ter = jnp.broadcast_to(ter, (h, w))
    agents = [(2 + 3 * i, 4, spec.Orientation.EAST) for i in range(cfg.initial_agents)]
    state = flat_world(cfg, agents=agents, terrain=ter, seed=seed)
    far = (cols > w // 2) & jnp.ones((h, 1), bool)
    veg = jnp.where(far, cfg.vegetation_capacity, 0.0).astype(F32)
    fert = jnp.where(far, 1.0, 0.0).astype(F32)
    state = state._replace(
        resources=state.resources._replace(vegetation=veg),
        terrain=state.terrain._replace(fertility=fert),
    )
    return cfg, state


def cold_snap(cfg: WorldConfig | None = None, seed: int = 0):
    cfg = cfg or small_config(equator_temperature=-15.0, pole_temperature=-15.0,
                             max_objects=32, initial_agents=2)
    agents = [(4, 4, 0), (10, 10, 0)]
    objects = [(r, c, spec.MaterialId.WOOD, spec.Geometry.PLATE)
               for r, c in [(3, 3), (3, 5), (5, 3), (5, 5)]]
    state = flat_world(cfg, agents=agents, objects=objects,
                       vegetation=cfg.vegetation_capacity, seed=seed)
    return cfg, state


def hard_quarry(cfg: WorldConfig | None = None, seed: int = 0):
    cfg = cfg or small_config()
    state = flat_world(cfg, agents=[(8, 8, 0)],
                       objects=[(8, 9, spec.MaterialId.STONE, spec.Geometry.WEDGE)], seed=seed)
    ore = jnp.zeros((cfg.height, cfg.width), F32).at[7, 8].set(cfg.ore_deposit)
    state = state._replace(resources=state.resources._replace(ore=ore))
    return cfg, state
