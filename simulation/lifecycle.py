"""Death and birth processing (the physical side of the life cycle).

Deaths
    * The agent's bulk inventory is dropped on its tile.
    * Its held object is placed on the tile when the tile is free. Otherwise
      (for example, when the agent stood on a raft) it is broken back into bulk
      material on the tile. Mass is conserved either way.
    * ``carcass_food * body_mass`` food is added to the tile.
    * The slot is marked dead and its ``agent_id`` is set to INVALID_ID. The
      slot cannot be reused until the next tick.

Births (asexual; Engineer 2 owns inheritance and mutation)
    * Eligibility: alive after this tick's physiology, chose REPRODUCE,
      energy >= threshold, age >= maturity, cooldown == 0, and hydration
      greater than ``offspring_hydration``.
    * Placement: the first free walkable tile among BACK, LEFT, RIGHT, FORWARD.
      Up to four rounds are run; contested tiles go to the highest priority.
    * Slots: free slots, excluding slots freed this tick, are handed out in
      priority order.
    * Energetics: the parent pays ``reproduction_cost`` energy and
      ``offspring_hydration``. The offspring receives
      ``offspring_energy_fraction * reproduction_cost`` energy (<= the cost, so
      energy is never created) plus the paid hydration.
    * The offspring body copies the parent's physical traits and ``genome_id``
      until the learning engine overrides them with ``apply_inheritance``.
      There is no recurrent memory in the simulation, so none can be copied.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from simulation import spec

from . import grid
from .actions import claim_winners, flat_index, material_kind
from .config import Trait, WorldConfig
from .state import F32, I32, ORIENT_DELTA, WorldState, in_bounds

D = spec.Direction


def process_deaths(cfg: WorldConfig, state: WorldState, died: jax.Array, cause: jax.Array):
    ag, ob, res = state.agents, state.objects, state.resources
    n = cfg.max_objects
    r = jnp.where(died, ag.pos[:, 0], cfg.height)
    c = jnp.where(died, ag.pos[:, 1], cfg.width)
    ground = res.ground.at[r, c].add(jnp.where(died[:, None], ag.inventory, 0.0), mode="drop")
    carcass = cfg.carcass_food * ag.traits[:, Trait.BODY_MASS]
    ground = ground.at[r, c, spec.ItemKind.FOOD].add(jnp.where(died, carcass, 0.0), mode="drop")

    # Held objects: place on the tile if free of other objects, else break down.
    holding = died & (ag.held_object >= 0)
    hi = jnp.maximum(ag.held_object, 0)
    og = grid.object_grid(cfg, state)
    tile_has_obj = grid.lookup(og, ag.pos, -1) >= 0
    terr = grid.lookup(state.terrain.terrain, ag.pos, spec.TerrainType.GRASSLAND)
    floats = grid.object_floats(cfg, ob.material[hi], ob.geometry[hi])
    can_place = holding & ~tile_has_obj & ((terr != spec.TerrainType.DEEP_WATER) | floats)
    breakdown = holding & ~can_place
    pidx = jnp.where(can_place, hi, n)
    bidx = jnp.where(breakdown, hi, n)
    kind = material_kind(ob.material[hi])
    ground = ground.at[
        jnp.where(breakdown, ag.pos[:, 0], cfg.height),
        jnp.where(breakdown, ag.pos[:, 1], cfg.width),
        kind,
    ].add(jnp.where(breakdown, ob.mass[hi], 0.0), mode="drop")
    ob = ob._replace(
        pos=ob.pos.at[pidx].set(ag.pos, mode="drop").at[bidx].set(spec.INVALID_ID, mode="drop"),
        held_by=ob.held_by.at[pidx].set(spec.INVALID_ID, mode="drop")
        .at[bidx].set(spec.INVALID_ID, mode="drop"),
        alive=ob.alive.at[bidx].set(False, mode="drop"),
        mass=ob.mass.at[bidx].set(0.0, mode="drop"),
    )
    ag = ag._replace(
        alive=ag.alive & ~died,
        agent_id=jnp.where(died, spec.INVALID_ID, ag.agent_id),
        inventory=jnp.where(died[:, None], 0.0, ag.inventory),
        held_object=jnp.where(died, spec.INVALID_ID, ag.held_object),
        death_tick=jnp.where(died, state.tick, ag.death_tick),
        death_cause=jnp.where(died, cause, ag.death_cause),
        signal=jnp.where(died, spec.NO_SYMBOL, ag.signal),
        pos=jnp.where(died[:, None], spec.INVALID_ID, ag.pos),
    )
    return state._replace(agents=ag, objects=ob, resources=res._replace(ground=ground))


def process_births(
    cfg: WorldConfig,
    state: WorldState,
    wants: jax.Array,
    died_now: jax.Array,
    prio: jax.Array,
):
    """Returns (state, born bool[A] over *offspring* slots, parent_slot int32[A],
    parent_success bool[A] over parent slots)."""
    ag = state.agents
    a = cfg.max_agents
    hw = cfg.height * cfg.width
    eligible = (
        wants & ag.alive
        & (ag.energy >= cfg.reproduction_energy_threshold)
        & (ag.age >= cfg.maturity_age)
        & (ag.cooldown <= 0)
        & (ag.hydration > cfg.offspring_hydration)
    )
    occ = grid.occupancy(cfg, state)
    # Candidate tiles in preference order BACK, LEFT, RIGHT, FORWARD.
    prefs = jnp.array([D.BACK, D.LEFT, D.RIGHT, D.FORWARD])
    absdir = (ag.orientation[:, None] + prefs[None, :] - 1) % 4
    cand = ag.pos[:, None, :] + ORIENT_DELTA[absdir]  # [A, 4, 2]
    cand_ok = (
        in_bounds(cfg, cand)
        & grid.lookup(occ.walkable, cand, False)
        & (grid.lookup(occ.agents, cand, -1) < 0)
    )
    chosen = jnp.full((a, 2), -1, I32)
    placed = jnp.zeros((a,), bool)
    taken = jnp.zeros((hw + 1,), bool)
    for k in range(4):
        tile = cand[:, k]
        tidx = flat_index(cfg, jnp.where(cand_ok[:, k, None], tile, 0))
        free = cand_ok[:, k] & ~taken[jnp.where(cand_ok[:, k], tidx, hw)]
        active = eligible & ~placed & free
        win = claim_winners(tidx, active, prio, hw)
        chosen = jnp.where(win[:, None], tile, chosen)
        placed = placed | win
        taken = taken.at[jnp.where(win, tidx, hw)].set(True)

    # Slot allocation: dead slots not freed this tick, in priority order.
    free_slot = ~ag.alive & ~died_now
    order = jnp.argsort(-jnp.where(placed, prio, -1))
    rank = jnp.zeros((a,), I32).at[order].set(jnp.arange(a, dtype=I32))
    slot_list = jnp.argsort(~free_slot)
    success = placed & (rank < free_slot.sum())
    child = jnp.where(success, slot_list[jnp.clip(rank, 0, a - 1)], a)

    # Persistent ids, assigned in priority order for determinism.
    new_ids = state.next_agent_id + rank
    idx = child

    def put(arr, val):
        return arr.at[idx].set(val, mode="drop")

    child_energy = cfg.offspring_energy_fraction * cfg.reproduction_cost
    ag2 = ag._replace(
        alive=put(ag.alive, True),
        agent_id=put(ag.agent_id, new_ids.astype(I32)),
        parent_id=put(ag.parent_id, ag.agent_id),
        genome_id=put(ag.genome_id, ag.genome_id),
        generation=put(ag.generation, ag.generation + 1),
        pos=put(ag.pos, chosen),
        orientation=put(ag.orientation, ag.orientation),
        energy=put(ag.energy, jnp.full((a,), child_energy, F32)),
        hydration=put(ag.hydration, jnp.full((a,), cfg.offspring_hydration, F32)),
        health=put(ag.health, jnp.full((a,), cfg.max_health, F32)),
        age=put(ag.age, jnp.zeros((a,), I32)),
        body_temp=put(ag.body_temp, ag.body_temp),
        inventory=put(ag.inventory, jnp.zeros_like(ag.inventory)),
        held_object=put(ag.held_object, jnp.full((a,), spec.INVALID_ID, I32)),
        traits=put(ag.traits, ag.traits),
        birth_tick=put(ag.birth_tick, jnp.full((a,), state.tick, I32)),
        cooldown=put(ag.cooldown, jnp.full((a,), cfg.maturity_age, I32)),
        signal=put(ag.signal, jnp.full((a,), spec.NO_SYMBOL, I32)),
        read_value=put(ag.read_value, jnp.zeros((a,), I32)),
        last_action_ok=put(ag.last_action_ok, jnp.zeros((a,), bool)),
        death_cause=put(ag.death_cause, jnp.zeros((a,), I32)),
    )
    # Parent pays.
    ag2 = ag2._replace(
        energy=jnp.where(success, ag2.energy - cfg.reproduction_cost, ag2.energy),
        hydration=jnp.where(success, ag2.hydration - cfg.offspring_hydration, ag2.hydration),
        cooldown=jnp.where(success, cfg.reproduction_cooldown, ag2.cooldown),
    )
    born = jnp.zeros((a + 1,), bool).at[child].set(True)[:a]
    parent_of = jnp.full((a + 1,), -1, I32).at[child].set(jnp.arange(a, dtype=I32))[:a]
    state = state._replace(
        agents=ag2, next_agent_id=state.next_agent_id + success.sum().astype(I32)
    )
    return state, born, parent_of, success
