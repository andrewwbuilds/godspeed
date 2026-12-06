"""Functional environment API.

    state = reset(cfg, rng)
    obs = observe(cfg, state)
    state, transition, events, births = step(cfg, state, actions, rng)
    snapshot = get_snapshot(cfg, state)
    state = apply_intervention(cfg, state, intervention)
    checkpoint = serialize(cfg, state); cfg, state = restore(checkpoint)

``cfg`` is static (hashable), so each function compiles once per config.
Batched variants (``batch_*``) ``vmap`` over a leading world axis.

Tick semantics (one call to ``step`` = tick t -> t+1)
----------------------------------------------------
Before ``step``, the caller observes the state at tick t; that state has
already had steps 1-2 applied.

1. Scheduled interventions for tick t        (done at the end of step t-1)
2. Environmental dynamics for tick t         (done at the end of step t-1)
3. Local observations: ``observe(state)``    (caller)
4. Action submission: ``step(state, actions)``
5. Simultaneous movement, then pushes        (actions.resolve_movement / push)
6. Consumption, harvesting, transfer, placement, modification, joints, marks
7. Biological update                         (biology.update_biology)
8. Deaths, then births                       (lifecycle)
9. Communication delivery: symbols emitted in step t become visible to
   ``observe`` at tick t+1 and no earlier
10. Event generation
11. tick := t+1, then steps 1-2 for tick t+1, so the returned state is ready
    for the next observation.

The order is identical in training, interactive play and replay because this
function is the only state transition.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from simulation import spec
from simulation.types import AgentAction, BirthEvent, Transition, WorldIntervention

from . import actions as A
from . import biology, ecology, grid, lifecycle, persistence
from . import observe as obs_mod
from .config import WorldConfig
from .events import ACTION_EVENT, build_events, rows
from .snapshot import get_snapshot as _snapshot
from .state import (
    F32,
    I32,
    ObjectState,
    WorldState,
    empty_agents,
    empty_hazards,
    empty_interventions,
    empty_objects,
)
from .worldgen import generate_terrain, sample_free_tiles

AT = spec.ActionType
T = spec.TerrainType


# ---------------------------------------------------------------------------
# reset


def _reset(cfg: WorldConfig, rng: jax.Array) -> WorldState:
    k_ter, k_pos, k_orient, k_obj, k_mat, k_sim = jax.random.split(rng, 6)
    terrain, resources = generate_terrain(cfg, k_ter)
    t = terrain.terrain
    habitable = (t == T.SAND) | (t == T.GRASSLAND) | (t == T.FOREST)
    n = cfg.initial_agents
    pos, valid = sample_free_tiles(k_pos, habitable, n)

    ag = empty_agents(cfg)
    sl = slice(0, n)
    ids = jnp.arange(n, dtype=I32)
    ag = ag._replace(
        alive=ag.alive.at[sl].set(valid),
        agent_id=ag.agent_id.at[sl].set(jnp.where(valid, ids, spec.INVALID_ID)),
        genome_id=ag.genome_id.at[sl].set(jnp.where(valid, ids, spec.INVALID_ID)),
        pos=ag.pos.at[sl].set(jnp.where(valid[:, None], pos, spec.INVALID_ID)),
        orientation=ag.orientation.at[sl].set(jax.random.randint(k_orient, (n,), 0, 4)),
        energy=ag.energy.at[sl].set(jnp.where(valid, cfg.initial_energy, 0.0)),
        hydration=ag.hydration.at[sl].set(jnp.where(valid, cfg.initial_hydration, 0.0)),
        health=ag.health.at[sl].set(jnp.where(valid, cfg.max_health, 0.0)),
        age=ag.age.at[sl].set(jnp.where(valid, cfg.maturity_age, 0)),
        birth_tick=ag.birth_tick.at[sl].set(jnp.where(valid, 0, spec.INVALID_ID)),
    )

    ob = empty_objects(cfg)
    n_obj = int(cfg.initial_object_fraction * cfg.max_objects)
    if n_obj > 0:
        occupied = grid.scatter_grid(cfg, ag.pos, ag.alive) >= 0
        opos, ovalid = sample_free_tiles(k_obj, habitable & ~occupied, n_obj)
        mat = jax.random.randint(k_mat, (n_obj,), 1, spec.NUM_MATERIALS)
        strength = jnp.asarray(cfg.materials.strength, F32)[mat]
        osl = slice(0, n_obj)
        ob = ObjectState(
            alive=ob.alive.at[osl].set(ovalid),
            pos=ob.pos.at[osl].set(jnp.where(ovalid[:, None], opos, spec.INVALID_ID)),
            material=ob.material.at[osl].set(jnp.where(ovalid, mat, 0)),
            geometry=ob.geometry,
            mass=ob.mass.at[osl].set(jnp.where(ovalid, cfg.form_amount, 0.0)),
            durability=ob.durability.at[osl].set(
                jnp.where(ovalid, cfg.durability_per_strength * strength * cfg.form_amount, 0.0)),
            held_by=ob.held_by,
            joints=ob.joints,
        )

    return WorldState(
        world_id=jnp.asarray(cfg.world_id, I32),
        tick=jnp.asarray(0, I32),
        rng=k_sim,
        next_agent_id=jnp.asarray(n, I32),
        terrain=terrain,
        resources=resources,
        agents=ag,
        objects=ob,
        hazards=empty_hazards(cfg),
        interventions=empty_interventions(cfg),
    )


# ---------------------------------------------------------------------------
# step


def _environment_phase(cfg: WorldConfig, state: WorldState, rng: jax.Array):
    """Phases 1-2 for ``state.tick``: interventions, then environmental dynamics."""
    pend_before = state.interventions
    hz_before = state.hazards
    state, fired = ecology.apply_scheduled_interventions(cfg, state)
    hz = ecology.update_hazards(cfg, state.hazards, rng)
    state = state._replace(hazards=hz)
    temp = ecology.ambient_temperature(cfg, state)
    state = ecology.regrow(cfg, state, temp)
    # Weathering: hazards wear down objects on the map inside their area.
    field = ecology.hazard_field(cfg, state.hazards)
    ob = state.objects
    on_map = grid.objects_on_map(state)
    wear = grid.lookup(field, ob.pos, 0.0) * cfg.hazard_object_wear
    dur = jnp.where(on_map, ob.durability - wear, ob.durability)
    state = state._replace(objects=ob._replace(durability=dur))
    state, broken = _break_worn_objects(cfg, state)
    hz_now = state.hazards
    new_hazard = hz_now.active & (
        ~hz_before.active | (hz_now.remaining != hz_before.remaining - 1)
    )
    return state, fired, pend_before, new_hazard, broken


def _break_worn_objects(cfg: WorldConfig, state: WorldState):
    """Objects on the map with durability <= 0 break into bulk material."""
    ob, res = state.objects, state.resources
    broken = grid.objects_on_map(state) & (ob.durability <= 0.0)
    kind = A.material_kind(ob.material)
    r = jnp.where(broken, ob.pos[:, 0], cfg.height)
    c = jnp.where(broken, ob.pos[:, 1], cfg.width)
    ground = res.ground.at[r, c, kind].add(jnp.where(broken, ob.mass, 0.0), mode="drop")
    state = A.clear_joints_of(cfg, state, broken)
    ob = state.objects
    ob = ob._replace(
        alive=ob.alive & ~broken,
        pos=jnp.where(broken[:, None], spec.INVALID_ID, ob.pos),
        mass=jnp.where(broken, 0.0, ob.mass),
    )
    return state._replace(objects=ob, resources=res._replace(ground=ground)), broken


def _step(cfg: WorldConfig, state: WorldState, actions: AgentAction, rng: jax.Array):
    k_prio, k_birth, k_env = jax.random.split(jax.random.fold_in(rng, state.tick), 3)
    a = cfg.max_agents
    pre = state.agents
    tick = state.tick
    atype, direction, param, target, symbol = A.sanitize(cfg, state, actions)
    # Fresh random priority permutation each tick (independent of slot order).
    prio = jax.random.permutation(k_prio, a).astype(I32)
    vis_r = ecology.visibility_radius(cfg, tick)
    nearby_slots, _, _ = grid.nearby_agent_slots(cfg, state, vis_r)

    out = A.empty_outcome(cfg)
    costs = jnp.asarray(cfg.action_costs, F32)[atype]
    out = out._replace(cost=jnp.where(pre.alive, costs, 0.0))

    # 5. Movement and pushes.
    state, out = A.resolve_movement(cfg, state, atype, direction, prio, out)
    state, out = A.resolve_push(cfg, state, atype, direction, prio, out)
    # 6. Interactions.
    state, out = A.resolve_consume(cfg, state, atype, direction, param, out)
    state, out = A.resolve_pickup(cfg, state, atype, direction, param, prio, out)
    state, out = A.resolve_transfer(cfg, state, atype, param, target, nearby_slots, out, prio)
    state, out = A.resolve_place(cfg, state, atype, direction, param, prio, out)
    state, out = A.resolve_modify_object(cfg, state, atype, direction, param, prio, out)
    state, out = A.resolve_joints(cfg, state, atype, direction, param, prio, out)
    state, out = A.resolve_marks(cfg, state, atype, direction, param, prio, out)
    out = A.merge(out, atype == AT.REST, success=pre.alive)
    out = A.merge(out, atype == AT.NO_OP, success=pre.alive)

    # Communication costs energy at emission.
    emitting = symbol != spec.NO_SYMBOL
    action_cost = out.cost + jnp.where(emitting, cfg.signal_cost, 0.0)

    # 7. Biology.
    temp_grid = ecology.ambient_temperature(cfg, state)
    ambient = grid.lookup(temp_grid, state.agents.pos, cfg.comfort_temperature)
    hazard = grid.lookup(ecology.hazard_field(cfg, state.hazards), state.agents.pos, 0.0)
    shel = A.shelter(cfg, state)
    ag, died, cause = biology.update_biology(
        cfg, state.agents, action_cost, atype == AT.REST, ambient, shel, hazard
    )
    state = state._replace(agents=ag)

    # 8. Deaths, then births.
    death_pos = state.agents.pos
    death_age = state.agents.age
    state = lifecycle.process_deaths(cfg, state, died, cause)
    wants = (atype == AT.REPRODUCE) & state.agents.alive
    state, born, parent_of, repro_ok = lifecycle.process_births(
        cfg, state, wants, died, jax.random.permutation(k_birth, a).astype(I32)
    )
    out = A.merge(out, atype == AT.REPRODUCE, success=repro_ok)

    # 9. Communication delivery (observable from tick t+1).
    ag = state.agents
    survived = pre.alive & ag.alive & ~born
    signal = jnp.where(survived & emitting, symbol, spec.NO_SYMBOL)
    signal = jnp.where(born, spec.NO_SYMBOL, signal)
    success = out.success & pre.alive
    ag = ag._replace(signal=signal.astype(I32), last_action_ok=jnp.where(born, False, success))
    state = state._replace(agents=ag)

    # 11. Advance time, then phases 1-2 for the new tick.
    state = state._replace(tick=tick + 1, rng=jax.random.fold_in(state.rng, tick))
    state, fired, pend, new_hazard, _ = _environment_phase(cfg, state, k_env)

    # 10. Events.
    ev_type = jnp.asarray(ACTION_EVENT)[atype]
    act_valid = success & (ev_type > 0)
    tile, _, _ = A.interaction_tiles(cfg, state._replace(agents=pre), direction)
    loc = jnp.where((atype == AT.MOVE)[:, None], state.agents.pos, tile)
    action_rows = rows(
        a, act_valid, ev_type, agent_id=pre.agent_id, target_id=out.target, location=loc,
        payload=jnp.stack([param.astype(F32), out.amount, direction.astype(F32),
                           out.tool_broke.astype(F32)], -1),
    )
    death_rows = rows(
        a, died, spec.EventType.DEATH, agent_id=pre.agent_id, location=death_pos,
        payload=jnp.stack([cause.astype(F32), death_age.astype(F32), ag.energy, ag.hydration],
                          -1),
    )
    po = jnp.maximum(parent_of, 0)
    birth_rows = rows(
        a, born, spec.EventType.BIRTH, agent_id=ag.agent_id, target_id=ag.parent_id,
        location=ag.pos,
        payload=jnp.stack([pre.genome_id[po].astype(F32), jnp.arange(a, dtype=F32),
                           ag.generation.astype(F32), parent_of.astype(F32)], -1),
    )
    signal_rows = rows(
        a, signal != spec.NO_SYMBOL, spec.EventType.SIGNAL, agent_id=ag.agent_id,
        location=ag.pos,
        payload=jnp.stack([signal.astype(F32)] + [jnp.zeros((a,), F32)] * 3, -1),
    )
    p = cfg.max_pending_interventions
    applied = jnp.full((p,), tick + 1, F32)
    intervention_rows = rows(
        p, fired, spec.EventType.INTERVENTION, location=pend.region[:, :2],
        payload=jnp.stack([pend.intervention_type.astype(F32), pend.parameters[:, 0],
                           pend.parameters[:, 1], applied], -1),
    )
    z = cfg.max_hazards
    hz = state.hazards
    hazard_rows = rows(
        z, new_hazard, spec.EventType.HAZARD, location=hz.center,
        payload=jnp.stack([hz.intensity, hz.radius.astype(F32), hz.remaining.astype(F32),
                           jnp.full((z,), tick + 1, F32)], -1),
    )
    events = build_events(
        cfg, world_id=state.world_id, tick=tick, action_rows=action_rows, death_rows=death_rows,
        birth_rows=birth_rows, signal_rows=signal_rows, intervention_rows=intervention_rows,
        hazard_rows=hazard_rows,
    )
    births = BirthEvent(
        valid=born,
        parent_id=jnp.where(born, ag.parent_id, spec.INVALID_ID),
        offspring_id=jnp.where(born, ag.agent_id, spec.INVALID_ID),
        parent_genome_id=jnp.where(born, pre.genome_id[po], spec.INVALID_ID),
        offspring_slot=jnp.where(born, jnp.arange(a, dtype=I32), spec.INVALID_ID),
    )
    transition = Transition(
        agent_id_before=jnp.where(pre.alive, pre.agent_id, spec.INVALID_ID),
        agent_id_after=jnp.where(ag.alive, ag.agent_id, spec.INVALID_ID),
        alive_before=pre.alive,
        alive_after=ag.alive,
        died=died,
        born=born,
        death_cause=cause,
        energy_before=pre.energy,
        energy_after=ag.energy,
        hydration_before=pre.hydration,
        hydration_after=ag.hydration,
        health_before=pre.health,
        health_after=ag.health,
        action_success=success,
        terminated=~ag.alive.any(),
        truncated=(tick + 1 >= cfg.max_ticks) & ag.alive.any(),
    )
    return state, transition, events, births


# ---------------------------------------------------------------------------
# Interventions & inheritance


def validate_intervention(cfg: WorldConfig, state: WorldState, iv: WorldIntervention) -> None:
    """Host-side validation. Raises ValueError for malformed interventions."""
    kind = int(iv.intervention_type)
    if kind not in {int(k) for k in spec.InterventionType} or kind == 0:
        raise ValueError(f"unknown intervention type {kind}")
    r0, c0, r1, c1 = (int(x) for x in np.asarray(iv.region))
    if not (0 <= r0 < r1 <= cfg.height and 0 <= c0 < c1 <= cfg.width):
        raise ValueError(f"region {(r0, c0, r1, c1)} outside world {cfg.height}x{cfg.width}")
    params = np.asarray(iv.parameters, np.float32)
    if params.shape != (spec.NUM_INTERVENTION_PARAMS,) or not np.all(np.isfinite(params)):
        raise ValueError("parameters must be finite float32[NUM_INTERVENTION_PARAMS]")
    if int(iv.world_id) != int(state.world_id):
        raise ValueError("intervention world_id does not match the state")
    if kind in (spec.InterventionType.SCALE_VEGETATION, spec.InterventionType.SCALE_FERTILITY):
        if params[0] < 0:
            raise ValueError("scale factor must be >= 0")
    if kind == spec.InterventionType.SET_TERRAIN and not (
        0 <= params[0] < spec.NUM_TERRAIN_TYPES
    ):
        raise ValueError("invalid terrain code")
    if kind == spec.InterventionType.SPAWN_HAZARD and not (0 <= params[0] <= 1 and params[1] >= 1):
        raise ValueError("hazard needs intensity in [0, 1] and duration >= 1")
    if not bool((~np.asarray(state.interventions.valid)).any()):
        raise ValueError("pending intervention buffer is full")


def _insert_intervention(cfg: WorldConfig, state: WorldState, iv: WorldIntervention):
    pend = state.interventions
    slot = jnp.argmax(~pend.valid)
    pend = pend._replace(
        valid=pend.valid.at[slot].set(True),
        scheduled_tick=pend.scheduled_tick.at[slot].set(jnp.asarray(iv.scheduled_tick, I32)),
        intervention_type=pend.intervention_type.at[slot].set(
            jnp.asarray(iv.intervention_type, I32)),
        region=pend.region.at[slot].set(jnp.asarray(iv.region, I32)),
        parameters=pend.parameters.at[slot].set(jnp.asarray(iv.parameters, F32)),
    )
    state = state._replace(interventions=pend)
    # Interventions scheduled for the current (or a past) tick apply at once,
    # since phases 1-2 of this tick have already run.
    state, _ = ecology.apply_scheduled_interventions(cfg, state)
    return state


def _apply_inheritance(cfg, state, slots, traits, genome_ids):
    """Set offspring physical traits (clamped to bounds) and genome references."""
    ag = state.agents
    slots = jnp.asarray(slots, I32)
    ok = (slots >= 0) & (slots < cfg.max_agents)
    idx = jnp.where(ok, slots, cfg.max_agents)
    traits = biology.clamp_traits(cfg, jnp.asarray(traits, F32))
    ag = ag._replace(
        traits=ag.traits.at[idx].set(traits, mode="drop"),
        genome_id=ag.genome_id.at[idx].set(jnp.asarray(genome_ids, I32), mode="drop"),
    )
    return state._replace(agents=ag)


# ---------------------------------------------------------------------------
# Public, jitted API (cfg is static).

reset = jax.jit(_reset, static_argnums=0)
observe = jax.jit(obs_mod.observe, static_argnums=0)
step = jax.jit(_step, static_argnums=0)
get_snapshot = jax.jit(_snapshot, static_argnums=0)
apply_inheritance = jax.jit(_apply_inheritance, static_argnums=0)
_insert_intervention_jit = jax.jit(_insert_intervention, static_argnums=0)

batch_reset = jax.jit(jax.vmap(_reset, in_axes=(None, 0)), static_argnums=0)
batch_observe = jax.jit(jax.vmap(obs_mod.observe, in_axes=(None, 0)), static_argnums=0)
batch_step = jax.jit(jax.vmap(_step, in_axes=(None, 0, 0, 0)), static_argnums=0)
batch_get_snapshot = jax.jit(jax.vmap(_snapshot, in_axes=(None, 0)), static_argnums=0)


def apply_intervention(cfg: WorldConfig, state: WorldState, iv: WorldIntervention) -> WorldState:
    """Validate (host side) and schedule an intervention for a single world."""
    validate_intervention(cfg, state, iv)
    return _insert_intervention_jit(cfg, state, iv)


def make_rollout(cfg: WorldConfig, policy_fn, num_steps: int):
    """Compile a ``lax.scan`` rollout with an observation->action policy.

    ``policy_fn(obs, rng) -> AgentAction`` must be a pure JAX function. Returns
    ``run(state, rng) -> (final_state, (transitions, populations))``.
    """

    def body(carry, _):
        st, key = carry
        key, k_pol, k_env = jax.random.split(key, 3)
        o = obs_mod.observe(cfg, st)
        act = policy_fn(o, k_pol)
        st, tr, _, _ = _step(cfg, st, act, k_env)
        return (st, key), (tr, st.agents.alive.sum())

    @jax.jit
    def run(state, rng):
        (state, _), traj = jax.lax.scan(body, (state, rng), None, length=num_steps)
        return state, traj

    return run


def serialize(cfg: WorldConfig, state: WorldState) -> dict:
    return persistence.serialize(cfg, state)


def restore(checkpoint: dict) -> tuple[WorldConfig, WorldState]:
    return persistence.restore(checkpoint)


def observation_spec(cfg: WorldConfig) -> dict:
    """Exact shapes/dtypes of a single-world Observation for this config."""
    a = cfg.max_agents
    return {
        "spatial_grid": ((a, cfg.view_size, cfg.view_size, spec.NUM_SPATIAL_CHANNELS), "float32"),
        "biological_state": ((a, spec.NUM_BIO_FEATURES), "float32"),
        "inventory": ((a, spec.NUM_ITEM_KINDS), "float32"),
        "nearby_agents": ((a, cfg.max_nearby_agents, spec.NUM_AGENT_FEATURES), "float32"),
        "nearby_objects": ((a, cfg.max_nearby_objects, spec.NUM_OBJECT_FEATURES), "float32"),
        "received_signals.symbols": ((a, cfg.max_received_signals), "int32"),
        "received_signals.features": (
            (a, cfg.max_received_signals, spec.NUM_SIGNAL_FEATURES), "float32"),
        "action_mask.action_type": ((a, spec.NUM_ACTION_TYPES), "bool"),
        "action_mask.direction": ((a, spec.NUM_ACTION_TYPES, spec.NUM_DIRECTIONS), "bool"),
        "action_mask.parameter": ((a, spec.NUM_ACTION_TYPES, spec.NUM_PARAMETERS), "bool"),
        "action_mask.target": ((a, cfg.max_nearby_agents), "bool"),
    }
