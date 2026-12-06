"""Local, egocentric observations and action masks.

Information policy (audited by tests/simulation/test_observation_leakage.py):

* Spatial data comes only from an 11x11 window around the agent, rotated so
  that FORWARD is up. Cells outside the map or beyond the current light radius
  are fully zeroed and flagged with VISIBLE = 0.
* Other agents expose only physically visible properties: relative position,
  relative heading, body mass and whether they hold something. Their energy,
  health, inventory, genome and identity are never observable.
* Written marks are visible as "present"; their value needs a READ action.
* Signals from the previous tick are heard within ``signal_range``
  irrespective of light.
* No global quantities (resource totals, population, future events) are
  exposed. Light level is local sensory input.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from simulation import spec
from simulation.types import ActionMask, Observation, ReceivedSignals

from . import biology, ecology, grid
from .config import Trait, WorldConfig
from .state import F32, WorldState

SC = spec.SpatialChannel
AT = spec.ActionType
D = spec.Direction
T = spec.TerrainType


def world_feature_stack(cfg: WorldConfig, state: WorldState, occ: grid.Occupancy) -> jax.Array:
    """float32[H, W, C-1] world-frame features for channels 1..C-1."""
    ter, res, ob = state.terrain, state.resources, state.objects
    onehot = jax.nn.one_hot(ter.terrain, spec.NUM_TERRAIN_TYPES, dtype=F32)
    og = occ.objects
    has_obj = og >= 0
    oi = jnp.maximum(og, 0)
    mat = jnp.where(has_obj, ob.material[oi], 0)
    attached = has_obj & ob.joints[oi].any(-1)
    temp = ecology.ambient_temperature(cfg, state)
    hazard = ecology.hazard_field(cfg, state.hazards)
    ground = res.ground
    feats = [
        onehot,
        ter.elevation[..., None],
        (res.vegetation / cfg.vegetation_capacity)[..., None],
        (res.wood / cfg.wood_capacity)[..., None],
        jnp.clip((res.stone + res.ore) / (cfg.stone_deposit + cfg.ore_deposit), 0, 1)[..., None],
        jnp.clip(ground[..., spec.ItemKind.FOOD] / 5.0, 0, 1)[..., None],
        jnp.clip(ground[..., spec.ItemKind.WOOD:].sum(-1) / 5.0, 0, 1)[..., None],
        has_obj[..., None].astype(F32),
        (mat == spec.MaterialId.WOOD)[..., None].astype(F32),
        (mat == spec.MaterialId.STONE)[..., None].astype(F32),
        (mat == spec.MaterialId.ORE)[..., None].astype(F32),
        attached[..., None].astype(F32),
        (occ.agents >= 0)[..., None].astype(F32),
        ((temp - cfg.comfort_temperature) / cfg.thermal_tolerance)[..., None],
        hazard[..., None],
        (res.marks > 0)[..., None].astype(F32),
    ]
    stack = jnp.concatenate(feats, axis=-1).astype(F32)
    assert stack.shape[-1] == spec.NUM_SPATIAL_CHANNELS - 1
    return stack


def observe(cfg: WorldConfig, state: WorldState) -> Observation:
    ag, ob = state.agents, state.objects
    a = cfg.max_agents
    alive = ag.alive
    occ = grid.occupancy(cfg, state)
    vis_r = ecology.visibility_radius(cfg, state.tick)
    cheb = jnp.asarray(grid.chebyshev_window(cfg))
    fwd_rel, right_rel = (jnp.asarray(x) for x in grid.view_rel(cfg.view_radius))
    center = cfg.view_radius

    # --- spatial grid -----------------------------------------------------
    wpos = grid.window_positions(cfg, ag.pos, ag.orientation)
    stack = world_feature_stack(cfg, state, occ)
    win = grid.gather_window(stack, wpos, 0.0)  # [A, V, V, C-1]
    inside = (
        (wpos[..., 0] >= 0) & (wpos[..., 0] < cfg.height)
        & (wpos[..., 1] >= 0) & (wpos[..., 1] < cfg.width)
    )
    visible = inside & (cheb[None] <= vis_r) & alive[:, None, None]
    own_elev = grid.lookup(state.terrain.elevation, ag.pos, 0.0)
    elev_ch = SC.ELEVATION_REL - 1
    win = win.at[..., elev_ch].add(-own_elev[:, None, None])
    agent_ch = SC.AGENT_PRESENT - 1
    win = win.at[:, center, center, agent_ch].set(0.0)  # exclude self
    win = jnp.where(visible[..., None], win, 0.0)
    spatial = jnp.concatenate([visible[..., None].astype(F32), win], axis=-1)

    # --- nearby agents ----------------------------------------------------
    slots, cell, present = grid.nearby_agent_slots(cfg, state, vis_r)
    s = jnp.maximum(slots, 0)
    rf = fwd_rel.reshape(-1)[cell]
    rr = right_rel.reshape(-1)[cell]
    dist = jnp.maximum(jnp.abs(rf), jnp.abs(rr))
    rel_o = ((ag.orientation[s] - ag.orientation[:, None]) % 4).astype(F32) * (jnp.pi / 2)
    holding = (ag.held_object[s] >= 0).astype(F32)
    agents_feat = jnp.stack(
        [
            jnp.ones_like(rf),
            rf / cfg.view_radius,
            rr / cfg.view_radius,
            dist / cfg.view_radius,
            jnp.sin(rel_o),
            jnp.cos(rel_o),
            ag.traits[s, Trait.BODY_MASS],
            holding,
            (dist <= 1).astype(F32),
        ],
        axis=-1,
    )
    agents_feat = jnp.where(present[..., None], agents_feat, 0.0).astype(F32)

    # --- nearby objects ---------------------------------------------------
    oids = grid.gather_window(occ.objects, wpos, -1)
    ovalid = (oids >= 0) & visible
    osel, ocell, opresent = grid.nearest_in_window(cfg, oids, ovalid, cfg.max_nearby_objects)
    oi = jnp.maximum(osel, 0)
    orf = fwd_rel.reshape(-1)[ocell]
    orr = right_rel.reshape(-1)[ocell]
    odist = jnp.maximum(jnp.abs(orf), jnp.abs(orr))
    mat1h = jax.nn.one_hot(ob.material[oi], spec.NUM_MATERIALS, dtype=F32)[..., 1:]
    geo1h = jax.nn.one_hot(ob.geometry[oi], spec.NUM_GEOMETRIES, dtype=F32)
    max_dur = durability_capacity(cfg, ob.material[oi], ob.mass[oi])
    objects_feat = jnp.concatenate(
        [
            jnp.ones_like(orf)[..., None],
            (orf / cfg.view_radius)[..., None],
            (orr / cfg.view_radius)[..., None],
            (odist / cfg.view_radius)[..., None],
            mat1h,
            geo1h,
            (ob.mass[oi] / 10.0)[..., None],
            (ob.durability[oi] / jnp.maximum(max_dur, 1e-6))[..., None],
            ob.joints[oi].any(-1)[..., None].astype(F32),
            (odist <= 1)[..., None].astype(F32),
        ],
        axis=-1,
    )
    objects_feat = jnp.where(opresent[..., None], objects_feat, 0.0).astype(F32)

    # --- received signals (emitted last tick) -------------------------------
    ag_ids = grid.gather_window(occ.agents, wpos, -1)
    sender_sym = jnp.where(ag_ids >= 0, ag.signal[jnp.maximum(ag_ids, 0)], spec.NO_SYMBOL)
    self_slot = jnp.arange(a)[:, None, None]
    svalid = (
        (ag_ids >= 0) & (ag_ids != self_slot) & (sender_sym != spec.NO_SYMBOL)
        & (cheb[None] <= cfg.signal_range) & inside & alive[:, None, None]
    )
    ssel, scell, spresent = grid.nearest_in_window(cfg, ag_ids, svalid, cfg.max_received_signals)
    symbols = jnp.where(spresent, ag.signal[jnp.maximum(ssel, 0)], spec.NO_SYMBOL)
    srf = fwd_rel.reshape(-1)[scell]
    srr = right_rel.reshape(-1)[scell]
    sig_feat = jnp.stack(
        [jnp.ones_like(srf), srf / cfg.view_radius, srr / cfg.view_radius,
         jnp.maximum(jnp.abs(srf), jnp.abs(srr)) / cfg.view_radius],
        axis=-1,
    )
    sig_feat = jnp.where(spresent[..., None], sig_feat, 0.0).astype(F32)
    signals = ReceivedSignals(symbols=symbols.astype(jnp.int32), features=sig_feat)

    # --- biological state & inventory --------------------------------------
    cap = biology.carry_capacity(cfg, ag.traits)
    load = biology.carried_mass(state)
    life = biology.lifespan(cfg, ag.traits).astype(F32)
    light = ecology.light_level(cfg, state.tick)
    bio = jnp.stack(
        [
            ag.energy / cfg.max_energy,
            ag.hydration / cfg.max_hydration,
            ag.health / cfg.max_health,
            ag.age.astype(F32) / life,
            (ag.body_temp - cfg.comfort_temperature) / cfg.thermal_tolerance,
            jnp.full((a,), light, F32),
            (ag.held_object >= 0).astype(F32),
            load / cap,
            ag.last_action_ok.astype(F32),
            (ag.read_value > 0).astype(F32),
            ag.read_value.astype(F32) / spec.NUM_PARAMETERS,
            biology.reproduction_ready(cfg, ag).astype(F32),
        ],
        axis=-1,
    )
    bio = jnp.where(alive[:, None], bio, 0.0).astype(F32)
    inventory = jnp.where(alive[:, None], ag.inventory / cap[:, None], 0.0).astype(F32)

    mask = action_mask(cfg, state, occ, present, agents_feat)
    return Observation(
        spatial_grid=spatial,
        biological_state=bio,
        inventory=inventory,
        nearby_agents=agents_feat,
        nearby_objects=objects_feat,
        received_signals=signals,
        action_mask=mask,
    )


def durability_capacity(cfg: WorldConfig, material: jax.Array, mass: jax.Array) -> jax.Array:
    strength = jnp.asarray(cfg.materials.strength, F32)[material]
    return cfg.durability_per_strength * strength * mass


def action_mask(cfg, state, occ, agent_present, agents_feat) -> ActionMask:
    """Masks derived only from locally observable information."""
    ag, ob, res, ter = state.agents, state.objects, state.resources, state.terrain
    a = cfg.max_agents
    alive = ag.alive
    nb = grid.neighbor_positions(ag.pos, ag.orientation)  # [A, 5, 2]
    inside = (
        (nb[..., 0] >= 0) & (nb[..., 0] < cfg.height) & (nb[..., 1] >= 0) & (nb[..., 1] < cfg.width)
    )
    obj = grid.lookup(occ.objects, nb, -1)
    has_obj = obj >= 0
    agent_here = grid.lookup(occ.agents, nb, -1) >= 0
    walk = grid.lookup(occ.walkable, nb, False) & ~agent_here & inside
    terr = grid.lookup(ter.terrain, nb, T.DEEP_WATER)
    water = (terr == T.DEEP_WATER) | (terr == T.SHALLOW_WATER)
    ground = grid.lookup(res.ground, nb, 0.0)  # [A, 5, K]
    veg = grid.lookup(res.vegetation, nb, 0.0)
    wood = grid.lookup(res.wood, nb, 0.0)
    stone = grid.lookup(res.stone, nb, 0.0)
    ore = grid.lookup(res.ore, nb, 0.0)
    marks = grid.lookup(res.marks, nb, 0) > 0
    oi = jnp.maximum(obj, 0)
    movable = has_obj & ~ob.joints[oi].any(-1)

    cap = biology.carry_capacity(cfg, ag.traits)
    load = biology.carried_mass(state)
    free_cap = cap - load
    inv = ag.inventory
    holding = ag.held_object >= 0
    not_here = jnp.arange(5)[None, :] != D.HERE
    here_only = jnp.broadcast_to(jnp.arange(5)[None, :] == D.HERE, (a, 5))

    # Per-kind availability at each neighbour tile (ground stock or source).
    avail = jnp.stack(
        [ground[..., 0] + veg, ground[..., 1] + jnp.where(water, 1.0, 0.0),
         ground[..., 2] + wood, ground[..., 3] + stone, ground[..., 4] + ore], axis=-1
    ) > 0
    avail = avail & inside[..., None] & ~has_obj[..., None]
    graze = ((veg > 0) | (ground[..., 0] > 0)) & inside
    adjacent_agents = agent_present & (agents_feat[..., spec.AgentFeature.ADJACENT] > 0)

    dirs = {}
    dirs[AT.NO_OP] = here_only
    dirs[AT.MOVE] = walk & not_here
    dirs[AT.TURN] = jnp.broadcast_to(
        (jnp.arange(5) >= D.RIGHT)[None, :], (a, 5))
    dirs[AT.REST] = here_only
    dirs[AT.CONSUME] = here_only | graze | (water & not_here)
    dirs[AT.PICK_UP] = (movable & not_here & (free_cap[:, None] > 0)) | (
        avail.any(-1) & (free_cap[:, None] > 0))
    dirs[AT.DROP] = inside & (here_only | ~agent_here) & ((inv.sum(-1) > 0) | holding)[:, None]
    dirs[AT.TRANSFER] = here_only & adjacent_agents.any(-1)[:, None]
    dirs[AT.PUSH] = has_obj & not_here
    dirs[AT.ATTACH] = has_obj & not_here
    dirs[AT.DETACH] = has_obj & not_here & ob.joints[oi].any(-1)
    mat_inv = inv[:, spec.ItemKind.WOOD:] >= cfg.form_amount  # [A, 3]
    free_tile = inside & ~has_obj & ~agent_here & not_here
    dirs[AT.MODIFY] = (has_obj & not_here) | (free_tile & mat_inv.any(-1)[:, None])
    ready = biology.reproduction_ready(cfg, ag)
    dirs[AT.REPRODUCE] = here_only & (ready & (walk & not_here).any(-1))[:, None]
    dirs[AT.WRITE] = inside
    dirs[AT.READ] = inside & marks
    direction = jnp.stack([dirs[t] for t in AT], axis=1)  # [A, 15, 5]

    p = spec.NUM_PARAMETERS
    pid = jnp.arange(p)[None, :]
    zero_only = jnp.broadcast_to(pid == 0, (a, p))
    none_p = jnp.zeros((a, p), bool)
    kinds = jnp.concatenate([inv > 0, jnp.zeros((a, p - spec.NUM_ITEM_KINDS), bool)], -1)
    kinds = kinds.at[:, spec.PARAM_HELD_OBJECT].set(holding)
    params = {t: zero_only for t in AT}
    params[AT.CONSUME] = jnp.stack(
        [inv[:, 0] > 0, inv[:, 1] > 0, graze.any(-1), (water & not_here).any(-1)]
        + [jnp.zeros((a,), bool)] * (p - 4), -1)
    pick_kind = avail.any(1)
    params[AT.PICK_UP] = jnp.concatenate(
        [pick_kind, jnp.zeros((a, p - spec.NUM_ITEM_KINDS), bool)], -1
    ) | ((pid == 0) & (movable & not_here).any(-1)[:, None])
    params[AT.DROP] = kinds
    params[AT.TRANSFER] = kinds
    side = (pid >= D.FORWARD) & (pid <= D.LEFT)
    params[AT.ATTACH] = jnp.broadcast_to(side, (a, p))
    params[AT.DETACH] = jnp.broadcast_to(side, (a, p))
    reshape = ((pid < spec.NUM_GEOMETRIES) | (pid == spec.PARAM_DISASSEMBLE)) & (
        has_obj & not_here).any(-1)[:, None]
    form = jnp.concatenate(
        [jnp.zeros((a, 1), bool), mat_inv, jnp.zeros((a, p - spec.NUM_MATERIALS), bool)], -1
    ) & free_tile.any(-1)[:, None]
    params[AT.MODIFY] = reshape | form
    params[AT.WRITE] = jnp.ones((a, p), bool)
    parameter = jnp.stack([params[t] for t in AT], axis=1)  # [A, 15, P]

    type_ok = direction.any(-1) & parameter.any(-1)
    type_ok = type_ok.at[:, AT.TRANSFER].set(
        type_ok[:, AT.TRANSFER] & adjacent_agents.any(-1)
    )
    type_ok = type_ok & alive[:, None]
    # Dead rows: only NO_OP so samplers never see an all-false distribution.
    type_ok = type_ok.at[:, AT.NO_OP].set(True)
    direction = direction & alive[:, None, None]
    direction = direction.at[:, AT.NO_OP, D.HERE].set(True)
    parameter = parameter & alive[:, None, None]
    parameter = parameter.at[:, AT.NO_OP, 0].set(True)
    del none_p
    return ActionMask(
        action_type=type_ok,
        direction=direction,
        parameter=parameter,
        target=adjacent_agents & alive[:, None],
    )
