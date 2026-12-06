"""Simultaneous action resolution.

Every agent submits one action per tick. Actions are resolved in fixed
sub-phases. Within a sub-phase all agents act simultaneously on the same
snapshot, and contention is settled without reference to array order:

1. TURN, then MOVE: movers that contest a tile are ranked by a fresh random
   priority permutation drawn each tick. Moves into tiles held by stationary
   agents fail, as do head-on swaps. Chains and rotations are resolved to a
   fixed point.
2. PUSH: the forces on each rigid object group (connected by joints) are summed
   per axis. A group moves one tile if the net force exceeds its friction
   resistance and every destination tile is free. Groups that would collide
   are all cancelled.
3. CONSUME: shared food sources are split in proportion to demand.
4. PICK_UP: unique objects go to the highest-priority claimant. Divisible
   stocks are split in proportion to demand and capped by carry capacity.
5. TRANSFER: one unit per giver. Receivers' incoming flow is scaled to their
   free capacity.
6. DROP and MODIFY(form): tile claims use priority. Bulk drops add up.
7. MODIFY(reshape / disassemble): per-object priority.
8. ATTACH / DETACH: each rigid group joins at most one merge per tick, so the
   group size bound is exact. DETACH beats ATTACH on the same joint.
9. WRITE / READ: the highest-priority writer wins a tile.

Each sub-phase rereads the state left by the previous one. Each agent performs
exactly one action, so sub-phase order only matters across agents (for
example, receiving a transfer after picking something up). Quantities are
clamped at zero and every unit taken is credited somewhere, so resources are
never duplicated.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from simulation import spec

from . import biology, grid
from .config import Trait, WorldConfig
from .state import F32, I32, ORIENT_DELTA, WorldState, in_bounds

AT = spec.ActionType
D = spec.Direction
K = spec.ItemKind
T = spec.TerrainType


class Outcome(NamedTuple):
    success: jax.Array  # bool[A]
    cost: jax.Array  # float32[A] energy for attempts (+ success extras)
    target: jax.Array  # int32[A] event target (agent id / object slot)
    amount: jax.Array  # float32[A] quantity moved / consumed
    tool_broke: jax.Array  # bool[A]


def empty_outcome(cfg: WorldConfig) -> Outcome:
    a = cfg.max_agents
    return Outcome(
        success=jnp.zeros((a,), bool),
        cost=jnp.zeros((a,), F32),
        target=jnp.full((a,), spec.INVALID_ID, I32),
        amount=jnp.zeros((a,), F32),
        tool_broke=jnp.zeros((a,), bool),
    )


def merge(out: Outcome, mask, success=None, target=None, amount=None, broke=None) -> Outcome:
    def sel(new, old):
        return old if new is None else jnp.where(mask, new, old)

    return Outcome(
        success=sel(success, out.success),
        cost=out.cost,
        target=sel(target, out.target),
        amount=sel(amount, out.amount),
        tool_broke=sel(broke, out.tool_broke),
    )


# ---------------------------------------------------------------------------
# Generic contention helpers.


def flat_index(cfg: WorldConfig, pos: jax.Array) -> jax.Array:
    return pos[..., 0] * cfg.width + pos[..., 1]


def claim_winners(index: jax.Array, active: jax.Array, prio: jax.Array, size: int) -> jax.Array:
    """Per contested resource ``index``, the active claimant with max ``prio`` wins."""
    idx = jnp.where(active, index, size)
    best = jnp.full((size + 1,), -1, I32).at[idx].max(jnp.where(active, prio, -1))
    return active & (best[idx] == prio)


def proportional_grant(
    index: jax.Array, active: jax.Array, demand: jax.Array, supply: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Split ``supply[index]`` among claimants in proportion to demand.

    Returns (grant per claimant, total taken per index cell).
    """
    size = supply.shape[0]
    idx = jnp.where(active, index, size)
    demand = jnp.where(active, jnp.maximum(demand, 0.0), 0.0)
    total = jnp.zeros((size + 1,), F32).at[idx].add(demand)
    avail = jnp.concatenate([jnp.maximum(supply, 0.0), jnp.zeros((1,), F32)])
    ratio = jnp.where(total > 0, jnp.minimum(1.0, avail / jnp.maximum(total, 1e-12)), 0.0)
    grant = demand * ratio[idx]
    taken = jnp.zeros((size + 1,), F32).at[idx].add(grant)[:size]
    return grant, jnp.minimum(taken, jnp.maximum(supply, 0.0))


# ---------------------------------------------------------------------------
# Object helpers.


def group_labels(cfg: WorldConfig, state: WorldState) -> jax.Array:
    """Connected-component label (min slot index) per object via joints.

    Joints are only honoured when reciprocal and both ends are on the map.
    Group size is bounded by ``max_attachment_group`` so the propagation
    converges within that many iterations.
    """
    ob = state.objects
    on_map = grid.objects_on_map(state)
    og = grid.object_grid(cfg, state)
    n = cfg.max_objects
    nbr_pos = ob.pos[:, None, :] + ORIENT_DELTA[None]  # [O, 4, 2]
    nbr = grid.lookup(og, nbr_pos, -1)
    opposite = jnp.array([2, 3, 0, 1])
    recip = ob.joints[jnp.maximum(nbr, 0), opposite[None, :].repeat(n, 0)]
    linked = ob.joints & (nbr >= 0) & recip & on_map[:, None]
    big = jnp.int32(n)
    label0 = jnp.where(on_map, jnp.arange(n, dtype=I32), big)

    def body(_, lab):
        nl = jnp.where(linked, lab[jnp.maximum(nbr, 0)], big)
        return jnp.minimum(lab, nl.min(-1))

    return jax.lax.fori_loop(0, cfg.max_attachment_group, body, label0)


def clear_joints_of(cfg: WorldConfig, state: WorldState, remove: jax.Array) -> WorldState:
    """Drop every joint touching objects in ``remove`` (bool[O]), both sides."""
    ob = state.objects
    og = grid.object_grid(cfg, state)
    nbr = grid.lookup(og, ob.pos[:, None, :] + ORIENT_DELTA[None], -1)
    touching = (nbr >= 0) & remove[jnp.maximum(nbr, 0)]
    joints = ob.joints & ~touching & ~remove[:, None]
    return state._replace(objects=ob._replace(joints=joints))


def tool_power(cfg: WorldConfig, state: WorldState) -> jax.Array:
    """Effective cutting/splitting power of each agent's held object (or hand)."""
    ag, ob = state.agents, state.objects
    held = ag.held_object
    hi = jnp.maximum(held, 0)
    hard = jnp.asarray(cfg.materials.hardness, F32)[ob.material[hi]]
    sharp = jnp.asarray(cfg.geometries.sharpness, F32)[ob.geometry[hi]]
    power = cfg.tool_gain * hard * sharp
    return jnp.where(held >= 0, jnp.maximum(power, cfg.hand_hardness), cfg.hand_hardness)


# ---------------------------------------------------------------------------
# Phases.


def sanitize(cfg: WorldConfig, state: WorldState, act) -> tuple:
    """Clip action fields into range; dead slots and invalid codes become NO_OP."""
    alive = state.agents.alive
    atype = jnp.asarray(act.action_type, I32)
    valid = (atype >= 0) & (atype < spec.NUM_ACTION_TYPES) & alive
    atype = jnp.where(valid, atype, AT.NO_OP)
    direction = jnp.asarray(act.direction, I32)
    direction = jnp.where((direction >= 0) & (direction < spec.NUM_DIRECTIONS), direction, -1)
    param = jnp.asarray(act.parameter, I32)
    param = jnp.where((param >= 0) & (param < spec.NUM_PARAMETERS), param, -1)
    target = jnp.asarray(act.target_id, I32)
    target = jnp.where((target >= 0) & (target < cfg.max_nearby_agents), target, -1)
    sym = jnp.asarray(act.emitted_symbol, I32)
    sym = jnp.where((sym >= 0) & (sym < spec.NUM_SYMBOLS) & alive, sym, spec.NO_SYMBOL)
    # Out-of-range direction/parameter invalidates the action (it fails, still costs).
    return atype, direction, param, target, sym


def resolve_movement(cfg, state, atype, direction, prio, out: Outcome):
    ag = state.agents
    a = cfg.max_agents
    # TURN.
    turning = (atype == AT.TURN) & (direction >= D.RIGHT)
    orient = jnp.where(turning, (ag.orientation + direction - 1) % 4, ag.orientation)
    out = merge(out, atype == AT.TURN, success=turning)

    # MOVE.
    occ = grid.occupancy(cfg, state)
    absdir = (ag.orientation + direction - 1) % 4
    wants = (atype == AT.MOVE) & (direction >= D.FORWARD)
    target = ag.pos + ORIENT_DELTA[jnp.clip(absdir, 0, 3)]
    ok = wants & in_bounds(cfg, target) & grid.lookup(occ.walkable, target, False)
    tidx = flat_index(cfg, jnp.where(ok[:, None], target, 0))
    hw = cfg.height * cfg.width
    moving = claim_winners(tidx, ok, prio, hw)

    occupant = grid.lookup(occ.agents, target, -1)
    slots = jnp.arange(a)

    def cond(c):
        return c[1]

    def body(c):
        mv, _ = c
        stay = ag.alive & ~mv
        stay_grid = grid.scatter_grid(cfg, ag.pos, stay) >= 0
        blocked = grid.lookup(stay_grid, target, True)
        j = jnp.maximum(occupant, 0)
        swap = (occupant >= 0) & mv[j] & jnp.all(target[j] == ag.pos, -1) & (occupant != slots)
        new = mv & ~blocked & ~swap
        return new, jnp.any(new != mv)

    moving, _ = jax.lax.while_loop(cond, body, (moving, jnp.array(True)))
    pos = jnp.where(moving[:, None], target, ag.pos)

    elev = state.terrain.elevation
    climb = jnp.maximum(grid.lookup(elev, target, 0.0) - grid.lookup(elev, ag.pos, 0.0), 0.0)
    wading = grid.lookup(state.terrain.terrain, target, -1) == T.SHALLOW_WATER
    load = biology.carried_mass(state)
    extra = (
        cfg.slope_cost * climb
        + jnp.where(wading, cfg.shallow_water_cost, 0.0)
        + cfg.carry_cost * load
    ) * ag.traits[:, Trait.BODY_MASS]
    out = merge(out, atype == AT.MOVE, success=moving)
    out = out._replace(cost=out.cost + jnp.where(moving, extra, 0.0))
    state = state._replace(agents=ag._replace(pos=pos, orientation=orient))
    return state, out


def interaction_tiles(cfg, state, direction):
    ag = state.agents
    absdir = (ag.orientation + direction - 1) % 4
    delta = jnp.where((direction >= D.FORWARD)[:, None], ORIENT_DELTA[jnp.clip(absdir, 0, 3)], 0)
    tile = ag.pos + delta
    return tile, in_bounds(cfg, tile) & (direction >= 0), absdir


def resolve_push(cfg, state, atype, direction, prio, out: Outcome):
    ag, ob = state.agents, state.objects
    n = cfg.max_objects
    tile, tok, absdir = interaction_tiles(cfg, state, direction)
    og = grid.object_grid(cfg, state)
    obj = grid.lookup(og, tile, -1)
    pushing = (atype == AT.PUSH) & (direction >= D.FORWARD) & tok & (obj >= 0)
    labels = group_labels(cfg, state)
    glabel = jnp.where(pushing, labels[jnp.maximum(obj, 0)], n)
    force = cfg.push_force * ag.traits[:, Trait.STRENGTH]
    # Force per group per absolute direction (N, E, S, W).
    gidx = jnp.where(pushing, glabel, n)
    fmat = jnp.zeros((n + 1, 4), F32).at[gidx, jnp.clip(absdir, 0, 3)].add(
        jnp.where(pushing, force, 0.0))[:n]
    net_v = fmat[:, 2] - fmat[:, 0]  # +south
    net_h = fmat[:, 1] - fmat[:, 3]  # +east
    use_v = jnp.abs(net_v) >= jnp.abs(net_h)
    mag = jnp.where(use_v, jnp.abs(net_v), jnp.abs(net_h))
    gdir = jnp.where(use_v, jnp.where(net_v > 0, 2, 0), jnp.where(net_h > 0, 1, 3))

    on_map = grid.objects_on_map(state)
    terr = grid.lookup(state.terrain.terrain, ob.pos, T.GRASSLAND)
    on_water = (terr == T.DEEP_WATER) | (terr == T.SHALLOW_WATER)
    fric = jnp.where(on_water, cfg.water_friction,
                     jnp.asarray(cfg.materials.friction, F32)[ob.material])
    lab_idx = jnp.where(on_map, labels, n)
    resist = jnp.zeros((n + 1,), F32).at[lab_idx].add(jnp.where(on_map, ob.mass * fric, 0.0))[:n]
    gmove = (mag > resist) & (mag > 0)

    # Per object proposed motion.
    my_lab = jnp.clip(labels, 0, n - 1)
    moves = on_map & gmove[my_lab]
    newpos = ob.pos + jnp.where(moves[:, None], ORIENT_DELTA[gdir[my_lab]], 0)
    # Destination validity (per member).
    occ = grid.occupancy(cfg, state)
    dest_obj = grid.lookup(og, newpos, -1)
    other_obj = (dest_obj >= 0) & (labels[jnp.maximum(dest_obj, 0)] != labels)
    dest_agent = grid.lookup(occ.agents, newpos, -1) >= 0
    dest_terr = grid.lookup(state.terrain.terrain, newpos, T.DEEP_WATER)
    floats = grid.object_floats(cfg, ob.material, ob.geometry)
    sink_ok = (dest_terr != T.DEEP_WATER) | floats
    carrying = grid.lookup(occ.agents, ob.pos, -1) >= 0  # agent standing on a raft member
    bad = moves & (~in_bounds(cfg, newpos) | other_obj | dest_agent | ~sink_ok | carrying)
    group_bad = jnp.zeros((n + 1,), bool).at[jnp.where(bad, labels, n)].max(bad)[:n]
    moves = moves & ~group_bad[my_lab]
    # Collisions between distinct moving groups.
    hw = cfg.height * cfg.width
    didx = jnp.where(moves, flat_index(cfg, jnp.where(moves[:, None], newpos, 0)), hw)
    counts = jnp.zeros((hw + 1,), I32).at[didx].add(1)
    collide = moves & (counts[didx] > 1)
    group_col = jnp.zeros((n + 1,), bool).at[jnp.where(collide, labels, n)].max(collide)[:n]
    moves = moves & ~group_col[my_lab]
    final = jnp.where(moves[:, None], newpos, ob.pos)
    moved_group = jnp.zeros((n + 1,), bool).at[jnp.where(moves, labels, n)].max(moves)[:n]

    success = pushing & moved_group[jnp.clip(glabel, 0, n - 1)]
    out = merge(out, atype == AT.PUSH, success=success, target=jnp.where(pushing, obj, -1))
    state = state._replace(objects=ob._replace(pos=final))
    return state, out


def resolve_consume(cfg, state, atype, direction, param, out: Outcome):
    ag, res = state.agents, state.resources
    acting = atype == AT.CONSUME
    tile, tok, _ = interaction_tiles(cfg, state, direction)
    e_room = jnp.maximum(cfg.max_energy - ag.energy, 0.0) / cfg.food_energy
    h_room = jnp.maximum(cfg.max_hydration - ag.hydration, 0.0) / cfg.water_hydration
    inv = ag.inventory

    eat_inv = acting & (param == 0)
    amt0 = jnp.where(eat_inv, jnp.minimum(jnp.minimum(cfg.bite_size, inv[:, K.FOOD]), e_room), 0)
    drink_inv = acting & (param == 1)
    amt1 = jnp.where(
        drink_inv, jnp.minimum(jnp.minimum(cfg.drink_size, inv[:, K.WATER]), h_room), 0)

    graze = acting & (param == 2) & tok
    hw = cfg.height * cfg.width
    tidx = flat_index(cfg, jnp.where(tok[:, None], tile, 0))
    ground_food = res.ground[..., K.FOOD].reshape(-1)
    veg = res.vegetation.reshape(-1)
    supply = ground_food + veg
    demand = jnp.minimum(cfg.bite_size, e_room)
    amt2, taken = proportional_grant(tidx, graze, demand, supply)
    from_ground = jnp.minimum(taken, ground_food)
    from_veg = taken - from_ground
    ground = res.ground.at[..., K.FOOD].set(
        jnp.maximum(ground_food - from_ground, 0.0).reshape(cfg.height, cfg.width))
    vegetation = jnp.maximum(veg - from_veg, 0.0).reshape(cfg.height, cfg.width)

    terr = grid.lookup(state.terrain.terrain, tile, T.GRASSLAND)
    water_tile = (terr == T.DEEP_WATER) | (terr == T.SHALLOW_WATER)
    drink = acting & (param == 3) & tok & water_tile & (direction >= D.HERE)
    amt3 = jnp.where(drink, jnp.minimum(cfg.drink_size, h_room), 0.0)

    food = amt0 + amt2
    water = amt1 + amt3
    inv = inv.at[:, K.FOOD].add(-amt0).at[:, K.WATER].add(-amt1)
    energy = jnp.minimum(ag.energy + food * cfg.food_energy, cfg.max_energy)
    hydration = jnp.minimum(ag.hydration + water * cfg.water_hydration, cfg.max_hydration)
    success = acting & ((food + water) > 0)
    out = merge(out, acting, success=success, amount=food + water)
    del hw
    state = state._replace(
        agents=ag._replace(inventory=jnp.maximum(inv, 0.0), energy=energy, hydration=hydration),
        resources=res._replace(ground=ground, vegetation=vegetation),
    )
    return state, out


def resolve_pickup(cfg, state, atype, direction, param, prio, out: Outcome):
    ag, ob, res = state.agents, state.objects, state.resources
    acting = atype == AT.PICK_UP
    tile, tok, _ = interaction_tiles(cfg, state, direction)
    og = grid.object_grid(cfg, state)
    obj = grid.lookup(og, tile, -1)
    oi = jnp.maximum(obj, 0)
    cap = biology.carry_capacity(cfg, ag.traits)
    free = jnp.maximum(cap - biology.carried_mass(state), 0.0)

    # (a) unique objects.
    want_obj = acting & tok & (obj >= 0) & (direction >= D.FORWARD)
    occupied = grid.agent_grid(cfg, state) >= 0
    nobody_on = ~grid.lookup(occupied, tile, False)  # cannot lift a raft someone stands on
    liftable = (want_obj & nobody_on & (ag.held_object < 0) & ~ob.joints[oi].any(-1)
                & (ob.mass[oi] <= free))
    got = claim_winners(obj, liftable, prio, cfg.max_objects)
    held_by = ob.held_by.at[jnp.where(got, obj, cfg.max_objects)].set(
        jnp.arange(cfg.max_agents, dtype=I32), mode="drop")
    opos = ob.pos.at[jnp.where(got, obj, cfg.max_objects)].set(spec.INVALID_ID, mode="drop")
    held = jnp.where(got, obj, ag.held_object)

    # (b) divisible stocks: ground first, then the natural source.
    bulk = acting & tok & (obj < 0) & (param >= 0) & (param < spec.NUM_ITEM_KINDS)
    kind = jnp.clip(param, 0, spec.NUM_ITEM_KINDS - 1)
    hw = cfg.height * cfg.width
    tidx = flat_index(cfg, jnp.where(tok[:, None], tile, 0))
    terrain = state.terrain.terrain.reshape(-1)
    water_tile = (terrain == T.DEEP_WATER) | (terrain == T.SHALLOW_WATER)
    sources = [
        res.vegetation.reshape(-1),
        jnp.where(water_tile, jnp.inf, 0.0),
        res.wood.reshape(-1),
        res.stone.reshape(-1),
        res.ore.reshape(-1),
    ]
    target_hardness = jnp.asarray([0.0, 0.0] + list(cfg.materials.hardness[1:]), F32)
    power = tool_power(cfg, state)
    yield_mult = jnp.where(
        kind >= K.WOOD,
        jnp.clip(power / jnp.maximum(target_hardness[kind], 1e-3), 0.1, 3.0),
        1.0,
    )
    demand = jnp.minimum(cfg.harvest_amount * yield_mult, free)
    ground = res.ground
    new_sources = []
    grant_total = jnp.zeros((cfg.max_agents,), F32)
    for k in range(spec.NUM_ITEM_KINDS):
        act_k = bulk & (kind == k)
        g_flat = ground[..., k].reshape(-1)
        src = sources[k]
        supply = g_flat + jnp.where(jnp.isinf(src), 1e9, src)
        grant, taken = proportional_grant(tidx, act_k, demand, supply)
        from_ground = jnp.minimum(taken, g_flat)
        ground = ground.at[..., k].set(
            jnp.maximum(g_flat - from_ground, 0.0).reshape(cfg.height, cfg.width))
        src_taken = taken - from_ground
        new_src = jnp.where(jnp.isinf(src), src, jnp.maximum(src - src_taken, 0.0))
        new_sources.append(new_src.reshape(cfg.height, cfg.width))
        grant_total = grant_total + jnp.where(act_k, grant, 0.0)
    inv = ag.inventory + jax.nn.one_hot(kind, spec.NUM_ITEM_KINDS, dtype=F32) * grant_total[:, None]

    # Tool wear for hard-material harvesting.
    used_tool = bulk & (kind >= K.WOOD) & (ag.held_object >= 0) & (grant_total > 0)
    hi = jnp.maximum(ag.held_object, 0)
    wear = jnp.where(used_tool, cfg.tool_wear * target_hardness[kind] * 10.0, 0.0)
    dur = ob.durability.at[jnp.where(used_tool, hi, cfg.max_objects)].add(-wear, mode="drop")
    broke = used_tool & (dur[hi] <= 0.0)
    del hw

    success = got | (grant_total > 0)
    out = merge(out, acting, success=success,
                target=jnp.where(got, obj, -1), amount=jnp.where(got, ob.mass[oi], grant_total),
                broke=broke)
    state = state._replace(
        agents=ag._replace(inventory=inv, held_object=held),
        objects=ob._replace(held_by=held_by, pos=opos, durability=dur),
        resources=res._replace(
            ground=ground, vegetation=new_sources[0], wood=new_sources[2],
            stone=new_sources[3], ore=new_sources[4]),
    )
    state = destroy_held(cfg, state, broke)
    return state, out


def destroy_held(cfg, state, mask):
    """Destroy agents' held objects where ``mask``; material goes to the agent's tile."""
    ag, ob, res = state.agents, state.objects, state.resources
    hi = jnp.maximum(ag.held_object, 0)
    mask = mask & (ag.held_object >= 0)
    kind = material_kind(ob.material[hi])
    r = jnp.where(mask, ag.pos[:, 0], cfg.height)
    c = jnp.where(mask, ag.pos[:, 1], cfg.width)
    ground = res.ground.at[r, c, kind].add(jnp.where(mask, ob.mass[hi], 0.0), mode="drop")
    idx = jnp.where(mask, hi, cfg.max_objects)
    alive = ob.alive.at[idx].set(False, mode="drop")
    held_by = ob.held_by.at[idx].set(spec.INVALID_ID, mode="drop")
    mass = ob.mass.at[idx].set(0.0, mode="drop")
    held = jnp.where(mask, spec.INVALID_ID, ag.held_object)
    return state._replace(
        agents=ag._replace(held_object=held),
        objects=ob._replace(alive=alive, held_by=held_by, mass=mass),
        resources=res._replace(ground=ground),
    )


def material_kind(material: jax.Array) -> jax.Array:
    """MaterialId -> ItemKind (WOOD->WOOD, STONE->STONE, ORE->ORE)."""
    return jnp.clip(material + (K.WOOD - spec.MaterialId.WOOD), K.WOOD, K.ORE)


def resolve_transfer(cfg, state, atype, param, target, nearby_slots, out: Outcome, prio):
    ag, ob = state.agents, state.objects
    a = cfg.max_agents
    acting = atype == AT.TRANSFER
    recv = jnp.where(target >= 0, nearby_slots[jnp.arange(a), jnp.maximum(target, 0)], -1)
    r = jnp.maximum(recv, 0)
    adjacent = jnp.max(jnp.abs(ag.pos[r] - ag.pos), axis=-1) <= 1
    ok = acting & (recv >= 0) & ag.alive[r] & adjacent & (recv != jnp.arange(a))
    cap = biology.carry_capacity(cfg, ag.traits)
    free = jnp.maximum(cap - biology.carried_mass(state), 0.0)

    # Bulk.
    bulk = ok & (param >= 0) & (param < spec.NUM_ITEM_KINDS)
    kind = jnp.clip(param, 0, spec.NUM_ITEM_KINDS - 1)
    amt = jnp.where(bulk, jnp.minimum(cfg.transfer_amount, ag.inventory[jnp.arange(a), kind]), 0.0)
    ridx = jnp.where(bulk, recv, a)
    incoming = jnp.zeros((a + 1,), F32).at[ridx].add(amt)[:a]
    scale = jnp.where(incoming > 0, jnp.minimum(1.0, free / jnp.maximum(incoming, 1e-12)), 0.0)
    amt = amt * scale[r]
    onehot = jax.nn.one_hot(kind, spec.NUM_ITEM_KINDS, dtype=F32) * amt[:, None]
    inv = ag.inventory - onehot
    inv = inv + jnp.zeros((a + 1, spec.NUM_ITEM_KINDS), F32).at[ridx].add(onehot)[:a]

    # Held object.
    give_obj = ok & (param == spec.PARAM_HELD_OBJECT) & (ag.held_object >= 0)
    hi = jnp.maximum(ag.held_object, 0)
    fits = give_obj & (ag.held_object[r] < 0) & (ob.mass[hi] <= free[r])
    won = claim_winners(recv, fits, prio, a)
    new_holder = jnp.where(won, recv, -1)
    held = jnp.where(won, spec.INVALID_ID, ag.held_object)
    held = held.at[jnp.where(won, recv, a)].set(ag.held_object, mode="drop")
    held_by = ob.held_by.at[jnp.where(won, hi, cfg.max_objects)].set(new_holder, mode="drop")

    success = (bulk & (amt > 0)) | won
    ids = jnp.where(recv >= 0, ag.agent_id[r], spec.INVALID_ID)
    out = merge(out, acting, success=success, target=ids,
                amount=jnp.where(won, ob.mass[hi], amt))
    state = state._replace(
        agents=ag._replace(inventory=jnp.maximum(inv, 0.0), held_object=held),
        objects=ob._replace(held_by=held_by),
    )
    return state, out


def resolve_place(cfg, state, atype, direction, param, prio, out: Outcome):
    """DROP (bulk and held object) and MODIFY(form) on empty tiles."""
    ag, ob, res = state.agents, state.objects, state.resources
    a, n = cfg.max_agents, cfg.max_objects
    tile, tok, _ = interaction_tiles(cfg, state, direction)
    occ = grid.occupancy(cfg, state)
    terr = grid.lookup(state.terrain.terrain, tile, T.DEEP_WATER)
    deep = terr == T.DEEP_WATER
    has_obj = grid.lookup(occ.objects, tile, -1) >= 0
    has_agent = grid.lookup(occ.agents, tile, -1) >= 0

    # Bulk drop: any in-bounds non-deep tile; additive, no contention.
    drop = atype == AT.DROP
    bulk = drop & tok & ~deep & (param >= 0) & (param < spec.NUM_ITEM_KINDS)
    kind = jnp.clip(param, 0, spec.NUM_ITEM_KINDS - 1)
    amt = jnp.where(bulk, jnp.minimum(cfg.drop_amount, ag.inventory[jnp.arange(a), kind]), 0.0)
    inv = ag.inventory - jax.nn.one_hot(kind, spec.NUM_ITEM_KINDS, dtype=F32) * amt[:, None]
    r = jnp.where(bulk, tile[:, 0], cfg.height)
    c = jnp.where(bulk, tile[:, 1], cfg.width)
    ground = res.ground.at[r, c, kind].add(amt, mode="drop")

    # Object placement candidates: held-object drop or form-from-material.
    hi = jnp.maximum(ag.held_object, 0)
    free_tile = tok & (direction >= D.FORWARD) & ~has_obj & ~has_agent
    place = drop & (param == spec.PARAM_HELD_OBJECT) & (ag.held_object >= 0) & free_tile
    place = place & (~deep | grid.object_floats(cfg, ob.material[hi], ob.geometry[hi]))
    mat = jnp.clip(param, 1, spec.NUM_MATERIALS - 1)
    mkind = material_kind(mat)
    has_mat = ag.inventory[jnp.arange(a), mkind] >= cfg.form_amount
    form = (atype == AT.MODIFY) & free_tile & (param >= 1) & (param < spec.NUM_MATERIALS) & has_mat
    form = form & (~deep | grid.object_floats(cfg, mat, jnp.zeros_like(mat)))
    hw = cfg.height * cfg.width
    tidx = flat_index(cfg, jnp.where(free_tile[:, None], tile, 0))
    win = claim_winners(tidx, place | form, prio, hw)
    place = place & win
    form = form & win

    # Allocate object slots to formers in priority order.
    free_slots = ~ob.alive
    order = jnp.argsort(-jnp.where(form, prio, -1))  # formers first, by priority
    rank = jnp.zeros((a,), I32).at[order].set(jnp.arange(a, dtype=I32))
    slot_list = jnp.argsort(~free_slots)  # free slots first (stable)
    nfree = free_slots.sum()
    form = form & (rank < nfree)
    new_slot = jnp.where(form, slot_list[jnp.clip(rank, 0, n - 1)], n)

    inv = inv - jax.nn.one_hot(mkind, spec.NUM_ITEM_KINDS, dtype=F32) * jnp.where(
        form, cfg.form_amount, 0.0)[:, None]
    strength = jnp.asarray(cfg.materials.strength, F32)[mat]
    ob = ob._replace(
        alive=ob.alive.at[new_slot].set(True, mode="drop"),
        pos=ob.pos.at[new_slot].set(tile, mode="drop"),
        material=ob.material.at[new_slot].set(mat, mode="drop"),
        geometry=ob.geometry.at[new_slot].set(spec.Geometry.BLOCK, mode="drop"),
        mass=ob.mass.at[new_slot].set(cfg.form_amount, mode="drop"),
        durability=ob.durability.at[new_slot].set(
            cfg.durability_per_strength * strength * cfg.form_amount, mode="drop"),
        held_by=ob.held_by.at[new_slot].set(spec.INVALID_ID, mode="drop"),
        joints=ob.joints.at[new_slot].set(False, mode="drop"),
    )
    pidx = jnp.where(place, hi, n)
    ob = ob._replace(
        pos=ob.pos.at[pidx].set(tile, mode="drop"),
        held_by=ob.held_by.at[pidx].set(spec.INVALID_ID, mode="drop"),
        joints=ob.joints.at[pidx].set(False, mode="drop"),
    )
    held = jnp.where(place, spec.INVALID_ID, ag.held_object)

    out = merge(out, drop, success=(bulk & (amt > 0)) | place,
                target=jnp.where(place, ag.held_object, -1), amount=amt)
    is_form = (atype == AT.MODIFY) & (grid.lookup(occ.objects, tile, -1) < 0)
    out = merge(out, is_form, success=form, target=jnp.where(form, new_slot, -1),
                amount=jnp.where(form, cfg.form_amount, 0.0))
    state = state._replace(
        agents=ag._replace(inventory=jnp.maximum(inv, 0.0), held_object=held),
        objects=ob,
        resources=res._replace(ground=ground),
    )
    return state, out


def resolve_modify_object(cfg, state, atype, direction, param, prio, out: Outcome):
    """MODIFY on an existing object: reshape or disassemble."""
    ob, res = state.objects, state.resources
    n = cfg.max_objects
    tile, tok, _ = interaction_tiles(cfg, state, direction)
    og = grid.object_grid(cfg, state)
    obj = grid.lookup(og, tile, -1)
    acting = (atype == AT.MODIFY) & tok & (direction >= D.FORWARD) & (obj >= 0)
    nobody_on = grid.lookup(grid.agent_grid(cfg, state), tile, -1) < 0
    mass_before = ob.mass
    reshape = acting & (param >= 0) & (param < spec.NUM_GEOMETRIES)
    dis = acting & (param == spec.PARAM_DISASSEMBLE) & nobody_on
    win = claim_winners(obj, reshape | dis, prio, n)
    reshape, dis = reshape & win, dis & win
    oi = jnp.maximum(obj, 0)
    geometry = ob.geometry.at[jnp.where(reshape, obj, n)].set(param, mode="drop")
    # Disassembly returns the full mass to the ground of the object's tile.
    kind = material_kind(ob.material[oi])
    r = jnp.where(dis, tile[:, 0], cfg.height)
    c = jnp.where(dis, tile[:, 1], cfg.width)
    ground = res.ground.at[r, c, kind].add(jnp.where(dis, ob.mass[oi], 0.0), mode="drop")
    remove = jnp.zeros((n,), bool).at[jnp.where(dis, obj, n)].set(True, mode="drop")
    state = state._replace(objects=ob._replace(geometry=geometry))
    state = clear_joints_of(cfg, state, remove)
    ob = state.objects
    state = state._replace(
        objects=ob._replace(
            alive=ob.alive & ~remove,
            pos=jnp.where(remove[:, None], spec.INVALID_ID, ob.pos),
            mass=jnp.where(remove, 0.0, ob.mass),
        ),
        resources=res._replace(ground=ground),
    )
    out = merge(out, acting, success=reshape | dis, target=obj,
                amount=jnp.where(dis, mass_before[oi], 0.0))
    return state, out


def resolve_joints(cfg, state, atype, direction, param, prio, out: Outcome):
    ag, ob = state.agents, state.objects
    n = cfg.max_objects
    tile, tok, _ = interaction_tiles(cfg, state, direction)
    og = grid.object_grid(cfg, state)
    x = grid.lookup(og, tile, -1)
    k = (ag.orientation + param - 1) % 4  # absolute joint direction from X
    side_ok = (param >= D.FORWARD) & (param <= D.LEFT)
    ypos = tile + ORIENT_DELTA[jnp.clip(k, 0, 3)]
    y = grid.lookup(og, ypos, -1)
    valid = tok & (direction >= D.FORWARD) & side_ok & (x >= 0) & (y >= 0) & (x != y)
    attach = (atype == AT.ATTACH) & valid
    detach = (atype == AT.DETACH) & valid
    xi, yi = jnp.maximum(x, 0), jnp.maximum(y, 0)
    kk = jnp.clip(k, 0, 3)
    opp = (kk + 2) % 4

    labels = group_labels(cfg, state)
    on_map = grid.objects_on_map(state)
    size = jnp.zeros((n + 1,), I32).at[jnp.where(on_map, labels, n)].add(1)[:n]
    gx, gy = labels[xi], labels[yi]
    same = gx == gy
    merged = jnp.where(same, size[jnp.clip(gx, 0, n - 1)],
                       size[jnp.clip(gx, 0, n - 1)] + size[jnp.clip(gy, 0, n - 1)])
    attach = attach & (merged <= cfg.max_attachment_group)
    # Each group may take part in at most one ATTACH per tick.
    wx = claim_winners(jnp.clip(gx, 0, n - 1), attach, prio, n)
    wy = claim_winners(jnp.clip(gy, 0, n - 1), attach, prio, n)
    attach = attach & wx & wy

    joints = ob.joints
    ax = jnp.where(attach, x, n)
    ay = jnp.where(attach, y, n)
    joints = joints.at[ax, kk].set(True, mode="drop").at[ay, opp].set(True, mode="drop")
    had = ob.joints[xi, kk] & ob.joints[yi, opp]
    dx = jnp.where(detach, x, n)
    dy = jnp.where(detach, y, n)
    joints = joints.at[dx, kk].set(False, mode="drop").at[dy, opp].set(False, mode="drop")
    out = merge(out, atype == AT.ATTACH, success=attach, target=x)
    out = merge(out, atype == AT.DETACH, success=detach & had, target=x)
    return state._replace(objects=ob._replace(joints=joints)), out


def resolve_marks(cfg, state, atype, direction, param, prio, out: Outcome):
    ag, res = state.agents, state.resources
    tile, tok, _ = interaction_tiles(cfg, state, direction)
    hw = cfg.height * cfg.width
    tidx = flat_index(cfg, jnp.where(tok[:, None], tile, 0))
    write = (atype == AT.WRITE) & tok & (param >= 0)
    win = claim_winners(tidx, write, prio, hw)
    flat = res.marks.reshape(-1).at[jnp.where(win, tidx, hw)].set(param + 1, mode="drop")
    marks_before = res.marks
    read = (atype == AT.READ) & tok
    value = jnp.where(read, grid.lookup(marks_before, tile, 0), 0)
    read_value = jnp.where(atype == AT.READ, value, 0)  # cleared unless reading
    out = merge(out, atype == AT.WRITE, success=win, amount=(param + 1).astype(F32))
    out = merge(out, atype == AT.READ, success=read & (value > 0), amount=value.astype(F32))
    state = state._replace(
        resources=res._replace(marks=flat.reshape(cfg.height, cfg.width)),
        agents=ag._replace(read_value=read_value.astype(I32)),
    )
    return state, out


def shelter(cfg: WorldConfig, state: WorldState) -> jax.Array:
    """Shelter in [0, 1] per agent from objects in the 8 surrounding tiles.

    Each neighbour object contributes coverage * thermal_resistance *
    (1 - conductivity) / 8.
    """
    ob = state.objects
    og = grid.object_grid(cfg, state)
    has = og >= 0
    oi = jnp.maximum(og, 0)
    cover = jnp.asarray(cfg.geometries.coverage, F32)[ob.geometry[oi]]
    tres = jnp.asarray(cfg.materials.thermal_resistance, F32)[ob.material[oi]]
    cond = jnp.asarray(cfg.materials.conductivity, F32)[ob.material[oi]]
    per_tile = jnp.where(has, cover * tres * (1.0 - cond), 0.0)
    offs = jnp.array([[dy, dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    vals = grid.lookup(per_tile, state.agents.pos[:, None, :] + offs[None], 0.0)
    return jnp.clip(vals.sum(-1) / 8.0, 0.0, 1.0)
