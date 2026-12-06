"""CONTRACT_V0 adapter: drive the world simulation through the shared contract.

The engine keeps its own primitive physics and native types (``simulation.spec``
and ``simulation.types``). This module translates at the boundary, so
Engineers 2 and 3 can use the shared ``contracts`` package (schema 0.1.0)
without depending on engine internals.

    from simulation import contract_v0 as v0
    cfg = v0.world_config(height=64, width=64)          # engine sizes that match V0
    ccfg = v0.contract_config(cfg)                       # matching contracts.ContractConfig
    state, obs, info = v0.reset(cfg, key)
    state, obs, info, events, births = v0.step(cfg, state, action, key)
    # batched: v0.batch_reset(cfg, keys[W]), v0.batch_step(cfg, states, actions, keys[W])

Environment-documented choices (CONTRACT_V0 leaves these to the environment)
---------------------------------------------------------------------------
* Frame: V0 grids are north-up with absolute directions. The adapter keeps
  every agent's orientation at NORTH, so the native egocentric window is
  north-up and native FORWARD/RIGHT/BACK/LEFT equal N/E/S/W. Diagonal
  directions are always masked (the engine moves on a 4-neighbourhood).
* Sizes: ``contract_config(cfg)`` keeps V0's defaults except
  ``grid_channels = 23`` (``simulation.spec.SpatialChannel``),
  ``bio_dim = 12`` (``simulation.spec.BioFeature``) and ``num_parameters = 8``
  (five item kinds plus the held-object code need more than four values).
* Feature rows: the native layouts (``AgentFeature``, ``ObjectFeature``)
  zero-padded to V0's widths. Positions are (forward, right) / view_radius,
  which under the north-up frame is (-drow, dcol) / view_radius.
* Signal features: ``[drow/R, dcol/R, dist/R, 1]`` with R = ``signal_range``.
* Action types:

  ==========  =====================================================================
  NOOP        no-op
  MOVE        direction N/E/S/W
  CONSUME     parameter 0 carried food, 1 carried water, 2 graze tile, 3 drink tile;
              direction picks the tile (NONE = own tile)
  PICKUP      target = adjacent object (orthogonal) to lift it, or NO_TARGET to take
              one unit of item kind ``parameter`` from the tile in ``direction``
  DROP        parameter = item kind, or 7 = held object; direction = tile
  GIVE        target = adjacent agent; parameter = item kind or 7 = held object
  ATTACK      not simulated yet: always masked; maps to NO_OP
  MANIPULATE  with an object target: parameter 0 push (away from the agent),
              1 attach / 2 detach the target to its neighbour in ``direction``,
              3 disassemble, 4..7 reshape to geometry (parameter - 4).
              With NO_TARGET: form a new object of material ``parameter`` (1..3)
              on the empty tile in ``direction``.
  ==========  =====================================================================

  If the contract defines the proposed additions (REST, REPRODUCE, WRITE, READ),
  the adapter maps them to the native primitives. Otherwise reproduction is not
  reachable through V0 (see docs/simulation/interface.md).
* StepInfo: no slot is refilled in the tick it is freed, so ``born`` never
  co-occurs with ``terminated`` except at reset. ``energy_delta`` uses
  energy 0 for agents that died. ``food_consumed`` counts food units eaten
  (carried or grazed).
"""

from __future__ import annotations

import json
from typing import Any

import contracts as C
import jax
import jax.numpy as jnp
import numpy as np

from . import ecology, grid
from . import env as native_env
from . import observe as native_observe
from . import spec as S
from .config import WorldConfig
from .events import events_to_records
from .state import F32, I32, WorldState
from .types import AgentAction as NativeAction

AT = S.ActionType
VD = C.Direction
VA = C.ActionType

# V0 direction -> native relative direction under a NORTH orientation (-1 = invalid).
_V2N_DIR = np.full(C.NUM_DIRECTIONS, -1, np.int32)
_V2N_DIR[VD.N], _V2N_DIR[VD.E], _V2N_DIR[VD.S], _V2N_DIR[VD.W] = 1, 2, 3, 4
_V2N_DIR[VD.NONE] = S.Direction.HERE
# Native relative direction -> V0 direction.
_N2V_DIR = np.array([VD.NONE, VD.N, VD.E, VD.S, VD.W], np.int32)

EXTENDED = {name: int(VA[name]) for name in ("REST", "REPRODUCE", "WRITE", "READ")
            if name in VA.__members__}
NUM_V0_TYPES = len(VA)

MANIP_PUSH, MANIP_ATTACH, MANIP_DETACH, MANIP_DISASSEMBLE, MANIP_RESHAPE = 0, 1, 2, 3, 4


def world_config(**overrides) -> WorldConfig:
    """A ``WorldConfig`` whose observation sizes match V0's defaults."""
    base = dict(max_nearby_agents=C.DEFAULT_CONFIG.max_nearby_agents,
                max_nearby_objects=C.DEFAULT_CONFIG.max_nearby_objects,
                max_received_signals=C.DEFAULT_CONFIG.max_received_signals)
    base.update(overrides)
    return WorldConfig(**base)


def contract_config(cfg: WorldConfig) -> C.ContractConfig:
    d = C.DEFAULT_CONFIG
    return C.ContractConfig(
        grid_size=cfg.view_size,
        grid_channels=S.NUM_SPATIAL_CHANNELS,
        bio_dim=S.NUM_BIO_FEATURES,
        inventory_dim=max(d.inventory_dim, S.NUM_ITEM_KINDS),
        max_nearby_agents=cfg.max_nearby_agents,
        agent_feature_dim=max(d.agent_feature_dim, S.NUM_AGENT_FEATURES),
        max_nearby_objects=cfg.max_nearby_objects,
        object_feature_dim=max(d.object_feature_dim, S.NUM_OBJECT_FEATURES),
        max_received_signals=cfg.max_received_signals,
        signal_feature_dim=4,
        num_action_types=NUM_V0_TYPES,
        num_parameters=S.NUM_PARAMETERS,
    )


def _pad(x: jax.Array, width: int) -> jax.Array:
    return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, width - x.shape[-1])])


def north_up(state: WorldState) -> WorldState:
    ag = state.agents
    return state._replace(agents=ag._replace(orientation=jnp.zeros_like(ag.orientation)))


# ---------------------------------------------------------------------------
# Local object selection (identical to the native observation's choice).


def _object_targets(cfg: WorldConfig, state: WorldState):
    """Per agent and V0 object row: (object slot, drow, dcol, present)."""
    ag = state.agents
    occ = grid.occupancy(cfg, state)
    vis_r = ecology.visibility_radius(cfg, state.tick)
    wpos = grid.window_positions(cfg, ag.pos, ag.orientation)
    cheb = jnp.asarray(grid.chebyshev_window(cfg))
    inside = ((wpos[..., 0] >= 0) & (wpos[..., 0] < cfg.height)
              & (wpos[..., 1] >= 0) & (wpos[..., 1] < cfg.width))
    visible = inside & (cheb[None] <= vis_r) & ag.alive[:, None, None]
    oids = grid.gather_window(occ.objects, wpos, -1)
    sel, cell, present = grid.nearest_in_window(cfg, oids, (oids >= 0) & visible,
                                                cfg.max_nearby_objects)
    fwd, right = (jnp.asarray(x).reshape(-1) for x in grid.view_rel(cfg.view_radius))
    return sel, -fwd[cell].astype(I32), right[cell].astype(I32), present


def _dir_from_delta(drow: jax.Array, dcol: jax.Array) -> jax.Array:
    """Native relative direction (NORTH frame) for an orthogonal unit step, else -1."""
    d = jnp.full(drow.shape, -1, I32)
    d = jnp.where((drow == -1) & (dcol == 0), 1, d)
    d = jnp.where((drow == 0) & (dcol == 1), 2, d)
    d = jnp.where((drow == 1) & (dcol == 0), 3, d)
    d = jnp.where((drow == 0) & (dcol == -1), 4, d)
    return d


# ---------------------------------------------------------------------------
# Observation.


def _observation(cfg: WorldConfig, state: WorldState) -> C.Observation:
    ccfg = contract_config(cfg)
    a = cfg.max_agents
    nat = native_observe.observe(cfg, state)
    m = nat.action_mask
    alive = state.agents.alive

    sig_present = nat.received_signals.symbols != S.NO_SYMBOL
    f = nat.received_signals.features
    scale = cfg.view_radius / max(cfg.signal_range, 1)
    sig_feat = jnp.stack([-f[..., S.SignalFeature.REL_FORWARD] * scale,
                          f[..., S.SignalFeature.REL_RIGHT] * scale,
                          f[..., S.SignalFeature.DISTANCE] * scale,
                          sig_present.astype(F32)], -1)
    sig_feat = jnp.where(sig_present[..., None], sig_feat, 0.0)

    agents_present = nat.nearby_agents[..., S.AgentFeature.PRESENT] > 0
    objects_present = nat.nearby_objects[..., S.ObjectFeature.PRESENT] > 0

    # ----- masks --------------------------------------------------------
    T = NUM_V0_TYPES
    ka, ko = cfg.max_nearby_agents, cfg.max_nearby_objects
    nt = ka + ko + 1
    no_t = ka + ko
    p = S.NUM_PARAMETERS

    def dir_row(native_dirs):  # [A, 5] native -> [A, 9] V0
        out = jnp.zeros((a, C.NUM_DIRECTIONS), bool)
        return out.at[:, jnp.asarray(_N2V_DIR)].set(native_dirs)

    default_t = jnp.zeros((a, nt), bool).at[:, no_t].set(True)
    default_d = jnp.zeros((a, C.NUM_DIRECTIONS), bool).at[:, VD.NONE].set(True)
    default_p = jnp.zeros((a, p), bool).at[:, 0].set(True)

    ofeat = nat.nearby_objects
    orth = objects_present & (
        (jnp.abs(ofeat[..., S.ObjectFeature.REL_FORWARD] * cfg.view_radius)
         + jnp.abs(ofeat[..., S.ObjectFeature.REL_RIGHT] * cfg.view_radius)) < 1.5)
    loose = orth & (ofeat[..., S.ObjectFeature.ATTACHED] == 0)
    attached = orth & (ofeat[..., S.ObjectFeature.ATTACHED] > 0)
    obj_t = lambda o: jnp.concatenate(  # noqa: E731
        [jnp.zeros((a, ka), bool), o, jnp.zeros((a, 1), bool)], -1)

    rows = {}
    rows[VA.NOOP] = (jnp.ones((a,), bool), default_t, default_d, default_p)
    rows[VA.MOVE] = (m.action_type[:, AT.MOVE], default_t, dir_row(m.direction[:, AT.MOVE]),
                     default_p)
    rows[VA.CONSUME] = (m.action_type[:, AT.CONSUME], default_t,
                        dir_row(m.direction[:, AT.CONSUME]), m.parameter[:, AT.CONSUME])
    bulk_ok = m.parameter[:, AT.PICK_UP, :S.NUM_ITEM_KINDS].any(-1)
    pick_t = obj_t(loose).at[:, no_t].set(True)
    pick_ok = m.action_type[:, AT.PICK_UP] & (loose.any(-1) | bulk_ok)
    rows[VA.PICKUP] = (pick_ok, pick_t,
                       dir_row(m.direction[:, AT.PICK_UP]).at[:, VD.NONE].set(True),
                       m.parameter[:, AT.PICK_UP].at[:, 0].set(True))
    rows[VA.DROP] = (m.action_type[:, AT.DROP], default_t, dir_row(m.direction[:, AT.DROP]),
                     m.parameter[:, AT.DROP])
    give_t = jnp.concatenate([m.target, jnp.zeros((a, ko + 1), bool)], -1)
    rows[VA.GIVE] = (m.action_type[:, AT.TRANSFER], give_t, default_d,
                     m.parameter[:, AT.TRANSFER])
    rows[VA.ATTACK] = (jnp.zeros((a,), bool), default_t, default_d, default_p)

    form_ok = m.parameter[:, AT.MODIFY, 1:S.NUM_MATERIALS].any(-1) & m.action_type[:, AT.MODIFY]
    man_t = obj_t(orth).at[:, no_t].set(form_ok)
    sides = jnp.zeros((a, C.NUM_DIRECTIONS), bool).at[:, jnp.asarray([VD.N, VD.E, VD.S, VD.W])]
    man_d = default_d | sides.set(orth.any(-1)[:, None]) | dir_row(
        m.direction[:, AT.MODIFY] & form_ok[:, None])
    pid = jnp.arange(p)[None, :]
    man_p = (
        ((pid == MANIP_PUSH) | (pid >= MANIP_DISASSEMBLE) | (pid == MANIP_ATTACH))
        & orth.any(-1)[:, None]
    ) | ((pid == MANIP_DETACH) & attached.any(-1)[:, None]) | (
        m.parameter[:, AT.MODIFY] & (pid >= 1) & (pid < S.NUM_MATERIALS) & form_ok[:, None])
    man_ok = orth.any(-1) | form_ok
    rows[VA.MANIPULATE] = (man_ok, man_t, man_d, man_p)
    if "REST" in EXTENDED:
        rows[EXTENDED["REST"]] = (jnp.ones((a,), bool), default_t, default_d, default_p)
    if "REPRODUCE" in EXTENDED:
        rows[EXTENDED["REPRODUCE"]] = (m.action_type[:, AT.REPRODUCE], default_t, default_d,
                                       default_p)
    if "WRITE" in EXTENDED:
        rows[EXTENDED["WRITE"]] = (m.action_type[:, AT.WRITE], default_t,
                                   dir_row(m.direction[:, AT.WRITE]), m.parameter[:, AT.WRITE])
    if "READ" in EXTENDED:
        rows[EXTENDED["READ"]] = (m.action_type[:, AT.READ], default_t,
                                  dir_row(m.direction[:, AT.READ]), default_p)

    at_ok, tg, dr, pr = [], [], [], []
    for k in range(T):
        ok, t_, d_, p_ = rows[k]
        ok = ok & alive if k != VA.NOOP else jnp.ones((a,), bool)
        at_ok.append(ok)
        # Rows of invalid types fall back to exactly the defaults.
        tg.append(jnp.where(ok[:, None], t_, default_t))
        dr.append(jnp.where(ok[:, None], d_, default_d))
        pr.append(jnp.where(ok[:, None], p_, default_p))
    sym_ok = jnp.ones((a, ccfg.num_emitted_symbols), bool)
    sym_ok = jnp.where(alive[:, None], sym_ok, jnp.arange(ccfg.num_emitted_symbols) == C.SILENT)
    mask = C.ActionMask(
        action_type=jnp.stack(at_ok, -1),
        target_id=jnp.stack(tg, 1),
        direction=jnp.stack(dr, 1),
        parameter=jnp.stack(pr, 1),
        emitted_symbol=sym_ok,
    )
    return C.Observation(
        spatial_grid=nat.spatial_grid,
        biological_state=nat.biological_state,
        inventory=_pad(nat.inventory, ccfg.inventory_dim),
        nearby_agents=_pad(nat.nearby_agents, ccfg.agent_feature_dim),
        nearby_agents_mask=agents_present,
        nearby_objects=_pad(nat.nearby_objects, ccfg.object_feature_dim),
        nearby_objects_mask=objects_present,
        received_signals=nat.received_signals.symbols.astype(I32),
        received_signal_features=sig_feat.astype(F32),
        action_mask=mask,
    )


# ---------------------------------------------------------------------------
# Actions.


def _to_native(cfg: WorldConfig, state: WorldState, act: C.AgentAction) -> NativeAction:
    ka, ko = cfg.max_nearby_agents, cfg.max_nearby_objects
    atype = jnp.asarray(act.action_type, I32)
    target = jnp.asarray(act.target_id, I32)
    vdir = jnp.asarray(act.direction, I32)
    param = jnp.asarray(act.parameter, I32)
    ndir = jnp.asarray(_V2N_DIR)[jnp.clip(vdir, 0, C.NUM_DIRECTIONS - 1)]
    ndir = jnp.where((vdir >= 0) & (vdir < C.NUM_DIRECTIONS), ndir, -1)

    slots, drow, dcol, present = _object_targets(cfg, state)
    is_obj = (target >= ka) & (target < ka + ko)
    j = jnp.clip(target - ka, 0, ko - 1)
    rows = jnp.arange(atype.shape[0])
    obj_dir = jnp.where(is_obj & present[rows, j],
                        _dir_from_delta(drow[rows, j], dcol[rows, j]), -1)
    is_agent = (target >= 0) & (target < ka)

    n_type = jnp.full_like(atype, -1)  # -1 = invalid -> NO_OP in the engine
    n_dir = ndir
    n_param = param
    n_target = jnp.where(is_agent, target, -1)

    def put(cond, t, d=None, p_=None):
        nonlocal n_type, n_dir, n_param
        n_type = jnp.where(cond, t, n_type)
        if d is not None:
            n_dir = jnp.where(cond, d, n_dir)
        if p_ is not None:
            n_param = jnp.where(cond, p_, n_param)

    put(atype == VA.NOOP, AT.NO_OP)
    put(atype == VA.MOVE, AT.MOVE)
    put(atype == VA.CONSUME, AT.CONSUME)
    put((atype == VA.PICKUP) & is_obj, AT.PICK_UP, obj_dir, 0)
    put((atype == VA.PICKUP) & ~is_obj, AT.PICK_UP)
    put(atype == VA.DROP, AT.DROP)
    put(atype == VA.GIVE, AT.TRANSFER)
    man = atype == VA.MANIPULATE
    put(man & is_obj & (param == MANIP_PUSH), AT.PUSH, obj_dir)
    put(man & is_obj & (param == MANIP_ATTACH), AT.ATTACH, obj_dir, ndir)
    put(man & is_obj & (param == MANIP_DETACH), AT.DETACH, obj_dir, ndir)
    put(man & is_obj & (param == MANIP_DISASSEMBLE), AT.MODIFY, obj_dir, S.PARAM_DISASSEMBLE)
    put(man & is_obj & (param >= MANIP_RESHAPE), AT.MODIFY, obj_dir, param - MANIP_RESHAPE)
    put(man & ~is_obj, AT.MODIFY)  # form: direction = tile, parameter = material
    for name, nat in (("REST", AT.REST), ("REPRODUCE", AT.REPRODUCE), ("WRITE", AT.WRITE),
                      ("READ", AT.READ)):
        if name in EXTENDED:
            put(atype == EXTENDED[name], nat)
    sym = jnp.asarray(act.emitted_symbol, I32)
    sym = jnp.where((sym >= 0) & (sym < S.NUM_SYMBOLS), sym, S.NO_SYMBOL)
    return NativeAction(n_type, n_target, n_dir, n_param, sym)


# ---------------------------------------------------------------------------
# reset / step.


def _info(state, tr=None, food=None, born=None) -> C.StepInfo:
    ag = state.agents
    a = ag.alive.shape[0]
    if tr is None:
        return C.StepInfo(
            alive=ag.alive, agent_id=jnp.where(ag.alive, ag.agent_id, -1),
            born=ag.alive, energy=jnp.where(ag.alive, ag.energy, 0.0),
            age=jnp.where(ag.alive, ag.age, 0), terminated=jnp.zeros((a,), bool),
            truncated=jnp.zeros((a,), bool), energy_delta=jnp.zeros((a,), F32),
            food_consumed=jnp.zeros((a,), F32))
    acted = tr.alive_before
    end_energy = jnp.where(tr.died, 0.0, tr.energy_after)
    return C.StepInfo(
        alive=tr.alive_after,
        agent_id=tr.agent_id_after,
        born=tr.born,
        energy=jnp.where(tr.alive_after, tr.energy_after, 0.0),
        age=jnp.where(tr.alive_after, ag.age, 0),
        terminated=tr.died,
        truncated=jnp.broadcast_to(tr.truncated, (a,)) & acted & ~tr.died,
        energy_delta=jnp.where(acted, end_energy - tr.energy_before, 0.0).astype(F32),
        food_consumed=jnp.where(acted, food, 0.0).astype(F32),
    )


def _reset(cfg: WorldConfig, rng: jax.Array):
    state = north_up(native_env._reset(cfg, rng))
    return state, _observation(cfg, state), _info(state)


def _step(cfg: WorldConfig, state: WorldState, action: C.AgentAction, rng: jax.Array):
    native = _to_native(cfg, state, action)
    state2, tr, events, births = native_env._step(cfg, state, native, rng)
    state2 = north_up(state2)
    a = cfg.max_agents
    is_consume = native.action_type == AT.CONSUME
    eats_food = (native.parameter == 0) | (native.parameter == 2)
    food = jnp.where(tr.action_success & is_consume & eats_food, events.payload[:a, 1], 0.0)
    return state2, _observation(cfg, state2), _info(state2, tr, food), events, births


reset = jax.jit(_reset, static_argnums=0)
step = jax.jit(_step, static_argnums=0)
observation = jax.jit(_observation, static_argnums=0)
to_native = jax.jit(_to_native, static_argnums=0)
batch_reset = jax.jit(jax.vmap(_reset, in_axes=(None, 0)), static_argnums=0)
batch_step = jax.jit(jax.vmap(_step, in_axes=(None, 0, 0, 0)), static_argnums=0)


# ---------------------------------------------------------------------------
# Host-side record conversion (Parquet schemas in contracts.schemas).

_PAYLOAD_KEYS = {
    "death": ("cause", "age", "energy", "hydration"),
    "birth": ("parent_genome_id", "offspring_slot", "generation", "parent_slot"),
    "signal": ("symbol",),
    "intervention": ("intervention_type", "param0", "param1", "applied_tick"),
    "hazard": ("intensity", "radius", "duration", "applied_tick"),
}
_OBJECT_EVENTS = {"pick_up", "drop", "push", "attach", "detach", "modify"}


def events_to_v0_records(events) -> list[dict[str, Any]]:
    """Convert one world's native event buffer to V0 SimulationEvent rows."""
    out = []
    for r in events_to_records(events):
        kind = r["event_type"].lower()
        keys = _PAYLOAD_KEYS.get(kind, ("parameter", "amount", "direction", "tool_broke"))
        payload = {k: v for k, v in zip(keys, r["payload"], strict=False)}
        if kind == "death":
            payload["cause"] = S.DeathCause(int(payload["cause"])).name.lower()
        target = r["target_id"] if r["target_id"] >= 0 else None
        if kind in _OBJECT_EVENTS and target is not None:
            payload["object_slot"] = target
            target = None
        loc = r["location"]
        out.append({
            "schema_version": C.SCHEMA_VERSION,
            "world_id": r["world_id"],
            "tick": r["tick"],
            "event_type": kind,
            "agent_id": r["agent_id"] if r["agent_id"] >= 0 else None,
            "target_id": target,
            "location": [float(loc[0]), float(loc[1])] if loc[0] >= 0 else None,
            "payload": json.dumps(payload, sort_keys=True),
        })
    return out


def births_to_v0_records(births, world_id: int, tick: int) -> list[dict[str, Any]]:
    b = {k: np.asarray(v) for k, v in births._asdict().items()}
    return [{
        "schema_version": C.SCHEMA_VERSION, "world_id": int(world_id), "tick": int(tick),
        "parent_id": int(b["parent_id"][i]) if b["parent_id"][i] >= 0 else None,
        "offspring_id": int(b["offspring_id"][i]),
        "parent_genome_id": int(b["parent_genome_id"][i]) if b["parent_genome_id"][i] >= 0
        else None,
        "offspring_slot": int(b["offspring_slot"][i]),
    } for i in np.nonzero(b["valid"])[0]]


def snapshot_to_v0_record(snapshot) -> dict[str, Any]:
    s = {k: np.asarray(v) for k, v in snapshot._asdict().items()}
    alive = s["agent_ids"] >= 0
    return {
        "schema_version": C.SCHEMA_VERSION,
        "world_id": int(s["world_id"]),
        "tick": int(s["tick"]),
        "terrain": s["terrain"].astype(np.int32).tolist(),
        "resources": s["resources"].astype(np.float32).tolist(),
        "agent_ids": s["agent_ids"][alive].astype(np.int64).tolist(),
        "agent_positions": s["agent_positions"][alive].astype(np.float32).tolist(),
        "agent_visual_states": s["agent_visual_states"][alive].tolist(),
        "object_states": s["object_states"][s["object_states"][:, 0] > 0].tolist(),
        "population": int(s["population"]),
    }


_IV_PARAM_KEYS = {
    S.InterventionType.SCALE_VEGETATION: ("factor",),
    S.InterventionType.SCALE_FERTILITY: ("factor",),
    S.InterventionType.TEMPERATURE_OFFSET: ("offset",),
    S.InterventionType.SPAWN_HAZARD: ("intensity", "duration"),
    S.InterventionType.SET_TERRAIN: ("terrain",),
}


def intervention_from_v0(cfg: WorldConfig, record: dict[str, Any]):
    """Build a native ``WorldIntervention`` from a V0 WorldIntervention row.

    ``intervention_type`` is a lowercase name of ``simulation.spec.InterventionType``
    (e.g. ``"spawn_hazard"``); ``parameters`` is a JSON object with the keys
    listed in ``_IV_PARAM_KEYS``; ``region`` None means the whole world.
    Terrain may be a TerrainType name or code.
    """
    from .types import WorldIntervention

    kind = S.InterventionType[str(record["intervention_type"]).upper()]
    params = record.get("parameters") or "{}"
    params = json.loads(params) if isinstance(params, str) else dict(params)
    keys = _IV_PARAM_KEYS[kind]
    missing = [k for k in keys if k not in params]
    if missing:
        raise ValueError(f"intervention {kind.name.lower()} needs parameters {missing}")
    vals = []
    for k in keys:
        v = params[k]
        if k == "terrain" and isinstance(v, str):
            v = int(S.TerrainType[v.upper()])
        vals.append(float(v))
    vals += [0.0] * (S.NUM_INTERVENTION_PARAMS - len(vals))
    region = record.get("region") or [0, 0, cfg.height, cfg.width]
    return WorldIntervention(
        world_id=jnp.asarray(int(record["world_id"]), I32),
        scheduled_tick=jnp.asarray(int(record["scheduled_tick"]), I32),
        intervention_type=jnp.asarray(int(kind), I32),
        region=jnp.asarray(region, I32),
        parameters=jnp.asarray(vals, F32),
    )
