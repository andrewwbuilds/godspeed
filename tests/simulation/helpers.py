"""Shared test utilities for the simulation tests."""

from __future__ import annotations

import jax
import numpy as np

from simulation import env, fixtures
from simulation.biology import carried_mass, carry_capacity


def act(cfg, state, rng_seed=0, **fields):
    """Step once with the given per-agent action fields (scalars broadcast)."""
    actions = fixtures.make_actions(cfg.max_agents, **fields)
    return env.step(cfg, state, actions, jax.random.PRNGKey(rng_seed))


def check_invariants(cfg, state) -> None:
    """Physical invariants that must hold after every tick."""
    ag, ob, res = state.agents, state.objects, state.resources
    alive = np.asarray(ag.alive)
    pos = np.asarray(ag.pos)[alive]
    # One agent per tile, all inside the map.
    assert len({tuple(p) for p in pos}) == len(pos), "two agents share a tile"
    assert (pos >= 0).all() and (pos[:, 0] < cfg.height).all() and (pos[:, 1] < cfg.width).all()
    # Unique persistent ids among living agents.
    ids = np.asarray(ag.agent_id)[alive]
    assert len(set(ids.tolist())) == len(ids)
    assert (np.asarray(ag.agent_id)[~alive] == -1).all()
    # Non-negative quantities and bounded biology.
    for arr in (ag.inventory, res.ground, res.vegetation, res.wood, res.stone, res.ore, ob.mass):
        assert (np.asarray(arr) >= -1e-5).all()
    e = np.asarray(ag.energy)[alive]
    assert (e >= 0).all() and (e <= cfg.max_energy + 1e-4).all()
    # Carry capacity respected.
    cap = np.asarray(carry_capacity(cfg, ag.traits))[alive]
    load = np.asarray(carried_mass(state))[alive]
    assert (load <= cap + 1e-4).all(), "carry capacity exceeded"
    # Objects: one per tile; held objects are off-map and consistent.
    oal = np.asarray(ob.alive)
    held_by = np.asarray(ob.held_by)
    on_map = oal & (held_by < 0)
    opos = np.asarray(ob.pos)[on_map]
    assert len({tuple(p) for p in opos}) == len(opos), "two objects share a tile"
    held = np.asarray(ag.held_object)
    for slot in np.nonzero(alive & (held >= 0))[0]:
        assert oal[held[slot]] and held_by[held[slot]] == slot
    for o in np.nonzero(oal & (held_by >= 0))[0]:
        assert held[held_by[o]] == o
    # No agent stands on a solid (non-floating, non-deep-water) object tile.
    occ_obj = {tuple(p) for p in opos}
    terr = np.asarray(state.terrain.terrain)
    for p in pos:
        if tuple(p) in occ_obj:
            assert terr[p[0], p[1]] == 0, "agent inside a solid object"
    # Finite floats everywhere.
    for leaf in jax.tree_util.tree_leaves(state):
        a = np.asarray(leaf)
        if a.dtype.kind == "f":
            assert np.isfinite(a).all(), "non-finite state value"
