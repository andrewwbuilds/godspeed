"""Observation shapes, egocentric frame, leakage audit and signal timing."""

import jax.numpy as jnp
import numpy as np

from simulation import spec
from simulation import env, scenarios
from tests.simulation.helpers import act

AT, D, OR, SC = spec.ActionType, spec.Direction, spec.Orientation, spec.SpatialChannel


def test_observation_matches_spec():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    obs = env.observe(cfg, s)
    flat = {
        "spatial_grid": obs.spatial_grid, "biological_state": obs.biological_state,
        "inventory": obs.inventory, "nearby_agents": obs.nearby_agents,
        "nearby_objects": obs.nearby_objects,
        "received_signals.symbols": obs.received_signals.symbols,
        "received_signals.features": obs.received_signals.features,
        "action_mask.action_type": obs.action_mask.action_type,
        "action_mask.direction": obs.action_mask.direction,
        "action_mask.parameter": obs.action_mask.parameter,
        "action_mask.target": obs.action_mask.target,
    }
    for k, (shape, dtype) in env.observation_spec(cfg).items():
        assert flat[k].shape == shape, k
        assert str(flat[k].dtype) == dtype, k


def test_egocentric_rotation():
    cfg = scenarios.small_config()
    # Object due east of the agent.
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)], objects=[(5, 7, 1, 0)])
    c = cfg.view_radius
    g = np.asarray(env.observe(cfg, s).spatial_grid[0, :, :, SC.OBJECT_PRESENT])
    assert g[c, c + 2] == 1  # facing north: east is to the right
    s = s._replace(agents=s.agents._replace(orientation=s.agents.orientation.at[0].set(OR.EAST)))
    g = np.asarray(env.observe(cfg, s).spatial_grid[0, :, :, SC.OBJECT_PRESENT])
    assert g[c - 2, c] == 1  # facing east: east is straight ahead


def test_hidden_state_of_others_is_not_observable():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH), (5, 7, OR.WEST)])
    base = env.observe(cfg, s)
    ag = s.agents._replace(
        energy=s.agents.energy.at[1].set(1.0), health=s.agents.health.at[1].set(3.0),
        hydration=s.agents.hydration.at[1].set(2.0),
        inventory=s.agents.inventory.at[1].set(5.0), genome_id=s.agents.genome_id.at[1].set(99),
        agent_id=s.agents.agent_id.at[1].set(1234), age=s.agents.age.at[1].set(1000),
    )
    changed = env.observe(cfg, s._replace(agents=ag))
    for a, b in zip(base[:5], changed[:5], strict=True):
        np.testing.assert_array_equal(np.asarray(a)[0], np.asarray(b)[0])


def test_outside_view_is_not_observable():
    cfg = scenarios.small_config(height=32, width=32)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    base = env.observe(cfg, s)
    res = s.resources._replace(
        vegetation=s.resources.vegetation.at[20:, 20:].set(9.0),
        ore=s.resources.ore.at[25, 25].set(10.0),
    )
    changed = env.observe(cfg, s._replace(resources=res))
    np.testing.assert_array_equal(np.asarray(base.spatial_grid), np.asarray(changed.spatial_grid))


def test_mark_value_needs_read():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    a = env.observe(cfg, s._replace(resources=s.resources._replace(
        marks=s.resources.marks.at[4, 5].set(3))))
    b = env.observe(cfg, s._replace(resources=s.resources._replace(
        marks=s.resources.marks.at[4, 5].set(7))))
    np.testing.assert_array_equal(np.asarray(a.spatial_grid), np.asarray(b.spatial_grid))
    np.testing.assert_array_equal(np.asarray(a.biological_state), np.asarray(b.biological_state))


def test_night_limits_vision():
    cfg = scenarios.small_config(night_view_radius=1, day_length=100)
    s = scenarios.flat_world(cfg, agents=[(8, 8, OR.NORTH)])
    day = s._replace(tick=jnp.asarray(25))  # light = 1
    night = s._replace(tick=jnp.asarray(75))  # light = 0
    vis_day = np.asarray(env.observe(cfg, day).spatial_grid[0, ..., SC.VISIBLE]).sum()
    vis_night = np.asarray(env.observe(cfg, night).spatial_grid[0, ..., SC.VISIBLE]).sum()
    assert vis_day == 121 and vis_night == 9


def test_signal_delivered_next_tick_only_within_range():
    cfg = scenarios.small_config(height=24, width=24, signal_range=3)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH), (5, 7, OR.NORTH), (5, 10, OR.NORTH)])
    obs0 = env.observe(cfg, s)
    assert (np.asarray(obs0.received_signals.symbols) == spec.NO_SYMBOL).all()
    sym = jnp.array([4, spec.NO_SYMBOL, spec.NO_SYMBOL] + [spec.NO_SYMBOL] * 5)
    s1, _, ev, _ = act(cfg, s, emitted_symbol=sym)
    obs1 = env.observe(cfg, s1)
    syms = np.asarray(obs1.received_signals.symbols)
    assert syms[1, 0] == 4  # 2 tiles away: heard
    assert (syms[2] == spec.NO_SYMBOL).all()  # 5 tiles away: out of range
    assert (syms[0] == spec.NO_SYMBOL).all()  # never hear yourself
    # Energy cost charged for emitting.
    assert float(s1.agents.energy[0]) < float(s1.agents.energy[1])
    s2, _, _, _ = act(cfg, s1)
    assert (np.asarray(env.observe(cfg, s2).received_signals.symbols) == spec.NO_SYMBOL).all()


def test_dead_rows_are_safe():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    obs = env.observe(cfg, s)
    m = np.asarray(obs.action_mask.action_type)
    assert m[1:].sum() == 7 and m[1:, AT.NO_OP].all()  # dead: NO_OP only
    assert np.asarray(obs.spatial_grid[1:]).sum() == 0
