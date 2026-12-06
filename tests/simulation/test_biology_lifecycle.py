"""Energy accounting, consumption, death disposition, reproduction, slot reuse."""

import jax.numpy as jnp
import numpy as np
import pytest

from simulation import spec
from simulation import scenarios
from tests.simulation.helpers import act

AT, D, OR, K = spec.ActionType, spec.Direction, spec.Orientation, spec.ItemKind


def test_noop_energy_is_exact_metabolism():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    s2, tr, _, _ = act(cfg, s)
    # Ambient == comfort == body temp, so only base metabolism applies.
    np.testing.assert_allclose(float(tr.energy_before[0] - tr.energy_after[0]),
                               cfg.base_metabolism, rtol=1e-4)
    s3, tr, _, _ = act(cfg, s, action_type=AT.REST)
    np.testing.assert_allclose(float(tr.energy_before[0] - tr.energy_after[0]),
                               cfg.base_metabolism * cfg.rest_metabolism_factor, rtol=1e-4)


def test_grazing_moves_food_from_tile_to_energy():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)], vegetation=3.0)
    s2, tr, _, _ = act(cfg, s, action_type=AT.CONSUME, direction=D.HERE, parameter=2)
    gained = float(tr.energy_after[0] - tr.energy_before[0])
    expected = cfg.bite_size * cfg.food_energy - cfg.base_metabolism - cfg.action_costs[AT.CONSUME]
    np.testing.assert_allclose(gained, expected, rtol=1e-5)
    np.testing.assert_allclose(float(s2.resources.vegetation[5, 5]), 3.0 - cfg.bite_size)


def test_shared_tile_split_never_exceeds_supply():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 4, OR.EAST), (5, 6, OR.WEST)])
    veg = s.resources.vegetation.at[5, 5].set(1.0)
    s = s._replace(resources=s.resources._replace(vegetation=veg))
    s2, tr, _, _ = act(cfg, s, action_type=AT.CONSUME, direction=D.FORWARD, parameter=2)
    eaten = (np.asarray(tr.energy_after[:2]) - np.asarray(tr.energy_before[:2])).sum()
    eaten += 2 * (cfg.base_metabolism + cfg.action_costs[AT.CONSUME])
    np.testing.assert_allclose(eaten, 1.0 * cfg.food_energy, rtol=1e-4)
    assert float(s2.resources.vegetation[5, 5]) == pytest.approx(0.0, abs=1e-6)


def test_drink_from_water():
    cfg = scenarios.small_config()
    ter = jnp.full((16, 16), spec.TerrainType.GRASSLAND).at[4, 5].set(
        spec.TerrainType.SHALLOW_WATER)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)], terrain=ter)
    s2, tr, _, _ = act(cfg, s, action_type=AT.CONSUME, direction=D.FORWARD, parameter=3)
    assert bool(tr.action_success[0])
    assert float(tr.hydration_after[0]) > float(tr.hydration_before[0])


def test_starvation_death_disposition_and_slot_reuse():
    cfg = scenarios.small_config(carcass_food=2.0)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH), (5, 7, OR.NORTH)])
    ag = s.agents
    ag = ag._replace(
        energy=ag.energy.at[0].set(0.0).at[1].set(cfg.max_energy),
        health=ag.health.at[0].set(0.5),
        inventory=ag.inventory.at[0, K.STONE].set(3.0),
        hydration=ag.hydration.at[1].set(cfg.max_hydration),
    )
    s = s._replace(agents=ag)
    s2, tr, ev, births = act(cfg, s, action_type=jnp.array([0, AT.REPRODUCE] + [0] * 6))
    assert bool(tr.died[0]) and int(tr.death_cause[0]) == spec.DeathCause.STARVATION
    assert not bool(s2.agents.alive[0]) and int(s2.agents.agent_id[0]) == -1
    np.testing.assert_allclose(float(s2.resources.ground[5, 5, K.STONE]), 3.0)
    np.testing.assert_allclose(float(s2.resources.ground[5, 5, K.FOOD]), 2.0)
    # The freed slot 0 is not reused in the same tick.
    assert not bool(tr.born[0]) and not bool((tr.died & tr.born).any())
    child = int(np.argmax(np.asarray(tr.born)))
    assert child != 0 and bool(births.valid[child])
    assert int(births.parent_id[child]) == 1 and int(births.offspring_slot[child]) == child
    ev_types = np.asarray(ev.event_type)[np.asarray(ev.valid)]
    assert spec.EventType.DEATH in ev_types and spec.EventType.BIRTH in ev_types


def test_reproduction_energetics_and_identity():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    ag = s.agents._replace(energy=s.agents.energy.at[0].set(90.0),
                           hydration=s.agents.hydration.at[0].set(90.0))
    s = s._replace(agents=ag)
    s2, tr, _, births = act(cfg, s, action_type=AT.REPRODUCE)
    child = int(np.argmax(np.asarray(tr.born)))
    assert child == 1 and bool(tr.action_success[0])
    parent_e = float(s2.agents.energy[0])
    child_e = float(s2.agents.energy[child])
    assert child_e == pytest.approx(cfg.offspring_energy_fraction * cfg.reproduction_cost)
    assert parent_e == pytest.approx(
        90.0 - cfg.base_metabolism - cfg.action_costs[AT.REPRODUCE] - cfg.reproduction_cost,
        rel=1e-5)
    assert parent_e + child_e < 90.0  # energy is never created
    assert int(s2.agents.agent_id[child]) == 1 and int(s2.agents.parent_id[child]) == 0
    assert int(s2.agents.generation[child]) == 1 and int(s2.agents.age[child]) == 0
    assert int(s2.agents.signal[child]) == spec.NO_SYMBOL
    # Placed behind the parent (parent faces north).
    assert tuple(np.asarray(s2.agents.pos[child])) == (6, 5)
    # Cooldown blocks immediate repetition.
    s3, tr3, _, _ = act(cfg, s2, action_type=jnp.array([AT.REPRODUCE] + [0] * 7))
    assert not bool(tr3.action_success[0])


def test_reproduction_needs_resources():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])  # energy 60 < 70 threshold
    s2, tr, _, _ = act(cfg, s, action_type=AT.REPRODUCE)
    assert not bool(tr.born.any()) and not bool(tr.action_success[0])


def test_senescence():
    cfg = scenarios.small_config(base_lifespan=300)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    s = s._replace(agents=s.agents._replace(age=s.agents.age.at[0].set(299)))
    _, tr, _, _ = act(cfg, s)
    assert bool(tr.died[0]) and int(tr.death_cause[0]) == spec.DeathCause.SENESCENCE


def test_cold_exposure_and_shelter():
    cfg, s = scenarios.cold_snap()
    # Agent 0 at (4, 4) is ringed by wooden plates on its diagonals: give it shelter.
    from simulation.actions import shelter
    sh = np.asarray(shelter(cfg, s))
    assert sh[0] > 0.0 and sh[1] == 0.0
    for _ in range(40):
        s, tr, _, _ = act(cfg, s, action_type=AT.REST)
    assert float(s.agents.body_temp[0]) > float(s.agents.body_temp[1])
