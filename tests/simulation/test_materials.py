"""Inventory, objects, attachment, pushing, rafts, tools, marks."""

import jax.numpy as jnp
import numpy as np
import pytest

from simulation import spec
from simulation import scenarios
from tests.simulation.helpers import act, check_invariants

AT, D, OR, K = spec.ActionType, spec.Direction, spec.Orientation, spec.ItemKind
M, G = spec.MaterialId, spec.Geometry


def with_inventory(state, slot, kind, amount):
    ag = state.agents
    return state._replace(agents=ag._replace(inventory=ag.inventory.at[slot, kind].set(amount)))


def test_harvest_respects_capacity_and_source():
    cfg = scenarios.small_config(carry_capacity=3.0, harvest_amount=2.0)
    ter = jnp.full((16, 16), spec.TerrainType.GRASSLAND).at[4, 5].set(spec.TerrainType.FOREST)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)], terrain=ter)
    wood0 = float(s.resources.wood[4, 5])
    total = 0.0
    for _ in range(10):
        s, tr, _, _ = act(cfg, s, action_type=AT.PICK_UP, direction=D.FORWARD, parameter=K.WOOD)
        check_invariants(cfg, s)
    total = float(s.agents.inventory[0, K.WOOD])
    assert total == pytest.approx(3.0, abs=1e-4)  # capped by capacity
    assert float(s.resources.wood[4, 5]) == pytest.approx(wood0 - total, abs=1e-4)


def test_tool_increases_ore_yield():
    cfg, s = scenarios.hard_quarry()
    # Bare hands.
    s_hand, tr, _, _ = act(cfg, s, action_type=AT.PICK_UP, direction=D.FORWARD, parameter=K.ORE)
    hand = float(s_hand.agents.inventory[0, K.ORE])
    # Pick up the stone wedge to the right, then harvest.
    s_tool, tr, _, _ = act(cfg, s, action_type=AT.PICK_UP, direction=D.RIGHT)
    assert bool(tr.action_success[0]) and int(s_tool.agents.held_object[0]) == 0
    s_tool, tr, _, _ = act(cfg, s_tool, action_type=AT.PICK_UP, direction=D.FORWARD,
                           parameter=K.ORE)
    tool = float(s_tool.agents.inventory[0, K.ORE])
    assert tool > 3 * hand > 0
    assert float(s_tool.objects.durability[0]) < float(s.objects.durability[0])  # wear


def test_form_reshape_disassemble_conserves_mass():
    cfg = scenarios.small_config()
    s = with_inventory(scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)]), 0, K.STONE, 5.0)
    s, tr, _, _ = act(cfg, s, action_type=AT.MODIFY, direction=D.FORWARD, parameter=M.STONE)
    assert bool(tr.action_success[0])
    slot = int(np.argmax(np.asarray(s.objects.alive)))
    assert tuple(np.asarray(s.objects.pos[slot])) == (4, 5)
    assert float(s.agents.inventory[0, K.STONE]) == pytest.approx(5.0 - cfg.form_amount)
    s, tr, _, _ = act(cfg, s, action_type=AT.MODIFY, direction=D.FORWARD, parameter=G.WEDGE)
    assert int(s.objects.geometry[slot]) == G.WEDGE
    s, tr, _, _ = act(cfg, s, action_type=AT.MODIFY, direction=D.FORWARD,
                      parameter=spec.PARAM_DISASSEMBLE)
    assert not bool(s.objects.alive[slot])
    total = float(s.agents.inventory[0, K.STONE]) + float(s.resources.ground[4, 5, K.STONE])
    assert total == pytest.approx(5.0)


def test_pickup_unique_object_single_winner():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 4, OR.EAST), (5, 6, OR.WEST)],
                             objects=[(5, 5, M.WOOD, G.BLOCK)])
    for seed in range(5):
        s2, tr, _, _ = act(cfg, s, rng_seed=seed, action_type=AT.PICK_UP, direction=D.FORWARD)
        assert int((np.asarray(s2.agents.held_object[:2]) == 0).sum()) == 1
        check_invariants(cfg, s2)


def test_drop_and_transfer():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 6, OR.WEST)])
    s = with_inventory(s, 0, K.FOOD, 2.0)
    # target_id 0 = nearest visible agent = the neighbour.
    s2, tr, ev, _ = act(cfg, s, action_type=jnp.array([AT.TRANSFER] + [0] * 7), target_id=0,
                        parameter=K.FOOD)
    assert bool(tr.action_success[0])
    assert float(s2.agents.inventory[0, K.FOOD]) == pytest.approx(1.0)
    assert float(s2.agents.inventory[1, K.FOOD]) == pytest.approx(1.0)
    s3, tr, _, _ = act(cfg, s2, action_type=jnp.array([AT.DROP] + [0] * 7), direction=D.BACK,
                       parameter=K.FOOD)
    assert float(s3.resources.ground[5, 4, K.FOOD]) == pytest.approx(1.0)


def test_transfer_to_non_adjacent_fails():
    cfg = scenarios.small_config()
    s = with_inventory(scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 8, OR.WEST)]),
                       0, K.FOOD, 2.0)
    s2, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.TRANSFER] + [0] * 7), target_id=0,
                       parameter=K.FOOD)
    assert not bool(tr.action_success[0])
    assert float(s2.agents.inventory[0, K.FOOD]) == pytest.approx(2.0)


def test_attach_push_group_and_detach():
    cfg = scenarios.small_config(push_force=1.0)
    # Two wooden blocks in a row east of the agent: (5,6) and (5,7).
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (4, 6, OR.SOUTH)],
                             objects=[(5, 6, M.WOOD, G.BLOCK), (5, 7, M.WOOD, G.BLOCK)])
    # Agent 0 attaches block ahead to its FORWARD neighbour.
    s, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.ATTACH] + [0] * 7),
                      direction=D.FORWARD, parameter=D.FORWARD)
    assert bool(tr.action_success[0]) and bool(s.objects.joints[0, 1]) and bool(
        s.objects.joints[1, 3])
    # Attached objects cannot be lifted.
    _, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.PICK_UP] + [0] * 7), direction=D.FORWARD)
    assert not bool(tr.action_success[0])
    # One agent: force 1.0 < resistance 2 * (2.0 * 0.5) = 2.0 -> no motion.
    s1, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.PUSH] + [0] * 7), direction=D.FORWARD)
    assert not bool(tr.action_success[0])
    # A stronger push (3.0 > 2.0) moves the whole rigid group one tile.
    cfg2 = scenarios.small_config(push_force=3.0)
    s2, tr, _, _ = act(cfg2, s, action_type=jnp.array([AT.PUSH] + [0] * 7), direction=D.FORWARD)
    assert bool(tr.action_success[0])
    assert [tuple(p) for p in np.asarray(s2.objects.pos[:2])] == [(5, 7), (5, 8)]
    check_invariants(cfg2, s2)
    # Detach.
    s2 = s2._replace(agents=s2.agents._replace(pos=s2.agents.pos.at[0].set(jnp.array([5, 6]))))
    s3, tr, _, _ = act(cfg2, s2, action_type=jnp.array([AT.DETACH] + [0] * 7),
                       direction=D.FORWARD, parameter=D.FORWARD)
    assert bool(tr.action_success[0]) and not bool(s3.objects.joints[:2].any())


def test_push_blocked_by_agent():
    cfg = scenarios.small_config(push_force=5.0)
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 7, OR.NORTH)],
                             objects=[(5, 6, M.WOOD, G.BLOCK)])
    s2, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.PUSH] + [0] * 7), direction=D.FORWARD)
    assert not bool(tr.action_success[0])
    assert tuple(np.asarray(s2.objects.pos[0])) == (5, 6)


def test_floating_plate_makes_deep_water_walkable():
    cfg = scenarios.small_config()
    ter = jnp.full((16, 16), spec.TerrainType.GRASSLAND).at[:, 7].set(spec.TerrainType.DEEP_WATER)
    s = scenarios.flat_world(cfg, agents=[(5, 6, OR.EAST)], terrain=ter)
    s, tr, _, _ = act(cfg, s, action_type=AT.MOVE, direction=D.FORWARD)
    assert not bool(tr.action_success[0])
    # Stone sinks: forming a stone block on deep water is refused.
    s_st = with_inventory(s, 0, K.STONE, 2.0)
    _, tr, _, _ = act(cfg, s_st, action_type=AT.MODIFY, direction=D.FORWARD, parameter=M.STONE)
    assert not bool(tr.action_success[0])
    # Wood floats.
    s = with_inventory(s, 0, K.WOOD, 2.0)
    s, tr, _, _ = act(cfg, s, action_type=AT.MODIFY, direction=D.FORWARD, parameter=M.WOOD)
    assert bool(tr.action_success[0])
    s, tr, _, _ = act(cfg, s, action_type=AT.MOVE, direction=D.FORWARD)
    assert bool(tr.action_success[0]) and tuple(np.asarray(s.agents.pos[0])) == (5, 7)
    check_invariants(cfg, s)
    s, tr, _, _ = act(cfg, s, action_type=AT.MOVE, direction=D.FORWARD)
    assert tuple(np.asarray(s.agents.pos[0])) == (5, 8)


def test_marks_write_read():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH), (8, 8, OR.NORTH)])
    s, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.WRITE] + [0] * 7), direction=D.FORWARD,
                      parameter=5)
    assert int(s.resources.marks[4, 5]) == 6
    s, tr, _, _ = act(cfg, s, action_type=jnp.array([AT.READ] + [0] * 7), direction=D.FORWARD)
    assert bool(tr.action_success[0]) and int(s.agents.read_value[0]) == 6
