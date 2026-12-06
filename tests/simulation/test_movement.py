"""Movement, collision and simultaneous-resolution rules."""

import jax.numpy as jnp
import numpy as np

from simulation import spec
from simulation import scenarios
from tests.simulation.helpers import act

AT, D, OR = spec.ActionType, spec.Direction, spec.Orientation


def positions(state):
    return [tuple(p) for p in np.asarray(state.agents.pos)]


def test_move_forward_and_turn():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.NORTH)])
    s2, tr, _, _ = act(cfg, s, action_type=AT.MOVE, direction=D.FORWARD)
    assert positions(s2)[0] == (4, 5) and bool(tr.action_success[0])
    s3, _, _, _ = act(cfg, s2, action_type=AT.TURN, direction=D.RIGHT)
    assert int(s3.agents.orientation[0]) == OR.EAST
    s4, _, _, _ = act(cfg, s3, action_type=AT.MOVE, direction=D.LEFT)  # relative left = north
    assert positions(s4)[0] == (3, 5)


def test_contested_tile_single_winner():
    cfg = scenarios.small_config()
    # Both agents step into (5, 6).
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 7, OR.WEST)])
    for seed in range(10):
        s2, tr, _, _ = act(cfg, s, rng_seed=seed, action_type=AT.MOVE, direction=D.FORWARD)
        p = positions(s2)[:2]
        assert p.count((5, 6)) == 1
        assert int(tr.action_success[:2].sum()) == 1


def test_winner_not_determined_by_slot_order():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 7, OR.WEST)])
    winners = set()
    for seed in range(20):
        s2, tr, _, _ = act(cfg, s, rng_seed=seed, action_type=AT.MOVE, direction=D.FORWARD)
        winners.add(int(np.argmax(np.asarray(tr.action_success[:2]))))
    assert winners == {0, 1}


def test_swap_is_blocked_and_chain_allowed():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 6, OR.WEST)])
    s2, tr, _, _ = act(cfg, s, action_type=AT.MOVE, direction=D.FORWARD)
    assert positions(s2)[:2] == [(5, 5), (5, 6)] and not bool(tr.action_success[:2].any())
    # Chain: a follows b, b moves into a free tile.
    s = scenarios.flat_world(cfg, agents=[(5, 5, OR.EAST), (5, 6, OR.EAST)])
    s2, tr, _, _ = act(cfg, s, action_type=AT.MOVE, direction=D.FORWARD)
    assert positions(s2)[:2] == [(5, 6), (5, 7)]


def test_blocked_by_stationary_agent_water_object_and_edge():
    cfg = scenarios.small_config()
    ter = jnp.full((16, 16), spec.TerrainType.GRASSLAND).at[3, 5].set(spec.TerrainType.DEEP_WATER)
    s = scenarios.flat_world(
        cfg,
        agents=[(4, 5, OR.NORTH), (8, 8, OR.NORTH), (7, 8, OR.NORTH), (0, 0, OR.NORTH),
                (9, 4, OR.WEST)],
        objects=[(9, 3, spec.MaterialId.STONE, spec.Geometry.BLOCK)], terrain=ter)
    actions = dict(action_type=jnp.array([AT.MOVE, AT.MOVE, AT.NO_OP, AT.MOVE, AT.MOVE, 0, 0, 0]),
                   direction=D.FORWARD)
    s2, tr, _, _ = act(cfg, s, **actions)
    p = positions(s2)
    assert p[0] == (4, 5)  # deep water
    assert p[1] == (8, 8)  # stationary agent ahead
    assert p[3] == (0, 0)  # map edge
    assert p[4] == (9, 4)  # solid object
    assert not np.asarray(tr.action_success)[[0, 1, 3, 4]].any()
