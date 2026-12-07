import jax
import jax.numpy as jnp
import numpy as np
import pytest
from learning_test_utils import action, jitted

import contracts as c
from contracts import ActionType as AT
from mocks import make_env
from mocks.gridworld import CH_FOOD, CH_WALL


def _two_agents(task, pos, **over):
    env = make_env(task, num_slots=4, initial_agents=2, **over)
    s, _, _ = jitted(env)[0](jax.random.key(0))
    full = jnp.array(pos + [(0, 0)] * (4 - len(pos)), jnp.int32)
    s = s.replace(pos=full, food=jnp.zeros_like(s.food))
    return env, s


def test_contested_food_single_winner_without_slot_bias():
    env, s = _two_agents("food_collection", [(3, 3), (3, 3)], food_spawn_attempts=0)
    s, _ = jitted(env)[2](s.replace(food=s.food.at[3, 3].set(1)))
    a = action(4, action_type=[AT.CONSUME, AT.CONSUME, 0, 0])
    winners = []
    for k in range(40):
        s1, _, info = jitted(env)[1](s, a, jax.random.key(k))
        fc = np.asarray(info.food_consumed)
        assert fc[:2].sum() == 1.0 and int(s1.food[3, 3]) == 0
        winners.append(int(np.argmax(fc)))
    assert 0 < sum(winners) < 40


def test_give_transfers_inventory_to_observed_target():
    env, s = _two_agents("multi_agent", [(2, 2), (2, 3)], food_spawn_attempts=0)
    s, obs = jitted(env)[2](s.replace(inventory=jnp.array([2, 0, 0, 0], jnp.int32)))
    m = obs.action_mask
    assert bool(m.action_type[0, AT.GIVE]) and not bool(m.action_type[1, AT.GIVE])
    assert np.asarray(m.target_id[0, AT.GIVE]).tolist()[:2] == [True, False]
    assert not bool(m.target_id[0, AT.GIVE, c.NO_TARGET])
    assert np.asarray(m.parameter[0, AT.GIVE]).tolist() == [True, True, False, False]
    a = action(4, action_type=[AT.GIVE, 0, 0, 0], target_id=[0, 24, 24, 24], parameter=[1, 0, 0, 0])
    s1, obs1, _ = jitted(env)[1](s, a, jax.random.key(1))
    assert np.asarray(s1.inventory).tolist()[:2] == [0, 2]
    np.testing.assert_allclose(np.asarray(obs1.inventory)[:2, 0], [0.0, 2 / 3], atol=1e-6)


def test_attack_damages_target():
    env, s = _two_agents("multi_agent", [(2, 2), (3, 3)], food_spawn_attempts=0)
    s, _ = jitted(env)[2](s)
    a = action(4, action_type=[AT.ATTACK, 0, 0, 0], target_id=[0, 24, 24, 24])
    _, _, info = jitted(env)[1](s, a, jax.random.key(1))
    cfg = env.cfg
    np.testing.assert_allclose(
        np.asarray(info.energy_delta)[:2],
        [-(cfg.energy_decay + cfg.attack_cost), -(cfg.energy_decay + cfg.attack_damage)],
        atol=1e-6,
    )


def test_invalid_action_is_treated_as_noop():
    env, s = _two_agents("food_collection", [(2, 2), (5, 5)], food_spawn_attempts=0)
    s, _ = jitted(env)[2](s)
    a = action(
        4, action_type=[AT.GIVE, AT.MOVE, 0, 0], target_id=[0, 24, 24, 24], direction=[8, 8, 8, 8]
    )
    s1, _, _ = jitted(env)[1](s, a, jax.random.key(1))
    np.testing.assert_array_equal(np.asarray(s1.pos[:2]), [[2, 2], [5, 5]])


def test_delayed_resource_reward_arrives_n_ticks_later():
    env, s = _two_agents("delayed_reward", [(4, 4), (9, 9)], food_spawn_attempts=0)
    s, _ = jitted(env)[2](s.replace(food=s.food.at[4, 4].set(1)))
    cfg = env.cfg
    a = action(4, action_type=[AT.CONSUME, 0, 0, 0])
    s, _, info = jitted(env)[1](s, a, jax.random.key(0))
    assert float(info.food_consumed[0]) == 1.0
    deltas = [float(info.energy_delta[0])]
    for t in range(1, 15):
        s, _, info = jitted(env)[1](s, action(4), jax.random.key(t))
        deltas.append(float(info.energy_delta[0]))
    expected = [-cfg.energy_decay] * 15
    expected[cfg.food_delay] += cfg.food_energy
    np.testing.assert_allclose(deltas, expected, atol=1e-6)


def test_partial_observability_hides_food_without_leaking_through_mask():
    env = make_env("partial_observability")
    s, obs, _ = jitted(env)[0](jax.random.key(0))
    step = jax.jit(env.step)
    vis, leaks = [], 0
    for t in range(60):
        s, obs, _ = step(s, action(8), jax.random.key(t))
        v = np.asarray(s.food_visible)
        vis.append(v)
        food_ch = np.asarray(obs.spatial_grid[..., CH_FOOD]).sum((-1, -2))
        assert np.all(food_ch[~v] == 0)
        assert np.all(~np.asarray(obs.nearby_objects_mask)[~v])
        consume_ok = np.asarray(obs.action_mask.action_type[:, AT.CONSUME])
        alive = np.asarray(s.alive)
        leaks += int(np.sum(~consume_ok[~v & alive]))
    frac = np.mean(vis)
    assert 0.12 < frac < 0.28
    assert leaks == 0


def test_information_sharing_roles():
    env = make_env("information_sharing")
    s, obs, _ = jitted(env)[0](jax.random.key(0))
    speakers = np.asarray(s.seer)
    assert speakers.tolist() == [True, False, True, False]
    assert np.all(np.asarray(s.pos)[speakers] == [5, 5])
    food_seen = np.asarray(obs.spatial_grid[..., CH_FOOD]).sum((-1, -2))
    assert np.all(food_seen[speakers] > 0) and np.all(food_seen[~speakers] == 0)
    om = np.asarray(obs.nearby_objects_mask)
    assert om[speakers].any() and not om[~speakers].any()
    at = np.asarray(obs.action_mask.action_type)
    assert not at[speakers, AT.MOVE].any() and at[~speakers, AT.MOVE].all()
    assert at[~speakers, AT.CONSUME].all()
    assert np.asarray(obs.action_mask.emitted_symbol)[:, :16].all()
    assert np.all(np.asarray(obs.received_signals) == c.NO_MESSAGE)


def _listener_on_patch(task, **over):
    env = make_env(task, **over)
    s, _, _ = jitted(env)[0](jax.random.key(0))
    centre = s.patch_center
    pos = s.pos.at[1].set(centre).at[3].set(centre)
    s, _ = jitted(env)[2](s.replace(pos=pos))
    a = action(4, action_type=[0, AT.CONSUME, 0, AT.CONSUME])
    s1, _, info = jitted(env)[1](s, a, jax.random.key(1))
    return s, s1, info


def test_information_sharing_non_rival_patch_feeds_everyone():
    s, s1, info = _listener_on_patch("information_sharing")
    assert np.asarray(info.food_consumed).tolist() == [0.0, 1.0, 0.0, 1.0]
    np.testing.assert_array_equal(np.asarray(s1.food), np.asarray(s.food))


def test_information_sharing_rival_patch_feeds_one_and_relocates():
    s, s1, info = _listener_on_patch("information_sharing_rival")
    assert float(info.food_consumed.sum()) == 1.0
    assert int(s1.food.sum()) == 1
    assert not np.array_equal(np.asarray(s1.patch_center), np.asarray(s.patch_center))


def test_oracle_messages_privileged_baseline():
    from mocks.gridworld import oracle_symbol

    env = make_env("information_sharing", oracle_messages=True)
    s, obs, _ = jitted(env)[0](jax.random.key(3))
    sig = np.asarray(obs.received_signals)
    expected = np.asarray(oracle_symbol(s.pos, s.patch_center[None, :]))
    listeners = ~np.asarray(s.seer)
    np.testing.assert_array_equal(sig[listeners, 0], expected[listeners])
    assert np.all(sig[~listeners] == c.NO_MESSAGE)
    feats = np.asarray(obs.received_signal_features)[listeners, 0]
    assert np.all(feats == np.array([0, 0, 0, 1], np.float32))
    assert oracle_symbol(jnp.array([5, 5]), jnp.array([2, 5])) == c.Direction.N
    assert oracle_symbol(jnp.array([5, 5]), jnp.array([5, 9])) == c.Direction.E
    assert oracle_symbol(jnp.array([5, 5]), jnp.array([8, 2])) == c.Direction.SW
    assert oracle_symbol(jnp.array([5, 5]), jnp.array([5, 5])) == 8
    c.check_observation(obs)


@pytest.mark.parametrize("cue", [0, 1])
def test_cue_memory_cue_hold_and_outcome(cue):
    from mocks.gridworld import CH_CUE, CH_SITE

    env = make_env("cue_memory", cue_delay=4)
    reset, step, refresh = jitted(env)
    s, obs, _ = reset(jax.random.key(0))
    s, obs = refresh(
        s.replace(cue_site=jnp.int32(cue), food=jnp.zeros_like(s.food).at[0, cue * 8].set(1))
    )
    assert np.asarray(s.pos[0]).tolist() == [4, 4]
    grid = np.asarray(obs.spatial_grid[0])
    real = (0 - 4 + 5, cue * 8 - 4 + 5)
    assert grid[real + (CH_CUE,)] == 1.0 and grid[..., CH_CUE].sum() == 1.0
    assert grid[..., CH_SITE].sum() == 2.0 and grid[..., CH_FOOD].sum() == 0.0
    noop = action(1)
    for t in range(4):
        assert not bool(obs.action_mask.action_type[0, AT.MOVE])
        s, obs, _ = step(s, noop, jax.random.key(t))
        assert float(obs.spatial_grid[0, ..., CH_CUE].sum()) == 0.0
    assert bool(obs.action_mask.action_type[0, AT.MOVE])

    def go(site):
        st, ob = s, obs
        d = c.Direction.NW if site == 0 else c.Direction.NE
        for t in range(4):
            st, ob, _ = step(st, action(1, action_type=[AT.MOVE], direction=[d]), jax.random.key(t))
        st, ob, info = step(st, action(1, action_type=[AT.CONSUME]), jax.random.key(9))
        return st, info

    st, info = go(cue)
    assert float(info.food_consumed[0]) == 1.0
    st, info = go(1 - cue)
    assert float(info.food_consumed[0]) == 0.0 and int(st.food.sum()) == 0


@pytest.mark.parametrize("cue", [0, 1])
def test_cue_memory_gated_charges_only_the_wrong_site(cue):
    """The gate's cost is real: standing on the decoy drains energy, the cued site does not."""
    env = make_env("cue_memory_gated", cue_delay=4)
    cfg = env.cfg
    reset, step, refresh = jitted(env)
    s, _, _ = reset(jax.random.key(0))
    sites = [[0, 0], [0, 8]]
    decoy, real = sites[1 - cue], sites[cue]
    s, _ = refresh(
        s.replace(
            cue_site=jnp.int32(cue),
            pos=jnp.array([decoy], jnp.int32),
            energy=jnp.array([0.9], jnp.float32),
            food=jnp.zeros_like(s.food),
        )
    )
    _, _, info = step(s, action(1), jax.random.key(1))
    np.testing.assert_allclose(
        float(info.energy_delta[0]), -cfg.energy_decay - cfg.cue_wrong_site_penalty, atol=1e-6
    )
    s, _ = refresh(
        s.replace(
            pos=jnp.array([real], jnp.int32),
            energy=jnp.array([0.9], jnp.float32),
            food=jnp.zeros_like(s.food),
        )
    )
    _, _, info = step(s, action(1), jax.random.key(2))
    np.testing.assert_allclose(float(info.energy_delta[0]), -cfg.energy_decay, atol=1e-6)

    ungated = make_env("cue_memory", cue_delay=4)
    s2, _, _ = jitted(ungated)[0](jax.random.key(0))
    s2, _ = jitted(ungated)[2](
        s2.replace(
            cue_site=jnp.int32(cue),
            pos=jnp.array([decoy], jnp.int32),
            energy=jnp.array([0.9], jnp.float32),
            food=jnp.zeros_like(s2.food),
        )
    )
    _, _, info2 = jitted(ungated)[1](s2, action(1), jax.random.key(1))
    np.testing.assert_allclose(
        float(info2.energy_delta[0]), -ungated.cfg.energy_decay, atol=1e-6
    )


def test_cue_memory_visible_keeps_the_cue_lit():
    """Diagnosis (a): the cue is still in view after tick 0, so the task needs no memory."""
    from mocks.gridworld import CH_CUE

    for preset, expected in (("cue_memory", 0.0), ("cue_memory_visible", 1.0)):
        env = make_env(preset, cue_delay=4)
        reset, step, refresh = jitted(env)
        s, obs, _ = reset(jax.random.key(0))
        s, obs = refresh(
            s.replace(cue_site=jnp.int32(1), food=jnp.zeros_like(s.food).at[0, 8].set(1))
        )
        assert float(obs.spatial_grid[0, ..., CH_CUE].sum()) == 1.0
        for t in range(3):
            s, obs, _ = step(s, action(1), jax.random.key(t))
            assert float(obs.spatial_grid[..., CH_CUE].sum()) == expected
        # the movement lock is unchanged by the visible cue
        assert not bool(obs.action_mask.action_type[0, AT.MOVE])


def test_cue_memory_switch_moves_the_cue_and_the_food():
    """The gate preset: a second cue names a different site at the switch, and food follows it."""
    from mocks.gridworld import CH_CUE

    cfg = make_env("cue_memory_switch").cfg
    env = make_env("cue_memory_switch")
    reset, step, refresh = jitted(env)
    s, obs, _ = reset(jax.random.key(3))
    sites = [[0, 0], [0, 5], [0, 10]]
    s, obs = refresh(
        s.replace(
            cue_site=jnp.int32(0),
            cue_site2=jnp.int32(2),
            food=jnp.zeros_like(s.food),
        )
    )
    s, obs = refresh(s.replace(food=s.food.at[0, 0].set(1)))
    assert np.argwhere(np.asarray(obs.spatial_grid[0, ..., CH_CUE]) > 0).tolist() == [[1, 0]]
    assert np.asarray(s.pos[0]).tolist() == [4, 5]

    for t in range(cfg.cue_switch_tick):
        cue = np.argwhere(np.asarray(obs.spatial_grid[0, ..., CH_CUE]) > 0).tolist()
        assert cue == ([[1, 0]] if t == 0 else []), t
        assert bool(obs.action_mask.action_type[0, AT.MOVE]) == (t >= cfg.cue_delay), t
        assert np.argwhere(np.asarray(s.food) > 0).tolist() == [[0, 0]], t
        s, obs, _ = step(s, action(1), jax.random.key(t))

    assert np.argwhere(np.asarray(obs.spatial_grid[0, ..., CH_CUE]) > 0).tolist() == [[1, 10]]
    assert np.argwhere(np.asarray(s.food) > 0).tolist() == [[0, 10]]
    assert sites[int(s.cue_site2)] == [0, 10]


def test_cue_sites_are_distinct_and_within_the_grid():
    for preset in ("cue_memory", "cue_memory_gated", "cue_memory_visible", "cue_memory_switch"):
        cfg = make_env(preset).cfg
        sites = np.asarray(
            [[0, int(c)] for c in np.linspace(0, cfg.width - 1, cfg.cue_num_sites, dtype=int)]
        )
        assert sites.shape[0] == cfg.cue_num_sites
        assert sites[:, 1].max() == cfg.width - 1 and sites[:, 1].min() == 0


def test_reproduction_rule_fills_free_slot_with_parent_id():
    env = make_env("reproduction", num_slots=4, initial_agents=2, food_spawn_attempts=0)
    reset, step, refresh = jitted(env)
    s, _, _ = reset(jax.random.key(0))
    s, _ = refresh(s.replace(energy=s.energy.at[0].set(0.95).at[1].set(0.5)))
    s1, _, info = step(s, action(4), jax.random.key(1))
    cfg = env.cfg
    assert np.asarray(info.born).tolist() == [False, False, True, False]
    assert int(info.agent_id[2]) == 2 and int(s1.parent_id[2]) == 0
    np.testing.assert_array_equal(np.asarray(s1.pos[2]), np.asarray(s.pos[0]))
    np.testing.assert_allclose(float(info.energy[2]), cfg.offspring_energy)
    np.testing.assert_allclose(
        float(info.energy_delta[0]), -cfg.energy_decay - cfg.reproduce_cost, atol=1e-6
    )
    assert float(info.energy_delta[2]) == 0.0
    c.check_step_info(info)


def test_walls_block_movement_and_appear_in_grid():
    env = make_env("obstacle_navigation", num_slots=2, initial_agents=1)
    s, _, _ = jitted(env)[0](jax.random.key(0))
    walls = jnp.zeros_like(s.walls).at[4, 5].set(True)
    s, obs = jitted(env)[2](s.replace(walls=walls, pos=jnp.array([[4, 4], [0, 0]], jnp.int32)))
    assert float(obs.spatial_grid[0, 5, 6, CH_WALL]) == 1.0
    assert not bool(obs.action_mask.direction[0, AT.MOVE, c.Direction.E])
    assert bool(obs.action_mask.direction[0, AT.MOVE, c.Direction.W])
    s1, _, _ = jitted(env)[1](
        s, action(2, action_type=[AT.MOVE, 0], direction=[c.Direction.E, 8]), jax.random.key(1)
    )
    assert np.asarray(s1.pos[0]).tolist() == [4, 4]
    s2, _, _ = jitted(env)[1](
        s, action(2, action_type=[AT.MOVE, 0], direction=[c.Direction.W, 8]), jax.random.key(1)
    )
    assert np.asarray(s2.pos[0]).tolist() == [4, 3]


def test_env_exposes_no_reward():
    assert "reward" not in c.StepInfo.__dataclass_fields__
