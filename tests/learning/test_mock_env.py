import jax
import numpy as np
import pytest
from learning_test_utils import rollout

import contracts as c
from agents.baselines import random_policy
from mocks import TASKS, make_env

ALL_TASKS = sorted(TASKS)


@pytest.mark.parametrize("task", ALL_TASKS)
def test_random_rollout_satisfies_contract(task):
    env = make_env(task, max_steps=30)
    reset_info, (obs, act, info) = rollout(env, random_policy, jax.random.key(0), 3, 40)
    T, W, A = info.alive.shape
    assert (W, A) == (3, env.cfg.num_slots)
    c.check_step_info(reset_info, (W, A))
    assert np.all(np.asarray(reset_info.born) == np.asarray(reset_info.alive))
    c.check_observation(obs, env.cfg.contract, (T, W, A))
    c.check_step_info(info, (T, W, A))
    c.check_action(act, env.cfg.contract, (T, W, A), mask=obs.action_mask)


@pytest.mark.parametrize("task", ALL_TASKS)
def test_masks_have_valid_entry_per_row_and_dead_slots_are_sentinel(task):
    env = make_env(task, max_steps=30)
    _, (obs, _, _) = rollout(env, random_policy, jax.random.key(1), 3, 40)
    m = obs.action_mask
    for head in ("action_type", "target_id", "direction", "parameter", "emitted_symbol"):
        assert np.all(np.asarray(getattr(m, head)).any(-1)), head
    alive = np.asarray(obs.biological_state[..., 0] > 0) | np.asarray(
        obs.spatial_grid[..., 5].sum((-1, -2)) > 0
    )
    dead = ~alive
    if dead.any():
        sentinel = c.sentinel_action_mask(dead.shape, env.cfg.contract)
        for head in ("action_type", "target_id", "direction", "parameter", "emitted_symbol"):
            np.testing.assert_array_equal(
                np.asarray(getattr(m, head))[dead], np.asarray(getattr(sentinel, head))[dead]
            )
        assert np.all(np.asarray(obs.spatial_grid)[dead] == 0)


@pytest.mark.parametrize("task", ALL_TASKS)
def test_determinism_under_fixed_seed(task):
    env = make_env(task, max_steps=30)
    a = rollout(env, random_policy, jax.random.key(7), 3, 40)
    b = rollout(env, random_policy, jax.random.key(7), 3, 40)
    d = rollout(env, random_policy, jax.random.key(8), 3, 40)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    differs = any(
        not np.array_equal(np.asarray(x), np.asarray(y))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(d), strict=True)
    )
    assert differs


@pytest.mark.parametrize("task", ["food_collection", "multi_agent", "information_sharing"])
def test_vmap_over_worlds_matches_single_world(task):
    env = make_env(task)
    keys = jax.random.split(jax.random.key(3), 4)
    bstate, bobs, binfo = jax.jit(jax.vmap(env.reset))(keys)
    step_keys = jax.random.split(jax.random.key(4), 4)
    act = jax.jit(random_policy)(jax.random.key(5), bobs)
    bs2, bo2, bi2 = jax.jit(jax.vmap(env.step))(bstate, act, step_keys)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    for w in range(4):
        s, o, i = reset(keys[w])
        a_w = jax.tree.map(lambda x, w=w: x[w], act)
        s2, o2, i2 = step(s, a_w, step_keys[w])
        for x, y in zip(jax.tree.leaves((o2, i2)), jax.tree.leaves((bo2, bi2)), strict=True):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y)[w], rtol=1e-6, atol=1e-6)


def test_obs_has_no_identity_channels():
    env = make_env("multi_agent")
    _, obs, info = jax.jit(env.reset)(jax.random.key(0))
    fields = set(obs.__dataclass_fields__)
    assert fields == {
        "spatial_grid",
        "biological_state",
        "inventory",
        "nearby_agents",
        "nearby_agents_mask",
        "nearby_objects",
        "nearby_objects_mask",
        "received_signals",
        "received_signal_features",
        "action_mask",
    }
    feats = np.asarray(obs.nearby_agents)[..., 7:]
    assert np.all(feats == 0)


def test_energy_decay_and_starvation_death():
    env = make_env(
        "food_collection",
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        energy_decay=1 / 64,
        initial_energy=0.5,
    )
    s, o, i = env.reset(jax.random.key(0))
    step = jax.jit(env.step)
    noop = c.noop_action((env.cfg.num_slots,))
    deaths_at = None
    for t in range(1, 80):
        s, o, i = step(s, noop, jax.random.key(t))
        np.testing.assert_allclose(
            np.asarray(i.energy_delta)[np.asarray(i.alive)], -1 / 64, atol=1e-6
        )
        if bool(i.terminated.any()):
            deaths_at = t
            break
    assert deaths_at == 32
    assert not bool(i.alive.any()) and bool(i.terminated.all())
    assert bool(env.world_done(s))


def test_autoreset_after_time_limit():
    env = make_env("food_collection", max_steps=5)
    s, o, i = env.reset(jax.random.key(0))
    step = jax.jit(env.step_autoreset)
    noop = c.noop_action((env.cfg.num_slots,))
    for t in range(1, 6):
        s, o, i, final = step(s, noop, jax.random.key(t))
    assert int(s.tick) == 0
    assert bool(i.truncated.all()) and bool(i.born.all()) and not bool(i.terminated.any())
    assert not np.array_equal(np.asarray(o.spatial_grid), np.asarray(final.spatial_grid))
