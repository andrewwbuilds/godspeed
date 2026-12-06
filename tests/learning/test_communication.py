import jax
import jax.numpy as jnp
import numpy as np
from learning_test_utils import action, jitted

import contracts as c
from mocks import make_env

POS = [(5, 5), (5, 7), (5, 9), (0, 0)]


def _setup(**over):
    env = make_env(
        "food_collection",
        num_slots=4,
        initial_agents=4,
        comm_enabled=True,
        comm_range=3,
        comm_cost=0.05,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        **over,
    )
    s, _, _ = jitted(env)[0](jax.random.key(0))
    s, obs = jitted(env)[2](s.replace(pos=jnp.array(POS, jnp.int32)))
    return env, s, obs


def test_one_tick_delay_and_range():
    env, s, obs0 = _setup()
    assert np.all(np.asarray(obs0.received_signals) == c.NO_MESSAGE)
    a = action(4, emitted_symbol=[3, 9, c.SILENT, c.SILENT])
    s1, obs1, info1 = jitted(env)[1](s, a, jax.random.key(1))
    sig = np.asarray(obs1.received_signals)
    feat = np.asarray(obs1.received_signal_features)
    # slot0 hears slot1 (distance 2); not itself
    assert sig[0].tolist() == [9] + [c.NO_MESSAGE] * 7
    # slot1 hears slot0
    assert sig[1].tolist() == [3] + [c.NO_MESSAGE] * 7
    np.testing.assert_allclose(feat[1, 0], [0.0, -2 / 3, 2 / 3, 1.0], atol=1e-6)
    # slot2 hears slot1 (distance 2) but not slot0 (distance 4 > range 3)
    assert sig[2].tolist() == [9] + [c.NO_MESSAGE] * 7
    # slot3 far away hears nothing
    assert np.all(sig[3] == c.NO_MESSAGE) and np.all(feat[3] == 0)
    c.check_observation(obs1)
    # delivered for exactly one tick
    s2, obs2, _ = jitted(env)[1](s1, action(4), jax.random.key(2))
    assert np.all(np.asarray(obs2.received_signals) == c.NO_MESSAGE)


def test_emission_energy_cost_and_mask():
    env, s, _ = _setup()
    a = action(4, emitted_symbol=[3, c.SILENT, c.SILENT, c.SILENT])
    _, _, info = jitted(env)[1](s, a, jax.random.key(1))
    d = np.asarray(info.energy_delta)
    np.testing.assert_allclose(d[0], -(env.cfg.energy_decay + 0.05), atol=1e-6)
    np.testing.assert_allclose(d[1:], -env.cfg.energy_decay, atol=1e-6)
    low = s.replace(energy=s.energy.at[0].set(0.04))
    low, obs = jitted(env)[2](low)
    m = np.asarray(obs.action_mask.emitted_symbol)
    assert m[0].tolist() == [False] * 16 + [True]
    assert m[1].all()


def test_nearest_first_and_bandwidth_limit():
    env = make_env(
        "food_collection",
        num_slots=12,
        initial_agents=12,
        comm_enabled=True,
        comm_range=5,
        comm_cost=0.0,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
    )
    s, _, _ = jitted(env)[0](jax.random.key(0))
    pos = [(8, 8)] + [(8, 8 + k) for k in range(1, 6)] + [(8 - k, 8) for k in range(1, 7)]
    s, _ = jitted(env)[2](s.replace(pos=jnp.array(pos, jnp.int32)))
    syms = [c.SILENT] + list(range(11))
    _, obs, _ = jitted(env)[1](s, action(12, emitted_symbol=syms), jax.random.key(1))
    got = np.asarray(obs.received_signals)[0]
    # M=8 slots; nearest first, ties broken by sender slot; the 6th-row sender is out of range
    assert got.tolist() == [0, 5, 1, 6, 2, 7, 3, 8]
