import jax
import jax.numpy as jnp
import numpy as np

from contracts.validation import action_is_valid, check_action
from learning.evolution import OpenES, evolve
from learning.evolution.mock_food import (
    TASK,
    ForagerMLP,
    evaluate_params,
    make_fitness_fn,
    make_policy,
)
from mocks import make_env


def setup():
    env = make_env(TASK)
    model = ForagerMLP(hidden=8)
    act = make_policy(model)
    _, obs, _ = env.reset(jax.random.PRNGKey(0))
    params = model.init(jax.random.PRNGKey(1), obs.spatial_grid[0], obs.biological_state[0])
    return env, act, params, obs


def test_forager_actions_respect_masks():
    env, act, params, obs = setup()
    action = act(params, obs, jax.random.PRNGKey(2))
    check_action(action, batch_shape=(env.cfg.num_slots,), mask=obs.action_mask)
    assert bool(action_is_valid(action, obs.action_mask).all())


def test_fitness_fn_shapes_and_common_random_numbers():
    env, act, params, _ = setup()
    fit = jax.jit(make_fitness_fn(env, act, train_worlds=2, steps=8))
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x, x, x + 0.5]), params)
    f = fit(batch, jax.random.PRNGKey(0))
    assert f.shape == (3,) and bool(jnp.isfinite(f).all())
    assert float(f[0]) == float(f[1])


def test_evolve_on_mock_runs_and_evaluates():
    env, act, params, _ = setup()
    fit = make_fitness_fn(env, act, train_worlds=1, steps=8)
    es = OpenES(params, pop_size=4)
    state, hist = evolve(es, fit, params, jax.random.PRNGKey(0), 2)
    assert hist["mean_fitness"].shape == (2,)
    food = evaluate_params(env, act, es.params(state), num_worlds=2, steps=8, seed=0)
    assert food.shape == (2,) and np.all(food >= 0)
