import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from standins import mlp_init

from learning.evolution import OpenES, TruncationGA, evolve
from learning.evolution.optimizers import centered_ranks

TEMPLATE = mlp_init(jax.random.PRNGKey(0))
TARGET, _ = ravel_pytree(mlp_init(jax.random.PRNGKey(42)))


def sphere(batched, rng):
    flat = jax.vmap(lambda p: ravel_pytree(p)[0])(batched)
    return -jnp.mean((flat - TARGET) ** 2, axis=1)


def test_centered_ranks():
    np.testing.assert_allclose(centered_ranks(jnp.array([3.0, -1.0, 10.0])), [0.0, -0.5, 0.5])


@pytest.mark.parametrize(
    "strategy",
    [
        OpenES(TEMPLATE, pop_size=64, sigma=0.02, learning_rate=0.02),
        TruncationGA(TEMPLATE, pop_size=64, num_elites=8, sigma=0.01),
    ],
)
def test_strategies_optimise_sphere_over_pytree(strategy):
    start = float(sphere(jax.tree_util.tree_map(lambda x: x[None], TEMPLATE), None)[0])
    state, hist = evolve(strategy, sphere, TEMPLATE, jax.random.PRNGKey(0), 300)
    final = float(
        sphere(jax.tree_util.tree_map(lambda x: x[None], strategy.params(state)), None)[0]
    )
    assert final > 0.5 * start  # fitness is -MSE: at least halve the distance to target
    assert hist["max_fitness"].shape == (300,)
    assert float(hist["max_fitness"][-20:].mean()) > float(hist["max_fitness"][:20].mean())
    assert float(state.best_fitness) >= float(hist["max_fitness"].max()) - 1e-6
    params = strategy.params(state)
    assert jax.tree_util.tree_structure(params) == jax.tree_util.tree_structure(TEMPLATE)


def test_evolve_is_reproducible():
    es = OpenES(TEMPLATE, pop_size=16)
    a, ha = evolve(es, sphere, TEMPLATE, jax.random.PRNGKey(3), 10)
    b, hb = evolve(es, sphere, TEMPLATE, jax.random.PRNGKey(3), 10)
    c, _ = evolve(es, sphere, TEMPLATE, jax.random.PRNGKey(4), 10)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(ha["max_fitness"], hb["max_fitness"])
    assert not np.array_equal(a.mean, c.mean)


def test_ask_shapes_and_antithetic():
    es = OpenES(TEMPLATE, pop_size=8, sigma=0.1)
    st = es.init(TEMPLATE)
    cand, noise = es.ask(st, jax.random.PRNGKey(0))
    np.testing.assert_allclose(noise[:4], -noise[4:])
    assert cand["params"]["Dense_0"]["kernel"].shape[0] == 8
    with pytest.raises(ValueError):
        OpenES(TEMPLATE, pop_size=7)
    with pytest.raises(ValueError):
        TruncationGA(TEMPLATE, pop_size=8, num_elites=8)
    ga = TruncationGA(TEMPLATE, pop_size=8, num_elites=2)
    gs = ga.init(TEMPLATE)
    cand, flat = ga.ask(gs, jax.random.PRNGKey(0))
    assert flat.shape == (8, TARGET.shape[0])
    fit = jnp.arange(8.0)
    gs = ga.tell(gs, flat, fit)
    np.testing.assert_array_equal(gs.elites, flat[jnp.array([7, 6])])
