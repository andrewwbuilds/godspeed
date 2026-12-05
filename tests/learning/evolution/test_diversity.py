import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
from standins import mlp_init

from learning.evolution import (
    diversity_metrics,
    founder_genomes,
    sampled_pairwise_distance,
    shannon_diversity,
    trait_moments,
)
from learning.evolution.diversity import flatten_batch


def test_trait_moments_masked():
    traits = jnp.asarray(np.random.default_rng(0).normal(size=(10, 3)), jnp.float32)
    alive = jnp.asarray([1, 0, 1, 1, 0, 1, 1, 0, 0, 1], bool)
    mean, var = trait_moments(traits, alive)
    sel = np.asarray(traits)[np.asarray(alive)]
    np.testing.assert_allclose(mean, sel.mean(0), rtol=1e-5)
    np.testing.assert_allclose(var, sel.var(0), rtol=1e-4)


def test_pairwise_distance_matches_bruteforce():
    g = founder_genomes(jax.random.PRNGKey(0), 10, mlp_init)
    alive = jnp.asarray([1, 1, 0, 1, 0, 1, 1, 0, 1, 0], bool)
    d = sampled_pairwise_distance(g.neural, alive, jax.random.PRNGKey(1), sample_size=10)
    flat = np.asarray(flatten_batch(g.neural))[np.asarray(alive)]
    brute = np.mean([np.linalg.norm(a - b) for a, b in itertools.permutations(flat, 2)])
    np.testing.assert_allclose(float(d), brute, rtol=1e-4)
    assert math.isnan(
        float(
            sampled_pairwise_distance(
                g.neural, jnp.zeros(10, bool).at[0].set(True), jax.random.PRNGKey(1)
            )
        )
    )


def test_shannon_diversity():
    np.testing.assert_allclose(
        float(shannon_diversity(jnp.asarray([5, 5, 5, 5]))), math.log(4), rtol=1e-6
    )
    assert float(shannon_diversity(jnp.asarray([7, 0, 0]))) == 0.0
    np.testing.assert_allclose(
        float(shannon_diversity(jnp.asarray([1, 3]))),
        -(0.25 * math.log(0.25) + 0.75 * math.log(0.75)),
        rtol=1e-6,
    )


def test_diversity_metrics_jit():
    g = founder_genomes(jax.random.PRNGKey(0), 8, mlp_init)
    alive = jnp.asarray([1, 1, 1, 0, 1, 1, 0, 1], bool)
    lineage = jnp.asarray([0, 0, 1, 2, 2, 3, 3, 3])
    family = jnp.asarray([0, 0, 0, 1, 1, 1, 1, 1])
    m = jax.jit(lambda *a: diversity_metrics(*a, max_lineages=4, max_families=2, sample_size=8))(
        g.traits, g.neural, alive, lineage, family, jax.random.PRNGKey(0)
    )
    assert (
        int(m["alive"]) == 6
        and int(m["surviving_lineages"]) == 4
        and int(m["surviving_families"]) == 2
    )
    np.testing.assert_allclose(float(m["family_shannon"]), math.log(2), rtol=1e-6)
    assert m["trait_variance"].shape == (6,)
