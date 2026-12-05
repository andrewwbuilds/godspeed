import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from standins import gru_init, mlp_init

from learning.evolution import (
    DEFAULT_TRAIT_TABLE,
    NeuralMutationConfig,
    TraitMutationConfig,
    TraitSpec,
    founder_genomes,
    get_trait,
    mutate_params,
    mutate_traits,
    reflect_into,
    traits_in_bounds,
)
from learning.evolution.mutation import BOUNDARY_CODES, DISTRIBUTION_CODES, layer_scale_tree

T = DEFAULT_TRAIT_TABLE
LOW, HIGH = T.low, T.high


def test_trait_table_documents_units_and_bounds():
    assert T.names == (
        "metabolic_efficiency",
        "movement_cost",
        "thermal_tolerance",
        "perception_radius",
        "reproductive_investment",
        "learning_rate_multiplier",
    )
    assert all(s.units and s.description for s in T.specs)
    with pytest.raises(ValueError):
        TraitSpec("x", 1.0, 0.0, 0.5, "u", "d")
    with pytest.raises(ValueError):
        TraitSpec("x", 0.0, 1.0, 0.5, "u", "d", distribution="lognormal")


def test_founder_genomes_vmapped_and_in_bounds():
    g = founder_genomes(jax.random.PRNGKey(0), 32, mlp_init)
    assert g.traits.shape == (32, T.num_traits)
    assert bool(traits_in_bounds(g.traits).all())
    assert g.neural["params"]["Dense_0"]["kernel"].shape[0] == 32
    assert np.unique(np.asarray(g.genome_id)).size == 32
    assert get_trait(g, "perception_radius").shape == (32,)
    k0 = g.neural["params"]["Dense_0"]["kernel"]
    assert not np.allclose(k0[0], k0[1])


@settings(max_examples=200, deadline=None)
@given(
    x=st.floats(-1e7, 1e7, width=32, allow_subnormal=False),
    low=st.floats(-100, 100, width=32, allow_subnormal=False),
    width=st.floats(0.0009765625, 100, width=32),
)
def test_reflect_into_always_in_bounds(x, low, width):
    lo, hi = jnp.float32(low), jnp.float32(low + width)
    y = float(reflect_into(jnp.float32(x), lo, hi))
    assert float(lo) <= y <= float(hi)


def test_reflect_is_identity_inside_and_mirrors_outside():
    lo, hi = jnp.float32(0.0), jnp.float32(1.0)
    assert np.isclose(float(reflect_into(jnp.float32(0.3), lo, hi)), 0.3)
    assert np.isclose(float(reflect_into(jnp.float32(1.2), lo, hi)), 0.8, atol=1e-6)
    assert np.isclose(float(reflect_into(jnp.float32(-0.25), lo, hi)), 0.25, atol=1e-6)
    assert np.isclose(float(reflect_into(jnp.float32(2.1), lo, hi)), 0.1, atol=1e-5)


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 2**31 - 1),
    dist=st.sampled_from(sorted(DISTRIBUTION_CODES)),
    boundary=st.sampled_from(sorted(BOUNDARY_CODES)),
    scale=st.floats(0.0, 50.0),
    rate=st.floats(0.0, 1.0),
)
def test_mutated_traits_always_respect_bounds(seed, dist, boundary, scale, rate):
    table = T
    for name in table.names:
        table = table.replace_spec(
            name, distribution=dist, boundary=boundary, scale=scale, rate=rate
        )
    cfg = TraitMutationConfig.from_table(table)
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    traits = founder_genomes(k1, 64, mlp_init, table).traits
    keys = jax.random.split(k2, 64)
    out = jax.vmap(mutate_traits, in_axes=(0, None, 0))(traits, cfg, keys)
    assert bool(jnp.isfinite(out).all())
    assert bool(traits_in_bounds(out, table).all())


def _stats_config(dist, scale, rate=1.0):
    table = T
    for name in table.names:
        table = table.replace_spec(name, distribution=dist, scale=scale, rate=rate)
    return TraitMutationConfig.from_table(table)


def _mutate_many(cfg, traits, n=20000, seed=1):
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    return np.asarray(jax.vmap(mutate_traits, in_axes=(None, None, 0))(traits, cfg, keys))


def test_gaussian_mutation_statistics_match_config():
    mid = jnp.asarray((LOW + HIGH) / 2)
    out = _mutate_many(_stats_config("gaussian", 0.01), mid)
    delta = (out - np.asarray(mid)) / (HIGH - LOW)
    np.testing.assert_allclose(delta.mean(0), 0.0, atol=5e-4)
    np.testing.assert_allclose(delta.std(0), 0.01, rtol=0.05)


def test_lognormal_mutation_statistics_match_config():
    mid = jnp.asarray(np.sqrt(LOW * HIGH))
    out = _mutate_many(_stats_config("lognormal", 0.02), mid)
    logr = np.log(out / np.asarray(mid))
    np.testing.assert_allclose(logr.mean(0), 0.0, atol=1e-3)
    np.testing.assert_allclose(logr.std(0), 0.02, rtol=0.05)


def test_cauchy_mutation_statistics_match_config():
    mid = jnp.asarray((LOW + HIGH) / 2)
    out = _mutate_many(_stats_config("cauchy", 0.001), mid)
    delta = np.abs(out - np.asarray(mid)) / (HIGH - LOW)
    np.testing.assert_allclose(np.median(delta, 0), 0.001, rtol=0.06)


def test_per_trait_rate_matches_config():
    cfg = TraitMutationConfig.from_table(T)
    cfg = cfg.replace(rate=jnp.asarray([0.0, 0.1, 0.25, 0.5, 0.9, 1.0], jnp.float32))
    mid = jnp.asarray((LOW + HIGH) / 2)
    out = _mutate_many(cfg, mid)
    frac = (out != np.asarray(mid)).mean(0)
    np.testing.assert_allclose(frac, [0.0, 0.1, 0.25, 0.5, 0.9, 1.0], atol=0.015)


def test_clip_piles_mass_on_bound_reflect_does_not():
    at_high = jnp.asarray(HIGH)
    clip_out = _mutate_many(
        _stats_config("gaussian", 0.05).replace(boundary=jnp.ones(6, jnp.int32)), at_high, 4000
    )
    refl_out = _mutate_many(_stats_config("gaussian", 0.05), at_high, 4000)
    assert (clip_out == HIGH).mean() > 0.45
    assert (refl_out == HIGH).mean() < 0.01
    assert (refl_out <= HIGH).all() and (clip_out <= HIGH).all()


def test_neural_mutation_per_layer_scaling_and_rate():
    params = gru_init(jax.random.PRNGKey(0))
    cfg = NeuralMutationConfig(sigma=0.1, layer_scales=(("Dense_0", 0.0), ("GRUCell", 2.0)))
    scales = layer_scale_tree(params, cfg.layer_scales)
    assert scales["params"]["Dense_0"]["kernel"] == 0.0
    assert scales["params"]["Dense_1"]["kernel"] == 1.0
    keys = jax.random.split(jax.random.PRNGKey(1), 500)
    out = jax.vmap(lambda k: mutate_params(params, cfg, k)[0])(keys)
    d = jax.tree_util.tree_map(lambda o, p: np.asarray(o - p), out, params)
    assert np.all(d["params"]["Dense_0"]["kernel"] == 0)
    np.testing.assert_allclose(d["params"]["Dense_1"]["kernel"].std(), 0.1, rtol=0.05)
    gru = np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(d["params"]["GRUCell_0"])])
    np.testing.assert_allclose(gru.std(), 0.2, rtol=0.05)

    sparse = NeuralMutationConfig(sigma=0.1, rate=0.3)
    out = jax.vmap(lambda k: mutate_params(params, sparse, k)[0])(keys[:50])
    k_d = np.asarray(out["params"]["Dense_1"]["kernel"] - params["params"]["Dense_1"]["kernel"])
    np.testing.assert_allclose((k_d != 0).mean(), 0.3, atol=0.03)


def test_neural_reseed():
    params = mlp_init(jax.random.PRNGKey(0))
    always = NeuralMutationConfig(sigma=0.1, reseed_prob=1.0)
    out, reseeded, seed = mutate_params(params, always, jax.random.PRNGKey(3), mlp_init)
    assert bool(reseeded)
    chex_equal = jax.tree_util.tree_map(
        lambda a, b: bool(jnp.array_equal(a, b)), out, mlp_init(seed)
    )
    assert all(jax.tree_util.tree_leaves(chex_equal))
    never = NeuralMutationConfig(sigma=0.1, reseed_prob=0.0)
    _, reseeded, _ = mutate_params(params, never, jax.random.PRNGKey(3))
    assert not bool(reseeded)
    with pytest.raises(ValueError):
        mutate_params(params, always, jax.random.PRNGKey(3), None)
    keys = jax.random.split(jax.random.PRNGKey(5), 2000)
    flags = jax.vmap(
        lambda k: mutate_params(params, NeuralMutationConfig(reseed_prob=0.2), k, mlp_init)[1]
    )(keys)
    np.testing.assert_allclose(np.asarray(flags).mean(), 0.2, atol=0.03)
