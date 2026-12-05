import jax
import jax.numpy as jnp
import numpy as np
import pytest
from standins import gru_carry, gru_init, make_config, mlp_init

from learning.evolution import (
    AgentPolicy,
    BirthInfo,
    NeuralMutationConfig,
    crossover,
    founder_genome,
    inherit,
    inherit_batch,
    traits_in_bounds,
)
from learning.evolution.inheritance import REGIME_CODES


def leaves(t):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(t)]


def tree_equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(leaves(a), leaves(b), strict=True))


def any_shared_value(a, b):
    """True if any randomly-initialised element of b reappears at the same position in a.

    Zero entries are skipped: initialisers set biases to exactly 0 for every agent.
    """
    return any(np.any((x == y) & (y != 0)) for x, y in zip(leaves(a), leaves(b), strict=True))


def parent(init_fn=gru_init, carry=None, learned_offset=100.0, seed=0):
    """A parent whose birth params and learned params are deliberately far apart."""
    g = founder_genome(jax.random.PRNGKey(seed), 7, init_fn)
    learned = jax.tree_util.tree_map(lambda x: x + learned_offset, g.neural)
    carry = gru_carry() + 3.0 if carry is None else carry
    return g, AgentPolicy(params=learned, carry=carry)


BIRTH = BirthInfo.make(
    offspring_id=11,
    offspring_genome_id=21,
    tick=5,
    slot=3,
    world_id=2,
    parent_id=4,
    parent_generation=6,
    parent_lineage_id=1,
    parent_family_id=9,
)


def test_darwinian_copies_birth_params_never_learned():
    g, pol = parent()
    exact = inherit(
        g, pol, make_config("darwinian", gru_init, sigma=0.0), jax.random.PRNGKey(1), birth=BIRTH
    )
    assert tree_equal(exact.params, g.neural)
    assert not any_shared_value(exact.params, pol.params)

    cfg = make_config("darwinian", gru_init, sigma=0.01)
    off = inherit(g, pol, cfg, jax.random.PRNGKey(1), birth=BIRTH)
    diffs = [np.abs(o - b).max() for o, b in zip(leaves(off.params), leaves(g.neural), strict=True)]
    assert 0 < max(diffs) < 0.1
    other_learned = AgentPolicy(
        params=jax.tree_util.tree_map(lambda x: -x * 7.0, pol.params), carry=pol.carry
    )
    off2 = inherit(g, other_learned, cfg, jax.random.PRNGKey(1), birth=BIRTH)
    assert tree_equal(off.params, off2.params)
    assert tree_equal(off.genome.neural, off.params)


def test_lamarckian_copies_learned_params():
    g, pol = parent()
    exact = inherit(
        g, pol, make_config("lamarckian", gru_init, sigma=0.0), jax.random.PRNGKey(1), birth=BIRTH
    )
    assert tree_equal(exact.params, pol.params)
    assert tree_equal(exact.genome.neural, pol.params)

    cfg = make_config("lamarckian", gru_init, sigma=0.01)
    off = inherit(g, pol, cfg, jax.random.PRNGKey(1), birth=BIRTH)
    diffs = [
        np.abs(o - lp).max() for o, lp in zip(leaves(off.params), leaves(pol.params), strict=True)
    ]
    assert 0 < max(diffs) < 0.1
    shifted = AgentPolicy(
        params=jax.tree_util.tree_map(lambda x: x + 1.0, pol.params), carry=pol.carry
    )
    off2 = inherit(g, shifted, cfg, jax.random.PRNGKey(1), birth=BIRTH)
    assert not tree_equal(off.params, off2.params)


def test_cultural_control_shares_nothing_with_parent():
    cfg = make_config("cultural_control", gru_init, sigma=0.01)
    key = jax.random.PRNGKey(1)
    g, pol = parent(seed=0)
    off = inherit(g, pol, cfg, key, birth=BIRTH)
    assert not any_shared_value(off.params, g.neural)
    assert not any_shared_value(off.params, pol.params)
    assert not np.array_equal(np.asarray(off.genome.init_seed), np.asarray(g.init_seed))
    # Output is a function of rng alone: a completely different parent gives identical weights.
    g2, pol2 = parent(seed=99, learned_offset=-50.0)
    off2 = inherit(g2, pol2, cfg, key, birth=BIRTH)
    assert tree_equal(off.params, off2.params)
    assert tree_equal(off.params, gru_init(off.genome.init_seed))
    # And weights are uncorrelated with the parent's across many births.
    keys = jax.random.split(jax.random.PRNGKey(2), 64)
    kids = jax.vmap(lambda k: inherit(g, pol, cfg, k).params)(keys)
    pk = np.asarray(g.neural["params"]["Dense_1"]["kernel"]).ravel()
    ck = np.asarray(kids["params"]["Dense_1"]["kernel"]).reshape(64, -1)
    corr = np.mean([np.corrcoef(pk, c)[0, 1] for c in ck])
    assert abs(corr) < 0.05


def test_cultural_control_fresh_traits_option():
    g, pol = parent()
    cfg = make_config("cultural_control", gru_init, trait_inheritance="fresh")
    a = inherit(g, pol, cfg, jax.random.PRNGKey(1))
    g2 = g.replace(traits=g.traits * 0 + jnp.asarray(cfg.trait_mutation.low))
    b = inherit(g2, pol, cfg, jax.random.PRNGKey(1))
    np.testing.assert_array_equal(a.genome.traits, b.genome.traits)
    assert bool(traits_in_bounds(a.genome.traits))


@pytest.mark.parametrize("regime", ["darwinian", "lamarckian", "cultural_control"])
def test_offspring_carry_record_and_reproducibility(regime):
    g, pol = parent()
    cfg = make_config(regime, gru_init)
    a = inherit(g, pol, cfg, jax.random.PRNGKey(1), birth=BIRTH)
    b = inherit(g, pol, cfg, jax.random.PRNGKey(1), birth=BIRTH)
    c = inherit(g, pol, cfg, jax.random.PRNGKey(2), birth=BIRTH)
    assert tree_equal(a, b)
    assert not tree_equal(a.params, c.params)
    np.testing.assert_array_equal(a.carry, np.zeros_like(pol.carry))
    r = a.record
    assert (int(r.agent_id), int(r.parent_id), int(r.genome_id), int(r.parent_genome_id)) == (
        11,
        4,
        21,
        7,
    )
    assert (int(r.birth_tick), int(r.generation), int(r.lineage_id), int(r.family_id)) == (
        5,
        7,
        1,
        9,
    )
    assert (int(r.slot), int(r.world_id), int(r.regime)) == (3, 2, REGIME_CODES[regime])
    assert int(a.genome.genome_id) == 21 and int(a.genome.parent_genome_id) == 7
    assert bool(traits_in_bounds(a.genome.traits))


def test_inherit_batch_is_vmapped_and_jittable():
    n = 16
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    gs = jax.vmap(lambda k: founder_genome(k, 0, mlp_init))(keys)
    pols = AgentPolicy(params=gs.neural, carry=jnp.ones((n, 4)))
    births = jax.vmap(lambda i: BirthInfo.make(offspring_id=i))(jnp.arange(n))
    cfg = make_config("darwinian", mlp_init)
    off = jax.jit(inherit_batch)(gs, pols, cfg, keys, births)
    assert off.genome.traits.shape == (n, 6)
    assert off.carry.shape == (n, 4) and not off.carry.any()
    np.testing.assert_array_equal(off.record.agent_id, np.arange(n))
    one = inherit(
        jax.tree_util.tree_map(lambda x: x[3], gs),
        jax.tree_util.tree_map(lambda x: x[3], pols),
        cfg,
        keys[3],
        birth=jax.tree_util.tree_map(lambda x: x[3], births),
    )
    np.testing.assert_allclose(off.genome.traits[3], one.genome.traits, rtol=1e-6)


def test_reseed_mutation_in_darwinian():
    g, pol = parent()
    cfg = make_config(
        "darwinian", gru_init, neural_mutation=NeuralMutationConfig(sigma=0.01, reseed_prob=1.0)
    )
    off = inherit(g, pol, cfg, jax.random.PRNGKey(4))
    assert bool(off.record.reseeded)
    assert tree_equal(off.params, gru_init(off.genome.init_seed))


def test_crossover_is_disabled():
    g, pol = parent()
    with pytest.raises(NotImplementedError):
        crossover(g, g, make_config(), jax.random.PRNGKey(0))
    cfg = make_config(crossover=True)
    with pytest.raises(NotImplementedError):
        cfg.validate()
    with pytest.raises(NotImplementedError):
        inherit(g, pol, cfg, jax.random.PRNGKey(0))


def test_config_validation():
    make_config().validate()
    with pytest.raises(ValueError):
        make_config("telepathic").validate()
    with pytest.raises(ValueError):
        make_config("cultural_control", init_fn=None).validate()
