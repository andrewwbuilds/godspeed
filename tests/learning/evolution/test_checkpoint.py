import jax
import jax.numpy as jnp
import numpy as np
from standins import gru_carry, gru_init, make_config

from learning.evolution import (
    DEFAULT_TRAIT_TABLE,
    BirthRequests,
    NeuralMutationConfig,
    PendingBirths,
    PopulationConfig,
    TraitMutationConfig,
    enqueue_births,
    init_population,
    reproduce,
)
from learning.evolution.checkpoint import (
    EvolutionState,
    configs_from_static,
    restore_evolution_state,
    save_evolution_state,
    static_config_dict,
)

A = 8


def build():
    pc = PopulationConfig(
        num_slots=A, max_lineages=A, max_families=A, lineage_capacity=64, world_id=1
    )
    inh = make_config(
        "lamarckian",
        gru_init,
        neural_mutation=NeuralMutationConfig(
            sigma=0.03, layer_scales=(("GRUCell", 0.5),), reseed_prob=0.1
        ),
    )
    pop = init_population(jax.random.PRNGKey(0), pc, gru_init, gru_carry(), num_founders=3)
    pop, _ = reproduce(
        pop,
        BirthRequests(jnp.array([0, 1]), jnp.array([4, 5]), jnp.array([True, True])),
        1,
        inh,
        pc,
        jax.random.PRNGKey(1),
    )
    pop = pop.replace(policy_params=jax.tree_util.tree_map(lambda x: x * 1.5, pop.policy_params))
    q, _ = enqueue_births(
        PendingBirths.empty(4), BirthRequests(jnp.array([4]), jnp.array([6]), jnp.array([True])), 2
    )
    state = EvolutionState(
        population=pop,
        trait_mutation=inh.trait_mutation,
        pending=q,
        rng=jax.random.PRNGKey(7),
        tick=jnp.asarray(2, jnp.int32),
    )
    return state, inh, pc


def advance(state, inh, pc):
    rng, k = jax.random.split(state.rng)
    req = BirthRequests(
        state.pending.parent_slot, state.pending.offspring_slot, state.pending.valid
    )
    pop, off = reproduce(state.population, req, state.tick, inh, pc, k)
    return pop, off


def test_orbax_round_trip_and_resume_identically(tmp_path):
    state, inh, pc = build()
    save_evolution_state(str(tmp_path / "ckpt"), state, static_config_dict(inh, pc))
    template, _, _ = build()
    restored, static = restore_evolution_state(str(tmp_path / "ckpt"), template)

    for a, b in zip(
        jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(restored), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert jax.tree_util.tree_structure(state) == jax.tree_util.tree_structure(restored)

    inh2, pc2 = configs_from_static(static, restored.trait_mutation, gru_init)
    assert inh2.regime == "lamarckian" and inh2.neural_mutation == inh.neural_mutation and pc2 == pc

    pop_a, off_a = advance(state, inh, pc)
    pop_b, off_b = advance(restored, inh2, pc2)
    for a, b in zip(
        jax.tree_util.tree_leaves((pop_a, off_a)),
        jax.tree_util.tree_leaves((pop_b, off_b)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert int(pop_b.counters.next_agent_id) == 6
    assert int(pop_b.lineage.size) == 6


def test_trait_mutation_config_is_pytree():
    cfg = TraitMutationConfig.from_table(DEFAULT_TRAIT_TABLE)
    assert len(jax.tree_util.tree_leaves(cfg)) == 6
