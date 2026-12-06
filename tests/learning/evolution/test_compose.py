import jax
import jax.numpy as jnp
import numpy as np
from standins import gru_carry, gru_init, make_config

from agents.config import SMALL
from learning.api import initialize_policy
from learning.config import PPOConfig, TrainConfig
from learning.evolution.compose import (
    HybridState,
    compose,
    load_all,
    load_training_config,
    save_all,
    save_evolution_config,
    tree_allclose,
)
from learning.evolution.coordinator import EvolutionCoordinator
from learning.evolution.population import PopulationConfig

A = 8
W = 2


def training_state(seed=0):
    cfg = TrainConfig(
        agent=SMALL,
        ppo=PPOConfig(
            num_worlds=W,
            num_slots=A,
            rollout_len=8,
            seq_len=8,
            sharing="independent",
            num_policies=A,
        ),
    )
    return initialize_policy(cfg, jax.random.PRNGKey(seed))


def coordinator_state(seed=1):
    coord = EvolutionCoordinator(
        PopulationConfig(
            num_slots=A, max_lineages=A, max_families=A, lineage_capacity=32, world_id=0
        ),
        make_config("darwinian", gru_init),
    )
    # evolution side must agree with the training batch shape [W, A]
    state = coord.init(jax.random.PRNGKey(seed), gru_init, gru_carry(), num_founders=3)
    pop = state.population
    batched = jax.tree.map(lambda x: jnp.broadcast_to(x[None], (W, *x.shape)), pop)
    return coord, state.replace(population=batched)


def test_hybrid_checkpoint_round_trip_is_bit_identical(tmp_path):
    coord, evo = coordinator_state()
    train = training_state()
    state = compose(train, evo, extra={"note": jnp.asarray(3, jnp.int32)})
    save_all(str(tmp_path / "hybrid"), state)
    save_evolution_config(str(tmp_path / "hybrid"), coord)
    assert (tmp_path / "hybrid" / "evolution_config.json").exists()

    template = compose(
        training_state(seed=7),
        evo.replace(rng=jnp.zeros_like(evo.rng)),
        extra={"note": jnp.asarray(0, jnp.int32)},
    )
    restored = load_all(str(tmp_path / "hybrid"), template)
    assert tree_allclose(restored, state)
    assert jax.tree_util.tree_structure(restored) == jax.tree_util.tree_structure(state)
    assert load_training_config(str(tmp_path / "hybrid")) == train.config
    # the evolution half still holds genomes, lineages, families and counters
    pop = restored.evolution.population
    assert np.all(np.asarray(pop.lineage.size) == 3)
    assert pop.genomes.traits.shape == (W, A, 6)
    assert np.all(np.asarray(restored.evolution.population.counters.next_agent_id) == 3)
    # the PPO half keeps its own field set and shapes
    assert restored.training.memory.shape == (W, A, SMALL.hidden_size)
    assert restored.training.policy_id.shape == (W, A)


def test_compose_rejects_mismatched_shapes():
    coord, evo = coordinator_state()
    train = training_state()
    bad = train.replace(
        config=train.config.replace(
            ppo=PPOConfig(num_worlds=W + 1, num_slots=A, rollout_len=8, seq_len=8)
        )
    )
    with np.testing.assert_raises(ValueError):
        compose(bad, evo)
    bad = train.replace(
        config=train.config.replace(
            ppo=PPOConfig(num_worlds=W, num_slots=A + 1, rollout_len=8, seq_len=8)
        )
    )
    with np.testing.assert_raises(ValueError):
        compose(bad, evo)
    assert isinstance(compose(train, evo), HybridState)
