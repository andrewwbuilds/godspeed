import jax
import jax.numpy as jnp
import numpy as np

from agents.config import SMALL
from learning.config import PPOConfig, RewardConfig, TrainConfig
from learning.evolution.hybrid import (
    HybridConfig,
    HybridState,
    init_hybrid,
    make_train,
    param_drift,
    policy_divergence,
    refresh_batched,
    run_generation,
)
from learning.evolution.inheritance import InheritanceConfig
from learning.evolution.mutation import NeuralMutationConfig, TraitMutationConfig
from learning.evolution.selection import SelectionConfig, build_env, population_config
from learning.evolution.traits import DEFAULT_TRAIT_TABLE
from learning.policy import init_single


def make_cfg(regime="darwinian", rollout_len=16, seq_len=16, **sel_overrides):
    sel = SelectionConfig(
        num_slots=8,
        initial_agents=4,
        max_lineages=16,
        lineage_capacity=256,
        energy_decay=0.005,
        food_energy=0.25,
        reproduce_cost=0.3,
        offspring_energy=0.3,
        **{"reproduce_threshold": 0.7, **sel_overrides},
    )
    inh = InheritanceConfig(
        trait_mutation=TraitMutationConfig.from_table(DEFAULT_TRAIT_TABLE),
        regime=regime,
        neural_mutation=NeuralMutationConfig(sigma=0.02),
        init_fn=lambda k: init_single(SMALL, k),
    )
    cfg = HybridConfig(
        selection=sel,
        train=TrainConfig(
            agent=SMALL,
            ppo=PPOConfig(
                num_worlds=1,
                num_slots=sel.num_slots,
                rollout_len=rollout_len,
                seq_len=seq_len,
                num_epochs=1,
                num_minibatches=1,
                sharing="independent",
                num_policies=sel.num_slots,
            ),
            reward=RewardConfig(),
        ),
        population=population_config(sel),
        inheritance=inh,
    )
    env = build_env(sel.num_slots, sel.initial_agents, food=24, spawn_attempts=2, spawn_prob=0.5)
    return cfg, env


def test_hybrid_requires_independent_policies():
    cfg, _ = make_cfg()
    cfg.validate()
    shared = cfg.train.replace(
        ppo=PPOConfig(
            num_worlds=1, num_slots=8, rollout_len=16, seq_len=16, sharing="shared", num_policies=1
        )
    )
    with np.testing.assert_raises(ValueError):
        HybridConfig(cfg.selection, shared, cfg.population, cfg.inheritance).validate()
    two_worlds = cfg.train.replace(
        ppo=PPOConfig(
            num_worlds=2,
            num_slots=8,
            rollout_len=16,
            seq_len=16,
            sharing="independent",
            num_policies=8,
        )
    )
    with np.testing.assert_raises(ValueError):
        HybridConfig(cfg.selection, two_worlds, cfg.population, cfg.inheritance).validate()


def test_hybrid_init_shapes():
    cfg, env = make_cfg()
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    assert isinstance(st, HybridState)
    assert st.pop.alive.shape == (8,)
    assert st.training.memory.shape == (1, 8, SMALL.hidden_size)
    assert int(np.asarray(st.pop.alive).sum()) == 4
    assert st.energy.shape == (8,)
    # founder genomes carry the founder policies as their birth params
    for birth_leaf, policy_leaf in zip(
        jax.tree_util.tree_leaves(st.pop.genomes.neural),
        jax.tree_util.tree_leaves(st.training.params),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(birth_leaf), np.asarray(policy_leaf))


def test_generation_keeps_state_consistent():
    cfg, env = make_cfg()
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    for g in range(3):
        st, m = run_generation(st, cfg, env, jax.random.PRNGKey(g + 1))
        jax.block_until_ready(st)
        alive = np.asarray(st.pop.alive)
        np.testing.assert_array_equal(np.asarray(st.env.alive)[0], alive)
        np.testing.assert_array_equal(
            np.asarray(st.training.agent_id)[0], np.asarray(st.pop.agent_id)
        )
        assert (st.energy >= 0).all() and (st.energy <= cfg.selection.max_energy).all()
        assert np.isfinite(float(m["trait_mean"])) or not alive.any()
        assert int(st.tick) == (g + 1) * cfg.train.ppo.rollout_len
        assert int(st.pop.lineage.size) == 4 + int(np.asarray(st.pop.counters.next_agent_id)) - 4


def test_lamarckian_installs_the_parents_learned_params():
    """After a generation the newborn's weights sit close to the parent's learned weights."""
    cfg, env = make_cfg("lamarckian", reproduce_threshold=0.2)
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    st, m = run_generation(st, cfg, env, jax.random.PRNGKey(1))
    jax.block_until_ready(st)
    if float(m["births"]) == 0:
        st, m = run_generation(st, cfg, env, jax.random.PRNGKey(2))
    assert float(m["births"]) > 0
    assert (
        float(m["birth_to_parent_learned_distance"])
        < float(m["birth_to_parent_birth_distance"]) + 1e-6
    )


def test_cultural_control_newborn_is_an_independent_draw():
    cfg, env = make_cfg("cultural_control", reproduce_threshold=0.2)
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    for g in range(4):
        st, m = run_generation(st, cfg, env, jax.random.PRNGKey(g + 1))
        jax.block_until_ready(st)
        if float(m["births"]) > 0:
            break
    assert float(m["births"]) > 0
    # a fresh draw is far from both the parent's birth params and its learned params
    assert float(m["birth_to_parent_birth_distance"]) > 0.1
    assert float(m["birth_to_parent_learned_distance"]) > 0.1


def test_train_is_deterministic_and_jitted():
    cfg, env = make_cfg()
    train = make_train(cfg, env, 2)
    a_state, a_m = train(jax.random.PRNGKey(3))
    b_state, b_m = train(jax.random.PRNGKey(3))
    for x, y in zip(
        jax.tree_util.tree_leaves(a_state.training.params),
        jax.tree_util.tree_leaves(b_state.training.params),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(a_m["food"]), np.asarray(b_m["food"]))
    c_state, c_m = train(jax.random.PRNGKey(4))
    assert not np.array_equal(np.asarray(a_m["food"]), np.asarray(c_m["food"]))


def test_policy_divergence_bounds():
    cfg, env = make_cfg()
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    d = float(policy_divergence(st.training.params, st.pop.alive))
    assert d > 0
    assert float(policy_divergence(st.training.params, jnp.zeros(8, bool))) == 0.0


def test_param_drift_is_zero_at_birth_and_positive_after_learning():
    cfg, env = make_cfg()
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    birth = st.pop.genomes.neural
    assert float(param_drift(st.pop.policy_params, birth, st.pop.alive)) < 1e-6
    assert float(param_drift(st.pop.policy_params, birth, jnp.zeros(8, bool))) == 0.0
    trained, _ = run_generation(st, cfg, env, jax.random.PRNGKey(1), DEFAULT_TRAIT_TABLE)
    d = float(param_drift(trained.pop.policy_params, trained.pop.genomes.neural, trained.pop.alive))
    assert np.isfinite(d) and d > 0.0


def test_refresh_batched_matches_per_world_refresh():
    cfg, env = make_cfg()
    st = init_hybrid(jax.random.PRNGKey(0), cfg, env)
    state2, obs2 = refresh_batched(env, st.env)
    single_state, single_obs = jax.vmap(env.refresh)(st.env)
    np.testing.assert_array_equal(
        np.asarray(obs2.biological_state), np.asarray(single_obs.biological_state)
    )
    np.testing.assert_array_equal(np.asarray(state2.alive), np.asarray(single_state.alive))
    assert np.asarray(state2.alive).shape == (1, 8)
