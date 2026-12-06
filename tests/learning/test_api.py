import jax
import jax.numpy as jnp
import numpy as np
from obs_fixtures import random_obs
from test_ppo import TINY

from learning import api
from learning.comm import apply_comm_ablation
from learning.config import PPOConfig, TrainConfig
from learning.policy import network
from learning.train import make_train
from mocks import make_env

CFG = TrainConfig(
    agent=TINY,
    ppo=PPOConfig(
        num_worlds=4, num_slots=4, rollout_len=16, seq_len=8, num_minibatches=2, num_epochs=2
    ),
)
ENV = make_env("food_collection", num_slots=4, initial_agents=4, max_steps=12, energy_decay=0.15)


def _tree_equal(a, b):
    return all(jax.tree.leaves(jax.tree.map(lambda x, y: bool(jnp.all(x == y)), a, b)))


def test_initialize_and_act_shapes():
    st = api.initialize_policy(CFG, jax.random.PRNGKey(0))
    obs = random_obs(TINY, jax.random.PRNGKey(1), (4, 4))
    actions, mem, out = api.act(st, obs, st.memory, jax.random.PRNGKey(2))
    assert actions.action_type.shape == (4, 4) and mem.shape == (4, 4, TINY.hidden_size)
    frozen = api.freeze(st)
    a2, _, _ = api.act(frozen, obs, st.memory, jax.random.PRNGKey(2))
    assert _tree_equal(actions, a2)
    greedy, _, _ = api.act(frozen, obs, st.memory, jax.random.PRNGKey(3), deterministic=True)
    greedy2, _, _ = api.act(frozen, obs, st.memory, jax.random.PRNGKey(4), deterministic=True)
    assert _tree_equal(greedy, greedy2)


def test_reproducibility_three_updates():
    """Criterion 2.6: same seed -> identical metrics over 3 updates; other seed differs."""
    train = jax.jit(make_train(CFG, ENV, 3))
    _, _, m1 = train(jax.random.PRNGKey(7))
    _, _, m2 = train(jax.random.PRNGKey(7))
    _, _, m3 = train(jax.random.PRNGKey(8))
    for k in ("loss", "approx_kl", "reward_per_tick", "grad_norm"):
        np.testing.assert_array_equal(np.asarray(m1[k]), np.asarray(m2[k]))
    assert not np.array_equal(np.asarray(m1["loss"]), np.asarray(m3["loss"]))


def test_checkpoint_round_trip(tmp_path):
    train = jax.jit(make_train(CFG, ENV, 2))
    st, _, _ = train(jax.random.PRNGKey(0))
    st = st.replace(agent_id=st.agent_id.at[0, 0].set(1234))
    path = api.save_training_state(st, str(tmp_path / "ckpt"))
    back = api.restore_training_state(path)
    assert back.config == st.config
    for name in (
        "params",
        "opt_state",
        "memory",
        "policy_id",
        "agent_id",
        "update_step",
        "env_steps",
        "agent_steps",
        "nan_skips",
        "rng",
    ):
        assert _tree_equal(getattr(back, name), getattr(st, name)), name
    obs = random_obs(TINY, jax.random.PRNGKey(1), (4, 4))
    a1 = api.act(st, obs, st.memory, jax.random.PRNGKey(5))[2].log_prob
    a2 = api.act(back, obs, back.memory, jax.random.PRNGKey(5))[2].log_prob
    np.testing.assert_array_equal(np.asarray(a1), np.asarray(a2))


def test_reset_carry_is_exact_and_independent_of_predecessor_history():
    """Criterion 2.5: after born the carry is exactly zeros (or the inherited init) and the
    newborn's outputs do not depend on what the predecessor experienced."""
    st = api.initialize_policy(CFG, jax.random.PRNGKey(0))
    net = network(TINY)
    p0 = jax.tree.map(lambda x: x[0], st.params)
    obs_seq = random_obs(TINY, jax.random.PRNGKey(1), (6, 2))

    def run(history_seed):
        hist = random_obs(TINY, jax.random.PRNGKey(history_seed), (5, 2))
        mem = jnp.zeros((2, TINY.hidden_size))
        for t in range(5):
            o = jax.tree.map(lambda x, t=t: x[t], hist)
            mem, _ = net.apply(p0, o, mem, jnp.zeros(2, bool), None, action=None)
        outs = []
        for t in range(6):
            o = jax.tree.map(lambda x, t=t: x[t], obs_seq)
            mem, out = net.apply(p0, o, mem, jnp.full((2,), t == 0), jax.random.PRNGKey(t))
            outs.append((mem, out.log_prob, out.value))
        return outs

    a, b = run(10), run(11)
    for (ma, la, va), (mb, lb, vb) in zip(a, b, strict=True):
        np.testing.assert_array_equal(np.asarray(ma), np.asarray(mb))
        np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))
        np.testing.assert_array_equal(np.asarray(va), np.asarray(vb))
    mem = jnp.ones((4, 4, TINY.hidden_size))
    mask = jnp.zeros((4, 4), bool).at[1, 2].set(True)
    out = api.reset_memory(mem, mask)
    assert bool(jnp.all(out[1, 2] == 0)) and float(out.sum()) == (16 - 1) * TINY.hidden_size
    init = jnp.full((TINY.hidden_size,), 0.5)
    assert bool(jnp.all(api.reset_memory(mem, mask, init)[1, 2] == 0.5))


def test_policy_assignment_and_independent_reinit():
    cfg = CFG.replace(ppo=PPOConfig(**{**CFG.ppo.__dict__, "sharing": "family", "num_policies": 3}))
    st = api.initialize_policy(cfg, jax.random.PRNGKey(0))
    mask = jnp.zeros((4, 4), bool).at[:, 0].set(True)
    st2 = api.assign_policy(st, mask, 2)
    assert bool(jnp.all(st2.policy_id[:, 0] == 2)) and bool(jnp.all(st2.policy_id[:, 1] == 1))
    st3 = api.reinitialize_policies(st2, jnp.array([False, True, False]), jax.random.PRNGKey(9))
    for a, b in zip(jax.tree.leaves(st3.params), jax.tree.leaves(st2.params), strict=True):
        assert bool(jnp.all(a[0] == b[0])) and bool(jnp.all(a[2] == b[2]))
    changed = [
        bool(jnp.any(a[1] != b[1]))
        for a, b in zip(jax.tree.leaves(st3.params), jax.tree.leaves(st2.params), strict=True)
    ]
    assert any(changed)
    single = api.single_policy_params(cfg, jax.random.PRNGKey(4))
    st4 = api.install_policy_params(st3, 0, single)
    for a, s in zip(jax.tree.leaves(st4.params), jax.tree.leaves(single), strict=True):
        assert bool(jnp.all(a[0] == s))


def test_comm_ablation_modes():
    obs = random_obs(TINY, jax.random.PRNGKey(3), (2, 4))
    z = apply_comm_ablation(obs, "zero")
    assert (
        bool(jnp.all(z.received_signals == 16))
        and float(jnp.abs(z.received_signal_features).sum()) == 0
    )
    s = apply_comm_ablation(obs, "shuffle", jax.random.PRNGKey(0))
    for w in range(2):
        got = sorted(map(tuple, np.asarray(s.received_signals[w]).tolist()))
        want = sorted(map(tuple, np.asarray(obs.received_signals[w]).tolist()))
        assert got == want
    assert apply_comm_ablation(obs, "remove") is obs


def test_online_learner_and_offline_training(tmp_path):
    st = api.initialize_policy(CFG, jax.random.PRNGKey(0))
    learner = api.OnlineLearner(st, jax.random.PRNGKey(1))
    env_state, obs, info = ENV.reset_batch(jax.random.PRNGKey(2), 4)
    step = jax.jit(ENV.step_autoreset_batch)
    metrics = None
    for t in range(CFG.ppo.rollout_len):
        actions = learner.act(obs, info)
        env_state, obs, info, final_obs = step(env_state, actions, jax.random.PRNGKey(100 + t))
        m = learner.observe(obs, info, final_obs)
        metrics = m if m is not None else metrics
    assert metrics is not None and int(learner.state.update_step) == 1
    assert np.isfinite(float(metrics["loss"]))

    from learning.rollout import collect_rollout, reset_envs

    rs = reset_envs(ENV, jax.random.PRNGKey(3), 4)
    _, _, traj, _ = jax.jit(lambda s, r, k: collect_rollout(s, r, ENV, k))(
        st, rs, jax.random.PRNGKey(4)
    )
    path = api.save_trajectories(traj, str(tmp_path / "traj.npz"))
    loaded = api.load_trajectories(path, traj)
    assert _tree_equal(loaded, traj)
    new, m = api.train_offline(st, [loaded], jax.random.PRNGKey(5), passes=2)
    assert int(new.update_step) == 2 and np.isfinite(float(m["loss"]))


def test_inherit_call_site_with_real_controller():
    from learning.evolution import (
        LAMARCKIAN,
        AgentPolicy,
        InheritanceConfig,
        NeuralMutationConfig,
        TraitMutationConfig,
        founder_genome,
    )
    from learning.evolution.traits import DEFAULT_TRAIT_TABLE

    cfg = CFG.replace(ppo=PPOConfig(**{**CFG.ppo.__dict__, "sharing": "family", "num_policies": 2}))
    st = api.initialize_policy(cfg, jax.random.PRNGKey(0))

    def init_fn(k):
        return api.single_policy_params(cfg, k)

    genome = founder_genome(jax.random.PRNGKey(1), 0, init_fn)
    learned = jax.tree.map(lambda x: x[0], st.params)
    icfg = InheritanceConfig(
        trait_mutation=TraitMutationConfig.from_table(DEFAULT_TRAIT_TABLE),
        regime=LAMARCKIAN,
        neural_mutation=NeuralMutationConfig(sigma=0.0),
        init_fn=init_fn,
    )
    child = api.inherit(
        genome, AgentPolicy(params=learned, carry=st.memory[0, 0]), icfg, jax.random.PRNGKey(2)
    )
    st2 = api.install_policy_params(st, 1, child.params)
    for a, b in zip(jax.tree.leaves(st2.params), jax.tree.leaves(learned), strict=True):
        np.testing.assert_allclose(np.asarray(a[1]), np.asarray(b), atol=1e-6)
    obs = random_obs(TINY, jax.random.PRNGKey(3), (4, 4))
    _, _, out = api.act(st2, obs, st2.memory, jax.random.PRNGKey(4))
    assert bool(jnp.all(jnp.isfinite(out.value)))
