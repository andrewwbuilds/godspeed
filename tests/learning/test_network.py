import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from obs_fixtures import random_obs

from agents import distributions as D
from agents.config import SMALL, AgentConfig
from agents.network import ActorCritic, param_count, zeros_memory
from contracts import action_is_valid

CFG = SMALL
N = 6


@functools.cache
def _params(cfg: AgentConfig):
    obs = random_obs(cfg, jax.random.PRNGKey(0), (2,))
    priv = jnp.zeros((2, cfg.privileged_dim))
    return ActorCritic(cfg).init(
        jax.random.PRNGKey(1),
        obs,
        zeros_memory(cfg, (2,)),
        jnp.zeros(2, bool),
        jax.random.PRNGKey(2),
        privileged=priv,
    )


@functools.cache
def _apply(cfg: AgentConfig):
    net = ActorCritic(cfg)

    @jax.jit
    def f(p, obs, mem, reset, key, action=None, gate=1.0, priv=None):
        return net.apply(p, obs, mem, reset, key, action=action, comm_gate=gate, privileged=priv)

    return f


def test_output_shapes_and_param_count_default_in_target_range():
    cfg = AgentConfig()
    p = _params(cfg)
    assert 100_000 <= param_count(p) <= 500_000
    obs = random_obs(cfg, jax.random.PRNGKey(3), (N,))
    mem, out = _apply(cfg)(
        p, obs, zeros_memory(cfg, (N,)), jnp.zeros(N, bool), jax.random.PRNGKey(4)
    )
    assert mem.shape == (N, cfg.hidden_size)
    assert out.log_prob.shape == out.entropy.shape == out.value.shape == (N,)
    for name in ("action_type", "target_id", "direction", "parameter", "emitted_symbol"):
        assert getattr(out.action, name).shape == (N,)
        assert getattr(out.action, name).dtype == jnp.int32


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**31 - 1), mask_p=st.floats(0.0, 1.0))
def test_masked_sampling_never_picks_invalid_actions(seed, mask_p):
    obs = random_obs(CFG, jax.random.PRNGKey(seed), (64,), mask_p=mask_p)
    _, out = _apply(CFG)(
        _params(CFG),
        obs,
        zeros_memory(CFG, (64,)),
        jnp.zeros(64, bool),
        jax.random.PRNGKey(seed + 1),
    )
    assert bool(jnp.all(action_is_valid(out.action, obs.action_mask)))
    assert bool(jnp.all(jnp.isfinite(out.log_prob))) and bool(jnp.all(jnp.isfinite(out.entropy)))


def test_masked_categorical_distribution():
    logits = jnp.array([[1.0, 2.0, 3.0, 4.0]])
    mask = jnp.array([[True, False, True, False]])
    lp = D.masked_log_softmax(logits, mask)
    p = jnp.exp(lp)
    np.testing.assert_allclose(p[0, [1, 3]], 0.0, atol=0)
    np.testing.assert_allclose(jnp.sum(p), 1.0, rtol=1e-6)
    expect = np.log(np.exp([1.0, 3.0]) / np.exp([1.0, 3.0]).sum())
    np.testing.assert_allclose(D.log_prob(logits, mask, jnp.array([2]))[0], expect[1], rtol=1e-6)
    ent = -(np.exp(expect) * expect).sum()
    np.testing.assert_allclose(D.entropy(logits, mask)[0], ent, rtol=1e-6)
    samples = jax.vmap(lambda k: D.sample(k, logits, mask))(
        jax.random.split(jax.random.PRNGKey(0), 2000)
    )
    assert set(np.unique(samples).tolist()) <= {0, 2}
    # extreme logits stay finite under the mask
    big = jnp.array([[1e30, -1e30, 0.0, 5.0]])
    assert bool(jnp.all(jnp.isfinite(D.entropy(big, mask))))


def test_joint_log_prob_is_sum_of_heads_under_conditional_mask():
    obs = random_obs(CFG, jax.random.PRNGKey(5), (N,))
    f = _apply(CFG)
    p = _params(CFG)
    mem, reset = zeros_memory(CFG, (N,)), jnp.zeros(N, bool)
    _, out = f(p, obs, mem, reset, jax.random.PRNGKey(6))
    _, out2 = f(p, obs, mem, reset, None, action=out.action)
    np.testing.assert_allclose(out.log_prob, out2.log_prob, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out.log_prob, sum(out.head_log_probs.values()), rtol=1e-5)
    # A head whose conditional row has a single valid entry contributes log 1 = 0.
    single = obs.action_mask.replace(
        action_type=jnp.zeros_like(obs.action_mask.action_type).at[:, 0].set(True),
        target_id=jnp.zeros_like(obs.action_mask.target_id).at[..., CFG.no_target].set(True),
    )
    _, out3 = f(p, obs.replace(action_mask=single), mem, reset, jax.random.PRNGKey(7))
    np.testing.assert_allclose(out3.head_log_probs["action_type"], 0.0, atol=1e-6)
    np.testing.assert_allclose(out3.head_log_probs["target_id"], 0.0, atol=1e-6)


def test_gru_reset_behaviour():
    obs = random_obs(CFG, jax.random.PRNGKey(8), (N,))
    f, p = _apply(CFG), _params(CFG)
    garbage = jax.random.normal(jax.random.PRNGKey(9), (N, CFG.hidden_size))
    zeros = zeros_memory(CFG, (N,))
    reset = jnp.array([True, False] * (N // 2))
    m_reset, o_reset = f(p, obs, garbage, reset, None, action=None)
    m_zero, o_zero = f(p, obs, zeros, jnp.zeros(N, bool), None)
    m_keep, o_keep = f(p, obs, garbage, jnp.zeros(N, bool), None)
    r = np.asarray(reset)
    np.testing.assert_allclose(m_reset[r], m_zero[r], rtol=1e-6)
    np.testing.assert_allclose(m_reset[~r], m_keep[~r], rtol=1e-6)
    assert not np.allclose(m_keep[r], m_zero[r])  # memory matters when not reset


def test_feedforward_variant_ignores_memory():
    cfg = SMALL.replace(recurrent=False)
    obs = random_obs(cfg, jax.random.PRNGKey(10), (N,))
    f, p = _apply(cfg), _params(cfg)
    garbage = jax.random.normal(jax.random.PRNGKey(11), (N, cfg.hidden_size))
    _, o1 = f(p, obs, garbage, jnp.zeros(N, bool), jax.random.PRNGKey(1))
    _, o2 = f(p, obs, zeros_memory(cfg, (N,)), jnp.zeros(N, bool), jax.random.PRNGKey(1))
    np.testing.assert_allclose(o1.value, o2.value, rtol=1e-6)


@pytest.mark.parametrize("kind", ["attention", "deepsets"])
def test_entity_and_comm_encoders_are_permutation_invariant(kind):
    cfg = SMALL.replace(entity_encoder=kind)
    obs = random_obs(cfg, jax.random.PRNGKey(12), (N,))
    # make the target head irrelevant: only NOOP / NO_TARGET valid
    am = obs.action_mask.replace(
        action_type=jnp.zeros_like(obs.action_mask.action_type).at[:, 0].set(True)
    )
    obs = obs.replace(action_mask=am)
    f, p = _apply(cfg), _params(cfg)
    mem, reset = zeros_memory(cfg, (N,)), jnp.zeros(N, bool)
    pa = jax.random.permutation(jax.random.PRNGKey(13), cfg.max_agents)
    po = jax.random.permutation(jax.random.PRNGKey(14), cfg.max_objects)
    ps = jax.random.permutation(jax.random.PRNGKey(15), cfg.max_signals)
    perm = obs.replace(
        nearby_agents=obs.nearby_agents[:, pa],
        nearby_agents_mask=obs.nearby_agents_mask[:, pa],
        nearby_objects=obs.nearby_objects[:, po],
        nearby_objects_mask=obs.nearby_objects_mask[:, po],
        received_signals=obs.received_signals[:, ps],
        received_signal_features=obs.received_signal_features[:, ps],
    )
    m1, o1 = f(p, obs, mem, reset, jax.random.PRNGKey(1))
    m2, o2 = f(p, perm, mem, reset, jax.random.PRNGKey(1))
    np.testing.assert_allclose(m1, m2, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(o1.value, o2.value, rtol=1e-4, atol=1e-5)
    # masked-out entities do not influence the output
    noise = obs.replace(
        nearby_agents=jnp.where(obs.nearby_agents_mask[..., None], obs.nearby_agents, 1e3)
    )
    m3, _ = f(p, noise, mem, reset, jax.random.PRNGKey(1))
    np.testing.assert_allclose(m1, m3, rtol=1e-4, atol=1e-5)


def test_comm_gate_removes_channel():
    obs = random_obs(CFG, jax.random.PRNGKey(16), (N,))
    f, p = _apply(CFG), _params(CFG)
    mem, reset = zeros_memory(CFG, (N,)), jnp.zeros(N, bool)
    other = obs.replace(received_signals=(obs.received_signals + 3) % 16)
    m1, _ = f(p, obs, mem, reset, None, None, 0.0)
    m2, _ = f(p, other, mem, reset, None, None, 0.0)
    m3, _ = f(p, other, mem, reset, None, None, 1.0)
    np.testing.assert_allclose(m1, m2, rtol=1e-6)
    assert not np.allclose(m1, m3)


def test_batch_consistency_vmap_equals_loop():
    obs = random_obs(CFG, jax.random.PRNGKey(17), (N,))
    f, p = _apply(CFG), _params(CFG)
    mem = jax.random.normal(jax.random.PRNGKey(18), (N, CFG.hidden_size)) * 0.1
    reset = jnp.zeros(N, bool)
    _, out = f(p, obs, mem, reset, jax.random.PRNGKey(1))
    _, batched = f(p, obs, mem, reset, None, out.action)
    for i in range(N):
        oi = jax.tree.map(lambda x, i=i: x[i : i + 1], obs)
        ai = jax.tree.map(lambda x, i=i: x[i : i + 1], out.action)
        _, single = f(p, oi, mem[i : i + 1], reset[i : i + 1], None, ai)
        np.testing.assert_allclose(single.log_prob[0], batched.log_prob[i], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(single.value[0], batched.value[i], rtol=1e-4, atol=1e-5)


def test_centralized_critic_uses_privileged_input_only_for_value():
    cfg = SMALL.replace(critic="centralized")
    obs = random_obs(cfg, jax.random.PRNGKey(19), (N,))
    f, p = _apply(cfg), _params(cfg)
    mem, reset = zeros_memory(cfg, (N,)), jnp.zeros(N, bool)
    pa = jnp.zeros((N, cfg.privileged_dim))
    pb = jnp.ones((N, cfg.privileged_dim))
    _, o1 = f(p, obs, mem, reset, jax.random.PRNGKey(1), None, 1.0, pa)
    _, o2 = f(p, obs, mem, reset, jax.random.PRNGKey(1), None, 1.0, pb)
    np.testing.assert_allclose(o1.log_prob, o2.log_prob, rtol=1e-6)
    assert not np.allclose(o1.value, o2.value)


def test_nan_guard_extreme_inputs_and_empty_sets():
    obs = random_obs(CFG, jax.random.PRNGKey(20), (N,))
    obs = obs.replace(
        spatial_grid=obs.spatial_grid * 1e4,
        nearby_agents_mask=jnp.zeros_like(obs.nearby_agents_mask),
        nearby_objects_mask=jnp.zeros_like(obs.nearby_objects_mask),
        received_signals=jnp.full_like(obs.received_signals, 16),
    )
    m, out = _apply(CFG)(
        _params(CFG), obs, zeros_memory(CFG, (N,)), jnp.ones(N, bool), jax.random.PRNGKey(1)
    )
    for x in (m, out.log_prob, out.entropy, out.value):
        assert bool(jnp.all(jnp.isfinite(x)))


def test_criterion_2_2_large_sample_masking_and_determined_heads():
    """1e5 sampled actions, 0 invalid; fully determined heads give log-prob 0 and entropy 0;
    gradients stay finite when all but one entry of every head is masked."""
    n = 100_000
    obs = random_obs(CFG, jax.random.PRNGKey(21), (n,), mask_p=0.3)
    f, p = _apply(CFG), _params(CFG)
    _, out = f(p, obs, zeros_memory(CFG, (n,)), jnp.zeros(n, bool), jax.random.PRNGKey(22))
    assert int(jnp.sum(~action_is_valid(out.action, obs.action_mask))) == 0

    m = 8
    small = random_obs(CFG, jax.random.PRNGKey(23), (m,))
    am = small.action_mask
    only = small.replace(
        action_mask=am.replace(
            action_type=jnp.zeros_like(am.action_type).at[:, 1].set(True),
            target_id=jnp.zeros_like(am.target_id).at[..., 3].set(True),
            direction=jnp.zeros_like(am.direction).at[..., 2].set(True),
            parameter=jnp.zeros_like(am.parameter).at[..., 1].set(True),
            emitted_symbol=jnp.zeros_like(am.emitted_symbol).at[:, 5].set(True),
        )
    )
    mem, reset = zeros_memory(CFG, (m,)), jnp.zeros(m, bool)
    _, o = f(p, only, mem, reset, jax.random.PRNGKey(24))
    np.testing.assert_array_less(jnp.abs(o.log_prob), 1e-6)
    np.testing.assert_array_less(jnp.abs(o.entropy), 1e-6)
    assert int(o.action.target_id[0]) == 3 and int(o.action.emitted_symbol[0]) == 5

    net = ActorCritic(CFG)

    def loss(params):
        _, out = net.apply(params, only, mem, reset, None, action=o.action)
        return jnp.sum(out.log_prob + out.entropy + out.value)

    grads = jax.grad(loss)(p)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
