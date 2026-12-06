import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.config import SMALL
from learning.api import initialize_policy, update
from learning.config import PPOConfig, TrainConfig
from learning.ppo import build_sequences, gae_from_trajectory, ppo_objective, unroll_sequences
from learning.rollout import collect_rollout, reset_envs
from mocks import make_env

TINY = SMALL.replace(
    conv_channels=(4, 8),
    conv_strides=(2, 2),
    spatial_dim=32,
    bio_dim_hidden=16,
    entity_dim=16,
    entity_heads=2,
    comm_dim=8,
    fusion_dim=32,
    hidden_size=16,
    head_dim=32,
)


def np_ppo(ppo, logp, ent, value, d, w):
    w = w.astype(np.float64)
    n = max(w.sum(), 1.0)
    adv = d["advantage"]
    mu = (adv * w).sum() / n
    sd = np.sqrt((((adv - mu) ** 2) * w).sum() / n + 1e-8)
    adv = (adv - mu) / sd
    ratio = np.exp(np.where(w > 0, logp - d["log_prob"], 0.0))
    pg = -np.minimum(ratio * adv, np.clip(ratio, 1 - ppo.clip_eps, 1 + ppo.clip_eps) * adv)
    v_err = (value - d["returns"]) ** 2
    v_clip = d["value"] + np.clip(value - d["value"], -ppo.clip_eps, ppo.clip_eps)
    v_err = np.maximum(v_err, (v_clip - d["returns"]) ** 2)
    return (
        (pg * w).sum() / n
        + ppo.vf_coef * 0.5 * (v_err * w).sum() / n
        - ppo.ent_coef * (ent * w).sum() / n
    )


def test_ppo_objective_matches_numpy_reference():
    rng = np.random.default_rng(0)
    shape = (3, 5)
    d = {
        k: rng.normal(size=shape).astype(np.float32)
        for k in ("log_prob", "advantage", "value", "returns")
    }
    logp = (d["log_prob"] + rng.normal(scale=0.4, size=shape)).astype(np.float32)
    ent = rng.random(shape).astype(np.float32)
    value = (d["value"] + rng.normal(scale=0.5, size=shape)).astype(np.float32)
    w = (rng.random(shape) < 0.7).astype(np.float32)
    ppo = PPOConfig()
    loss, m = ppo_objective(ppo, logp, ent, value, d, w)
    ref = np_ppo(
        ppo, logp.astype(np.float64), ent, value, {k: v.astype(np.float64) for k, v in d.items()}, w
    )
    np.testing.assert_allclose(float(loss), ref, rtol=1e-5)
    assert 0.0 < float(m["clip_frac"]) < 1.0


def _cfg(sharing="shared", P=1, W=4, A=4, critic="decentralized"):
    return TrainConfig(
        agent=TINY.replace(critic=critic),
        ppo=PPOConfig(
            num_worlds=W,
            num_slots=A,
            rollout_len=16,
            seq_len=8,
            num_minibatches=2,
            num_epochs=2,
            sharing=sharing,
            num_policies=P,
        ),
    )


@functools.cache
def _rollout(cfg, seed=0):
    env = make_env(
        "slot_reuse_fixture", num_slots=cfg.ppo.num_slots, initial_agents=3, max_steps=12
    )
    st = initialize_policy(cfg, jax.random.PRNGKey(seed))
    rs = reset_envs(env, jax.random.PRNGKey(seed + 1), cfg.ppo.num_worlds)
    roll = jax.jit(lambda s, r, k: collect_rollout(s, r, env, k))
    st, rs, traj, stats = roll(st, rs, jax.random.PRNGKey(seed + 2))
    return st, traj, stats


@pytest.mark.parametrize(
    "sharing,P,critic",
    [
        ("shared", 1, "decentralized"),
        ("family", 3, "decentralized"),
        ("independent", 4, "centralized"),
    ],
)
def test_first_epoch_ratio_is_one(sharing, P, critic):
    """Criterion 2.4: re-running stored sequences reproduces rollout log-probs."""
    cfg = _cfg(sharing, P, critic=critic)
    st, traj, stats = _rollout(cfg)
    # the fixture produced deaths, truncations and world resets inside the rollout
    assert int(jnp.sum(stats["deaths"])) > 0 and int(jnp.sum(stats["episode_end"])) > 0
    adv, ret = gae_from_trajectory(traj, cfg.ppo)
    d = build_sequences(traj, adv, ret, cfg.ppo)
    if sharing == "independent":
        logp = jax.vmap(
            lambda p, i: unroll_sequences(cfg, p, jax.tree.map(lambda x: x[:, i], d))[0], out_axes=1
        )(st.params, jnp.arange(P))
    else:
        d0 = jax.tree.map(lambda x: x[:, 0], d)
        allp = jax.vmap(lambda p: unroll_sequences(cfg, p, d0)[0])(st.params)
        logp = jnp.take_along_axis(allp, d0["policy_id"][None], axis=0)[0][:, None]
    valid = np.asarray(d["valid"])
    ratio = np.exp(np.asarray(logp) - np.asarray(d["log_prob"]))[valid]
    assert valid.sum() > 0
    np.testing.assert_allclose(ratio, 1.0, atol=1e-5)


def test_update_changes_params_and_reports_finite_metrics():
    cfg = _cfg()
    st, traj, _ = _rollout(cfg)
    new, m = update(st, traj, jax.random.PRNGKey(3))
    changed = jax.tree.map(lambda a, b: bool(jnp.any(a != b)), new.params, st.params)
    assert any(jax.tree.leaves(changed))
    for k in (
        "loss",
        "approx_kl",
        "clip_frac",
        "explained_variance",
        "grad_norm",
        "entropy",
        "entropy_action_type",
    ):
        assert np.isfinite(float(m[k])), k
    assert int(new.update_step) == int(st.update_step) + 1 and int(new.nan_skips) == 0


def test_nan_guard_skips_update():
    cfg = _cfg()
    st, traj, _ = _rollout(cfg)
    bad = traj.replace(reward=traj.reward.at[0, 0, 0].set(jnp.nan))
    new, m = update(st, bad, jax.random.PRNGKey(3))
    same = jax.tree.map(lambda a, b: bool(jnp.all(a == b)), new.params, st.params)
    assert all(jax.tree.leaves(same))
    assert int(new.nan_skips) > 0 and float(m["nonfinite_inputs"]) == 1.0


def test_family_update_only_touches_policies_with_data():
    cfg = _cfg("family", 3)
    st, traj, _ = _rollout(cfg)
    traj = traj.replace(policy_id=jnp.where(traj.policy_id == 2, 0, traj.policy_id))
    new, _ = update(st, traj, jax.random.PRNGKey(3))
    pairs = list(zip(jax.tree.leaves(new.params), jax.tree.leaves(st.params), strict=True))
    assert all(bool(jnp.all(a[2] == b[2])) for a, b in pairs)
    assert any(bool(jnp.any(a[0] != b[0])) for a, b in pairs)
    assert any(bool(jnp.any(a[1] != b[1])) for a, b in pairs)
