"""Recurrent PPO update (clip objective, optional value clipping, entropy bonus).

Minibatches are drawn over agent-sequences: the rollout [T, W, A] is cut into chunks of
``seq_len`` and every (chunk, world, slot) triple becomes one sequence that is re-run
through the GRU from its stored initial hidden state with the stored reset flags.
Policies are updated independently: per-policy losses, per-policy gradient-norm clipping
and per-policy Adam state (vmapped over the policy axis). A policy whose minibatch is
empty, or whose loss/gradients are non-finite, keeps its parameters and optimizer state;
if the trajectory itself holds non-finite rewards/values/log-probs the whole update is skipped.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax

from learning.comm import comm_gate
from learning.config import PPOConfig, TrainConfig
from learning.gae import compute_gae
from learning.policy import network
from learning.types import TrainingState, Trajectory


def make_optimizer(ppo: PPOConfig) -> optax.GradientTransformation:
    steps = max(ppo.total_updates * ppo.num_epochs * ppo.num_minibatches, 1)
    if ppo.lr_schedule == "linear":
        lr = optax.linear_schedule(ppo.lr, 0.0, steps)
    else:
        lr = ppo.lr
    return optax.chain(
        optax.clip_by_global_norm(ppo.max_grad_norm), optax.adam(lr, eps=ppo.adam_eps)
    )


def gae_from_trajectory(traj: Trajectory, ppo: PPOConfig) -> tuple[jax.Array, jax.Array]:
    cat = lambda x, last: jnp.concatenate([x[1:], last[None]], axis=0)  # noqa: E731
    return compute_gae(
        rewards=traj.reward,
        values=traj.value,
        next_values=cat(traj.value, traj.last_value),
        valid=traj.valid,
        terminated=traj.terminated,
        truncated=traj.truncated,
        next_valid=cat(traj.valid, traj.last_valid),
        next_reset=cat(traj.reset, traj.last_reset),
        bootstrap_values=traj.bootstrap_value,
        gamma=ppo.gamma,
        gae_lambda=ppo.gae_lambda,
    )


def _wmean(x, w, n):
    return jnp.sum(x * w) / n


def unroll_sequences(cfg: TrainConfig, params: Any, d: dict):
    """Re-run one policy over sequences d[...] [s, L, ...] from their stored initial memory
    with the stored reset flags.

    Returns (log_prob, entropy, value, per-head entropy), each [s, L].
    """
    net = network(cfg.agent)
    tm = lambda x: jnp.swapaxes(x, 0, 1)  # noqa: E731
    seq = jax.tree.map(tm, {k: d[k] for k in ("obs", "action", "reset", "privileged")})
    gate = comm_gate(cfg.ppo.comm_ablation, cfg.ppo.comm_mode)
    priv = seq["privileged"] if cfg.agent.critic == "centralized" else None

    def step(mem, x):
        o, a, r, pv = x
        mem, out = net.apply(params, o, mem, r, None, action=a, comm_gate=gate, privileged=pv)
        return mem, (out.log_prob, out.entropy, out.value, out.head_entropy)

    xs = (seq["obs"], seq["action"], seq["reset"], priv)
    _, (logp, ent, value, head_ent) = jax.lax.scan(step, d["memory0"], xs)
    if not cfg.ppo.symbol_entropy_bonus:
        # The symbol head receives no exploration bonus in Experiment 2: emission is never
        # rewarded or shaped, so it can only be learned through the task return.
        head_ent = {k: v for k, v in head_ent.items() if k != "emitted_symbol"}
        ent = sum(head_ent.values())
    return tm(logp), tm(ent), tm(value), jax.tree.map(tm, head_ent)


def ppo_objective(ppo: PPOConfig, logp, ent, value, d: dict, w: jax.Array):
    """Clipped PPO objective from recomputed (logp, entropy, value) and stored batch d."""
    n = jnp.maximum(jnp.sum(w), 1.0)
    adv = d["advantage"]
    if ppo.normalize_advantages:
        mu = _wmean(adv, w, n)
        sd = jnp.sqrt(_wmean((adv - mu) ** 2, w, n) + 1e-8)
        adv = (adv - mu) / sd
    log_ratio = jnp.where(w > 0, logp - d["log_prob"], 0.0)
    ratio = jnp.exp(log_ratio)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - ppo.clip_eps, 1 + ppo.clip_eps) * adv)
    pg_loss = _wmean(pg, w, n)
    ret = d["returns"]
    v_err = (value - ret) ** 2
    if ppo.clip_value:
        v_clip = d["value"] + jnp.clip(value - d["value"], -ppo.clip_eps, ppo.clip_eps)
        v_err = jnp.maximum(v_err, (v_clip - ret) ** 2)
    v_loss = 0.5 * _wmean(v_err, w, n)
    entropy = _wmean(ent, w, n)
    loss = pg_loss + ppo.vf_coef * v_loss - ppo.ent_coef * entropy
    metrics = {
        "loss": loss,
        "pg_loss": pg_loss,
        "value_loss": v_loss,
        "entropy": entropy,
        "approx_kl": _wmean((ratio - 1) - log_ratio, w, n),
        "clip_frac": _wmean((jnp.abs(ratio - 1) > ppo.clip_eps).astype(jnp.float32), w, n),
        "num_samples": jnp.sum(w),
    }
    return loss, metrics


def policy_loss(cfg: TrainConfig, params: Any, d: dict, w: jax.Array):
    """PPO loss of one policy on sequences d[...] of shape [s, L, ...] with weights [s, L]."""
    logp, ent, value, head_ent = unroll_sequences(cfg, params, d)
    loss, metrics = ppo_objective(cfg.ppo, logp, ent, value, d, w)
    n = jnp.maximum(jnp.sum(w), 1.0)
    metrics.update({f"entropy_{k}": _wmean(v, w, n) for k, v in head_ent.items()})
    return loss, metrics


def build_sequences(traj: Trajectory, adv: jax.Array, ret: jax.Array, ppo: PPOConfig) -> dict:
    """[T, W, A, ...] -> [S, A', L, ...] with S x A' agent-sequences of length L."""
    T, W, A = traj.valid.shape
    L = ppo.seq_len
    C = T // L

    def chunk(x):
        x = x.reshape((C, L, W, A, *x.shape[3:]))
        x = jnp.moveaxis(x, 1, 3)
        return x.reshape((C * W, A, L, *x.shape[4:]))

    d = {
        "obs": traj.obs,
        "action": traj.action,
        "reset": traj.reset,
        "privileged": traj.privileged,
        "log_prob": traj.log_prob,
        "value": traj.value,
        "valid": traj.valid,
        "advantage": adv,
        "returns": ret,
        "policy_id": traj.policy_id,
    }
    d = jax.tree.map(chunk, d)
    d["memory0"] = traj.memory_in[::L].reshape((C * W, A, -1))
    if ppo.sharing != "independent":
        d = jax.tree.map(lambda x: x.reshape((-1, 1, *x.shape[2:])), d)
    return d


def freeze_symbol_grads(grads: Any) -> Any:
    """Zero every gradient that lands in the emitted-symbol head (arm vi: frozen at init)."""

    def leaf(path, g):
        frozen = any(getattr(k, "key", k) == "emitted_symbol" for k in path)
        return jnp.zeros_like(g) if frozen else g

    return jax.tree.map_with_path(leaf, grads)


def _total_loss(cfg: TrainConfig, params: Any, mb: dict):
    ppo = cfg.ppo
    if ppo.sharing == "independent":

        def one(p, i):
            di = jax.tree.map(lambda x: x[:, i], mb)
            return policy_loss(cfg, p, di, di["valid"].astype(jnp.float32))

        losses, metrics = jax.vmap(one)(params, jnp.arange(ppo.num_policies))
    else:
        d0 = jax.tree.map(lambda x: x[:, 0], mb)

        def one(p, i):
            w = (d0["valid"] & (d0["policy_id"] == i)).astype(jnp.float32)
            return policy_loss(cfg, p, d0, w)

        losses, metrics = jax.vmap(one)(params, jnp.arange(ppo.num_policies))
    return jnp.sum(losses), metrics


def explained_variance(values, returns, valid):
    w = valid.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(w), 1.0)
    var = lambda x: _wmean((x - _wmean(x, w, n)) ** 2, w, n)  # noqa: E731
    return 1.0 - var(returns - values) / jnp.maximum(var(returns), 1e-8)


def _finite_tree(tree) -> jax.Array:
    leaves = [jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]
    return jnp.all(jnp.stack(leaves))


def ppo_update(state: TrainingState, traj: Trajectory, rng: jax.Array):
    cfg = state.config
    ppo = cfg.ppo
    tx = make_optimizer(ppo)
    adv, ret = gae_from_trajectory(traj, ppo)
    data = build_sequences(traj, adv, ret, ppo)
    S = data["valid"].shape[0]
    mb_size = S // ppo.num_minibatches
    if mb_size == 0:
        raise ValueError(f"{S} sequence groups cannot fill {ppo.num_minibatches} minibatches")
    grad_fn = jax.value_and_grad(lambda p, mb: _total_loss(cfg, p, mb), has_aux=True)

    def minibatch_step(carry, idx):
        params, opt_state, nan_skips = carry
        mb = jax.tree.map(lambda x: x[idx], data)
        (_, metrics), grads = grad_fn(params, mb)
        if ppo.freeze_symbol_head:
            grads = freeze_symbol_grads(grads)

        def per_policy(g, o, p, loss, n):
            ok = jnp.isfinite(loss) & _finite_tree(g) & (n > 0)
            upd, new_o = tx.update(g, o, p)
            new_p = optax.apply_updates(p, upd)
            keep = lambda new, old: jnp.where(ok, new, old)  # noqa: E731
            gnorm = optax.tree.norm(g)
            return jax.tree.map(keep, new_p, p), jax.tree.map(keep, new_o, o), ok, gnorm

        params, opt_state, ok, gnorm = jax.vmap(per_policy)(
            grads, opt_state, params, metrics["loss"], metrics["num_samples"]
        )
        skipped = jnp.sum((~ok) & (metrics["num_samples"] > 0))
        metrics = dict(metrics, grad_norm=gnorm, update_ok=ok.astype(jnp.float32))
        return (params, opt_state, nan_skips + skipped), metrics

    def epoch_step(carry, key):
        perm = jax.random.permutation(key, S)[: mb_size * ppo.num_minibatches]
        return jax.lax.scan(minibatch_step, carry, perm.reshape(ppo.num_minibatches, mb_size))

    keys = jax.random.split(rng, ppo.num_epochs)
    (params, opt_state, nan_skips), metrics = jax.lax.scan(
        epoch_step, (state.params, state.opt_state, state.nan_skips), keys
    )
    agg = {}
    for k, v in metrics.items():
        if k == "num_samples":
            continue
        agg[k] = jnp.mean(v)
    agg["grad_norm_max"] = jnp.max(metrics["grad_norm"])
    agg["explained_variance"] = explained_variance(traj.value, ret, traj.valid)
    agg["advantage_mean"] = _wmean(adv, traj.valid, jnp.maximum(jnp.sum(traj.valid), 1))
    inputs_ok = _finite_tree((traj.reward, traj.value, traj.log_prob, adv, ret))
    keep = lambda new, old: jnp.where(inputs_ok, new, old)  # noqa: E731
    params = jax.tree.map(keep, params, state.params)
    opt_state = jax.tree.map(keep, opt_state, state.opt_state)
    nan_skips = jnp.where(inputs_ok, nan_skips, state.nan_skips + 1)
    agg["nan_skips"] = nan_skips
    agg["nonfinite_inputs"] = 1.0 - inputs_ok.astype(jnp.float32)
    new_state = state.replace(
        params=params,
        opt_state=opt_state,
        update_step=state.update_step + 1,
        nan_skips=nan_skips,
    )
    return new_state, agg
