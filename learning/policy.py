"""Multi-policy application over [W worlds, A slots].

Parameters are always stacked with a leading policy axis P:

* ``shared``: P = 1, one policy for every slot.
* ``family``: P small (lineage/family policies); each slot carries ``policy_id`` in
  [0, P). Every policy is evaluated on every agent and the output of the slot's own
  policy is selected, so cost grows linearly in P (intended for P <= ~8). Gradients only
  reach the selected policy.
* ``independent``: P = A, policy i is bound to slot i and is vmapped over the slot axis
  (no wasted compute). A newborn reusing slot i gets slot i's parameters unless the
  caller re-initializes or installs inherited parameters for that slot.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from agents.config import AgentConfig
from agents.network import ActorCritic, PolicyOutput
from contracts import AgentAction, Observation, zeros_observation


def network(cfg: AgentConfig) -> ActorCritic:
    return ActorCritic(cfg)


def init_single(cfg: AgentConfig, key: jax.Array) -> Any:
    obs = zeros_observation((1,), cfg.contract())
    mem = jnp.zeros((1, cfg.hidden_size), jnp.float32)
    priv = jnp.zeros((1, cfg.privileged_dim), jnp.float32)
    k_init, k_sample = jax.random.split(key)
    return network(cfg).init(k_init, obs, mem, jnp.zeros((1,), bool), k_sample, privileged=priv)


def init_stacked(cfg: AgentConfig, key: jax.Array, num_policies: int) -> Any:
    return jax.vmap(lambda k: init_single(cfg, k))(jax.random.split(key, num_policies))


def _flatten(tree, nd: int):
    return jax.tree.map(lambda x: x.reshape((-1, *x.shape[nd:])), tree)


def _unflatten(tree, shape):
    return jax.tree.map(lambda x: x.reshape((*shape, *x.shape[1:])), tree)


def apply_policies(
    cfg: AgentConfig,
    sharing: str,
    params: Any,
    obs: Observation,
    memory: jax.Array,
    reset: jax.Array,
    policy_id: jax.Array,
    key: jax.Array | None,
    action: AgentAction | None = None,
    comm_gate: float | jax.Array = 1.0,
    privileged: jax.Array | None = None,
    deterministic: bool = False,
) -> tuple[jax.Array, PolicyOutput]:
    """Apply the stacked policies to inputs with batch shape ``reset.shape`` = [..., A].

    For ``independent`` the last batch axis must be the slot axis.
    """
    net = network(cfg)
    batch = reset.shape

    def run(p, o, m, r, k, a, pv):
        return net.apply(
            p, o, m, r, k, action=a, comm_gate=comm_gate, privileged=pv, deterministic=deterministic
        )

    if sharing == "independent":

        def per_slot(p, o, m, r, a, pv, k):
            nd = r.ndim
            o, m, r, a, pv = (_flatten(t, nd) if t is not None else None for t in (o, m, r, a, pv))
            mem, out = run(p, o, m, r, k, a, pv)
            return _unflatten(mem, batch[:-1]), _unflatten(out, batch[:-1])

        nslots = batch[-1]
        keys = jax.random.split(key, nslots) if key is not None else None
        ax = len(batch) - 1
        move = lambda t: None if t is None else jax.tree.map(lambda x: jnp.moveaxis(x, ax, 0), t)  # noqa: E731
        mem, out = jax.vmap(
            per_slot,
            in_axes=(
                0,
                0,
                0,
                0,
                0 if action is not None else None,
                0 if privileged is not None else None,
                0 if keys is not None else None,
            ),
        )(params, move(obs), move(memory), move(reset), move(action), move(privileged), keys)
        back = lambda t: jax.tree.map(lambda x: jnp.moveaxis(x, 0, ax), t)  # noqa: E731
        return back(mem), back(out)

    nd = len(batch)
    o, m, r, a, pv = (
        _flatten(t, nd) if t is not None else None for t in (obs, memory, reset, action, privileged)
    )
    if sharing == "shared":
        p0 = jax.tree.map(lambda x: x[0], params)
        mem, out = run(p0, o, m, r, key, a, pv)
    elif sharing == "family":
        mems, outs = jax.vmap(lambda p: run(p, o, m, r, key, a, pv))(params)
        pid = policy_id.reshape(-1)
        n = pid.shape[0]
        sel = lambda x: x[pid, jnp.arange(n)]  # noqa: E731
        mem, out = jax.tree.map(sel, mems), jax.tree.map(sel, outs)
    else:
        raise ValueError(f"unknown sharing mode {sharing!r}")
    return _unflatten(mem, batch), _unflatten(out, batch)
