"""Generalized advantage estimation with agent-slot semantics.

All arrays are time-major [T, ...] over any trailing batch shape (e.g. [W, A]).
For transition t of a slot (obs_t -> obs_{t+1}):

* ``valid[t]``: a living agent occupied the slot at t and acted.
* ``terminated[t]``: that agent died during the transition. Next value is 0.
* ``truncated[t]``: time limit hit at this transition. Bootstrap from
  ``bootstrap_value[t]`` = V(final obs_{t+1}), and cut the trace (the next
  stored obs belongs to a fresh episode).
* ``next_valid[t]`` / ``next_reset[t]``: whether obs_{t+1} is valid and whether
  the slot was reset there (born / new episode). If the slot holds a newborn at
  t+1, the trace is cut and nothing is bootstrapped across the boundary.

Continuation: cont[t] = valid & ~terminated & ~truncated & next_valid & ~next_reset.
A slot that is alive at t, not terminated/truncated, and invalid or reset at t+1
(the agent vanished without a death signal) is treated as terminal: no bootstrap.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def continuation(valid, terminated, truncated, next_valid, next_reset):
    return valid & ~terminated & ~truncated & next_valid & ~next_reset


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    next_values: jax.Array,
    valid: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    next_valid: jax.Array,
    next_reset: jax.Array,
    bootstrap_values: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Returns (advantages, returns), both zero where ``valid`` is False."""
    cont = continuation(valid, terminated, truncated, next_valid, next_reset)
    boot = valid & truncated & ~terminated
    nv = jnp.where(cont, next_values, jnp.where(boot, bootstrap_values, 0.0))
    deltas = jnp.where(valid, rewards + gamma * nv - values, 0.0)
    contf = cont.astype(values.dtype)

    def step(carry, x):
        delta, c = x
        adv = delta + gamma * gae_lambda * c * carry
        return adv, adv

    _, adv = jax.lax.scan(step, jnp.zeros_like(values[0]), (deltas, contf), reverse=True)
    adv = jnp.where(valid, adv, 0.0)
    returns = jnp.where(valid, adv + values, 0.0)
    return adv, returns
