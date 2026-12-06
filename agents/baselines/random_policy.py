"""Uniform-random masked policy (BASELINE). Samples action_type uniformly among valid types,
then each conditional head uniformly among the entries valid for the sampled type."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from contracts.types import AgentAction, Observation


def masked_uniform(key: jax.Array, mask: jax.Array) -> jax.Array:
    """Sample an index uniformly among True entries of the last axis."""
    return jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf), axis=-1).astype(jnp.int32)


def _row(mask: jax.Array, action_type: jax.Array) -> jax.Array:
    return jnp.take_along_axis(mask, action_type[..., None, None], axis=-2)[..., 0, :]


def random_policy(key: jax.Array, obs: Observation) -> AgentAction:
    """Works for any batch shape ``[..., ]`` of observations."""
    m = obs.action_mask
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    at = masked_uniform(k1, m.action_type)
    return AgentAction(
        action_type=at,
        target_id=masked_uniform(k2, _row(m.target_id, at)),
        direction=masked_uniform(k3, _row(m.direction, at)),
        parameter=masked_uniform(k4, _row(m.parameter, at)),
        emitted_symbol=masked_uniform(k5, m.emitted_symbol),
    )
