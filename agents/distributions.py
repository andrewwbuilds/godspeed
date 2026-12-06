"""Masked categorical distributions.

Invalid entries get a large negative *finite* logit so that softmax never sees
-inf - (-inf) and nothing produces NaN. Log-probabilities and entropies are
computed under the mask, so masked entries carry exactly zero probability mass
(exp(-1e9) underflows to 0 in float32).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

MASKED_LOGIT = -1e9


def masked_logits(logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask, logits, MASKED_LOGIT)


def masked_log_softmax(logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jax.nn.log_softmax(masked_logits(logits, mask), axis=-1)


def log_prob(logits: jax.Array, mask: jax.Array, action: jax.Array) -> jax.Array:
    logp = masked_log_softmax(logits, mask)
    return jnp.take_along_axis(logp, action[..., None].astype(jnp.int32), axis=-1)[..., 0]


def entropy(logits: jax.Array, mask: jax.Array) -> jax.Array:
    logp = masked_log_softmax(logits, mask)
    p = jnp.exp(logp)
    return -jnp.sum(jnp.where(mask, p * logp, 0.0), axis=-1)


def sample(key: jax.Array, logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jax.random.categorical(key, masked_logits(logits, mask), axis=-1).astype(jnp.int32)


def mode(logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.argmax(masked_logits(logits, mask), axis=-1).astype(jnp.int32)


def select_row(conditional_mask: jax.Array, action_type: jax.Array) -> jax.Array:
    """Pick mask[..., action_type, :] from a [..., num_action_types, head] mask."""
    idx = action_type[..., None, None].astype(jnp.int32)
    return jnp.take_along_axis(conditional_mask, idx, axis=-2)[..., 0, :]
