"""Population diversity metrics over alive slots (all masked, fixed-shape)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


def trait_moments(traits: jax.Array, alive: jax.Array) -> tuple[jax.Array, jax.Array]:
    w = alive.astype(jnp.float32)[:, None]
    n = jnp.maximum(w.sum(), 1.0)
    mean = (traits * w).sum(0) / n
    var = (((traits - mean) ** 2) * w).sum(0) / n
    return mean, var


def flatten_batch(params) -> jax.Array:
    return jax.vmap(lambda p: ravel_pytree(p)[0])(params)


def sampled_pairwise_distance(
    params, alive: jax.Array, rng: jax.Array, sample_size: int = 32
) -> jax.Array:
    """Mean L2 distance over all pairs in a random sample of alive agents (NaN if < 2 alive)."""
    num = alive.shape[0]
    scores = jnp.where(alive, jax.random.uniform(rng, (num,)), -1.0)
    k = min(sample_size, num)
    _, idx = jax.lax.top_k(scores, k)
    chosen = alive[idx]
    flat = flatten_batch(jax.tree_util.tree_map(lambda x: x[idx], params))
    sq = jnp.sum(flat**2, axis=1)
    d2 = jnp.maximum(sq[:, None] + sq[None, :] - 2.0 * flat @ flat.T, 0.0)
    d = jnp.sqrt(d2)
    pair = chosen[:, None] & chosen[None, :] & ~jnp.eye(k, dtype=bool)
    n_pairs = pair.sum()
    return jnp.where(
        n_pairs > 0, jnp.sum(jnp.where(pair, d, 0.0)) / jnp.maximum(n_pairs, 1), jnp.nan
    )


def group_counts(group: jax.Array, alive: jax.Array, num_groups: int) -> jax.Array:
    seg = jnp.where(alive, group, num_groups)
    return jax.ops.segment_sum(alive.astype(jnp.int32), seg, num_segments=num_groups + 1)[
        :num_groups
    ]


def shannon_diversity(counts: jax.Array) -> jax.Array:
    """Shannon entropy (nats) of a count vector; exp() of it is the effective number of groups."""
    total = jnp.maximum(counts.sum(), 1)
    p = counts / total
    return -jnp.sum(jnp.where(p > 0, p * jnp.log(jnp.where(p > 0, p, 1.0)), 0.0))


def diversity_metrics(
    traits: jax.Array,
    params,
    alive: jax.Array,
    lineage_id: jax.Array,
    family_id: jax.Array,
    rng: jax.Array,
    *,
    max_lineages: int,
    max_families: int,
    sample_size: int = 32,
) -> dict:
    _, var = trait_moments(traits, alive)
    lineage_n = group_counts(lineage_id, alive, max_lineages)
    family_n = group_counts(family_id, alive, max_families)
    h = shannon_diversity(family_n)
    return {
        "alive": alive.sum(),
        "trait_variance": var,
        "mean_pairwise_param_distance": sampled_pairwise_distance(params, alive, rng, sample_size),
        "surviving_lineages": (lineage_n > 0).sum(),
        "surviving_families": (family_n > 0).sum(),
        "family_shannon": h,
        "family_effective_number": jnp.exp(h),
    }
