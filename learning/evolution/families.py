"""Policy-family assignment: which policy index each agent slot acts with.

Modes
* shared: every agent uses family 0 (one jointly-trained policy).
* per_lineage: family = lineage; a newborn joins its parent's family unless
  its initial params are farther than ``threshold`` (L2) from that family's
  params, in which case it founds a new family while capacity remains.
* independent: family = slot index (F == A); every agent owns its params.

All functions are pure array functions usable under jit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

SHARED = "shared"
PER_LINEAGE = "per_lineage"
INDEPENDENT = "independent"
FAMILY_MODES = (SHARED, PER_LINEAGE, INDEPENDENT)


def initial_families(mode: str, lineage_id: jax.Array) -> jax.Array:
    num_slots = lineage_id.shape[0]
    if mode == SHARED:
        return jnp.zeros((num_slots,), jnp.int32)
    if mode == PER_LINEAGE:
        return lineage_id.astype(jnp.int32)
    if mode == INDEPENDENT:
        return jnp.arange(num_slots, dtype=jnp.int32)
    raise ValueError(f"unknown family mode {mode}")


def flat_distance(a, b) -> jax.Array:
    fa, _ = ravel_pytree(a)
    fb, _ = ravel_pytree(b)
    return jnp.linalg.norm(fa - fb)


def distances_to_families(offspring_params, family_params, family_idx: jax.Array) -> jax.Array:
    """L2 distance of each offspring [R, ...] to its candidate family's params."""
    gathered = jax.tree_util.tree_map(lambda x: x[family_idx], family_params)
    return jax.vmap(flat_distance)(offspring_params, gathered)


def newborn_families(
    mode: str,
    parent_family: jax.Array,
    offspring_slot: jax.Array,
    valid: jax.Array,
    distance: jax.Array,
    threshold: float,
    next_family_id: jax.Array,
    max_families: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (family per request [R], founded mask [R], advanced next_family_id)."""
    if mode == SHARED:
        return jnp.zeros_like(parent_family), jnp.zeros_like(valid), next_family_id
    if mode == INDEPENDENT:
        return offspring_slot.astype(jnp.int32), valid, next_family_id
    if mode != PER_LINEAGE:
        raise ValueError(f"unknown family mode {mode}")
    wants = valid & (distance > threshold)
    new_ids = next_family_id + jnp.cumsum(wants.astype(jnp.int32)) - 1
    founded = wants & (new_ids < max_families)
    family = jnp.where(founded, new_ids, parent_family).astype(jnp.int32)
    return family, founded, (next_family_id + founded.sum()).astype(jnp.int32)
