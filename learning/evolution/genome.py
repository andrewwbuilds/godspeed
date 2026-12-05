"""Genome: heritable traits plus the genetic neural initialisation.

A genome is a ``flax.struct`` pytree. Batch a population by giving every leaf a
leading axis (build it with ``jax.vmap``); all functions here act on a single
genome and are vmapped by callers.

``neural`` holds the agent's *birth* params: the weights it was born with. The
weights it later learns live outside the genome (``Population.policy_params``),
so the two are never confused; Darwinian inheritance reads only ``neural``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from learning.evolution.traits import DEFAULT_TRAIT_TABLE, TraitTable

InitFn = Callable[[jax.Array], Any]


@struct.dataclass
class Genome:
    traits: jax.Array
    neural: Any
    init_seed: jax.Array
    genome_id: jax.Array
    parent_genome_id: jax.Array


def sample_traits(
    rng: jax.Array, table: TraitTable = DEFAULT_TRAIT_TABLE, mode: str = "uniform"
) -> jax.Array:
    low, high = jnp.asarray(table.low), jnp.asarray(table.high)
    if mode == "default":
        return jnp.asarray(table.default)
    if mode == "uniform":
        return jax.random.uniform(rng, low.shape, jnp.float32, low, high)
    raise ValueError(f"unknown trait init mode {mode}")


def founder_genome(
    rng: jax.Array,
    genome_id: jax.Array,
    init_fn: InitFn,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
    trait_init: str = "uniform",
) -> Genome:
    trait_key, seed = jax.random.split(rng)
    return Genome(
        traits=sample_traits(trait_key, table, trait_init),
        neural=init_fn(seed),
        init_seed=seed,
        genome_id=jnp.asarray(genome_id, jnp.int32),
        parent_genome_id=jnp.asarray(-1, jnp.int32),
    )


def founder_genomes(
    rng: jax.Array,
    num: int,
    init_fn: InitFn,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
    trait_init: str = "uniform",
    first_genome_id: int = 0,
) -> Genome:
    keys = jax.random.split(rng, num)
    ids = jnp.arange(num, dtype=jnp.int32) + first_genome_id
    return jax.vmap(lambda k, i: founder_genome(k, i, init_fn, table, trait_init))(keys, ids)


def get_trait(genome: Genome, name: str, table: TraitTable = DEFAULT_TRAIT_TABLE) -> jax.Array:
    return genome.traits[..., table.index(name)]


def traits_in_bounds(traits: jax.Array, table: TraitTable = DEFAULT_TRAIT_TABLE) -> jax.Array:
    return jnp.all((traits >= table.low) & (traits <= table.high), axis=-1)
