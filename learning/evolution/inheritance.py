"""Offspring construction under the three inheritance regimes.

``inherit(parent_genome, parent_policy, inheritance_config, rng, birth=...)``
returns an ``Offspring`` holding the child's genome, its initial params, its
initial recurrent state and its lineage record.

Regimes (only the neural component differs; traits follow
``trait_inheritance`` in every regime):

* darwinian: initial params = mutate(parent_genome.neural), the params the
  parent was *born* with. The parent's learned params are never read.
* lamarckian: initial params = mutate(parent_policy.params), the parent's
  current learned params.
* cultural_control: initial params = init_fn(fresh key), an independent random
  initialisation. No parent weights (birth or learned) are read, so behaviour
  can only reach the child through the environment (observation, signals,
  artifacts). Pair it with family mode "independent": a shared or per-lineage
  family hands the newborn the family's jointly-updated weights, which is
  weight sharing, not social transmission (see ``validate_regime_family``).

In every regime the child's birth params become its genome's ``neural``
component, so its own children (under Darwinian inheritance) see what it was
born with, never what it learned.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from learning.evolution.genome import Genome
from learning.evolution.mutation import (
    NeuralMutationConfig,
    TraitMutationConfig,
    mutate_params,
    mutate_traits,
)

DARWINIAN = "darwinian"
LAMARCKIAN = "lamarckian"
CULTURAL_CONTROL = "cultural_control"
REGIMES = (DARWINIAN, LAMARCKIAN, CULTURAL_CONTROL)
REGIME_CODES = {r: i for i, r in enumerate(REGIMES)}

TRAITS_INHERIT = "inherit"
TRAITS_FRESH = "fresh"


@struct.dataclass
class InheritanceConfig:
    trait_mutation: TraitMutationConfig
    regime: str = struct.field(pytree_node=False, default=DARWINIAN)
    neural_mutation: NeuralMutationConfig = struct.field(
        pytree_node=False, default=NeuralMutationConfig()
    )
    init_fn: Callable[[jax.Array], Any] | None = struct.field(pytree_node=False, default=None)
    mutate_traits: bool = struct.field(pytree_node=False, default=True)
    trait_inheritance: str = struct.field(pytree_node=False, default=TRAITS_INHERIT)
    crossover: bool = struct.field(pytree_node=False, default=False)

    def validate(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime {self.regime}; expected one of {REGIMES}")
        if self.trait_inheritance not in (TRAITS_INHERIT, TRAITS_FRESH):
            raise ValueError(f"unknown trait_inheritance {self.trait_inheritance}")
        if self.regime == CULTURAL_CONTROL and self.init_fn is None:
            raise ValueError("cultural_control needs init_fn")
        if self.neural_mutation.reseed_prob > 0 and self.init_fn is None:
            raise ValueError("reseed_prob > 0 needs init_fn")
        if self.crossover:
            raise NotImplementedError(
                "crossover is disabled until asexual inheritance is validated"
            )
        self.trait_mutation.validate()


@struct.dataclass
class AgentPolicy:
    """What inherit reads from the parent's controller.

    params: the parent's current (learned) params.
    carry: the parent's recurrent state; used only as a shape template.
    """

    params: Any
    carry: Any


@struct.dataclass
class BirthInfo:
    offspring_id: jax.Array
    offspring_genome_id: jax.Array
    tick: jax.Array
    slot: jax.Array
    world_id: jax.Array
    parent_id: jax.Array
    parent_generation: jax.Array
    parent_lineage_id: jax.Array
    parent_family_id: jax.Array

    @classmethod
    def make(cls, **kw) -> BirthInfo:
        defaults = dict(
            offspring_id=-1,
            offspring_genome_id=-1,
            tick=0,
            slot=-1,
            world_id=0,
            parent_id=-1,
            parent_generation=0,
            parent_lineage_id=-1,
            parent_family_id=0,
        )
        defaults.update(kw)
        return cls(**{k: jnp.asarray(v, jnp.int32) for k, v in defaults.items()})


@struct.dataclass
class LineageRecord:
    agent_id: jax.Array
    parent_id: jax.Array
    genome_id: jax.Array
    parent_genome_id: jax.Array
    birth_tick: jax.Array
    family_id: jax.Array
    generation: jax.Array
    lineage_id: jax.Array
    slot: jax.Array
    world_id: jax.Array
    regime: jax.Array
    reseeded: jax.Array


@struct.dataclass
class Offspring:
    genome: Genome
    params: Any
    carry: Any
    record: LineageRecord


def crossover(
    genome_a: Genome, genome_b: Genome, config: InheritanceConfig, rng: jax.Array
) -> Genome:
    raise NotImplementedError("crossover is disabled until asexual inheritance is validated")


def inherit(
    parent_genome: Genome,
    parent_policy: AgentPolicy,
    inheritance_config: InheritanceConfig,
    rng: jax.Array,
    *,
    birth: BirthInfo | None = None,
) -> Offspring:
    cfg = inheritance_config
    if cfg.crossover:
        raise NotImplementedError("crossover is disabled until asexual inheritance is validated")
    if birth is None:
        birth = BirthInfo.make()
    k_traits, k_neural = jax.random.split(rng)

    if cfg.trait_inheritance == TRAITS_FRESH:
        tm = cfg.trait_mutation
        traits = jax.random.uniform(k_traits, tm.low.shape, jnp.float32, tm.low, tm.high)
    elif cfg.mutate_traits:
        traits = mutate_traits(parent_genome.traits, cfg.trait_mutation, k_traits)
    else:
        traits = parent_genome.traits

    if cfg.regime == DARWINIAN:
        params, reseeded, seed = mutate_params(
            parent_genome.neural, cfg.neural_mutation, k_neural, cfg.init_fn
        )
        init_seed = jnp.where(reseeded, seed, parent_genome.init_seed)
    elif cfg.regime == LAMARCKIAN:
        params, reseeded, seed = mutate_params(
            parent_policy.params, cfg.neural_mutation, k_neural, cfg.init_fn
        )
        init_seed = jnp.where(reseeded, seed, parent_genome.init_seed)
    elif cfg.regime == CULTURAL_CONTROL:
        if cfg.init_fn is None:
            raise ValueError("cultural_control needs init_fn")
        init_seed = jax.random.fold_in(k_neural, 0)
        params = cfg.init_fn(init_seed)
        reseeded = jnp.asarray(True)
    else:
        raise ValueError(f"unknown regime {cfg.regime}")

    genome = Genome(
        traits=traits,
        neural=params,
        init_seed=init_seed,
        genome_id=birth.offspring_genome_id,
        parent_genome_id=jnp.asarray(parent_genome.genome_id, jnp.int32),
    )
    carry = jax.tree_util.tree_map(jnp.zeros_like, parent_policy.carry)
    record = LineageRecord(
        agent_id=birth.offspring_id,
        parent_id=birth.parent_id,
        genome_id=birth.offspring_genome_id,
        parent_genome_id=jnp.asarray(parent_genome.genome_id, jnp.int32),
        birth_tick=birth.tick,
        family_id=birth.parent_family_id,
        generation=birth.parent_generation + 1,
        lineage_id=birth.parent_lineage_id,
        slot=birth.slot,
        world_id=birth.world_id,
        regime=jnp.asarray(REGIME_CODES[cfg.regime], jnp.int32),
        reseeded=jnp.asarray(reseeded, jnp.bool_),
    )
    return Offspring(genome=genome, params=params, carry=carry, record=record)


def inherit_batch(
    parent_genomes: Genome,
    parent_policies: AgentPolicy,
    inheritance_config: InheritanceConfig,
    rngs: jax.Array,
    births: BirthInfo,
) -> Offspring:
    """vmap of ``inherit`` over a leading batch axis (config is shared)."""
    return jax.vmap(lambda g, p, k, b: inherit(g, p, inheritance_config, k, birth=b))(
        parent_genomes, parent_policies, rngs, births
    )
