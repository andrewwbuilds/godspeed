"""Population state and vectorised reproduction (the inheritance bridge).

``Population`` keeps two neural stores apart:

* ``genomes.neural`` [A, ...]: each slot's *birth* params (genetic).
* ``policy_params`` [F, ...]: the params agents act and learn with, indexed by
  ``family_id``. In "independent" mode F == A and family == slot, so these are
  per-agent learned params; in "shared"/"per_lineage" modes they are the
  family's jointly trained params.

Engineer 1's simulation decides *when* a birth happens and which slot the
child occupies (BirthEvent). ``reproduce`` decides *what* the child is:
traits, neural init, recurrent reset, identities and lineage record. Process
births before the parent's slot is reused within the same tick.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from learning.evolution.families import (
    FAMILY_MODES,
    INDEPENDENT,
    PER_LINEAGE,
    SHARED,
    distances_to_families,
    initial_families,
    newborn_families,
)
from learning.evolution.genome import Genome, InitFn, founder_genomes
from learning.evolution.inheritance import (
    CULTURAL_CONTROL,
    AgentPolicy,
    BirthInfo,
    InheritanceConfig,
    LineageRecord,
    Offspring,
    inherit_batch,
)
from learning.evolution.lineage import (
    IdCounters,
    LineageTable,
    LineageTracker,
    allocate_ids,
    append_records,
    update_lineages,
)
from learning.evolution.traits import DEFAULT_TRAIT_TABLE, TraitTable


def validate_regime_family(regime: str, family_mode: str) -> None:
    """Cultural-control needs per-agent weights; shared families would leak weights to newborns."""
    if family_mode not in FAMILY_MODES:
        raise ValueError(f"unknown family mode {family_mode}")
    if regime == CULTURAL_CONTROL and family_mode != INDEPENDENT:
        raise ValueError(
            "cultural_control requires family_mode='independent': a shared or per-lineage "
            "family gives the newborn the family's trained weights, which is weight sharing, "
            "not cultural transmission"
        )


@dataclasses.dataclass(frozen=True)
class PopulationConfig:
    num_slots: int
    max_lineages: int
    max_families: int
    family_mode: str = INDEPENDENT
    family_threshold: float = math.inf
    lineage_capacity: int = 4096
    world_id: int = 0

    @property
    def num_policies(self) -> int:
        return self.num_slots if self.family_mode == INDEPENDENT else self.max_families


@struct.dataclass
class Population:
    genomes: Genome
    policy_params: Any
    carry: Any
    alive: jax.Array
    agent_id: jax.Array
    generation: jax.Array
    lineage_id: jax.Array
    family_id: jax.Array
    birth_tick: jax.Array
    counters: IdCounters
    lineage: LineageTable
    tracker: LineageTracker


@struct.dataclass
class BirthRequests:
    """A fixed-size batch of births [R].

    offspring_agent_id: ids assigned by the simulation (StepInfo.agent_id of the newborn); when
    None, the learning side allocates fresh ids from its counter.
    """

    parent_slot: jax.Array
    offspring_slot: jax.Array
    valid: jax.Array
    offspring_agent_id: jax.Array | None = None


def _gather(tree, idx):
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def _scatter(tree, idx, values):
    return jax.tree_util.tree_map(
        lambda x, v: x.at[idx].set(v.astype(x.dtype), mode="drop"), tree, values
    )


@functools.partial(
    jax.jit, static_argnames=("config", "init_fn", "table", "num_founders", "trait_init")
)
def init_population(
    rng: jax.Array,
    config: PopulationConfig,
    init_fn: InitFn,
    carry_template: Any,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
    num_founders: int | None = None,
    trait_init: str = "uniform",
    tick: int = 0,
) -> Population:
    """Founders fill slots [0, num_founders); each founds its own lineage."""
    a = config.num_slots
    n = a if num_founders is None else num_founders
    if n > config.max_lineages:
        raise ValueError("max_lineages must be >= num_founders")
    if config.family_mode == PER_LINEAGE and n > config.max_families:
        raise ValueError("per_lineage needs max_families >= num_founders")
    if config.family_mode not in FAMILY_MODES:
        raise ValueError(f"unknown family mode {config.family_mode}")
    genomes = founder_genomes(rng, a, init_fn, table, trait_init)
    alive = jnp.arange(a) < n
    agent_id = jnp.where(alive, jnp.arange(a, dtype=jnp.int32), -1)
    lineage_id = jnp.where(alive, jnp.arange(a, dtype=jnp.int32), -1)
    genomes = genomes.replace(genome_id=jnp.where(alive, genomes.genome_id, -1))
    family = jnp.where(
        alive, initial_families(config.family_mode, jnp.arange(a, dtype=jnp.int32)), -1
    )

    f = config.num_policies
    if config.family_mode == INDEPENDENT:
        policy_params = genomes.neural
    else:
        src = jnp.minimum(jnp.arange(f), a - 1)
        policy_params = jax.tree_util.tree_map(
            lambda x: jnp.where(
                (jnp.arange(f) < (1 if config.family_mode == SHARED else n)).reshape(
                    (f,) + (1,) * (x.ndim - 1)
                ),
                x[src],
                0.0,
            ),
            genomes.neural,
        )
    next_family = {SHARED: 1, PER_LINEAGE: n, INDEPENDENT: a}[config.family_mode]
    carry = jax.tree_util.tree_map(lambda c: jnp.zeros((a,) + c.shape, c.dtype), carry_template)

    records = LineageRecord(
        agent_id=agent_id,
        parent_id=jnp.full((a,), -1, jnp.int32),
        genome_id=genomes.genome_id,
        parent_genome_id=jnp.full((a,), -1, jnp.int32),
        birth_tick=jnp.full((a,), tick, jnp.int32),
        family_id=family,
        generation=jnp.zeros((a,), jnp.int32),
        lineage_id=lineage_id,
        slot=jnp.arange(a, dtype=jnp.int32),
        world_id=jnp.full((a,), config.world_id, jnp.int32),
        regime=jnp.full((a,), -1, jnp.int32),
        reseeded=jnp.zeros((a,), jnp.bool_),
    )
    lineage = append_records(
        LineageTable.empty(config.lineage_capacity, table.num_traits),
        records,
        genomes.traits,
        alive,
    )
    tracker, _ = update_lineages(
        LineageTracker.empty(config.max_lineages), jnp.maximum(lineage_id, 0), alive, tick
    )
    return Population(
        genomes=genomes,
        policy_params=policy_params,
        carry=carry,
        alive=alive,
        agent_id=agent_id,
        generation=jnp.zeros((a,), jnp.int32),
        lineage_id=lineage_id,
        family_id=family,
        birth_tick=jnp.where(alive, tick, -1).astype(jnp.int32),
        counters=IdCounters.start(agent=n, genome=n, family=next_family),
        lineage=lineage,
        tracker=tracker,
    )


@functools.partial(jax.jit, static_argnames=("config",))
def reproduce(
    pop: Population,
    requests: BirthRequests,
    tick,
    inheritance_config: InheritanceConfig,
    config: PopulationConfig,
    rng: jax.Array,
) -> tuple[Population, Offspring]:
    """Apply a fixed-size batch of birth requests; invalid rows are ignored."""
    a = config.num_slots
    f = config.num_policies
    valid = requests.valid.astype(jnp.bool_)
    ps, os_ = requests.parent_slot, requests.offspring_slot
    if requests.offspring_agent_id is None:
        agent_ids, next_agent = allocate_ids(pop.counters.next_agent_id, valid)
    else:
        agent_ids = jnp.where(valid, requests.offspring_agent_id, -1).astype(jnp.int32)
        next_agent = jnp.maximum(pop.counters.next_agent_id, agent_ids.max() + 1)
    genome_ids, next_genome = allocate_ids(pop.counters.next_genome_id, valid)
    tick = jnp.broadcast_to(jnp.asarray(tick, jnp.int32), valid.shape)

    births = BirthInfo(
        offspring_id=agent_ids,
        offspring_genome_id=genome_ids,
        tick=tick,
        slot=os_.astype(jnp.int32),
        world_id=jnp.full(valid.shape, config.world_id, jnp.int32),
        parent_id=pop.agent_id[ps],
        parent_generation=pop.generation[ps],
        parent_lineage_id=pop.lineage_id[ps],
        parent_family_id=pop.family_id[ps],
    )
    parent_family = jnp.clip(pop.family_id[ps], 0, f - 1)
    parents = AgentPolicy(
        params=_gather(pop.policy_params, parent_family), carry=_gather(pop.carry, ps)
    )
    keys = jax.random.split(rng, valid.shape[0])
    off = inherit_batch(_gather(pop.genomes, ps), parents, inheritance_config, keys, births)

    if config.family_mode == PER_LINEAGE and math.isfinite(config.family_threshold):
        distance = distances_to_families(off.params, pop.policy_params, parent_family)
    else:
        distance = jnp.zeros(valid.shape, jnp.float32)
    family, founded, next_family = newborn_families(
        config.family_mode,
        parent_family,
        os_,
        valid,
        distance,
        config.family_threshold,
        pop.counters.next_family_id,
        f,
    )
    off = off.replace(record=off.record.replace(family_id=family))

    idx = jnp.where(valid, os_, a)
    fidx = jnp.where(founded, family, f)
    alive = pop.alive.at[idx].set(True, mode="drop")
    new_pop = pop.replace(
        genomes=_scatter(pop.genomes, idx, off.genome),
        policy_params=_scatter(pop.policy_params, fidx, off.params),
        carry=_scatter(pop.carry, idx, off.carry),
        alive=alive,
        agent_id=pop.agent_id.at[idx].set(agent_ids, mode="drop"),
        generation=pop.generation.at[idx].set(off.record.generation, mode="drop"),
        lineage_id=pop.lineage_id.at[idx].set(off.record.lineage_id, mode="drop"),
        family_id=pop.family_id.at[idx].set(family, mode="drop"),
        birth_tick=pop.birth_tick.at[idx].set(tick, mode="drop"),
        counters=IdCounters(
            next_agent_id=next_agent, next_genome_id=next_genome, next_family_id=next_family
        ),
        lineage=append_records(pop.lineage, off.record, off.genome.traits, valid),
    )
    tracker, _ = update_lineages(
        pop.tracker, jnp.maximum(new_pop.lineage_id, 0), alive, jnp.max(tick)
    )
    return new_pop.replace(tracker=tracker), off


@jax.jit
def kill(pop: Population, died: jax.Array, tick) -> tuple[Population, jax.Array]:
    """Mark slots dead; return the population and lineages that went extinct at this tick."""
    alive = pop.alive & ~died.astype(jnp.bool_)
    tracker, newly_extinct = update_lineages(
        pop.tracker, jnp.maximum(pop.lineage_id, 0), alive, tick
    )
    return pop.replace(alive=alive, tracker=tracker), newly_extinct


@struct.dataclass
class PendingBirths:
    """Birth requests received from the simulation but not yet materialised."""

    parent_slot: jax.Array
    offspring_slot: jax.Array
    tick: jax.Array
    valid: jax.Array

    @classmethod
    def empty(cls, capacity: int) -> PendingBirths:
        z = jnp.zeros((capacity,), jnp.int32)
        return cls(parent_slot=z, offspring_slot=z, tick=z, valid=jnp.zeros((capacity,), jnp.bool_))


@jax.jit
def enqueue_births(
    queue: PendingBirths, requests: BirthRequests, tick
) -> tuple[PendingBirths, jax.Array]:
    """Write valid requests into free queue entries; returns the queue and how many did not fit."""
    q = queue.valid.shape[0]
    free_rank = jnp.cumsum(~queue.valid) - 1
    free_pos = (
        jnp.full((q + 1,), q, jnp.int32)
        .at[jnp.where(~queue.valid, free_rank, q)]
        .set(jnp.arange(q, dtype=jnp.int32), mode="drop")
    )
    req = requests.valid.astype(jnp.bool_)
    rank = jnp.cumsum(req) - 1
    pos = jnp.where(req, free_pos[jnp.clip(rank, 0, q)], q)
    pos = jnp.where(rank < (~queue.valid).sum(), pos, q)
    new = PendingBirths(
        parent_slot=queue.parent_slot.at[pos].set(requests.parent_slot, mode="drop"),
        offspring_slot=queue.offspring_slot.at[pos].set(requests.offspring_slot, mode="drop"),
        tick=queue.tick.at[pos].set(jnp.asarray(tick, jnp.int32), mode="drop"),
        valid=queue.valid.at[pos].set(True, mode="drop"),
    )
    overflow = (req & (pos >= q)).sum()
    return new, overflow


def flush_births(
    pop: Population,
    queue: PendingBirths,
    inheritance_config: InheritanceConfig,
    config: PopulationConfig,
    rng: jax.Array,
) -> tuple[Population, PendingBirths, Offspring]:
    requests = BirthRequests(queue.parent_slot, queue.offspring_slot, queue.valid)
    new_pop, off = reproduce(pop, requests, queue.tick, inheritance_config, config, rng)
    return new_pop, PendingBirths.empty(queue.valid.shape[0]), off
