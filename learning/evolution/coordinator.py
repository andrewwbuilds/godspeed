"""One checkpointable coordinator for the evolutionary state.

The coordinator bundles everything a running evolutionary loop needs at rest: genomes (birth
params), the acting/learned params per policy family, recurrent state, identities, the lineage
table and extinction tracker, pending inheritance operations, the id counters, the RNG and the
tick. ``extra`` is a free subtree (a pytree without leading batch axes) so a later hybrid loop can
compose the PPO training state next to the evolutionary state without changing this schema.

Static, non-array configuration (regime, neural mutation rules, family mode, sizes) is written as
JSON beside the Orbax checkpoint. ``init_fn`` is code, so the caller passes it again on restore.
"""

from __future__ import annotations

import json
import os
from typing import Any

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import struct

from learning.evolution.inheritance import InheritanceConfig
from learning.evolution.population import (
    BirthRequests,
    Offspring,
    PendingBirths,
    Population,
    PopulationConfig,
    enqueue_births,
    flush_births,
    init_population,
    reproduce,
)
from learning.evolution.traits import DEFAULT_TRAIT_TABLE, TraitTable

STATIC_FILE = "evolution_coordinator.json"
STATE_DIR = "state"


@struct.dataclass
class CoordinatorState:
    population: Population
    pending: PendingBirths
    rng: jax.Array
    tick: jax.Array
    extra: dict = struct.field(default_factory=dict)


class EvolutionCoordinator:
    """Owns the evolutionary state, its transitions and its checkpoint round trip."""

    def __init__(
        self,
        population_config: PopulationConfig,
        inheritance_config: InheritanceConfig,
        trait_table: TraitTable = DEFAULT_TRAIT_TABLE,
    ) -> None:
        self.population_config = population_config
        self.inheritance_config = inheritance_config
        self.trait_table = trait_table
        inheritance_config.validate()

    # ------------------------------------------------------------------ construction
    def init(
        self,
        rng: jax.Array,
        init_fn,
        carry_template: Any,
        num_founders: int | None = None,
        tick: int = 0,
        extra: dict | None = None,
        pending_capacity: int = 64,
    ) -> CoordinatorState:
        k_pop, k_rest = jax.random.split(rng)
        pop = init_population(
            k_pop,
            self.population_config,
            init_fn,
            carry_template,
            self.trait_table,
            num_founders=num_founders,
            tick=tick,
        )
        return CoordinatorState(
            population=pop,
            pending=PendingBirths.empty(pending_capacity),
            rng=k_rest,
            tick=jnp.asarray(tick, jnp.int32),
            extra=dict(extra or {}),
        )

    # ------------------------------------------------------------------ transitions
    def current_params(self, state: CoordinatorState) -> tuple[Any, Any]:
        """Actor and critic (family) params, i.e. what a policy owner outside this module uses."""
        return state.population.policy_params, state.population.carry

    def enqueue(
        self, state: CoordinatorState, requests: BirthRequests
    ) -> tuple[CoordinatorState, jax.Array]:
        """Queue birth requests for a later ``materialise`` (returns state and overflow)."""
        pending, overflow = enqueue_births(state.pending, requests, state.tick)
        return state.replace(pending=pending), overflow

    def materialise(self, state: CoordinatorState) -> tuple[CoordinatorState, Offspring]:
        """Apply the queued inheritance operations (births) to the population."""
        k, rng = jax.random.split(state.rng)
        pop, pending, offspring = flush_births(
            state.population, state.pending, self.inheritance_config, self.population_config, k
        )
        return state.replace(population=pop, pending=pending, rng=rng), offspring

    def step_births(
        self, state: CoordinatorState, requests: BirthRequests
    ) -> tuple[CoordinatorState, Offspring]:
        """Direct path: apply a batch of birth requests now."""
        k, rng = jax.random.split(state.rng)
        pop, offspring = reproduce(
            state.population,
            requests,
            state.tick,
            self.inheritance_config,
            self.population_config,
            k,
        )
        return state.replace(population=pop, rng=rng), offspring

    def advance_tick(self, state: CoordinatorState, ticks: int = 1) -> CoordinatorState:
        return state.replace(tick=state.tick + jnp.asarray(ticks, jnp.int32))

    # ------------------------------------------------------------------ checkpointing
    def static_config(self) -> dict:
        nm = self.inheritance_config.neural_mutation
        pc = self.population_config
        return {
            "regime": self.inheritance_config.regime,
            "mutate_traits": self.inheritance_config.mutate_traits,
            "trait_inheritance": self.inheritance_config.trait_inheritance,
            "neural_mutation": {
                "sigma": nm.sigma,
                "rate": nm.rate,
                "layer_scales": [list(x) for x in nm.layer_scales],
                "reseed_prob": nm.reseed_prob,
            },
            "population": {
                "num_slots": pc.num_slots,
                "max_lineages": pc.max_lineages,
                "max_families": pc.max_families,
                "family_mode": pc.family_mode,
                "family_threshold": repr(pc.family_threshold),
                "lineage_capacity": pc.lineage_capacity,
                "world_id": pc.world_id,
            },
            "trait_table": [
                {
                    "name": s.name,
                    "low": s.low,
                    "high": s.high,
                    "default": s.default,
                    "units": s.units,
                    "description": s.description,
                    "distribution": s.distribution,
                    "scale": s.scale,
                    "rate": s.rate,
                    "boundary": s.boundary,
                }
                for s in self.trait_table.specs
            ],
        }

    def save(self, path: str, state: CoordinatorState) -> None:
        path = os.path.abspath(path)
        checkpointer = ocp.StandardCheckpointer()
        checkpointer.save(os.path.join(path, STATE_DIR), state)
        checkpointer.wait_until_finished()
        with open(os.path.join(path, STATIC_FILE), "w") as fh:
            json.dump(self.static_config(), fh, indent=2, sort_keys=True)

    def restore(self, path: str, template: CoordinatorState) -> CoordinatorState:
        path = os.path.abspath(path)
        abstract = jax.tree_util.tree_map(ocp.utils.to_shape_dtype_struct, template)
        return ocp.StandardCheckpointer().restore(os.path.join(path, STATE_DIR), abstract)

    def restore_config(self, path: str) -> dict:
        with open(os.path.join(os.path.abspath(path), STATIC_FILE)) as fh:
            return json.load(fh)


def load_coordinator(path: str, init_fn) -> tuple[EvolutionCoordinator, dict]:
    """Rebuild a coordinator from the JSON written by ``EvolutionCoordinator.save``."""
    from learning.evolution.mutation import NeuralMutationConfig, TraitMutationConfig
    from learning.evolution.traits import TraitSpec, TraitTable

    with open(os.path.join(os.path.abspath(path), STATIC_FILE)) as fh:
        static = json.load(fh)
    pc = dict(static["population"])
    pc["family_threshold"] = float(pc["family_threshold"])
    nm = dict(static["neural_mutation"])
    nm["layer_scales"] = tuple((str(a), float(b)) for a, b in nm["layer_scales"])
    pop_cfg = PopulationConfig(**pc)
    table = TraitTable(tuple(TraitSpec(**s) for s in static["trait_table"]))
    trait_mutation = TraitMutationConfig.from_table(table)
    inh = InheritanceConfig(
        trait_mutation=trait_mutation,
        regime=static["regime"],
        neural_mutation=NeuralMutationConfig(**nm),
        init_fn=init_fn,
        mutate_traits=static["mutate_traits"],
        trait_inheritance=static["trait_inheritance"],
    )
    return EvolutionCoordinator(pop_cfg, inh, table), static
