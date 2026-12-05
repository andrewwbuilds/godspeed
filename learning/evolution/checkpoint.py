"""Orbax checkpointing of the whole evolutionary state.

Array state (genomes, birth and learned params, recurrent state, identities,
lineage table and tracker, trait mutation config, pending births, RNG, tick)
goes through Orbax; static configuration (regime, neural mutation rules,
family mode) is written next to it as JSON. ``init_fn`` is code, not state: the
caller supplies it again on restore.
"""

from __future__ import annotations

import dataclasses
import json
import os

import jax
import orbax.checkpoint as ocp
from flax import struct

from learning.evolution.inheritance import InheritanceConfig
from learning.evolution.mutation import NeuralMutationConfig, TraitMutationConfig
from learning.evolution.population import PendingBirths, Population, PopulationConfig

STATIC_FILE = "evolution_static.json"


@struct.dataclass
class EvolutionState:
    population: Population
    trait_mutation: TraitMutationConfig
    pending: PendingBirths
    rng: jax.Array
    tick: jax.Array


def static_config_dict(
    inheritance_config: InheritanceConfig, population_config: PopulationConfig
) -> dict:
    nm = dataclasses.asdict(inheritance_config.neural_mutation)
    nm["layer_scales"] = [list(x) for x in nm["layer_scales"]]
    pc = dataclasses.asdict(population_config)
    pc["family_threshold"] = repr(pc["family_threshold"])
    return {
        "regime": inheritance_config.regime,
        "neural_mutation": nm,
        "mutate_traits": inheritance_config.mutate_traits,
        "trait_inheritance": inheritance_config.trait_inheritance,
        "crossover": inheritance_config.crossover,
        "population": pc,
    }


def configs_from_static(
    static: dict, trait_mutation: TraitMutationConfig, init_fn
) -> tuple[InheritanceConfig, PopulationConfig]:
    nm = dict(static["neural_mutation"])
    nm["layer_scales"] = tuple((str(a), float(b)) for a, b in nm["layer_scales"])
    pc = dict(static["population"])
    pc["family_threshold"] = float(pc["family_threshold"])
    inh = InheritanceConfig(
        trait_mutation=trait_mutation,
        regime=static["regime"],
        neural_mutation=NeuralMutationConfig(**nm),
        init_fn=init_fn,
        mutate_traits=static["mutate_traits"],
        trait_inheritance=static["trait_inheritance"],
        crossover=static["crossover"],
    )
    return inh, PopulationConfig(**pc)


def save_evolution_state(path: str, state: EvolutionState, static: dict | None = None) -> None:
    path = os.path.abspath(path)
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(os.path.join(path, "state"), state)
    ckptr.wait_until_finished()
    if static is not None:
        with open(os.path.join(path, STATIC_FILE), "w") as fh:
            json.dump(static, fh, indent=2, sort_keys=True)


def restore_evolution_state(
    path: str, template: EvolutionState
) -> tuple[EvolutionState, dict | None]:
    path = os.path.abspath(path)
    abstract = jax.tree_util.tree_map(ocp.utils.to_shape_dtype_struct, template)
    state = ocp.StandardCheckpointer().restore(os.path.join(path, "state"), abstract)
    static_path = os.path.join(path, STATIC_FILE)
    static = None
    if os.path.exists(static_path):
        with open(static_path) as fh:
            static = json.load(fh)
    return state, static
