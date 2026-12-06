"""One checkpoint tree for the hybrid loop: PPO training state + evolutionary state.

`learning.checkpoint` owns the PPO half and `learning.evolution.coordinator` the evolutionary half;
this module composes them into a single Orbax checkpoint so a hybrid run resumes as one unit
(params, optimizer state, recurrent memory, genomes, lineages, families, RNG, counters).

    from learning.evolution.compose import compose, save_all, load_all

    state = compose(training_state, coordinator_state)   # one pytree
    save_all("ckpt/hybrid", state)                       # Orbax + two JSON config sidecars
    restored = load_all("ckpt/hybrid", template_state)   # bit-identical on CPU

The PPO half is stored through `learning.checkpoint._state_dict` (the same item set the standalone
PPO checkpoint uses), so a hybrid checkpoint's PPO part stays readable by the PPO tooling and the
evolution part stays readable by `EvolutionCoordinator.restore`.
"""

from __future__ import annotations

import json
import os

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import struct

from learning.checkpoint import _state_dict
from learning.config import TrainConfig
from learning.evolution.coordinator import CoordinatorState, EvolutionCoordinator
from learning.types import TrainingState

TRAINING_DIR = "training"
EVOLUTION_DIR = "evolution"
TRAINING_CONFIG = "training_config.json"
EVOLUTION_CONFIG = "evolution_config.json"


@struct.dataclass
class HybridState:
    """Both halves of a hybrid run, plus a free subtree for anything else."""

    training: TrainingState
    evolution: CoordinatorState
    extra: dict = struct.field(default_factory=dict)


def compose(
    training: TrainingState, evolution: CoordinatorState, extra: dict | None = None
) -> HybridState:
    """Check that both halves describe the same worlds/slots, then join them."""
    cfg = training.config
    pop = evolution.population
    if cfg.ppo.num_slots != pop.alive.shape[-1]:
        raise ValueError(
            f"slot count mismatch: training {cfg.ppo.num_slots} vs evolution {pop.alive.shape[-1]}"
        )
    if cfg.ppo.num_worlds != pop.alive.shape[0]:
        raise ValueError(
            f"world count mismatch: training {cfg.ppo.num_worlds} vs evolution {pop.alive.shape[0]}"
        )
    return HybridState(training=training, evolution=evolution, extra=dict(extra or {}))


def _training_state_dict(state: TrainingState) -> dict:
    return _state_dict(state)


def save_all(path: str, state: HybridState) -> str:
    path = os.path.abspath(path)
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        ckptr.save(
            path,
            args=ocp.args.Composite(
                training=ocp.args.StandardSave(_training_state_dict(state.training)),
                evolution=ocp.args.StandardSave(state.evolution),
                extra=ocp.args.StandardSave(state.extra),
                training_config=ocp.args.JsonSave(state.training.config.to_dict()),
            ),
            force=True,
        )
    return path


def save_evolution_config(path: str, coordinator: EvolutionCoordinator) -> None:
    """Static evolutionary configuration beside the checkpoint (regime, mutation, families)."""
    with open(os.path.join(os.path.abspath(path), EVOLUTION_CONFIG), "w") as fh:
        json.dump(coordinator.static_config(), fh, indent=2, sort_keys=True)


def load_all(path: str, template: HybridState) -> HybridState:
    """Restore both halves; ``template`` supplies the abstract structure (and the configs).

    The template must carry the same ``extra`` subtree structure the saved state had.
    """
    path = os.path.abspath(path)
    training_target = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), _training_state_dict(template.training)
    )
    evolution_target = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), template.evolution
    )
    extra_target = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), template.extra)
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        out = ckptr.restore(
            path,
            args=ocp.args.Composite(
                training=ocp.args.StandardRestore(training_target),
                evolution=ocp.args.StandardRestore(evolution_target),
                extra=ocp.args.StandardRestore(extra_target),
            ),
        )
    return HybridState(
        training=TrainingState(config=template.training.config, **out["training"]),
        evolution=out["evolution"],
        extra=out["extra"],
    )


def load_training_config(path: str) -> TrainConfig:
    path = os.path.abspath(path)
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        cfg = ckptr.restore(path, args=ocp.args.Composite(training_config=ocp.args.JsonRestore()))[
            "training_config"
        ]
    return TrainConfig.from_dict(cfg)


def tree_allclose(a, b, atol: float = 0.0) -> bool:
    """Bit-identical (atol=0) comparison over every leaf, including nested structs."""
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        return False
    for x, y in zip(la, lb, strict=True):
        if np.asarray(x).shape != np.asarray(y).shape:
            return False
        if not np.allclose(np.asarray(x), np.asarray(y), atol=atol, rtol=0.0, equal_nan=True):
            return False
    return True


__all__ = [
    "HybridState",
    "compose",
    "load_all",
    "load_training_config",
    "save_all",
    "save_evolution_config",
    "tree_allclose",
]
