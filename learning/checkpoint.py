"""Orbax checkpointing of the full learning state.

A checkpoint directory holds two items: ``state`` (params, optimizer state, recurrent
memory, policy assignments, agent identities, counters, RNG key) and ``config``
(TrainConfig as JSON). Restoring rebuilds the abstract state from the stored config,
so the restored pytree has exactly the structure and dtypes of a fresh one.
"""

from __future__ import annotations

import os

import jax
import orbax.checkpoint as ocp

from learning.config import TrainConfig
from learning.types import TrainingState


def _state_dict(state: TrainingState) -> dict:
    return {
        "params": state.params,
        "opt_state": state.opt_state,
        "memory": state.memory,
        "policy_id": state.policy_id,
        "agent_id": state.agent_id,
        "update_step": state.update_step,
        "env_steps": state.env_steps,
        "agent_steps": state.agent_steps,
        "nan_skips": state.nan_skips,
        "rng": state.rng,
    }


def save(state: TrainingState, directory: str) -> str:
    directory = os.path.abspath(directory)
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        ckptr.save(
            directory,
            args=ocp.args.Composite(
                state=ocp.args.StandardSave(_state_dict(state)),
                config=ocp.args.JsonSave(state.config.to_dict()),
            ),
            force=True,
        )
    return directory


def restore(directory: str) -> TrainingState:
    from learning.api import initialize_policy

    directory = os.path.abspath(directory)
    with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as ckptr:
        cfg_dict = ckptr.restore(directory, args=ocp.args.Composite(config=ocp.args.JsonRestore()))[
            "config"
        ]
        cfg = TrainConfig.from_dict(cfg_dict)
        abstract = jax.eval_shape(lambda: initialize_policy(cfg, jax.random.PRNGKey(0)))
        target = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), _state_dict(abstract)
        )
        restored = ckptr.restore(
            directory, args=ocp.args.Composite(state=ocp.args.StandardRestore(target))
        )["state"]
    return TrainingState(config=cfg, **restored)
