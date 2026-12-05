"""Typed JAX pytrees for the learning-side contract (schema 0.1.0).

PROPOSAL from Engineer 2, awaiting review by Engineers 1 and 3.

Every field is a JAX array. Batch axes lead: ``[W worlds, A slots, ...]`` (any number of
leading batch axes is allowed; the trailing axes are fixed by :class:`ContractConfig`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from contracts.config import DEFAULT_CONFIG, DIRECTION_NONE, NO_MESSAGE, SILENT, ContractConfig


@struct.dataclass
class ActionMask:
    """Per-head validity. True = valid.

    ``action_type`` is unconditional. ``target_id``, ``direction`` and ``parameter`` are
    conditional on the sampled action type: row ``k`` is the mask to use when
    ``action_type == k``. ``emitted_symbol`` is unconditional (an agent may speak while acting).
    Every row has at least one True entry.
    """

    action_type: jax.Array  # bool [..., NUM_ACTION_TYPES]
    target_id: jax.Array  # bool [..., NUM_ACTION_TYPES, Ka + Ko + 1]
    direction: jax.Array  # bool [..., NUM_ACTION_TYPES, 9]
    parameter: jax.Array  # bool [..., NUM_ACTION_TYPES, P]
    emitted_symbol: jax.Array  # bool [..., 17]


@struct.dataclass
class Observation:
    """What one agent slot perceives at one tick. Contains no agent_id and no lineage id."""

    spatial_grid: jax.Array  # f32 [..., G, G, C]
    biological_state: jax.Array  # f32 [..., B]
    inventory: jax.Array  # f32 [..., I]
    nearby_agents: jax.Array  # f32 [..., Ka, Fa]
    nearby_agents_mask: jax.Array  # bool [..., Ka]
    nearby_objects: jax.Array  # f32 [..., Ko, Fo]
    nearby_objects_mask: jax.Array  # bool [..., Ko]
    received_signals: jax.Array  # i32 [..., M], 0..15 or NO_MESSAGE=16
    received_signal_features: jax.Array  # f32 [..., M, Fs]
    action_mask: ActionMask


@struct.dataclass
class AgentAction:
    """One factorized action per agent slot. All heads int32 [...]."""

    action_type: jax.Array
    target_id: jax.Array
    direction: jax.Array
    parameter: jax.Array
    emitted_symbol: jax.Array


@struct.dataclass
class StepInfo:
    """Per-slot primitive quantities returned with every observation.

    Occupant fields describe the agent occupying the slot in the observation returned with
    this info (obs_{t+1}): ``alive``, ``agent_id``, ``born``, ``energy``, ``age``.

    Transition fields describe the transition obs_t -> obs_{t+1} of the agent that acted at t
    in this slot (the previous occupant if ``born`` is also set): ``terminated``,
    ``truncated``, ``energy_delta``, ``food_consumed``.

    The simulation emits no reward. Rewards are computed by learning-side code from these
    primitives so reward variants are swappable.
    """

    alive: jax.Array  # bool [...]
    agent_id: jax.Array  # i32 [...], unique within a world forever, -1 for empty slots
    born: jax.Array  # bool [...]
    energy: jax.Array  # f32 [...], occupant energy, 0 for empty slots
    age: jax.Array  # i32 [...], ticks since birth of the occupant, 0 for empty slots
    terminated: jax.Array  # bool [...], previous occupant died during this transition
    truncated: jax.Array  # bool [...], time limit hit while previous occupant was alive
    energy_delta: jax.Array  # f32 [...], energy change of the acting agent over the transition
    food_consumed: jax.Array  # f32 [...], resource units eaten by the acting agent this tick


def _full(batch_shape, tail, dtype, value):
    return jnp.full(tuple(batch_shape) + tuple(tail), value, dtype=dtype)


def sentinel_action_mask(
    batch_shape: tuple[int, ...] = (), cfg: ContractConfig = DEFAULT_CONFIG
) -> ActionMask:
    """Mask where only the guaranteed defaults are valid (NOOP / NO_TARGET / NONE / 0 / SILENT).

    This is the mask of an empty (dead) slot.
    """
    a = cfg.num_action_types
    at = _full(batch_shape, (a,), bool, False).at[..., 0].set(True)
    tg = _full(batch_shape, (a, cfg.num_targets), bool, False).at[..., cfg.no_target].set(True)
    dr = _full(batch_shape, (a, cfg.num_directions), bool, False).at[..., DIRECTION_NONE].set(True)
    pr = _full(batch_shape, (a, cfg.num_parameters), bool, False).at[..., 0].set(True)
    sy = _full(batch_shape, (cfg.num_emitted_symbols,), bool, False).at[..., SILENT].set(True)
    return ActionMask(action_type=at, target_id=tg, direction=dr, parameter=pr, emitted_symbol=sy)


def zeros_observation(
    batch_shape: tuple[int, ...] = (), cfg: ContractConfig = DEFAULT_CONFIG
) -> Observation:
    """A valid all-empty observation (the observation of an empty slot)."""
    g, c = cfg.grid_size, cfg.grid_channels
    return Observation(
        spatial_grid=_full(batch_shape, (g, g, c), jnp.float32, 0.0),
        biological_state=_full(batch_shape, (cfg.bio_dim,), jnp.float32, 0.0),
        inventory=_full(batch_shape, (cfg.inventory_dim,), jnp.float32, 0.0),
        nearby_agents=_full(
            batch_shape, (cfg.max_nearby_agents, cfg.agent_feature_dim), jnp.float32, 0.0
        ),
        nearby_agents_mask=_full(batch_shape, (cfg.max_nearby_agents,), bool, False),
        nearby_objects=_full(
            batch_shape, (cfg.max_nearby_objects, cfg.object_feature_dim), jnp.float32, 0.0
        ),
        nearby_objects_mask=_full(batch_shape, (cfg.max_nearby_objects,), bool, False),
        received_signals=_full(batch_shape, (cfg.max_received_signals,), jnp.int32, NO_MESSAGE),
        received_signal_features=_full(
            batch_shape, (cfg.max_received_signals, cfg.signal_feature_dim), jnp.float32, 0.0
        ),
        action_mask=sentinel_action_mask(batch_shape, cfg),
    )


def noop_action(
    batch_shape: tuple[int, ...] = (), cfg: ContractConfig = DEFAULT_CONFIG
) -> AgentAction:
    """The always-valid default action (NOOP, NO_TARGET, NONE, 0, SILENT)."""
    return AgentAction(
        action_type=_full(batch_shape, (), jnp.int32, 0),
        target_id=_full(batch_shape, (), jnp.int32, cfg.no_target),
        direction=_full(batch_shape, (), jnp.int32, DIRECTION_NONE),
        parameter=_full(batch_shape, (), jnp.int32, 0),
        emitted_symbol=_full(batch_shape, (), jnp.int32, SILENT),
    )


def empty_step_info(batch_shape: tuple[int, ...] = ()) -> StepInfo:
    b = tuple(batch_shape)
    return StepInfo(
        alive=jnp.zeros(b, bool),
        agent_id=jnp.full(b, -1, jnp.int32),
        born=jnp.zeros(b, bool),
        energy=jnp.zeros(b, jnp.float32),
        age=jnp.zeros(b, jnp.int32),
        terminated=jnp.zeros(b, bool),
        truncated=jnp.zeros(b, bool),
        energy_delta=jnp.zeros(b, jnp.float32),
        food_consumed=jnp.zeros(b, jnp.float32),
    )


def observation_spec(cfg: ContractConfig = DEFAULT_CONFIG) -> Observation:
    """Unbatched ``jax.ShapeDtypeStruct`` pytree describing one slot's Observation."""
    return jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), zeros_observation((), cfg)
    )


def action_spec(cfg: ContractConfig = DEFAULT_CONFIG) -> AgentAction:
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), noop_action((), cfg))


def step_info_spec() -> StepInfo:
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), empty_step_info(()))
