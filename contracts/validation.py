"""Host-side validation helpers for contract pytrees (call on concrete arrays, not in jit).

``action_is_valid`` is the exception: it is pure jnp and may be used inside jit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from contracts.config import DEFAULT_CONFIG, NO_MESSAGE, ContractConfig
from contracts.types import (
    ActionMask,
    AgentAction,
    Observation,
    StepInfo,
    action_spec,
    observation_spec,
    step_info_spec,
)


class ContractError(ValueError):
    """Raised when a pytree does not satisfy the contract."""


def _leaves_with_path(tree):
    return jax.tree_util.tree_flatten_with_path(tree)[0]


def _path_str(path) -> str:
    return "".join(str(p) for p in path).lstrip(".")


def _check_against_spec(tree, spec, kind: str, batch_shape) -> tuple[int, ...]:
    if type(tree) is not type(spec):
        raise ContractError(f"{kind}: expected {type(spec).__name__}, got {type(tree).__name__}")
    leaves = _leaves_with_path(tree)
    spec_leaves = _leaves_with_path(spec)
    if len(leaves) != len(spec_leaves):
        raise ContractError(f"{kind}: expected {len(spec_leaves)} leaves, got {len(leaves)}")
    inferred = None if batch_shape is None else tuple(batch_shape)
    for (path, x), (_, s) in zip(leaves, spec_leaves, strict=True):
        name = _path_str(path)
        x = np.asarray(x)
        if x.dtype != np.dtype(s.dtype):
            raise ContractError(f"{kind}.{name}: dtype {x.dtype}, expected {np.dtype(s.dtype)}")
        tail = tuple(s.shape)
        if x.ndim < len(tail) or (tail and tuple(x.shape[-len(tail) :]) != tail):
            raise ContractError(f"{kind}.{name}: shape {x.shape}, expected [..., *{tail}]")
        lead = tuple(x.shape[: x.ndim - len(tail)])
        if inferred is None:
            inferred = lead
        elif lead != inferred:
            raise ContractError(f"{kind}.{name}: batch shape {lead}, expected {inferred}")
    return inferred if inferred is not None else ()


def check_action_mask(mask: ActionMask, cfg: ContractConfig = DEFAULT_CONFIG) -> None:
    """Every row of every head must have at least one valid entry."""
    for name in ("action_type", "target_id", "direction", "parameter", "emitted_symbol"):
        m = np.asarray(getattr(mask, name))
        if m.dtype != np.bool_:
            raise ContractError(f"action_mask.{name}: dtype {m.dtype}, expected bool")
        if not np.all(m.any(axis=-1)):
            bad = np.argwhere(~m.any(axis=-1))[:5].tolist()
            raise ContractError(f"action_mask.{name}: rows with no valid entry at {bad}")


def check_observation(
    obs: Observation,
    cfg: ContractConfig = DEFAULT_CONFIG,
    batch_shape: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Validate shapes, dtypes, value ranges and mask guarantees. Returns the batch shape."""
    lead = _check_against_spec(obs, observation_spec(cfg), "Observation", batch_shape)
    sig = np.asarray(obs.received_signals)
    if sig.size and (sig.min() < 0 or sig.max() > NO_MESSAGE):
        raise ContractError("received_signals must be in [0, 16] (16 = NO_MESSAGE)")
    for name in (
        "spatial_grid",
        "biological_state",
        "inventory",
        "nearby_agents",
        "nearby_objects",
        "received_signal_features",
    ):
        x = np.asarray(getattr(obs, name))
        if not np.all(np.isfinite(x)):
            raise ContractError(f"Observation.{name}: non-finite values")
    for feats, mask, name in (
        (obs.nearby_agents, obs.nearby_agents_mask, "nearby_agents"),
        (obs.nearby_objects, obs.nearby_objects_mask, "nearby_objects"),
    ):
        f, m = np.asarray(feats), np.asarray(mask)
        if np.any(np.abs(f[~m]) > 0):
            raise ContractError(f"Observation.{name}: masked-out entries must be zero")
    rf = np.asarray(obs.received_signal_features)
    if np.any(np.abs(rf[sig == NO_MESSAGE]) > 0):
        raise ContractError("received_signal_features must be zero where signal is NO_MESSAGE")
    check_action_mask(obs.action_mask, cfg)
    return lead


def check_action(
    action: AgentAction,
    cfg: ContractConfig = DEFAULT_CONFIG,
    batch_shape: tuple[int, ...] | None = None,
    mask: ActionMask | None = None,
) -> tuple[int, ...]:
    """Validate dtypes, index ranges and (optionally) validity under ``mask``."""
    lead = _check_against_spec(action, action_spec(cfg), "AgentAction", batch_shape)
    for name, size in cfg.head_sizes().items():
        x = np.asarray(getattr(action, name))
        if x.size and (x.min() < 0 or x.max() >= size):
            raise ContractError(f"AgentAction.{name}: values outside [0, {size})")
    if mask is not None:
        ok = np.asarray(action_is_valid(action, mask))
        if not ok.all():
            raise ContractError(f"AgentAction: {int((~ok).sum())} actions invalid under mask")
    return lead


def check_step_info(info: StepInfo, batch_shape: tuple[int, ...] | None = None) -> tuple[int, ...]:
    lead = _check_against_spec(info, step_info_spec(), "StepInfo", batch_shape)
    alive, born = np.asarray(info.alive), np.asarray(info.born)
    aid = np.asarray(info.agent_id)
    if np.any(born & ~alive):
        raise ContractError("StepInfo: born implies alive")
    if np.any(alive & (aid < 0)) or np.any(~alive & (aid != -1)):
        raise ContractError("StepInfo: agent_id must be >= 0 for alive slots and -1 for empty")
    if np.any(np.asarray(info.terminated) & np.asarray(info.truncated)):
        raise ContractError("StepInfo: terminated and truncated are exclusive")
    return lead


def action_is_valid(action: AgentAction, mask: ActionMask) -> jax.Array:
    """jit-safe: bool [...] whether each factorized action is valid under the conditional mask."""

    def pick(m, idx):
        return jnp.take_along_axis(m, idx[..., None], axis=-1)[..., 0]

    at = action.action_type
    row = lambda m: jnp.take_along_axis(m, at[..., None, None], axis=-2)[..., 0, :]  # noqa: E731
    return (
        pick(mask.action_type, at)
        & pick(row(mask.target_id), action.target_id)
        & pick(row(mask.direction), action.direction)
        & pick(row(mask.parameter), action.parameter)
        & pick(mask.emitted_symbol, action.emitted_symbol)
    )
