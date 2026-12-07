"""Test-time causal interventions on the communication channel (Experiment 2).

Each intervention takes the observation a listener would have received and returns the
observation it actually gets. They are deterministic under a seed: the shuffle draws from
``jax.random.fold_in(seed, tick)`` and the substitution table is measured from the run's own
evaluation data with a fixed, documented rule.

====================  ======================================================================
intervention          operation
====================  ======================================================================
``removal``           every delivered symbol becomes NO_MESSAGE, sender features zeroed
``shuffle``           delivered rows are permuted across the slots of the world each tick,
                      which keeps the symbol marginal and destroys who-said-what
``substitution``      every symbol is replaced by the symbol speakers use most for the
                      opposite patch direction (a fixed relabeling)
``delay``             the tick-``t`` delivery is replaced by the delivery of ``t - k``
``fresh_speaker``     **MISMATCH TEST (Experiment 2c)** every symbol an agent would have
                      emitted is replaced by an independent uniform draw from the 16 symbols,
                      i.e. the listener keeps its trained policy but the speaker it hears is an
                      untrained one. A protocol that only exists because the listener ignores
                      messages does not degrade; a real one does.
====================  ======================================================================

The metrics these interventions feed are described in docs/learning/communication.md.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from contracts import NO_MESSAGE, NUM_SYMBOLS, SILENT, Observation
from learning.comm import apply_comm_ablation

InterventionKind = Literal[
    "none", "removal", "shuffle", "substitution", "delay", "fresh_speaker"
]

MAX_DELAY = 8


@dataclasses.dataclass(frozen=True)
class ChannelIntervention:
    kind: InterventionKind = "none"
    delay: int = 0
    table: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.kind == "delay" and not 1 <= self.delay <= MAX_DELAY:
            raise ValueError(f"delay must be in 1..{MAX_DELAY}, got {self.delay}")
        if self.table is not None and len(self.table) != NUM_SYMBOLS + 1:
            raise ValueError("substitution table has one entry per token (16 + SILENT)")


NONE = ChannelIntervention()


@struct.dataclass
class DelayBuffer:
    """The last ``k`` delivered message rows, oldest first."""

    messages: jax.Array  # i32 [k, W, A, M]
    features: jax.Array  # f32 [k, W, A, M, Fs]

    @classmethod
    def zeros(cls, k: int, obs: Observation) -> DelayBuffer:
        shape = obs.received_signals.shape
        return cls(
            jnp.full((k, *shape), NO_MESSAGE, jnp.int32),
            jnp.zeros((k, *shape, obs.received_signal_features.shape[-1]), jnp.float32),
        )


def apply_intervention(
    obs: Observation,
    intervention: ChannelIntervention,
    key: jax.Array,
    tick: int | jax.Array,
    buffer: DelayBuffer | None = None,
) -> tuple[Observation, DelayBuffer | None]:
    """Apply one intervention to one tick's received messages.

    ``key`` is the run's intervention seed; the shuffle uses ``fold_in(key, tick)`` so the same
    seed and tick always produce the same permutation.
    """
    kind = intervention.kind
    if kind == "none":
        return obs, buffer
    if kind == "removal":
        return apply_comm_ablation(obs, "zero"), buffer
    if kind == "shuffle":
        return apply_comm_ablation(obs, "shuffle", jax.random.fold_in(key, tick)), buffer
    if kind == "substitution":
        if intervention.table is None:
            raise ValueError("substitution needs a measured table")
        table = jnp.asarray(np.asarray(intervention.table, np.int32))
        sig = obs.received_signals
        mapped = table[jnp.clip(sig, 0, NUM_SYMBOLS)]
        mapped = jnp.where(sig == NO_MESSAGE, NO_MESSAGE, mapped)
        return obs.replace(received_signals=mapped), buffer
    if kind == "fresh_speaker":
        # The speaker side of this intervention is applied where actions are sampled
        # (learning.comm_eval); reception is untouched.
        return obs, buffer
    if kind == "delay":
        if buffer is None:
            raise ValueError("delay needs a DelayBuffer")
        out = obs.replace(
            received_signals=buffer.messages[0],
            received_signal_features=buffer.features[0],
        )
        new = DelayBuffer(
            messages=jnp.concatenate([buffer.messages[1:], obs.received_signals[None]], axis=0),
            features=jnp.concatenate(
                [buffer.features[1:], obs.received_signal_features[None]], axis=0
            ),
        )
        return out, new
    raise ValueError(f"unknown intervention {kind!r}")


def measure_substitution_table(
    symbols: np.ndarray, directions: np.ndarray
) -> tuple[int, ...]:
    """Symbol -> symbol spoken most for the opposite patch direction.

    ``symbols`` are delivered message values (16 = SILENT, 17 = NO_MESSAGE excluded by the
    caller), ``directions`` the speaker's discrete direction to the patch (0..7 compass,
    8 = on the patch). A symbol never used for a known direction maps to itself, and SILENT
    maps to SILENT: a listener that hears nothing cannot be redirected by silence.
    """
    symbols = np.asarray(symbols, np.int64)
    directions = np.asarray(directions, np.int64)
    keep = (symbols >= 0) & (symbols < SILENT) & (directions >= 0) & (directions <= 8)
    symbols, directions = symbols[keep], directions[keep]
    table = list(range(NUM_SYMBOLS + 1))
    if symbols.size == 0:
        return tuple(table)
    counts = np.zeros((NUM_SYMBOLS, 9), np.int64)
    np.add.at(counts, (symbols, directions), 1)
    modal = counts.argmax(axis=1)
    used = counts.sum(axis=1) > 0
    for s in range(NUM_SYMBOLS):
        if not used[s]:
            continue
        target = (int(modal[s]) + 4) % 8
        candidates = [t for t in range(NUM_SYMBOLS) if used[t] and modal[t] == target and t != s]
        if candidates:
            table[s] = max(candidates, key=lambda t: (counts[t, target], -t))
    return tuple(table)


def oracle_direction(pos: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Compass direction (0..7 = N..NW, 8 = on the patch) from positions to centres.

    Matches ``mocks.gridworld.oracle_symbol`` so recorded directions mean the same thing in
    the oracle arm and in the substitution table.
    """
    d = np.asarray(center, np.float64) - np.asarray(pos, np.float64)
    ang = np.arctan2(d[..., 1], -d[..., 0])
    idx = np.rint(ang / (np.pi / 4)).astype(np.int64) % 8
    here = np.all(d == 0, axis=-1)
    return np.where(here, 8, idx).astype(np.int64)


__all__ = [
    "MAX_DELAY",
    "NONE",
    "ChannelIntervention",
    "DelayBuffer",
    "apply_intervention",
    "measure_substitution_table",
    "oracle_direction",
]
