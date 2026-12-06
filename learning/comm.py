"""Communication channel modes and ablations applied at the policy input.

Channel modes (``PPOConfig.comm_mode``, the Experiment-2 "arm"):
* ``learned``: unchanged; the channel carries whatever speakers emitted.
* ``random``: delivered messages are kept where they are (same NO_MESSAGE mask, so the
  listener's message rate equals the speakers' empirical emission rate) but every delivered
  symbol is drawn uniformly from the 16 symbols. The scrambled-channel control.
* ``silent``: the channel is absent in training and test: received symbols are all
  NO_MESSAGE, sender features are zeroed, and the emitted-symbol head is masked to SILENT
  only, so no symbol can be emitted and no emission cost can be paid.
* ``receive_only``: **SCAFFOLDING (INDUCTIVE BIAS)** — reception is untouched (so an
  oracle-written message reaches the listener) while the emitted-symbol head is masked to
  SILENT, so the speaker cannot say anything and pays no emission cost. It exists for the
  Experiment-2c scaffold phase only; no experiment arm uses it as its final channel.

Test-time ablations (``PPOConfig.comm_ablation``, unchanged semantics):
* ``none``: unchanged.
* ``zero``: every received symbol becomes NO_MESSAGE and sender features are zeroed, so the
  agent perceives an empty channel (as if nobody spoke).
* ``shuffle``: received-signal rows (symbols + sender features) are permuted across the slots
  of each world, preserving the marginal message distribution but breaking the
  sender/receiver/context contingency. Empty slots take part in the permutation.
* ``remove``: the communication encoder's output is gated to zero inside the network
  (``comm_gate = 0``), removing the channel including the learned "empty channel"
  embedding. Inputs are left untouched.

Nothing here assigns meaning to a symbol; modes only select which symbols reach the encoder.
"""

from __future__ import annotations

import math
from typing import Literal

import jax
import jax.numpy as jnp

from contracts import NO_MESSAGE, NUM_SYMBOLS, SILENT, ActionMask, Observation

ChannelMode = Literal["learned", "random", "silent", "receive_only"]


def apply_comm_ablation(obs: Observation, mode: str, key: jax.Array | None = None) -> Observation:
    """``obs`` has batch shape [..., A]; shuffling permutes along the slot axis."""
    if mode in ("none", "remove"):
        return obs
    if mode == "zero":
        return obs.replace(
            received_signals=jnp.full_like(obs.received_signals, NO_MESSAGE),
            received_signal_features=jnp.zeros_like(obs.received_signal_features),
        )
    if mode == "shuffle":
        sig, feat = obs.received_signals, obs.received_signal_features
        batch = sig.shape[:-1]
        nslots = batch[-1]
        nworlds = math.prod(batch[:-1])
        keys = jax.random.split(key, nworlds)
        perms = jax.vmap(lambda k: jax.random.permutation(k, nslots))(keys)
        perms = perms.reshape((*batch[:-1], nslots))
        sig = jnp.take_along_axis(sig, perms[..., None], axis=-2)
        feat = jnp.take_along_axis(feat, perms[..., None, None], axis=-3)
        return obs.replace(received_signals=sig, received_signal_features=feat)
    raise ValueError(f"unknown comm ablation {mode!r}")


def comm_gate(mode: str, channel: str = "learned") -> float:
    """Gate for the comm encoder output: 0 removes the channel inside the network."""
    return 0.0 if mode == "remove" or channel == "silent" else 1.0


def silent_emission_mask(mask: ActionMask) -> ActionMask:
    """Every slot may emit only SILENT (index 16 of the 17-token head)."""
    only_silent = jnp.zeros_like(mask.emitted_symbol).at[..., SILENT].set(True)
    return mask.replace(emitted_symbol=only_silent)


def scramble_received(obs: Observation, key: jax.Array) -> Observation:
    """Keep the NO_MESSAGE pattern, replace every delivered symbol by a uniform draw."""
    sig = obs.received_signals
    delivered = sig != NO_MESSAGE
    draw = jax.random.randint(key, sig.shape, 0, NUM_SYMBOLS, dtype=jnp.int32)
    return obs.replace(received_signals=jnp.where(delivered, draw, NO_MESSAGE))


def silent_channel(obs: Observation) -> Observation:
    """Remove the channel: nothing is heard and nothing can be said."""
    return obs.replace(
        received_signals=jnp.full_like(obs.received_signals, NO_MESSAGE),
        received_signal_features=jnp.zeros_like(obs.received_signal_features),
        action_mask=silent_emission_mask(obs.action_mask),
    )


def receive_only(obs: Observation) -> Observation:
    """Hear everything, say nothing (SCAFFOLDING (INDUCTIVE BIAS), Experiment 2c)."""
    return obs.replace(action_mask=silent_emission_mask(obs.action_mask))


def apply_channel(obs: Observation, mode: str, key: jax.Array | None = None) -> Observation:
    """Apply the arm's training/test channel mode to an observation batch."""
    if mode == "learned":
        return obs
    if mode == "receive_only":
        return receive_only(obs)
    if mode == "random":
        if key is None:
            raise ValueError("random channel mode needs a random key")
        return scramble_received(obs, key)
    if mode == "silent":
        return silent_channel(obs)
    raise ValueError(f"unknown channel mode {mode!r}")
