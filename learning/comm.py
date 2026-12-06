"""Communication-channel ablations applied at the policy input.

* ``none``: unchanged.
* ``zero``: every received symbol becomes NO_MESSAGE and sender features are zeroed, so the
  agent perceives an empty channel (as if nobody spoke).
* ``shuffle``: received-signal rows (symbols + sender features) are permuted across the slots
  of each world, preserving the marginal message distribution but breaking the
  sender/receiver/context contingency. Empty slots take part in the permutation.
* ``remove``: the communication encoder's output is gated to zero inside the network
  (``comm_gate = 0``), removing the channel including the learned "empty channel"
  embedding. Inputs are left untouched.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from contracts import NO_MESSAGE, Observation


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


def comm_gate(mode: str) -> float:
    return 0.0 if mode == "remove" else 1.0
