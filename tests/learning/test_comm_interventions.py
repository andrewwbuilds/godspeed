"""Test-time interventions: semantics, determinism under a seed, and the measured table."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import contracts as c
from learning.interventions import (
    ChannelIntervention,
    DelayBuffer,
    apply_intervention,
    measure_substitution_table,
    oracle_direction,
)


def _obs(n=4, m=8):
    obs = c.zeros_observation((n,), c.DEFAULT_CONFIG)
    sig = jnp.full((n, m), c.NO_MESSAGE, jnp.int32).at[:, 0].set(3).at[:, 1].set(7)
    sig = sig + jnp.arange(n, dtype=jnp.int32)[:, None] * 0  # distinct rows via features only
    feat = jnp.ones((n, m, c.DEFAULT_CONFIG.signal_feature_dim), jnp.float32)
    feat = feat * jnp.arange(1, n + 1, dtype=jnp.float32)[:, None, None]
    return obs.replace(received_signals=sig, received_signal_features=feat)


def test_removal_zeroes_every_received_signal():
    obs = _obs()
    out, _ = apply_intervention(obs, ChannelIntervention("removal"), jax.random.key(0), 0)
    assert np.all(np.asarray(out.received_signals) == c.NO_MESSAGE)
    assert np.all(np.asarray(out.received_signal_features) == 0)


def test_shuffle_is_seeded_and_preserves_the_marginal():
    base = _obs(n=12)
    obs = base.replace(received_signals=base.received_signals.at[:, 2].set(jnp.arange(12)))
    spec = ChannelIntervention("shuffle")
    a, _ = apply_intervention(obs, spec, jax.random.key(1), 5)
    b, _ = apply_intervention(obs, spec, jax.random.key(1), 5)
    np.testing.assert_array_equal(np.asarray(a.received_signals), np.asarray(b.received_signals))
    c2, _ = apply_intervention(obs, spec, jax.random.key(2), 5)
    assert not np.array_equal(np.asarray(a.received_signals), np.asarray(c2.received_signals))
    # rows are permuted, not resampled
    perm_sorted = np.sort(np.asarray(a.received_signals), axis=0)
    orig_sorted = np.sort(np.asarray(obs.received_signals), axis=0)
    np.testing.assert_array_equal(perm_sorted, orig_sorted)


def test_substitution_applies_a_fixed_relabelling():
    table = tuple(list(range(16))[::-1] + [16])
    spec = ChannelIntervention("substitution", table=table)
    obs = _obs()
    out, _ = apply_intervention(obs, spec, jax.random.key(0), 0)
    got = np.asarray(out.received_signals)
    assert got[0, 0] == table[3] and got[0, 1] == table[7]
    assert out.received_signals[..., 2:].tolist() == obs.received_signals[..., 2:].tolist()
    again, _ = apply_intervention(obs, spec, jax.random.key(9), 3)
    np.testing.assert_array_equal(np.asarray(again.received_signals), got)


def test_delay_delivers_k_ticks_late():
    obs = _obs()
    k = 2
    spec = ChannelIntervention("delay", delay=k)
    buf = DelayBuffer.zeros(k, obs)
    current = obs
    delivered = []
    for tick in range(5):
        out, buf = apply_intervention(current, spec, jax.random.key(0), tick, buf)
        delivered.append(np.asarray(out.received_signals))
        current = current.replace(
            received_signals=jnp.full_like(current.received_signals, tick % 16)
        )
    # the first k deliveries are empty (the buffer starts empty)
    assert np.all(delivered[0] == c.NO_MESSAGE) and np.all(delivered[1] == c.NO_MESSAGE)
    # delivery at tick t is the row that arrived at t - k
    np.testing.assert_array_equal(delivered[2], np.asarray(obs.received_signals))
    np.testing.assert_array_equal(delivered[3], np.zeros_like(delivered[3]))


def test_substitution_table_uses_the_opposite_direction_symbol():
    # symbol 3 is the only one used for direction 0, symbol 7 for direction 4 (opposite)
    symbols = np.array([3] * 10 + [7] * 10, np.int64)
    directions = np.array([0] * 10 + [4] * 10, np.int64)
    table = measure_substitution_table(symbols, directions)
    assert table[3] == 7
    assert table[7] == 3
    assert table[c.SILENT] == c.SILENT
    assert all(0 <= t <= 16 for t in table)


def test_substitution_table_is_identity_without_data():
    table = measure_substitution_table(np.array([], np.int64), np.array([], np.int64))
    assert table == tuple(range(17))


def test_oracle_direction_matches_the_environment_encoding():
    from mocks.gridworld import oracle_symbol

    pos = np.array([[5, 5], [5, 9], [2, 5], [5, 5]], np.int64)
    centre = np.array([5, 5], np.int64)
    expected = np.asarray(oracle_symbol(jnp.asarray(pos), jnp.asarray(centre)))
    np.testing.assert_array_equal(oracle_direction(pos, centre), expected)


def test_bad_intervention_arguments_are_rejected():
    with pytest.raises(ValueError):
        ChannelIntervention("delay", delay=0)
    with pytest.raises(ValueError):
        ChannelIntervention("substitution", table=(1, 2, 3))
    obs = _obs()
    with pytest.raises(ValueError):
        apply_intervention(obs, ChannelIntervention("delay", delay=1), jax.random.key(0), 0)
    with pytest.raises(ValueError):
        apply_intervention(obs, ChannelIntervention("nonsense"), jax.random.key(0), 0)
