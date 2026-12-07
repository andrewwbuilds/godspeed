"""Experiment 2c: the scaffolding cell, its labels, and the fresh-speaker mismatch test."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from learning_test_utils import action, jitted

import contracts as c
from learning.comm import apply_channel
from learning.comm_eval import EpisodeProtocol, make_episode_fn
from learning.config import CELLS, SCAFFOLD_LABEL
from learning.interventions import ChannelIntervention
from learning.rewards import RewardConfig
from learning.train import make_train
from mocks import make_env
from mocks.tasks import make_config


def test_scaffold_is_declared_and_labeled():
    assert CELLS == ("none", "scaffold")
    assert "INDUCTIVE BIAS" in SCAFFOLD_LABEL


def test_receive_only_keeps_reception_and_silences_the_speaker():
    """The scaffold must hear the oracle and say nothing."""
    env = make_env("information_sharing_survival_inherit")
    _state, obs, _info = jitted(env)[0](jax.random.key(0))
    out = apply_channel(obs, "receive_only")
    assert np.array_equal(np.asarray(out.received_signals), np.asarray(obs.received_signals))
    assert np.array_equal(np.asarray(out.received_signal_features),
                          np.asarray(obs.received_signal_features))
    mask = np.asarray(out.action_mask.emitted_symbol)
    assert mask.shape[-1] == c.NUM_SYMBOLS + 1
    assert mask[..., c.SILENT].all()
    assert mask.sum(axis=-1).max() == 1  # nothing but SILENT is available


def test_scaffold_env_writes_the_oracle_into_the_listener():
    from experiments.exp2_comm import make_env_for, scaffold_env_for

    plain = make_env_for("learned_recurrent", "information_sharing_survival_inherit")
    scaffold = scaffold_env_for("information_sharing_survival_inherit")
    assert not plain.cfg.oracle_messages
    assert scaffold.cfg.oracle_messages and scaffold.cfg.comm_enabled
    base = make_config("information_sharing_survival_inherit")
    assert (scaffold.cfg.height, scaffold.cfg.width) == (base.height, base.width)


def test_scaffold_config_freezes_the_symbol_head_and_silences_emission():
    from experiments.exp2_comm import make_env_for, scaffold_config
    from learning.arms import train_config

    env = make_env_for("learned_recurrent", "information_sharing_survival_inherit")
    cfg = train_config("learned_recurrent", num_worlds=1, num_slots=env.cfg.num_slots,
                       reward=RewardConfig())
    frozen = scaffold_config(cfg)
    assert frozen.ppo.comm_mode == "receive_only"
    assert frozen.ppo.freeze_symbol_head
    assert cfg.ppo.comm_mode == "learned" and not cfg.ppo.freeze_symbol_head


def test_training_can_be_continued_from_a_state():
    """Phase 2 must start from phase 1's parameters, not from a fresh init."""
    env = make_env("information_sharing_survival_inherit")
    from learning.arms import train_config

    cfg = train_config("no_comm", num_worlds=1, num_slots=env.cfg.num_slots, rollout_len=4,
                       seq_len=4, total_updates=1)
    first, _, _ = make_train(cfg, env, 1)(jax.random.key(0))
    same, _, _ = make_train(cfg, env, 1, init_state=first)(jax.random.key(1))
    other, _, _ = make_train(cfg, env, 1)(jax.random.key(1))
    a = np.asarray(jax.tree.leaves(first.params)[0])
    b = np.asarray(jax.tree.leaves(same.params)[0])
    d = np.asarray(jax.tree.leaves(other.params)[0])
    # one update from the same state is nearer to it than a fresh init's update
    assert a.shape == b.shape == d.shape
    assert np.abs(b - a).max() < np.abs(d - a).max()


def test_concat_metrics_joins_phases_in_order():
    from experiments.exp2_comm import concat_metrics

    joined = concat_metrics({"loss": jnp.array([1.0, 2.0])}, {"loss": jnp.array([3.0])})
    assert np.allclose(joined["loss"], [1.0, 2.0, 3.0])


def test_run_ids_distinguish_the_scaffold_cell():
    from experiments.exp2_comm import run_id_for

    assert run_id_for("learned_recurrent", 7300, "independent", "none") == "learned_recurrent-s7300"
    assert run_id_for("learned_recurrent", 7300, "independent", "scaffold") == (
        "learned_recurrent-scaffold-s7300")


def test_fresh_speaker_replaces_what_the_speaker_says():
    """MISMATCH TEST: the listener policy is untouched, the messages become uninformative."""
    from learning.arms import train_config

    env = make_env("information_sharing_survival_inherit")
    cfg = train_config("learned_recurrent", num_worlds=1, num_slots=env.cfg.num_slots,
                       reward=RewardConfig())
    protocol = EpisodeProtocol(episodes=2, horizon=8)
    from learning.api import initialize_policy

    state = initialize_policy(cfg, jax.random.key(0))
    zeros = jnp.zeros(17, jnp.int32)
    intact = make_episode_fn(env, cfg, protocol.horizon, ChannelIntervention("none"))
    mismatch = make_episode_fn(env, cfg, protocol.horizon,
                               ChannelIntervention("fresh_speaker"))
    a = intact(jax.random.key(1), jax.random.key(2), state.params, zeros)
    b = mismatch(jax.random.key(1), jax.random.key(2), state.params, zeros)
    # tick 0 is the same state in both runs, so it isolates the message replacement
    ea = np.asarray(a["emitted"][0])
    eb = np.asarray(b["emitted"][0])
    assert ea.shape == eb.shape
    assert not np.array_equal(ea, eb), "the fresh speaker must change the messages"
    # SILENT stays SILENT: only would-be emissions are replaced
    np.testing.assert_array_equal(eb[ea == c.SILENT], c.SILENT)


def test_fresh_speaker_needs_no_delay_buffer_and_is_a_known_kind():
    from learning.interventions import apply_intervention

    env = make_env("information_sharing_survival_inherit")
    _state, obs, _info = jitted(env)[0](jax.random.key(0))
    spec = ChannelIntervention("fresh_speaker")
    out, buf = apply_intervention(obs, spec, jax.random.key(3), 0, None)
    assert buf is None
    np.testing.assert_array_equal(np.asarray(out.received_signals),
                                 np.asarray(obs.received_signals))


def test_silent_arm_is_unchanged_by_the_new_mode():
    """``silent`` must still zero reception; the scaffold mode must not be used by any arm."""
    from learning.arms import ARM_NAMES, ARMS

    assert all(ARMS[a].comm_mode != "receive_only" for a in ARM_NAMES)
    env = make_env("information_sharing_survival_inherit")
    _state, obs, _info = jitted(env)[0](jax.random.key(0))
    silent = apply_channel(obs, "silent")
    assert np.all(np.asarray(silent.received_signals) == c.NO_MESSAGE)


def test_episode_actions_still_round_trip_under_the_plain_cell():
    env = make_env("information_sharing_survival_inherit")
    a = action(env.cfg.num_slots)
    _state, _obs, info = jitted(env)[1](env.reset(jax.random.key(0))[0], a, jax.random.key(1))
    assert info.alive.shape == (env.cfg.num_slots,)


@pytest.mark.parametrize("cell", CELLS)
def test_episode_stats_rows_carry_the_cell_label(cell):
    from experiments.exp2_comm import episode_stats_rows
    from learning.comm_analysis import EpisodeStats

    stats = [EpisodeStats.empty()]
    row = episode_stats_rows(stats, "r", "a", "independent", cell)[0]
    assert row["cell"] == cell and row["reward_structure"] == "independent"
