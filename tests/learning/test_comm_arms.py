"""The six Experiment-2 arms are configuration, not forks, and each is enforced in code."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from learning_test_utils import action, jitted

import contracts as c
from contracts import SILENT
from learning.arms import ARM_NAMES, ARMS, env_config, get_arm, train_config
from learning.comm import apply_channel, scramble_received
from learning.ppo import freeze_symbol_grads
from mocks import make_env
from mocks.tasks import make_config


def test_six_arms_with_the_pre_registered_fields():
    assert len(ARM_NAMES) == 6
    assert set(ARM_NAMES) == {
        "no_comm", "random_messages", "learned_ff", "learned_recurrent",
        "oracle_messages", "frozen_symbol_head",
    }
    assert get_arm("no_comm").comm_mode == "silent"
    assert get_arm("random_messages").comm_mode == "random"
    assert not get_arm("learned_ff").recurrent and get_arm("learned_ff").comm_mode == "learned"
    assert get_arm("learned_recurrent").recurrent
    assert get_arm("oracle_messages").oracle_messages and get_arm("oracle_messages").privileged
    assert get_arm("frozen_symbol_head").freeze_symbol_head


def test_train_config_only_changes_the_arm_fields():
    base = train_config("learned_recurrent", num_worlds=4, num_slots=4, total_updates=3)
    ff = train_config("learned_ff", num_worlds=4, num_slots=4, total_updates=3)
    assert ff.agent.recurrent is False and base.agent.recurrent is True
    assert base.ppo.comm_mode == "learned" and ff.ppo.comm_mode == "learned"
    no_comm = train_config("no_comm", num_worlds=4, num_slots=4, total_updates=3)
    assert no_comm.ppo.comm_mode == "silent"
    frozen = train_config("frozen_symbol_head", num_worlds=4, num_slots=4, total_updates=3)
    assert frozen.ppo.freeze_symbol_head is True
    for cfg in (base, ff, no_comm, frozen):
        assert cfg.ppo.symbol_entropy_bonus is False  # no shaping of the symbol head
        assert cfg.ppo.num_worlds == 4 and cfg.ppo.total_updates == 3


def test_env_side_of_the_arms():
    cfg = make_config("information_sharing")
    assert env_config("no_comm", cfg).comm_enabled is False
    assert env_config("learned_recurrent", cfg).comm_enabled is True
    assert env_config("oracle_messages", cfg).oracle_messages is True
    assert env_config("learned_recurrent", cfg).oracle_messages is False


def test_random_messages_keep_the_delivery_rate_and_scramble_content():
    env = make_env("information_sharing", num_slots=4, initial_agents=4)
    state, obs, _ = jitted(env)[0](jax.random.key(0))
    delivered = np.asarray(obs.received_signals) != c.NO_MESSAGE
    key = jax.random.key(1)
    sig = np.asarray(jax.vmap(lambda k: scramble_received(obs, k).received_signals)(
        jax.random.split(key, 64)))
    assert np.all((sig != c.NO_MESSAGE) == delivered[None])  # same mask everywhere
    vals = sig[sig != c.NO_MESSAGE]
    if vals.size > 50:
        counts = np.bincount(vals, minlength=16)
        # a uniform draw over 16 symbols: every symbol appears, none dominates
        assert (counts > 0).sum() >= 10
        assert counts.max() < 0.4 * vals.size
    del state


def test_oracle_arm_delivers_the_true_patch_direction():
    env = make_env("information_sharing", num_slots=4, initial_agents=4, oracle_messages=True)
    state, obs, _ = jitted(env)[0](jax.random.key(3))
    sentinel = action(4, emitted_symbol=[SILENT] * 4)
    _, obs1, _ = jitted(env)[1](state, sentinel, jax.random.key(4))
    listeners = ~np.asarray(state.seer)
    from mocks.gridworld import oracle_symbol

    expected = np.asarray(oracle_symbol(state.pos, state.patch_center[None, :]))
    got = np.asarray(obs1.received_signals)[:, 0]
    np.testing.assert_array_equal(got[listeners], expected[listeners])


def test_frozen_symbol_head_receives_no_gradient():
    params = {
        "policy": {
            "spatial": {"kernel": jnp.ones((2, 2))},
            "emitted_symbol": {"kernel": jnp.ones((3, 17)), "bias": jnp.ones((17,))},
            "actor_torso": {"kernel": jnp.ones((3, 3))},
        }
    }
    grads = jax.tree.map(jnp.ones_like, params)
    frozen = freeze_symbol_grads(grads)
    assert np.all(np.asarray(frozen["policy"]["emitted_symbol"]["kernel"]) == 0)
    assert np.all(np.asarray(frozen["policy"]["emitted_symbol"]["bias"]) == 0)
    assert np.all(np.asarray(frozen["policy"]["actor_torso"]["kernel"]) == 1)
    # a frozen group under Adam leaves the parameters untouched
    tx = optax.adam(1e-2)
    opt = tx.init(frozen["policy"]["emitted_symbol"])
    upd, _ = tx.update(frozen["policy"]["emitted_symbol"], opt, params["policy"]["emitted_symbol"])
    new = optax.apply_updates(params["policy"]["emitted_symbol"], upd)
    np.testing.assert_array_equal(
        np.asarray(new["kernel"]), np.asarray(params["policy"]["emitted_symbol"]["kernel"])
    )


def test_silent_arm_leaves_the_channel_off_at_evaluation():
    cfg = train_config("no_comm", num_worlds=2, num_slots=4, total_updates=1)
    env = make_env("information_sharing", num_slots=4, initial_agents=4, comm_enabled=False)
    _, obs, _ = jitted(env)[0](jax.random.key(5))
    out = apply_channel(obs, cfg.ppo.comm_mode)
    assert np.all(np.asarray(out.received_signals) == c.NO_MESSAGE)
    assert np.all(np.asarray(out.received_signal_features) == 0)
    mask = np.asarray(out.action_mask.emitted_symbol)
    assert mask[..., SILENT].all() and not mask[..., :SILENT].any()
    assert ARMS["no_comm"].privileged is False
