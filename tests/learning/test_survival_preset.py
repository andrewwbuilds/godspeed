"""The M5 survival preset (AND-25): the patch pays, listeners stay blind, speech is unpaid."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from learning_test_utils import action, jitted

import contracts as c
from mocks import make_env
from mocks.config import MockEnvConfig
from mocks.tasks import make_config


def test_patch_feed_pays_only_on_the_patch():
    env = make_env("information_sharing_survival")
    state, obs, _ = jitted(env)[0](jax.random.key(0))
    centre = np.asarray(state.patch_center)
    pos = np.asarray(state.pos)
    # put one listener on the patch cell and one two cells away
    listener = np.flatnonzero(~np.asarray(state.seer))
    new_pos = pos.copy()
    new_pos[listener[0]] = centre
    new_pos[listener[1]] = np.array([0, 0])
    state, obs = jitted(env)[2](state.replace(pos=jnp.asarray(new_pos)))
    quiet = action(4, emitted_symbol=[c.SILENT] * 4)
    _, _, info = jitted(env)[1](state, quiet, jax.random.key(1))
    delta = np.asarray(info.energy_delta)
    fed = np.asarray(info.food_consumed)
    assert fed[listener[0]] == 1.0 and delta[listener[0]] > 0.2
    assert fed[listener[1]] == 0.0 and delta[listener[1]] < 0.0


def test_speakers_do_not_feed_at_the_centre():
    """The speaker is pinned at the centre; the patch never spawns there, so it earns nothing."""
    env = make_env("information_sharing_survival")
    state, _, _ = jitted(env)[0](jax.random.key(3))
    assert not np.array_equal(np.asarray(state.patch_center), np.array([5, 5]))
    _, _, info = jitted(env)[1](state, action(4), jax.random.key(4))
    seer = np.asarray(state.seer)
    assert np.all(np.asarray(info.food_consumed)[seer] == 0.0)


def test_speakers_survive_the_episode_and_an_idle_listener_starves():
    env = make_env("information_sharing_survival")
    state, obs, info = jitted(env)[0](jax.random.key(5))
    seer = np.asarray(state.seer)
    pos = np.asarray(state.pos)
    centre = np.asarray(state.patch_center)
    corners = np.array([[0, 0], [0, 10], [10, 0], [10, 10]])
    far = corners[np.argmax(np.max(np.abs(corners - centre), axis=1))]
    corner = np.zeros_like(pos)
    corner[~seer] = far  # farthest corner from the patch, then stay put
    state, obs = jitted(env)[2](state.replace(pos=jnp.asarray(corner)))
    died_at = {}
    for t in range(128):
        state, obs, info = jitted(env)[1](state, action(4), jax.random.key(100 + t))
        for slot in np.flatnonzero(~seer):
            if not np.asarray(info.alive)[slot] and slot not in died_at:
                died_at[slot] = t
    alive = np.asarray(info.alive)
    assert alive[seer].all()  # the information source lasts the episode
    assert died_at and all(t < 60 for t in died_at.values())  # an idle listener starves


def test_emission_is_unpaid_in_the_survival_preset():
    env = make_env("information_sharing_survival")
    state, obs, _ = jitted(env)[0](jax.random.key(6))
    quiet = action(4, emitted_symbol=[c.SILENT] * 4)
    loud = action(4, emitted_symbol=[1, 2, 3, 4])
    _, _, qi = jitted(env)[1](state, quiet, jax.random.key(7))
    _, _, li = jitted(env)[1](state, loud, jax.random.key(7))
    diff = np.asarray(qi.energy_delta) - np.asarray(li.energy_delta)
    np.testing.assert_allclose(diff[~np.asarray(state.seer)], env.cfg.comm_cost, atol=1e-6)


def test_observation_never_shows_listeners_the_patch():
    env = make_env("information_sharing_survival")
    state, obs, _ = jitted(env)[0](jax.random.key(8))
    # food_visible is False for listeners in the information-sharing task
    assert not np.asarray(state.food_visible)[~np.asarray(state.seer)].any()


def test_rival_survival_preset_rejects_patch_feed():
    cfg = make_config("information_sharing_survival_rival")
    try:
        MockEnvConfig(**{**dataclasses.asdict(cfg), "patch_feed": True})
    except ValueError as exc:
        assert "non-rival" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("patch_feed must be refused on the rival task")


def test_original_information_sharing_preset_is_unchanged():
    cfg = make_config("information_sharing")
    assert cfg.patch_radius == 1 and cfg.patch_rival is False
    assert cfg.comm_cost == 0.005 and cfg.energy_decay == 0.004
    assert cfg.patch_feed is False and cfg.patch_duration == 32


def test_gate_statistic_hedges_g():
    import numpy as np

    from experiments.exp2_gate import hedges_g

    a = np.array([0.8, 0.82, 0.79, 0.81])
    b = np.array([0.1, 0.12, 0.09, 0.11])
    assert hedges_g(a, b) > 5
    assert abs(hedges_g(b, a) + hedges_g(a, b)) < 1e-9
