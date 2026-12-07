"""Experiment 2b reward structures: the no-bias baseline and the two declared biases.

``independent`` must be unchanged by the added ``structure`` field; ``team`` and ``kin`` must add
exactly the group mean of the survival utility they claim to add, and nothing may read the
emitted symbol.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from learning_test_utils import action, jitted

import contracts as c
from learning.config import STRUCTURE_LABELS, STRUCTURES, RewardConfig
from learning.genealogy import advance_roots, empty_roots, kin_of_slots
from learning.rewards import compute_reward, survival_reward
from mocks import make_env
from mocks.tasks import make_config


class _Info:
    """Minimal StepInfo stand-in: only the fields ``compute_reward`` reads."""

    def __init__(self, terminated, energy_delta):
        self.terminated = jnp.asarray(terminated, jnp.bool_)
        self.energy_delta = jnp.asarray(energy_delta, jnp.float32)


def _independent(cfg, info, valid, prev):
    return compute_reward(cfg, info, valid, prev, 0.99)


def test_structures_are_declared_and_labeled():
    assert STRUCTURES == ("independent", "team", "kin")
    assert "NO BIAS" in STRUCTURE_LABELS["independent"]
    for bias in ("team", "kin"):
        assert "INDUCTIVE BIAS" in STRUCTURE_LABELS[bias]


def test_kin_structure_requires_capacity_and_unknown_structure_is_refused():
    with pytest.raises(ValueError, match="kin_capacity"):
        RewardConfig(structure="kin")
    with pytest.raises(ValueError, match="unknown reward structure"):
        RewardConfig(structure="shared")


def test_independent_structure_is_the_untouched_default():
    cfg = RewardConfig()
    valid = jnp.array([[True, True, True]])
    info = _Info([[False, True, False]], [[0.1, -0.2, 0.0]])
    prev = jnp.array([[0.5, 0.5, 0.5]])
    base = survival_reward(cfg, valid, info.terminated, info.energy_delta, prev, 0.99)
    assert np.allclose(np.asarray(compute_reward(cfg, info, valid, prev, 0.99)),
                       np.asarray(jnp.where(valid, base, 0.0)))


def test_team_reward_adds_the_mean_survival_utility_of_living_agents():
    """One of two agents dies: the survivor gains -death_penalty / 2 on its own reward."""
    cfg = RewardConfig(structure="team")
    valid = jnp.array([[True, True]])
    info = _Info([[True, False]], [[0.0, 0.0]])
    prev = jnp.zeros((1, 2))
    student = RewardConfig()
    alone = np.asarray(compute_reward(student, info, valid, prev, 0.99))
    team = np.asarray(compute_reward(cfg, info, valid, prev, 0.99))
    delta = team - alone
    expected = cfg.team_weight * (cfg.survival_utility - cfg.death_penalty) / 2.0
    assert np.allclose(delta, expected), (delta, expected)


def test_kin_reward_pays_only_for_living_relatives():
    """Slots 0 and 1 share a lineage root; slot 2 is unrelated."""
    cfg = RewardConfig(structure="kin", kin_capacity=8)
    valid = jnp.array([[True, True, True]])
    kin = jnp.array([[7, 7, 9]])
    info = _Info([[False, True, True]], [[0.0, 0.0, 0.0]])
    prev = jnp.zeros((1, 3))
    alone = np.asarray(compute_reward(RewardConfig(), info, valid, prev, 0.99))
    biased = np.asarray(compute_reward(cfg, info, valid, prev, 0.99, kin=kin))
    delta = biased - alone
    assert delta[0, 0] < 0.0 and delta[0, 2] == pytest.approx(0.0), delta


def test_kin_reward_needs_the_roots():
    cfg = RewardConfig(structure="kin", kin_capacity=8)
    invalid = jnp.array([[True]])
    info = _Info([[False]], [[0.0]])
    with pytest.raises(ValueError, match="lineage roots"):
        compute_reward(cfg, info, invalid, jnp.zeros((1, 1)), 0.99)


def test_no_structure_reads_the_emitted_symbol():
    """Emission may only cost energy: a silent and a speaking action must earn the same reward
    when the transition primitives are identical."""
    env = make_env("information_sharing_survival_inherit")
    state, _, _ = jitted(env)[0](jax.random.key(5))
    a = 4
    quiet = action(a, emitted_symbol=[c.SILENT] * a)
    loud = action(a, emitted_symbol=[3] * a)
    _, _, info_q = jitted(env)[1](state, quiet, jax.random.key(6))
    _, _, info_l = jitted(env)[1](state, loud, jax.random.key(6))
    valid = info_q.alive
    prev = state.energy[None, :]
    for structure in STRUCTURES:
        cfg = RewardConfig(structure=structure, kin_capacity=64)
        kin = jnp.zeros((1, a), jnp.int32)
        rq = compute_reward(cfg, info_q, valid, prev, 0.99, kin=kin)
        rl = compute_reward(cfg, info_l, valid, prev, 0.99, kin=kin)
        # the only difference is the emission cost the environment charges
        assert np.all(np.asarray(rl) <= np.asarray(rq) + 1e-6)


def test_genealogy_roots_follow_parent_links():
    roots = empty_roots(1, 16)
    # tick 1: founders 0 and 1
    roots = advance_roots(roots, jnp.array([[-1, -1]]), jnp.array([[0, 1]]), jnp.array([False]))
    assert np.allclose(np.asarray(kin_of_slots(roots, jnp.array([[0, 1]]))), [[0, 1]])
    # tick 2: slot 1 dies and 0's child takes it (agent id 2, parent 0)
    roots = advance_roots(roots, jnp.array([[0, 0]]), jnp.array([[0, 2]]), jnp.array([False]))
    assert np.allclose(np.asarray(kin_of_slots(roots, jnp.array([[0, 2]]))), [[0, 0]])


def test_genealogy_table_clears_on_episode_end():
    """Ids restart with a new episode, so a previous episode's rows must not survive."""
    roots = empty_roots(1, 8)
    roots = advance_roots(roots, jnp.array([[-1, -1]]), jnp.array([[3, 5]]), jnp.array([False]))
    assert np.allclose(np.asarray(roots), [[0, 0, 0, 3, 0, 5, 0, 0]])
    roots = advance_roots(roots, jnp.array([[-1, -1]]), jnp.array([[0, 1]]), jnp.array([True]))
    assert np.allclose(np.asarray(roots), [[0, 1, 0, 0, 0, 0, 0, 0]])


def test_inherit_preset_differs_from_survival_only_in_reproduction():
    base = make_config("information_sharing_survival")
    inherit = make_config("information_sharing_survival_inherit")
    changed = {f.name for f in dataclasses.fields(base)
               if getattr(base, f.name) != getattr(inherit, f.name)}
    assert changed == {"task", "reproduction", "reproduce_threshold", "reproduce_cost",
                       "offspring_energy"}, changed
    assert inherit.reproduction and inherit.reproduce_threshold > inherit.reproduce_cost


def test_inherit_preset_produces_relatives():
    """The kin reward needs relatives: births must happen and share a living root."""
    env = make_env("information_sharing_survival_inherit")
    A = env.cfg.num_slots
    state, obs, info = jitted(env)[0](jax.random.key(0))
    roots = empty_roots(1, A * (env.cfg.max_steps + 1))
    births = 0
    shared = 0
    for t in range(64):
        a = action(A)
        key = jax.random.fold_in(jax.random.key(9), t)
        state, obs, info = jitted(env)[1](state, a, key)
        births += int(np.sum(np.asarray(info.born)))
        kin = np.asarray(kin_of_slots(roots, info.agent_id))
        alive = np.asarray(info.alive)
        for i in range(A):
            for j in range(i + 1, A):
                if alive[i] and alive[j] and kin[i] == kin[j]:
                    shared += 1
        roots = advance_roots(roots, state.parent_id[None], info.agent_id[None],
                              jnp.array([False]))
    assert births > 0
    assert shared > 0


def test_runner_labels_every_arm_and_keeps_experiment_two_run_ids():
    from experiments.exp2_comm import make_env_for, reward_config, run_id_for

    env = make_env_for("learned_recurrent", "information_sharing_survival_inherit")
    assert reward_config("independent", env).structure == "independent"
    assert reward_config("team", env).team_weight == 1.0
    kin = reward_config("kin", env)
    assert kin.kin_capacity == env.cfg.num_slots * (env.cfg.max_steps + 1)
    assert run_id_for("no_comm", 7000, "independent") == "no_comm-s7000"
    assert run_id_for("no_comm", 7000, "kin") == "no_comm-kin-s7000"


def test_report_columns_are_arm_means_not_one_run():
    """Regression for the generator bug that published one seed's values as an arm mean."""
    from experiments.exp2_comm import _arm_means

    rs = [
        {"emit_rate": 0.0, "message_rate": 0.0, "emit_entropy": float("nan"),
         "routine_symbol_share": float("nan")},
        {"emit_rate": 0.10, "message_rate": 0.40, "emit_entropy": 2.0,
         "routine_symbol_share": 0.5},
        {"emit_rate": 0.20, "message_rate": 0.50, "emit_entropy": 2.4,
         "routine_symbol_share": 0.7},
    ]
    stats = [
        {"reward_structure": "independent", "cell": "none", "arm": "learned_recurrent",
         "statistic": "cic", "observed": 1e-06},
        {"reward_structure": "independent", "cell": "none", "arm": "learned_recurrent",
         "statistic": "cic", "observed": 3e-06},
        {"reward_structure": "independent", "cell": "none", "arm": "learned_recurrent",
         "statistic": "task_mi", "observed": 0.01},
    ]
    means = _arm_means(rs, stats, "independent", "none", "learned_recurrent")
    assert means["emit_rate"] == pytest.approx(0.1)
    assert means["message_rate"] == pytest.approx(0.3)
    assert means["emit_entropy"] == pytest.approx(2.2)
    assert means["routine_symbol_share"] == pytest.approx(0.6)
    assert means["cic"] == pytest.approx(2e-06)
    assert means["task_mi"] == pytest.approx(0.01)
