"""Cheap checks for the Experiment-1 arm scripts (budget arithmetic, metrics, configs)."""

import numpy as np

from agents.config import SMALL
from experiments.exp1 import evolution_arm, policy_families
from learning.config import PPOConfig
from mocks import make_env


def test_budget_matches_the_ppo_arms():
    env = make_env("food_collection")
    budget = evolution_arm.slot_steps(16, 40, 4, 32, env.cfg.num_slots)
    assert budget == 655_360, "must match GODS-4's slot_steps_per_run"
    # 40 updates x 128 rollout x 16 worlds x 8 slots, the PPO arms' figure
    assert 40 * 128 * 16 * env.cfg.num_slots == 655_360


def test_evolution_configs_use_the_production_controller():
    env = make_env("food_collection")
    cfg = evolution_arm.make_config(
        env, worlds=2, num_policies=env.cfg.num_slots, sharing="independent"
    )
    assert cfg.agent == SMALL
    assert cfg.ppo.sharing == "independent"
    assert cfg.ppo.num_policies == env.cfg.num_slots


def test_policy_family_modes_are_distinct():
    env = make_env("food_collection")
    args = type(
        "A",
        (),
        dict(
            worlds=2,
            rollout_len=8,
            seq_len=8,
            epochs=1,
            minibatches=1,
            lr=3e-4,
            ent_coef=0.01,
            updates=1,
            family_policies=2,
        ),
    )()
    shared = policy_families.train_config(env, "shared", args)
    family = policy_families.train_config(env, "family", args)
    independent = policy_families.train_config(env, "independent", args)
    assert (shared.ppo.sharing, shared.ppo.num_policies) == ("shared", 1)
    assert (family.ppo.sharing, family.ppo.num_policies) == ("family", 2)
    assert (independent.ppo.sharing, independent.ppo.num_policies) == (
        "independent",
        env.cfg.num_slots,
    )
    # independent mode requires one policy per slot; PPOConfig enforces it
    with np.testing.assert_raises(ValueError):
        PPOConfig(
            num_worlds=1,
            num_slots=8,
            rollout_len=8,
            seq_len=8,
            sharing="independent",
            num_policies=2,
        )


def test_episode_metrics_and_ci():
    rows = [
        dict(food_consumed=3.0, lifetime_ticks=100.0, censored=False, episode_index=0),
        dict(food_consumed=1.0, lifetime_ticks=50.0, censored=True, episode_index=0),
    ]
    m = evolution_arm.episode_metrics(rows)
    assert m["food_per_slot"] == 2.0
    assert m["mean_lifespan_ticks"] == 75.0
    assert m["censored_frac"] == 0.5
    ci = evolution_arm.ci95([1.0, 2.0, 3.0])
    assert ci["n"] == 3 and abs(ci["mean"] - 2.0) < 1e-9
    assert ci["ci95"] > 0
