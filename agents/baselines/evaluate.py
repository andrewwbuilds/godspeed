"""Batched evaluation of baselines on the mock env. The world is the experimental unit."""

from __future__ import annotations

import jax
import numpy as np

from agents.baselines.heuristic import heuristic_policy
from agents.baselines.random_policy import random_policy
from mocks.gridworld import MockGridWorld

POLICIES = ("random", "heuristic")


def rollout_metrics(env: MockGridWorld, policy: str, num_worlds: int, steps: int, seed: int):
    """Run ``steps`` ticks (no auto-reset) in ``num_worlds`` worlds; return per-world metrics."""
    if policy not in POLICIES:
        raise ValueError(policy)
    if steps > env.cfg.max_steps:
        raise ValueError("steps must be <= max_steps (rollout does not auto-reset)")

    def act(key, obs, state):
        if policy == "random":
            return random_policy(key, obs)
        return heuristic_policy(key, obs, state, env.cfg)

    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        state, obs, info = env.reset_batch(k0, num_worlds)

        def body(carry, k):
            state, obs = carry
            ka, ks = jax.random.split(k)
            action = act(ka, obs, state)
            state, obs, info = env.step_batch(state, action, ks)
            return (state, obs), (
                info.food_consumed.sum(-1),
                info.terminated.sum(-1),
                info.alive.sum(-1),
            )

        _, (food, deaths, alive) = jax.lax.scan(body, (state, obs), jax.random.split(key, steps))
        return food.sum(0), deaths.sum(0), alive.mean(0), alive[-1]

    food, deaths, mean_alive, final_alive = run(jax.random.key(seed))
    slots = env.cfg.num_slots
    return {
        "food_per_agent": np.asarray(food) / slots,
        "deaths": np.asarray(deaths),
        "mean_alive_frac": np.asarray(mean_alive) / slots,
        "final_alive_frac": np.asarray(final_alive) / slots,
    }


def summarize(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    return {"mean": float(v.mean()), "sd": sd, "ci95": 1.96 * sd / max(np.sqrt(n), 1.0), "n": n}


__all__ = ["POLICIES", "rollout_metrics", "summarize"]
