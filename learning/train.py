"""End-to-end recurrent IPPO training loop (fully jitted rollout + update scan)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from learning.api import initialize_policy
from learning.config import TrainConfig
from learning.ppo import ppo_update
from learning.rollout import collect_rollout, reset_envs
from learning.types import TrainingState


def summarize_stats(stats: dict) -> dict:
    """Per-update scalars from per-tick rollout stats [T, W]."""
    deaths = jnp.sum(stats["deaths"])
    return {
        "mean_alive": jnp.mean(stats["alive"]),
        "deaths": deaths,
        "births": jnp.sum(stats["births"]),
        "food_per_tick": jnp.mean(stats["food"]),
        "reward_per_tick": jnp.mean(stats["reward"]),
        "mean_lifetime_at_death": jnp.sum(stats["lifetime_at_death"]) / jnp.maximum(deaths, 1),
        "episodes": jnp.sum(stats["episode_end"]),
        "truncation_without_final_obs": jnp.sum(stats["truncation_without_final_obs"]),
    }


def make_train(config: TrainConfig, env, num_updates: int):
    """Returns ``train(rng) -> (state, runner, metrics[num_updates])``, jittable."""

    def update_step(carry, key):
        state, runner = carry
        k_roll, k_upd = jax.random.split(key)
        state, runner, traj, stats = collect_rollout(state, runner, env, k_roll)
        state, metrics = ppo_update(state, traj, k_upd)
        metrics = {**metrics, **summarize_stats(stats)}
        return (state, runner), metrics

    def train(rng: jax.Array):
        k_init, k_env, k_loop = jax.random.split(rng, 3)
        state = initialize_policy(config, k_init)
        runner = reset_envs(env, k_env, config.ppo.num_worlds)
        (state, runner), metrics = jax.lax.scan(
            update_step, (state, runner), jax.random.split(k_loop, num_updates)
        )
        return state, runner, metrics

    return train


@functools.partial(jax.jit, static_argnames=("env", "num_ticks", "deterministic"))
def evaluate(state: TrainingState, env, rng: jax.Array, num_ticks: int, deterministic=False):
    """Run ``num_ticks`` from freshly reset worlds without learning; per-tick stats [T, W]."""
    cfg = state.config
    ppo = cfg.ppo.__class__(**{**cfg.ppo.__dict__, "rollout_len": num_ticks, "seq_len": num_ticks})
    st = state.replace(config=cfg.replace(ppo=ppo), memory=jnp.zeros_like(state.memory))
    k_env, k_roll = jax.random.split(rng)
    runner = reset_envs(env, k_env, ppo.num_worlds)
    _, _, _, stats = collect_rollout(st, runner, env, k_roll, deterministic=deterministic)
    return stats
