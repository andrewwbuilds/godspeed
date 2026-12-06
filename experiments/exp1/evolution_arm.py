"""Experiment 1, evolution-only arm: the production controller evolved by OpenES / GA.

The production recurrent actor-critic (`agents.network.ActorCritic`, SMALL config, the same
architecture the PPO arms use) is evolved end to end on mock M1 `food_collection`. No gradient is
ever computed: OpenES and a truncation GA search the flattened parameter vector, and each candidate
is scored by rolling out the environment.

Budget (matched to the PPO arms, `experiments/results/survival_food_collection.json`:
`slot_steps_per_run = 655360` = 40 updates x 128 rollout ticks x 16 worlds x 8 slots):

    pop_size x generations x worlds_per_candidate x horizon x num_slots = 655_360

with the defaults below (16 x 40 x 4 x 32 x 8). Every candidate population step is a real
environment interaction; nothing is spent on gradients, so the comparison is at equal agent-steps
(the plan's primary matching rule).

Evaluation (plan §1): the evolved parameters are frozen, then `learning.eval_export.evaluate_run`
runs 32 episodes of 256 ticks on held-out worlds (environment seeds 5000+, never used in training)
and writes one row per agent-episode.

    python -m experiments.exp1.evolution_arm --seeds 0 1 2 3 4 5 6 7 8 9 --task food_collection
    python -m experiments.exp1.evolution_arm --seeds 0 --methods openes --episodes 2   # smoke
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from agents.config import SMALL
from learning.config import PPOConfig, TrainConfig
from learning.eval_export import (
    EVAL_EPISODE_SCHEMA,
    RUN_MANIFEST_SCHEMA,
    EvalProtocol,
    config_hash,
    evaluate_run,
    git_sha,
    partition_path,
    write_table,
)
from learning.evolution.optimizers import OpenES, TruncationGA, evolve
from learning.policy import apply_policies, init_single
from mocks import make_env

HELDOUT_SEED_BASE = 5000
TRAIN_SEED_BASE = 100


def make_config(env, worlds: int, num_policies: int = 1, sharing: str = "shared") -> TrainConfig:
    return TrainConfig(
        agent=SMALL,
        ppo=PPOConfig(
            num_worlds=worlds,
            num_slots=env.cfg.num_slots,
            sharing=sharing,
            num_policies=num_policies,
        ),
    )


def tiled_params(batched_params, num_slots: int):
    """[N, ...] candidate params -> [N, A, ...] so every slot of world i acts on candidate i."""
    return jax.tree.map(
        lambda x: jnp.broadcast_to(x[:, None], (x.shape[0], num_slots, *x.shape[1:])),
        batched_params,
    )


def make_fitness(env, worlds: int, horizon: int):
    """fitness(batched_params [N, ...], rng) -> food per slot per tick, averaged over worlds."""
    a = env.cfg.num_slots
    cfg = make_config(env, worlds, num_policies=a, sharing="independent")
    policy_id = jnp.broadcast_to(jnp.arange(a, dtype=jnp.int32), (worlds, a))

    def rollout(params, key):
        k_reset, k_loop = jax.random.split(key)
        state, obs, info = env.reset_batch(k_reset, worlds)
        memory = jnp.zeros((worlds, a, cfg.agent.hidden_size), jnp.float32)

        def body(carry, k):
            state, obs, info, memory = carry
            k_act, k_env = jax.random.split(k)
            mem, out = apply_policies(
                cfg.agent, "independent", params, obs, memory, info.born, policy_id, k_act
            )
            state, nobs, ninfo = env.step_batch(state, out.action, k_env)
            memory = jnp.where((ninfo.terminated | ninfo.born)[..., None], 0.0, mem)
            return (state, nobs, ninfo, memory), jnp.sum(
                jnp.where(info.alive, ninfo.food_consumed, 0.0), axis=-1
            )

        (_, _, _, _), food = jax.lax.scan(
            body, (state, obs, info, memory), jax.random.split(k_loop, horizon)
        )
        return jnp.sum(food, axis=0) / (horizon * a)  # [worlds], food per slot per tick

    def fitness(batched_params, rng):
        n = jax.tree_util.tree_leaves(batched_params)[0].shape[0]
        params = tiled_params(batched_params, a)
        keys = jax.random.split(rng, n)
        food = jax.vmap(rollout)(params, keys)
        return food.mean(axis=1)

    return jax.jit(fitness)


def make_eval_policy_fn(config: TrainConfig, params):
    """Frozen shared-parameter policy over one world's slots (for eval_export)."""
    a = config.ppo.num_slots

    def policy_fn(key, obs, info, env_state, memory):
        mem, out = apply_policies(
            config.agent,
            "shared",
            params,
            obs,
            memory,
            info.born,
            jnp.zeros((a,), jnp.int32),
            key,
        )
        return out.action, mem

    return policy_fn


def slot_steps(pop_size: int, generations: int, worlds: int, horizon: int, num_slots: int) -> int:
    return pop_size * generations * worlds * horizon * num_slots


def episode_metrics(rows: list[dict]) -> dict:
    food = np.array([r["food_consumed"] for r in rows], dtype=np.float64)
    life = np.array([r["lifetime_ticks"] for r in rows], dtype=np.float64)
    cens = np.array([r["censored"] for r in rows], dtype=bool)
    episodes = len({r["episode_index"] for r in rows})
    return {
        "food_per_slot": float(food.mean()),
        "mean_lifespan_ticks": float(life.mean()),
        "censored_frac": float(cens.mean()),
        "agent_episodes": int(food.size),
        "episodes": episodes,
    }


def ci95(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    return {"mean": float(v.mean()), "sd": sd, "ci95": 1.96 * sd / max(np.sqrt(n), 1.0), "n": n}


def run_arm(method: str, seeds, args, env, out_dir: str):
    fitness = make_fitness(env, args.worlds, args.horizon)
    budget = slot_steps(
        args.pop_size, args.generations, args.worlds, args.horizon, env.cfg.num_slots
    )
    assert budget == args.budget, f"budget {budget} != {args.budget}"
    per_run: dict[str, list] = {}
    manifest_rows, all_rows = [], []
    curves = []
    for seed in seeds:
        run_id = f"{method}-s{seed}"
        t0 = time.time()
        k_init, k_train, k_eval = jax.random.split(jax.random.PRNGKey(TRAIN_SEED_BASE + seed), 3)
        template = init_single(SMALL, k_init)
        if method == "openes":
            strategy = OpenES(
                template, pop_size=args.pop_size, sigma=args.sigma, learning_rate=args.lr
            )
        elif method == "truncation_ga":
            strategy = TruncationGA(
                template,
                pop_size=args.pop_size,
                num_elites=max(2, args.pop_size // 8),
                sigma=args.sigma,
            )
        elif method == "no_evolution":
            state = None
            params = template
        else:
            raise ValueError(method)
        if method != "no_evolution":
            state, hist = evolve(strategy, fitness, template, k_train, args.generations)
            params = strategy.params(state)
            curves.append(
                {
                    "seed": seed,
                    "mean_fitness": np.asarray(hist["mean_fitness"]).tolist(),
                    "max_fitness": np.asarray(hist["max_fitness"]).tolist(),
                }
            )
        params = jax.tree.map(lambda x: x[None], params)  # stack: one policy

        cfg = make_config(env, args.episodes)
        policy_fn = make_eval_policy_fn(cfg, params)
        env_seeds = [HELDOUT_SEED_BASE + 1000 * seed + i for i in range(args.episodes)]
        protocols = {"held_out": EvalProtocol(episodes=args.episodes, horizon=args.horizon_eval)}
        tables = evaluate_run(
            env,
            policy_fn,
            run_id,
            method,
            seed,
            protocols,
            SMALL.hidden_size,
            {"held_out": env_seeds},
        )
        rows = tables["held_out"]
        write_table(
            rows,
            partition_path(out_dir, method, run_id, "eval_episode_held_out"),
            EVAL_EPISODE_SCHEMA,
            partition={"arm": method, "run_id": run_id},
        )
        all_rows.extend(rows)
        m = episode_metrics(rows)
        for k, v in m.items():
            per_run.setdefault(k, []).append(v)
        wall = time.time() - t0
        hyper = {k: v for k, v in vars(args).items() if k not in ("out",)}
        hyper.update(method=method, sigma=args.sigma, lr=args.lr, budget=budget)
        manifest_rows.append(
            {
                "schema_version": "0.1.0",
                "run_id": run_id,
                "arm": method,
                "seed": seed,
                "config_hash": config_hash(hyper),
                "git_sha": git_sha(),
                "env_seeds_train": [TRAIN_SEED_BASE + seed],
                "env_seeds_heldout": env_seeds,
                "agent_step_budget": budget,
                "wall_time_s": float(wall),
                "hardware": f"cpu x{os.cpu_count()} {platform.machine()}",
                "mock_or_real": "mock",
                "status": "ok",
                "exclusion_reason": "",
                "data_label": "REAL",
            }
        )
        print(method, seed, {k: round(v, 3) for k, v in m.items()}, f"{wall:.0f}s", flush=True)
    write_table(
        manifest_rows,
        partition_path(out_dir, method, "all", "run_manifest"),
        RUN_MANIFEST_SCHEMA,
        partition={"arm": method},
    )
    return {k: ci95(v) for k, v in per_run.items()}, manifest_rows, curves


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="food_collection")
    p.add_argument("--methods", nargs="+", default=["openes", "truncation_ga", "no_evolution"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    p.add_argument("--pop-size", type=int, default=16)
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--horizon-eval", type=int, default=256)
    p.add_argument("--budget", type=int, default=655_360)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--out", default=os.path.join("experiments", "results", "exp1_evolution.json"))
    p.add_argument("--runs-dir", default=os.path.join("experiments", "exp1", "runs"))
    args = p.parse_args(argv)

    env = make_env(args.task)
    results = {
        "meta": {
            "experiment": "exp1 evolution-only arm",
            "task": args.task,
            "agent_config": "SMALL (production recurrent actor-critic)",
            "args": vars(args),
            "budget_formula": "pop_size x generations x worlds x horizon x num_slots",
            "matched_ppo_budget": 655_360,
            "data_label": "REAL (mock environment)",
            "jax": jax.__version__,
            "cpu_count": os.cpu_count(),
            "git_sha": git_sha(),
        },
        "arms": {},
        "curves": {},
    }
    for method in args.methods:
        metrics, manifest, curves = run_arm(method, args.seeds, args, env, args.runs_dir)
        results["arms"][method] = {"metrics": metrics, "manifest": manifest}
        results["curves"][method] = curves
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    for arm, r in results["arms"].items():
        line = ", ".join(f"{k} {v['mean']:.3f} +- {v['ci95']:.3f}" for k, v in r["metrics"].items())
        print(f"{arm}: {line}")
    return results


if __name__ == "__main__":
    main()
