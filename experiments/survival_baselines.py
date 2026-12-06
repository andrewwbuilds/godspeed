"""Experiment 1 (first pass): survival adaptation on the mock M1 tasks.

Arms: recurrent PPO (GRU), feedforward PPO (same encoders, GRU replaced by a Dense layer),
random baseline (masked uniform), HEURISTIC BASELINE (privileged: reads the true food map).
The experimental unit is one independent run: a training seed for the PPO arms, an evaluation
seed for the baselines. Every run is evaluated on fresh worlds (evaluation seeds disjoint from
training seeds) for one full episode with the same loop and metrics for all arms.

    python -m experiments.survival_baselines --task food_collection --seeds 0 1 2 3 4 \\
        --updates 60 --out experiments/results/survival_food_collection.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from agents.baselines import heuristic_policy, random_policy
from agents.config import SMALL
from learning.api import act
from learning.config import PPOConfig, RewardConfig, TrainConfig
from learning.train import make_train
from mocks import make_env

EVAL_SEED_OFFSET = 10_000
T_CRIT_95 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def train_config(env, recurrent: bool, args) -> TrainConfig:
    return TrainConfig(
        agent=SMALL.replace(recurrent=recurrent),
        ppo=PPOConfig(
            num_worlds=args.worlds,
            num_slots=env.cfg.num_slots,
            rollout_len=args.rollout_len,
            seq_len=args.seq_len,
            num_epochs=args.epochs,
            num_minibatches=args.minibatches,
            lr=args.lr,
            ent_coef=args.ent_coef,
            total_updates=args.updates,
        ),
        reward=RewardConfig(kind="survival"),
    )


def evaluate_policy(env, policy_fn, key, num_worlds: int, ticks: int, hidden: int):
    """One episode from fresh worlds; returns per-world metrics (numpy)."""

    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        state, obs, info = env.reset_batch(k0, num_worlds)
        mem = jnp.zeros((num_worlds, env.cfg.num_slots, hidden))

        def body(carry, k):
            state, obs, info, mem = carry
            ka, ks = jax.random.split(k)
            action, mem = policy_fn(ka, obs, info, state, mem)
            state, nobs, ninfo = env.step_batch(state, action, ks)
            mem = jnp.where((ninfo.terminated | ninfo.born)[..., None], 0.0, mem)
            out = (
                ninfo.food_consumed.sum(-1),
                ninfo.terminated.sum(-1),
                info.alive.sum(-1),
                jnp.where(ninfo.terminated, info.age + 1, 0).sum(-1),
            )
            return (state, nobs, ninfo, mem), out

        (_, _, info_T, _), (food, deaths, alive, life) = jax.lax.scan(
            body, (state, obs, info, mem), jax.random.split(key, ticks)
        )
        return food.sum(0), deaths.sum(0), alive.mean(0), info_T.alive.sum(-1), life.sum(0)

    food, deaths, mean_alive, final_alive, life = (np.asarray(x) for x in run(key))
    A = env.cfg.num_slots
    # lifespan of initial agents: dead agents contribute their age at death; agents still
    # alive at the end are censored at the episode length (no births in M1 food tasks)
    lifespan = (life + final_alive * ticks) / A
    return {
        "food_per_slot": food / A,
        "mean_alive_frac": mean_alive / A,
        "final_alive_frac": final_alive / A,
        "deaths_per_world": deaths,
        "mean_lifespan_ticks": lifespan,
    }


def ci95(values) -> dict:
    v = np.asarray(values, np.float64)
    n = v.size
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    half = T_CRIT_95.get(n, 1.96) * sd / np.sqrt(n) if n > 1 else 0.0
    return {
        "mean": float(v.mean()),
        "ci95": float(half),
        "sd": sd,
        "n": n,
        "runs": [float(x) for x in v],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="food_collection")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument(
        "--arms", nargs="+", default=["recurrent_ppo", "feedforward_ppo", "random", "heuristic"]
    )
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--eval-worlds", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    env = make_env(args.task)
    ticks = env.cfg.max_steps
    results: dict = {
        "meta": {
            "task": args.task,
            "env_config": dataclasses.asdict(env.cfg),
            "args": vars(args),
            "eval_ticks": ticks,
            "jax": jax.__version__,
            "backend": jax.default_backend(),
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "unit": "independent run (training seed for PPO arms, evaluation seed for baselines)",
            "data_label": "REAL (mock environment)",
        },
        "arms": {},
    }
    hidden = SMALL.hidden_size

    for arm in args.arms:
        per_run: dict[str, list] = {}
        curves = []
        t0 = time.time()
        for seed in args.seeds:
            k_eval = jax.random.PRNGKey(EVAL_SEED_OFFSET + seed)
            if arm in ("recurrent_ppo", "feedforward_ppo"):
                cfg = train_config(env, arm == "recurrent_ppo", args)
                train = jax.jit(make_train(cfg, env, args.updates))
                st, _, metrics = train(jax.random.PRNGKey(seed))
                curves.append(
                    {
                        k: np.asarray(v).tolist()
                        for k, v in metrics.items()
                        if k
                        in (
                            "food_per_tick",
                            "mean_alive",
                            "reward_per_tick",
                            "entropy",
                            "approx_kl",
                            "clip_frac",
                            "explained_variance",
                            "grad_norm",
                            "nan_skips",
                            "mean_lifetime_at_death",
                        )
                    }
                )
                st = st.replace(
                    config=cfg.replace(
                        ppo=dataclasses.replace(cfg.ppo, num_worlds=args.eval_worlds)
                    ),
                    policy_id=jnp.zeros((args.eval_worlds, env.cfg.num_slots), jnp.int32),
                )

                def pfn(k, obs, info, state, mem, st=st):
                    a, m, _ = act(st, obs, mem, k, reset=info.born)
                    return a, m
            elif arm == "random":

                def pfn(k, obs, info, state, mem):
                    return random_policy(k, obs), mem
            elif arm == "heuristic":

                def pfn(k, obs, info, state, mem):
                    return heuristic_policy(k, obs, state, env.cfg), mem
            else:
                raise ValueError(arm)
            m = evaluate_policy(env, pfn, k_eval, args.eval_worlds, ticks, hidden)
            for k, v in m.items():
                per_run.setdefault(k, []).append(float(np.mean(v)))
            print(arm, seed, {k: round(float(np.mean(v)), 3) for k, v in m.items()}, flush=True)
        results["arms"][arm] = {
            "metrics": {k: ci95(v) for k, v in per_run.items()},
            "wall_clock_s": time.time() - t0,
            "training_curves": curves,
        }
        if arm.endswith("ppo"):
            agent_steps = args.updates * args.rollout_len * args.worlds * env.cfg.num_slots
            results["arms"][arm]["slot_steps_per_run"] = agent_steps
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
    for arm, r in results["arms"].items():
        line = ", ".join(f"{k} {v['mean']:.3f} ± {v['ci95']:.3f}" for k, v in r["metrics"].items())
        print(f"{arm}: {line} ({r['wall_clock_s']:.0f}s)")


if __name__ == "__main__":
    main()
