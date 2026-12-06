"""Experiment 1, policy-assignment arm: shared vs per-lineage (family) vs independent policies.

Question (brief §7, plan criterion 4.x): at equal environment agent-steps, does giving agents their
own policy, or a policy per lineage/family, help or hurt learning compared with one shared policy?

M1 `food_collection` has no reproduction, so "lineage" here means founder identity: the family arm
gives slots 0-7 four policies (slot mod 4), the independent arm gives every slot its own, the shared
arm gives all slots one. All three use the same controller, reward, PPO hyperparameters and budget
(655_360 slot-steps = 40 updates x 128 ticks x 16 worlds x 8 slots), and are evaluated with the same
frozen-episode protocol on held-out env seeds (5000+).

    python -m experiments.exp1.policy_families --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
import numpy as np

from agents.config import SMALL
from learning.config import PPOConfig, RewardConfig, TrainConfig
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
from learning.policy import apply_policies
from learning.train import make_train
from mocks import make_env

HELDOUT_SEED_BASE = 5000

MODES = {
    "shared": dict(sharing="shared", num_policies=1),
    "family": dict(sharing="family", num_policies=None),  # --family-policies
    "independent": dict(sharing="independent", num_policies=None),  # = num_slots
}


def train_config(env, mode: str, args) -> TrainConfig:
    spec = MODES[mode]
    if spec["num_policies"] is not None:
        n_pol = spec["num_policies"]
    elif mode == "family":
        n_pol = args.family_policies
    else:
        n_pol = env.cfg.num_slots
    return TrainConfig(
        agent=SMALL,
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
            sharing=spec["sharing"],
            num_policies=n_pol,
        ),
        reward=RewardConfig(kind="survival"),
    )


def eval_policy_fn(cfg: TrainConfig, params, policy_id_row):
    def policy_fn(key, obs, info, env_state, memory):
        mem, out = apply_policies(
            cfg.agent, cfg.ppo.sharing, params, obs, memory, info.born, policy_id_row, key
        )
        return out.action, mem

    return policy_fn


def episode_metrics(rows: list[dict]) -> dict:
    food = np.array([r["food_consumed"] for r in rows], dtype=np.float64)
    life = np.array([r["lifetime_ticks"] for r in rows], dtype=np.float64)
    return {
        "food_per_slot": float(food.mean()),
        "mean_lifespan_ticks": float(life.mean()),
        "censored_frac": float(np.mean([r["censored"] for r in rows])),
        "agent_episodes": int(food.size),
    }


def ci95(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return {
        "mean": float(v.mean()),
        "sd": sd,
        "ci95": 1.96 * sd / max(np.sqrt(v.size), 1.0),
        "n": v.size,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="food_collection")
    p.add_argument("--modes", nargs="+", default=["shared", "family", "independent"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--rollout-len", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--family-policies", type=int, default=2)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--horizon", type=int, default=256)
    p.add_argument(
        "--out", default=os.path.join("experiments", "results", "exp1_policy_families.json")
    )
    p.add_argument("--runs-dir", default=os.path.join("experiments", "exp1", "runs"))
    args = p.parse_args(argv)

    env = make_env(args.task)
    budget = args.updates * args.rollout_len * args.worlds * env.cfg.num_slots
    results = {
        "meta": {
            "experiment": "exp1 policy-family arm",
            "task": args.task,
            "agent_steps_per_run": budget,
            "args": vars(args),
            "git_sha": git_sha(),
            "data_label": "REAL (mock environment)",
            "note": "M1 has no reproduction, so 'family' = slot mod 4 founder group",
        },
        "arms": {},
    }
    for mode in args.modes:
        cfg = train_config(env, mode, args)
        train = jax.jit(make_train(cfg, env, args.updates))
        per_run: dict[str, list] = {}
        curves = []
        manifest = []
        for seed in args.seeds:
            run_id = f"{mode}-s{seed}"
            t0 = time.time()
            st, _, metrics = train(jax.random.PRNGKey(seed))
            curves.append({k: np.asarray(v).tolist() for k, v in metrics.items()})
            eval_cfg = cfg.replace(ppo=cfg.ppo.__class__(**{**cfg.ppo.__dict__, "num_worlds": 1}))
            policy_id_row = st.policy_id[0]
            fn = eval_policy_fn(eval_cfg, st.params, policy_id_row)
            env_seeds = [HELDOUT_SEED_BASE + 1000 * seed + i for i in range(args.episodes)]
            rows = evaluate_run(
                env,
                fn,
                run_id,
                mode,
                seed,
                {"held_out": EvalProtocol(episodes=args.episodes, horizon=args.horizon)},
                SMALL.hidden_size,
                {"held_out": env_seeds},
            )["held_out"]
            write_table(
                rows,
                partition_path(args.runs_dir, mode, run_id, "eval_episode_held_out"),
                EVAL_EPISODE_SCHEMA,
                partition={"arm": mode, "run_id": run_id},
            )
            m = episode_metrics(rows)
            for k, v in m.items():
                per_run.setdefault(k, []).append(v)
            wall = time.time() - t0
            manifest.append(
                {
                    "schema_version": "0.1.0",
                    "run_id": run_id,
                    "arm": mode,
                    "seed": seed,
                    "config_hash": config_hash({**vars(args), "mode": mode}),
                    "git_sha": git_sha(),
                    "env_seeds_train": [seed],
                    "env_seeds_heldout": env_seeds,
                    "agent_step_budget": budget,
                    "wall_time_s": float(wall),
                    "hardware": f"cpu x{os.cpu_count()}",
                    "mock_or_real": "mock",
                    "status": "ok",
                    "exclusion_reason": "",
                    "data_label": "REAL",
                }
            )
            print(mode, seed, {k: round(v, 3) for k, v in m.items()}, f"{wall:.0f}s", flush=True)
        write_table(
            manifest,
            partition_path(args.runs_dir, mode, "all", "run_manifest"),
            RUN_MANIFEST_SCHEMA,
            partition={"arm": mode},
        )
        results["arms"][mode] = {
            "metrics": {k: ci95(v) for k, v in per_run.items()},
            "curves": curves,
            "manifest": manifest,
            "num_policies": cfg.ppo.num_policies,
        }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    for arm, r in results["arms"].items():
        line = ", ".join(f"{k} {v['mean']:.3f} +- {v['ci95']:.3f}" for k, v in r["metrics"].items())
        print(f"{arm}: {line}")
    return results


if __name__ == "__main__":
    main()
