"""Experiment 1 cell runner: one (task, arm, seed) per invocation, resumable.

    python -m experiments.exp1_run --task food_collection --arm d_gru_ppo --seed 1000

Writes, under ``--out`` (default ``benchmarks/learning/results/exp1``), the five per-run
Parquet tables of docs/analytics/exp1_analysis_plan.md §2 for that run, plus the final
learning checkpoint for learned arms (the reward-hacking audit is computed from the evaluation
episodes of that checkpoint, so it audits what the tables report):

    runs/arm=<arm>/run_id=<run_id>/run_manifest.parquet
                                       eval_episode_train.parquet
                                       eval_episode_held_out.parquet
                                       training_curve.parquet
                                       reward_audit_train.parquet
                                       reward_audit_held_out.parquet
                                       run_metrics.parquet
    checkpoints/<run_id>/...

Arms: ``a_random`` (masked uniform), ``b_heuristic`` (HEURISTIC BASELINE, privileged),
``c_ff_ppo`` (feedforward), ``d_gru_ppo`` (recurrent), ``g_mappo`` (recurrent with a pooled
centralized critic; the exploratory MAPPO contrast). Every learned arm of one task uses the
same agent-step budget, recorded in the manifest.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from agents.baselines import heuristic_policy, random_policy
from agents.config import SMALL
from learning.api import act, save_training_state
from learning.audit import episode_audit
from learning.config import PPOConfig, RewardConfig, TrainConfig
from learning.eval_export import (
    EVAL_EPISODE_SCHEMA,
    RUN_MANIFEST_SCHEMA,
    EvalProtocol,
    _run_episode_jax,
    agent_episode_rows,
    config_hash,
    git_sha,
    partition_path,
    write_table,
)
from learning.metrics import run_metric_rows
from learning.train import make_train
from mocks import make_env

TRAIN_SEED_BASE, HOLDOUT_SEED_BASE = 1000, 5000
EPISODES = 32
TRAINING_CURVE_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "update_step": "int64",
    "env_steps": "int64",
    "agent_steps": "int64",
    "metric": "string",
    "value": "float64",
    "data_label": "string",
}
REWARD_AUDIT_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "eval_distribution": "string",
    "episode_index": "int32",
    "energy_ledger_error": "float64",
    "noop_fraction": "float64",
    "action_ngram_top10": "string",
    "inventory_saturation": "float64",
    "death_at_low_energy_rate": "float64",
    "reference_arm": "string",
    "notes": "string",
    "data_label": "string",
}
RUN_METRICS_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "seed": "int64",
    "world_id": "int32",
    "update_step": "int64",
    "env_steps": "int64",
    "wall_time_s": "float64",
    "metric": "string",
    "value": "float64",
    "data_label": "string",
    "eval_distribution": "string",
    "n_units": "int64",
    "notes": "string",
    "score_source": "string",
}

LEARNED = {
    "c_ff_ppo": dict(recurrent=False, critic="decentralized"),
    "d_gru_ppo": dict(recurrent=True, critic="decentralized"),
    "g_mappo": dict(recurrent=True, critic="centralized"),
}

DEFAULT_BUDGET = {
    "food_collection": (60, 16),
    "cue_memory": (60, 32),
    "delayed_reward": (60, 16),
    "information_sharing": (40, 16),
    "obstacle_navigation": (60, 16),
    "partial_observability": (60, 16),
}

HELDOUT_OVERRIDES = {
    # different resource density and regrowth, plus a few walls: a genuinely different world
    "food_collection": dict(
        initial_food=10, max_food=20, food_spawn_prob=0.3, food_spawn_attempts=1, wall_density=0.05
    ),
    "partial_observability": dict(
        initial_food=8, max_food=14, food_spawn_prob=0.15, food_visible_prob=0.15, wall_density=0.05
    ),
    "delayed_reward": dict(initial_food=10, max_food=18, food_spawn_prob=0.3, food_delay=16),
    "information_sharing": dict(patch_radius=2, patch_duration=24, comm_cost=0.01),
    "cue_memory": dict(width=11),
    "obstacle_navigation": dict(wall_density=0.35, initial_food=6, max_food=6),
}


def make_envs(task: str, **overrides):
    """Training-distribution env and the held-out env (different density/regrowth/layout)."""
    env = make_env(task, **overrides)
    held = make_env(task, **{**overrides, **HELDOUT_OVERRIDES.get(task, {})})
    return env, held


def world_batched(fn):
    def policy(key, obs, info, state, mem):
        ob = jax.tree.map(lambda x: x[None], obs)
        st = jax.tree.map(lambda x: x[None], state)
        return jax.tree.map(lambda x: x[0], fn(key, ob, st)), mem

    return policy


def learned_config(env, arm: str, args) -> TrainConfig:
    spec = LEARNED[arm]
    updates, worlds = DEFAULT_BUDGET.get(args.task, (60, 16))
    updates = args.updates or updates
    worlds = args.worlds or worlds
    hidden = args.hidden or SMALL.hidden_size
    return TrainConfig(
        agent=SMALL.replace(recurrent=spec["recurrent"], critic=spec["critic"], hidden_size=hidden),
        ppo=PPOConfig(
            num_worlds=worlds,
            num_slots=env.cfg.num_slots,
            rollout_len=128,
            seq_len=32,
            num_epochs=4,
            num_minibatches=4,
            lr=args.lr,
            ent_coef=args.ent_coef,
            total_updates=updates,
        ),
        reward=RewardConfig(kind=args.reward),
    )


def agent_step_budget(args, env) -> int:
    """Training agent-steps this cell will consume (0 for baselines, which do not train)."""
    if args.arm not in LEARNED:
        return 0
    updates, worlds = DEFAULT_BUDGET.get(args.task, (60, 16))
    updates = args.updates or updates
    worlds = args.worlds or worlds
    return updates * 128 * worlds * env.cfg.num_slots


def guard_existing(args, budget: int) -> None:
    """Refuse to overwrite a run whose manifest records a different agent-step budget.

    The budget is part of ``run_id``, so this can only fire on a tree written before that
    change (see ``experiments/exp1_migrate_run_ids.py``); it stays as the last line of defence
    against silently changing the budget behind an already reported number.
    """
    path = os.path.join(
        args.out, "runs", f"arm={args.arm}", f"run_id={_run_id(args, budget)}",
        "run_manifest.parquet"
    )
    if not os.path.exists(path):
        return
    import pyarrow.parquet as pq

    existing = pq.read_table(path).to_pylist()[0]["agent_step_budget"]
    if int(existing) != int(budget):
        raise SystemExit(
            f"refusing to overwrite {path}: existing budget {existing} != new budget {budget}. "
            "Use a different --tag."
        )


def _run_id(args, budget: int) -> str:
    """``<arm>-<task>-s<seed>-g<gamma>-b<agent-step budget>``.

    The budget is part of the identity: without it two shards training the same cell at
    different budgets silently replaced one another (the MAPPO shard hit exactly this).
    """
    run_id = f"{args.arm}-{args.task}-s{args.seed}-g{args.gamma}-b{budget}"
    if args.tag:
        run_id += f"-{args.tag}"
    return run_id


def training_curve_rows(run_id: str, arm: str, metrics: dict, per_update: int) -> list[dict]:
    rows = []
    n = int(np.asarray(metrics["loss"]).shape[0])
    for step in range(n):
        for metric in (
            "loss",
            "pg_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_frac",
            "explained_variance",
            "grad_norm",
            "mean_alive",
            "food_per_tick",
            "reward_per_tick",
            "deaths",
        ):
            if metric in metrics:
                rows.append(
                    dict(
                        schema_version="0.1.0",
                        run_id=run_id,
                        arm=arm,
                        update_step=step,
                        env_steps=step + 1,
                        agent_steps=(step + 1) * per_update,
                        metric=metric,
                        value=float(np.asarray(metrics[metric])[step]),
                        data_label="REAL",
                    )
                )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument(
        "--arm",
        required=True,
        choices=["a_random", "b_heuristic", "c_ff_ppo", "d_gru_ppo", "g_mappo"],
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--worlds", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--reward", default="survival")
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for run_id (sweeps); partitions stay unique")
    ap.add_argument(
        "--seed-base",
        type=int,
        default=0,
        help="run seeds are --seed; episode blocks start at seed-base (0 for tuning, "
        "1000 for development, 5000+ held out)",
    )
    ap.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="env config overrides for both distributions, e.g. cue_delay=8",
    )
    ap.add_argument("--out", default="benchmarks/learning/results/exp1")
    ap.add_argument("--no-checkpoint", dest="checkpoint", action="store_false", default=True)
    args = ap.parse_args()

    t0 = time.time()
    over = {}
    for item in args.override:
        k, _, v = item.partition("=")
        try:
            over[k] = int(v)
        except ValueError:
            try:
                over[k] = float(v)
            except ValueError:
                over[k] = v
    env, held = make_envs(args.task, **over)
    budget_tag = agent_step_budget(args, env)
    guard_existing(args, budget_tag)
    run_id = _run_id(args, budget_tag)
    out = os.path.join(args.out, "runs")
    metrics, budget = {}, 0

    if args.arm in LEARNED:
        cfg = learned_config(env, args.arm, args)
        cfg = cfg.replace(
            ppo=dataclasses.replace(
                cfg.ppo, gamma=args.gamma, num_epochs=args.epochs or cfg.ppo.num_epochs
            )
        )
        train = jax.jit(make_train(cfg, env, cfg.ppo.total_updates))
        state, _, metrics = train(jax.random.PRNGKey(args.seed))
        budget = budget_tag
        if args.checkpoint:
            save_training_state(state, os.path.join(args.out, "checkpoints", run_id))
        state = state.replace(policy_id=jnp.zeros((1, env.cfg.num_slots), jnp.int32))
        hidden = cfg.agent.hidden_size

        def policy(key, obs, info, state_, mem, st=state):
            ob = jax.tree.map(lambda x: x[None], obs)
            a, mem2, _ = act(st, ob, mem[None], key, reset=info.born[None])
            return jax.tree.map(lambda x: x[0], a), mem2[0]

        config_json = json.loads(json.dumps(cfg.to_dict(), default=str))
    elif args.arm == "a_random":
        policy = world_batched(lambda k, o, s: random_policy(k, o))
        hidden = SMALL.hidden_size
        config_json = {"policy": "random_policy", "seed": args.seed}
    else:
        policy = world_batched(lambda k, o, s: heuristic_policy(k, o, s, env.cfg))
        hidden = SMALL.hidden_size
        config_json = {"policy": "heuristic_policy", "baseline": "HEURISTIC", "seed": args.seed}

    base = args.seed_base or TRAIN_SEED_BASE
    seeds = {
        "train": [base + 100 * (args.seed % 100) + i for i in range(args.episodes)],
        "held_out": [
            max(HOLDOUT_SEED_BASE, base) + 100 * (args.seed % 100) + i for i in range(args.episodes)
        ],
    }
    audit_all, metric_rows = [], []
    for dist in ("train", "held_out"):
        e = env if dist == "train" else held
        horizon = e.cfg.max_steps
        proto = EvalProtocol(args.episodes, horizon, "sampled")
        jit_episode = jax.jit(
            lambda k, h, _p=policy, _e=e, _hidden=hidden: _run_episode_jax(_e, _p, k, h, _hidden),
            static_argnums=1,
        )
        rows = []
        for ep in range(proto.episodes):
            seed = seeds[dist][ep]
            episode = jax.tree.map(np.asarray, jit_episode(jax.random.PRNGKey(seed), horizon))
            ep_rows = agent_episode_rows(
                episode,
                run_id=run_id,
                arm=args.arm,
                eval_distribution=dist,
                episode_index=ep,
                env_seed=seed,
                horizon=horizon,
                mode=proto.mode,
            )
            rows += ep_rows
            audit_all.append(
                dict(
                    episode_audit(
                        ep_rows, episode["trace"], ep, run_id, args.arm, dist, "a_random"
                    ),
                    _dist=dist,
                )
            )
        write_table(
            rows,
            partition_path(out, args.arm, run_id, f"eval_episode_{dist}"),
            EVAL_EPISODE_SCHEMA,
            partition={"arm": args.arm, "run_id": run_id},
        )
        metric_rows += run_metric_rows(
            rows,
            run_id=run_id,
            seed=args.seed,
            distribution=dist,
            env_steps=budget,
            wall_time_s=time.time() - t0,
        )
    for dist in ("train", "held_out"):
        write_table(
            [{k: v for k, v in r.items() if k != "_dist"} for r in audit_all if r["_dist"] == dist],
            partition_path(out, args.arm, run_id, f"reward_audit_{dist}"),
            REWARD_AUDIT_SCHEMA,
            partition={"arm": args.arm, "run_id": run_id},
        )
    by_dist = {
        d: {r["metric"]: r["value"] for r in metric_rows if r["eval_distribution"] == d}
        for d in ("train", "held_out")
    }
    gap = by_dist["train"]["lifespan_rmst_ticks"] - by_dist["held_out"]["lifespan_rmst_ticks"]
    metric_rows.append(
        dict(
            schema_version="0.1.0",
            run_id=run_id,
            seed=args.seed,
            world_id=None,
            update_step=-1,
            env_steps=budget,
            wall_time_s=time.time() - t0,
            metric="generalization_gap_rmst",
            value=float(gap),
            data_label="REAL",
            eval_distribution="train",
            n_units=int(by_dist["train"]["eval_episodes_n"]),
            notes="train RMST minus held-out RMST",
            score_source="observed",
        )
    )
    write_table(
        metric_rows,
        partition_path(out, args.arm, run_id, "run_metrics"),
        RUN_METRICS_SCHEMA,
        partition={"arm": args.arm, "run_id": run_id},
    )
    if metrics:
        curve = training_curve_rows(
            run_id,
            args.arm,
            metrics,
            args.updates or DEFAULT_BUDGET[args.task][1] * env.cfg.num_slots * 128,
        )
        write_table(
            curve,
            partition_path(out, args.arm, run_id, "training_curve"),
            TRAINING_CURVE_SCHEMA,
            partition={"arm": args.arm, "run_id": run_id},
        )
    write_table(
        [
            dict(
                schema_version="0.1.0",
                run_id=run_id,
                arm=args.arm,
                seed=args.seed,
                config_hash=config_hash(config_json),
                git_sha=git_sha(),
                env_seeds_train=seeds["train"],
                env_seeds_heldout=seeds["held_out"],
                agent_step_budget=budget,
                wall_time_s=time.time() - t0,
                hardware=f"{os.cpu_count()}vCPU-cpu-only",
                mock_or_real="mock",
                status="done",
                exclusion_reason=None,
                data_label="REAL",
            )
        ],
        partition_path(out, args.arm, run_id, "run_manifest"),
        RUN_MANIFEST_SCHEMA,
        partition={"arm": args.arm, "run_id": run_id},
    )
    print(f"{run_id}: {time.time() - t0:.0f}s budget={budget}", flush=True)


if __name__ == "__main__":
    main()
