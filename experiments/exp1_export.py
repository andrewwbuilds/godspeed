"""Experiment 1 export: the five tables docs/analytics/exp1_analysis_plan.md §2 asks for.

The learning engine emits `eval_episode` (per agent-episode), `run_manifest`,
`training_curve` and `reward_audit` rows, Hive-partitioned as
`<out>/runs/arm=<arm>/run_id=<run_id>/<table>.parquet`. `run_metrics` is the analysis
workstream's table (it reduces `eval_episode`); the engine does not compute it.

    python -m experiments.exp1_export --task food_collection --runs 2 --updates 40 \\
        --arms a_random b_heuristic c_ff_ppo d_gru_ppo --out experiments/exp1

Arms follow the plan's naming: a_random, b_heuristic (HEURISTIC BASELINE, privileged),
c_ff_ppo, d_gru_ppo. Evaluation: E episodes x A slots per distribution, sampled actions
(primary protocol); `--greedy` adds the greedy secondary tables.
"""

from __future__ import annotations

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from agents.baselines import heuristic_policy, random_policy
from agents.config import SMALL
from learning.api import act
from learning.config import PPOConfig, RewardConfig, TrainConfig
from learning.eval_export import (
    DATA_LABEL,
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
from learning.train import make_train
from mocks import make_env

PPO_ARMS = {"c_ff_ppo": False, "d_gru_ppo": True}
TRAIN_SEED_BASE, HOLDOUT_SEED_BASE = 1000, 5000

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


def world_batched(fn):
    """Adapt a baseline that expects a [W, A, ...] batch to one world ([A, ...])."""

    def policy(key, obs, info, state, mem):
        ob = jax.tree.map(lambda x: x[None], obs)
        st = jax.tree.map(lambda x: x[None], state)
        return jax.tree.map(lambda x: x[0], fn(key, ob, st)), mem

    return policy


def learned_config(env, recurrent: bool, args) -> TrainConfig:
    return TrainConfig(
        agent=SMALL.replace(recurrent=recurrent),
        ppo=PPOConfig(
            num_worlds=args.worlds,
            num_slots=env.cfg.num_slots,
            rollout_len=args.rollout_len,
            seq_len=args.seq_len,
            num_epochs=args.epochs,
            num_minibatches=args.minibatches,
            total_updates=args.updates,
        ),
        reward=RewardConfig(kind=args.reward),
    )


def training_curve_rows(run_id: str, arm: str, metrics: dict, agent_steps_per_update: int):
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
            if metric not in metrics:
                continue
            rows.append(
                dict(
                    schema_version="0.1.0",
                    run_id=run_id,
                    arm=arm,
                    update_step=step,
                    env_steps=(step + 1),
                    agent_steps=(step + 1) * agent_steps_per_update,
                    metric=metric,
                    value=float(np.asarray(metrics[metric])[step]),
                    data_label=DATA_LABEL,
                )
            )
    return rows


def audit_rows(rows: list[dict], run_id: str, arm: str, distribution: str, reference_arm: str):
    """Reward-audit aggregates per episode from the engine's own action/energy accounting."""
    by_ep: dict[int, list[dict]] = {}
    for r in rows:
        by_ep.setdefault(r["episode_index"], []).append(r)
    out = []
    for ep, rs in sorted(by_ep.items()):
        ticks = sum(r["lifetime_ticks"] for r in rs)
        moved = sum(r["n_moves"] for r in rs)
        gained = sum(r["energy_gained"] for r in rs)
        spent = sum(r["energy_spent"] for r in rs)
        deaths = [r for r in rs if r["deaths"]]
        out.append(
            dict(
                schema_version="0.1.0",
                run_id=run_id,
                arm=arm,
                eval_distribution=distribution,
                episode_index=ep,
                # the mock reports energy_delta only: spend is its negative part, so the residual
                # is zero by construction for food_collection and non-zero where damage is hidden
                energy_ledger_error=float(
                    gained - spent + sum(r["end_energy"] - r["start_energy"] for r in rs)
                ),
                noop_fraction=float(1.0 - moved / ticks) if ticks else float("nan"),
                action_ngram_top10="[]",
                inventory_saturation=float("nan"),
                death_at_low_energy_rate=float(np.mean([r["end_energy"] <= 0.05 for r in deaths]))
                if deaths
                else 0.0,
                reference_arm=reference_arm,
                notes="n-gram and inventory fields unavailable: not exposed by the mock",
                data_label=DATA_LABEL,
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="food_collection")
    ap.add_argument(
        "--arms", nargs="+", default=["a_random", "b_heuristic", "c_ff_ppo", "d_gru_ppo"]
    )
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--reward", default="survival")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--out", default="experiments/exp1")
    args = ap.parse_args()

    env = make_env(args.task)
    horizon = env.cfg.max_steps
    sha = git_sha()
    hardware = f"{os.cpu_count()}vCPU-cpu-only"
    protocols = {
        "train": EvalProtocol(args.episodes, horizon, "sampled"),
        # the mock has no separate held-out distribution: held_out = unseen environment seeds
        "held_out": EvalProtocol(args.episodes, horizon, "sampled"),
    }
    if args.greedy:
        protocols["train_greedy"] = EvalProtocol(args.episodes, horizon, "greedy")

    def seed_block(base: int, run: int) -> list[int]:
        """Each run evaluates its own episode block; run r uses the same block in every arm,
        so arms stay paired run-by-run while runs stay independent (plan §2a)."""
        return [base + 100 * run + i for i in range(args.episodes)]

    for arm in args.arms:
        for run in range(args.runs):
            t0 = time.time()
            seed = TRAIN_SEED_BASE + run
            run_id = f"{arm}-{seed}"
            metrics, slots_used = {}, 0
            if arm in PPO_ARMS:
                cfg = learned_config(env, PPO_ARMS[arm], args)
                train = jax.jit(make_train(cfg, env, args.updates))
                st, _, metrics = train(jax.random.PRNGKey(seed))
                st = st.replace(policy_id=jnp.zeros((1, env.cfg.num_slots), jnp.int32))
                hidden = cfg.agent.hidden_size
                slots_used = args.updates * args.rollout_len * args.worlds * env.cfg.num_slots

                def policy(key, obs, info, state, mem, st=st):
                    ob = jax.tree.map(lambda x: x[None], obs)
                    a, mem2, _ = act(st, ob, mem[None], key, reset=info.born[None])
                    return jax.tree.map(lambda x: x[0], a), mem2[0]

                params_json = cfg.to_dict()
            elif arm == "a_random":
                policy = world_batched(lambda k, o, s: random_policy(k, o))
                hidden = SMALL.hidden_size
                params_json = {"policy": "random_policy"}
            elif arm == "b_heuristic":
                policy = world_batched(lambda k, o, s: heuristic_policy(k, o, s, env.cfg))
                hidden = SMALL.hidden_size
                params_json = {"policy": "heuristic_policy", "label": "HEURISTIC BASELINE"}
            else:
                raise ValueError(f"unknown arm {arm!r}")

            jit_episode = jax.jit(
                lambda k, h, _p=policy, _hidden=hidden: _run_episode_jax(env, _p, k, h, _hidden),
                static_argnums=1,
            )
            seeds = {
                "train": seed_block(TRAIN_SEED_BASE, run),
                "held_out": seed_block(HOLDOUT_SEED_BASE, run),
            }
            manifest_dist = {"train": seeds["train"], "held_out": seeds["held_out"]}
            for dist, proto in protocols.items():
                rows = []
                base = seeds["held_out"] if dist == "held_out" else seeds["train"]
                for ep in range(proto.episodes):
                    episode = jax.tree.map(
                        np.asarray, jit_episode(jax.random.PRNGKey(base[ep]), horizon)
                    )
                    rows += agent_episode_rows(
                        episode,
                        run_id=run_id,
                        arm=arm,
                        eval_distribution=dist,
                        episode_index=ep,
                        env_seed=base[ep],
                        horizon=horizon,
                        mode=proto.mode,
                    )
                write_table(
                    rows,
                    partition_path(
                        os.path.join(args.out, "runs"), arm, run_id, f"eval_episode_{dist}"
                    ),
                    EVAL_EPISODE_SCHEMA,
                    partition={"arm": arm, "run_id": run_id},
                )
                write_table(
                    audit_rows(rows, run_id, arm, dist, "a_random"),
                    partition_path(
                        os.path.join(args.out, "runs"), arm, run_id, f"reward_audit_{dist}"
                    ),
                    REWARD_AUDIT_SCHEMA,
                    partition={"arm": arm, "run_id": run_id},
                )
            if metrics:
                curve = training_curve_rows(
                    run_id, arm, metrics, args.rollout_len * args.worlds * env.cfg.num_slots
                )
                write_table(
                    curve,
                    partition_path(os.path.join(args.out, "runs"), arm, run_id, "training_curve"),
                    TRAINING_CURVE_SCHEMA,
                    partition={"arm": arm, "run_id": run_id},
                )
            write_table(
                [
                    dict(
                        schema_version="0.1.0",
                        run_id=run_id,
                        arm=arm,
                        seed=seed,
                        config_hash=config_hash(params_json),
                        git_sha=sha,
                        env_seeds_train=manifest_dist["train"],
                        env_seeds_heldout=manifest_dist["held_out"],
                        agent_step_budget=slots_used,
                        wall_time_s=time.time() - t0,
                        hardware=hardware,
                        mock_or_real="mock",
                        status="done",
                        exclusion_reason=None,
                        data_label=DATA_LABEL,
                    )
                ],
                partition_path(os.path.join(args.out, "runs"), arm, run_id, "run_manifest"),
                RUN_MANIFEST_SCHEMA,
                partition={"arm": arm, "run_id": run_id},
            )
            print(f"{run_id}: {time.time() - t0:.0f}s slots={slots_used}", flush=True)


if __name__ == "__main__":
    main()
