"""Experiment 1, evolution-only at larger candidate budgets: is 4.57 food/slot a ceiling?

AND-21 measured OpenES at 4.57 +- 1.53 food/slot on the production controller with 640 candidate
evaluations per run (16 population x 40 generations) and 1,024 slot-steps of environment per
candidate, for 655,360 slot-steps per seed. That is the PPO arms' agent-step budget but only 640
candidate evaluations, so a low score could mean either "evolution has little to find at this
budget" or "evolution was given too few candidates". This script separates the two by moving the
candidate count with the agent-step budget held fixed where possible.

Points (num_slots = 8, so slot-steps per candidate = worlds x horizon x 8):

    arm            pop  gens  worlds  horizon  candidates  slot-steps/cand  slot-steps/run
    c640_p1024      16    40    4       32        640          1024            655,360
    c2560_p256      32    80    1       32       2560           256            655,360  (parity)
    c2560_p1024     32    80    4       32       2560          1024          2,621,440  (4x budget)
    c10240_p256     64   160    1       32      10240           256          2,621,440  (4x budget)

Four candidates cannot be had at exactly 655,360 slot-steps without cutting each candidate's
evaluation below one 256-tick survival unit, so the 4x-candidate/4x-budget arm pays for the extra
candidates with extra environment steps instead; both budgets are reported per arm and the fit is
reported both over candidates at fixed budget (c640_p1024 vs c2560_p256) and over candidates with
per-candidate evaluation held at 256 steps (c2560_p256 vs c10240_p256).

Method and evaluation are those of `experiments.exp1.evolution_arm` (OpenES, sigma 0.05, lr 0.02,
frozen policy then 32 held-out episodes of 256 ticks on environment seeds 5000+). OpenES is the
method that reached 4.57; the GA is not re-swept here.

    python -m experiments.exp1.evolution_budget --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agents.config import SMALL
from experiments.exp1.evolution_arm import (
    HELDOUT_SEED_BASE,
    TRAIN_SEED_BASE,
    ci95,
    episode_metrics,
    make_config,
    make_eval_policy_fn,
    make_fitness,
    slot_steps,
)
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
from learning.evolution.optimizers import OpenES, evolve
from learning.policy import init_single
from mocks import make_env

OUT_DIR = os.path.join("benchmarks", "learning", "results")
RUNS_DIR = os.path.join("experiments", "exp1", "runs")

POINTS = {
    "c640_p1024": dict(pop=16, gens=40, worlds=4, horizon=32),
    "c2560_p256": dict(pop=32, gens=80, worlds=1, horizon=32),
    "c2560_p1024": dict(pop=32, gens=80, worlds=4, horizon=32),
    "c10240_p256": dict(pop=64, gens=160, worlds=1, horizon=32),
}
SIGMA = 0.05
ES_LR = 0.02


def point_budget(p, num_slots: int) -> tuple[int, int]:
    """(candidate evaluations, total slot-steps) for one point."""
    cand = p["pop"] * p["gens"]
    steps = slot_steps(p["pop"], p["gens"], p["worlds"], p["horizon"], num_slots)
    return cand, steps


def run_point(arm: str, p: dict, seeds, env, args, done=(), partial=None) -> list[dict]:
    cand, steps = point_budget(p, env.cfg.num_slots)
    per_cand = steps // cand
    fitness = make_fitness(env, p["worlds"], p["horizon"])
    rows = []
    for seed in seeds:
        if (arm, seed) in done:
            continue
        run_id = f"openes-s{seed}"
        t0 = time.time()
        k_init, k_train = jax.random.split(jax.random.PRNGKey(TRAIN_SEED_BASE + seed))
        template = init_single(SMALL, k_init)
        strategy = OpenES(template, pop_size=p["pop"], sigma=SIGMA, learning_rate=ES_LR)
        state, _ = evolve(strategy, fitness, template, k_train, p["gens"])
        params = jax.tree.map(lambda x: x[None], strategy.params(state))

        cfg = make_config(env, args.episodes)
        env_seeds = [HELDOUT_SEED_BASE + 1000 * seed + i for i in range(args.episodes)]
        tables = evaluate_run(
            env,
            make_eval_policy_fn(cfg, params),
            f"{arm}-s{seed}",
            arm,
            seed,
            {"held_out": EvalProtocol(episodes=args.episodes, horizon=args.horizon_eval)},
            SMALL.hidden_size,
            {"held_out": env_seeds},
        )
        eval_rows = tables["held_out"]
        write_table(
            eval_rows,
            partition_path(args.runs_dir, arm, run_id, "eval_episode_held_out"),
            EVAL_EPISODE_SCHEMA,
            partition={"arm": arm, "run_id": run_id},
        )
        m = episode_metrics(eval_rows)
        wall = time.time() - t0
        row = {
            "arm": arm,
            "seed": seed,
            "pop_size": p["pop"],
            "generations": p["gens"],
            "worlds_per_candidate": p["worlds"],
            "horizon": p["horizon"],
            "candidates": cand,
            "slot_steps_per_candidate": per_cand,
            "agent_step_budget": steps,
            "food_per_slot": m["food_per_slot"],
            "mean_lifespan_ticks": m["mean_lifespan_ticks"],
            "censored_frac": m["censored_frac"],
            "wall_time_s": wall,
            "env_seeds_heldout": env_seeds,
        }
        rows.append(row)
        if partial is not None:
            with open(partial, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    if not rows:
        return rows
    write_table(
        [
            {
                "schema_version": "0.1.0",
                "run_id": f"openes-s{r['seed']}",
                "arm": arm,
                "seed": r["seed"],
                "config_hash": config_hash(
                    {"arm": arm, "sigma": SIGMA, "lr": ES_LR, **{k: p[k] for k in p}}
                ),
                "git_sha": git_sha(),
                "env_seeds_train": [TRAIN_SEED_BASE + r["seed"]],
                "env_seeds_heldout": r["env_seeds_heldout"],
                "agent_step_budget": r["agent_step_budget"],
                "wall_time_s": float(r["wall_time_s"]),
                "hardware": f"cpu x{os.cpu_count()} {platform.machine()}",
                "mock_or_real": "mock",
                "status": "ok",
                "exclusion_reason": "",
                "data_label": "REAL",
            }
            for r in rows
        ],
        partition_path(args.runs_dir, arm, "all", "run_manifest"),
        RUN_MANIFEST_SCHEMA,
        partition={"arm": arm},
    )
    return rows


def paired(rows, arm_a: str, arm_b: str) -> dict | None:
    """Per-seed paired difference arm_b - arm_a, same seeds."""
    a = {r["seed"]: r["food_per_slot"] for r in rows if r["arm"] == arm_a}
    b = {r["seed"]: r["food_per_slot"] for r in rows if r["arm"] == arm_b}
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return None
    d = ci95([b[s] - a[s] for s in seeds])
    return {**d, "comparison": f"{arm_b} - {arm_a}", "per_seed_diff": [b[s] - a[s] for s in seeds]}


def regress(rows: list[dict]) -> dict | None:
    """OLS food_per_slot ~ 1 + log2(agent steps) + log2(candidates), one row per run."""
    if len(rows) < 4:
        return None
    X = np.column_stack(
        [
            np.ones(len(rows)),
            np.log2([r["agent_step_budget"] for r in rows]),
            np.log2([r["candidates"] for r in rows]),
        ]
    )
    y = np.array([r["food_per_slot"] for r in rows])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(rows) - X.shape[1]
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tss = float(np.sum((y - y.mean()) ** 2))
    return {
        "model": "food_per_slot ~ 1 + log2(agent_step_budget) + log2(candidates)",
        "per_doubling": {
            "agent_steps": {
                "coef": float(beta[1]),
                "ci95": float(1.96 * se[1]),
            },
            "candidates": {"coef": float(beta[2]), "ci95": float(1.96 * se[2])},
        },
        "r2": 1.0 - float(resid @ resid) / tss if tss > 0 else float("nan"),
        "n_runs": len(rows),
        "dof": dof,
    }


def fit(rows: list[dict]) -> dict:
    by_arm = {}
    for arm in POINTS:
        sel = [r for r in rows if r["arm"] == arm]
        if not sel:
            continue
        vals = [r["food_per_slot"] for r in sel]
        by_arm[arm] = {
            **ci95(vals),
            "candidates": sel[0]["candidates"],
            "slot_steps_per_candidate": sel[0]["slot_steps_per_candidate"],
            "agent_step_budget": sel[0]["agent_step_budget"],
            "lifespan": ci95([r["mean_lifespan_ticks"] for r in sel]),
        }
    fits = {}
    for a, b in (("c640_p1024", "c2560_p256"), ("c2560_p256", "c10240_p256")):
        if a in by_arm and b in by_arm:
            fits[f"paired_{b}_minus_{a}"] = paired(rows, a, b)
    fits["multiple_regression"] = regress(rows)
    return {"by_arm": by_arm, "fits": fits}


def markdown(f: dict, command: str, seeds) -> str:
    lines = [
        command,
        "",
        "### Evolution-only at larger candidate budgets (mock M1 food collection)",
        "",
        f"OpenES on the production SMALL recurrent actor-critic (114,544 parameters), "
        f"{len(seeds)} seeds per arm, frozen evaluation on 32 held-out episodes of 256 ticks "
        "(environment seeds 5000+, never seen in training). Experimental unit = run; CIs are "
        "1.96 x sd / sqrt(n). Every candidate evaluation is real environment interaction, so "
        "`agent-step budget` is the total environment steps the arm was allowed.",
        "",
        "| arm | candidates | slot-steps per candidate | agent-step budget | food/slot | lifespan "
        "ticks |",
        "|---|---|---|---|---|---|",
    ]
    for arm, s in f["by_arm"].items():
        lines.append(
            f"| {arm} | {s['candidates']} | {s['slot_steps_per_candidate']} | "
            f"{s['agent_step_budget']:,} | {s['mean']:.3f} +- {s['ci95']:.3f} | "
            f"{s['lifespan']['mean']:.1f} +- {s['lifespan']['ci95']:.1f} |"
        )
    lines += [
        "",
        "Paired per-seed contrasts (same seeds in both arms, so run-to-run spread cancels):",
        "",
        "| contrast | mean difference (food/slot) | 95% CI | n | budget parity |",
        "|---|---|---|---|---|",
    ]
    for fit_ in f["fits"].values():
        if not fit_ or "comparison" not in fit_:
            continue
        a, b = fit_["comparison"].split(" - ")
        arms = f["by_arm"]
        same = arms[a]["agent_step_budget"] == arms[b]["agent_step_budget"]
        budget = format(arms[b]["agent_step_budget"], ",")
        parity = "same budget " + budget if same else "budget differs"
        lines.append(
            f"| {fit_['comparison']} | {fit_['mean']:+.3f} | +-{fit_['ci95']:.3f} | "
            f"{fit_['n']} | {parity} |"
        )
    reg = f["fits"].get("multiple_regression")
    if reg:
        lines += [
            "",
            f"Multiple regression over all {reg['n_runs']} runs "
            "(`food/slot ~ 1 + log2(agent steps) + log2(candidates)`), R^2 "
            f"{reg['r2']:.3f}: each doubling of the agent-step budget is worth "
            f"{reg['per_doubling']['agent_steps']['coef']:+.3f} +- "
            f"{reg['per_doubling']['agent_steps']['ci95']:.3f} food/slot; each doubling of the "
            "candidate count, at fixed steps per candidate, is worth "
            f"{reg['per_doubling']['candidates']['coef']:+.3f} +- "
            f"{reg['per_doubling']['candidates']['ci95']:.3f} food/slot.",
        ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="food_collection")
    p.add_argument("--arms", nargs="+", default=list(POINTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--horizon-eval", type=int, default=256)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--runs-dir", default=RUNS_DIR)
    args = p.parse_args(argv)

    env = make_env(args.task)
    os.makedirs(args.out_dir, exist_ok=True)
    partial = os.path.join(args.out_dir, "evolution_budget.partial.jsonl")
    rows, done = [], set()
    if os.path.exists(partial):
        with open(partial) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        done = {(r["arm"], r["seed"]) for r in rows}
    for arm in args.arms:
        rows.extend(run_point(arm, POINTS[arm], args.seeds, env, args, done=done, partial=partial))
    f = fit(rows)
    command = (
        f"python -m experiments.exp1.evolution_budget --seeds {' '.join(map(str, args.seeds))}"
    )
    pq.write_table(
        pa.Table.from_pylist(rows), os.path.join(args.out_dir, "evolution_budget.parquet")
    )
    payload = {
        "command": command,
        "points": POINTS,
        "sigma": SIGMA,
        "es_lr": ES_LR,
        "seeds": args.seeds,
        **f,
        "data_label": "MEASURED on mock M1 food_collection; not the production simulation",
    }
    with open(os.path.join(args.out_dir, "evolution_budget.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    md = markdown(f, command, args.seeds)
    with open(os.path.join(args.out_dir, "evolution_budget.md"), "w") as fh:
        fh.write(md)
    print(md)
    return payload


if __name__ == "__main__":
    main()
