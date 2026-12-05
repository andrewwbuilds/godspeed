"""Measure random vs HEURISTIC BASELINE on every mock task (world = experimental unit).

Usage: python benchmarks/learning/baseline_gap.py [--worlds 16] [--steps 256] [--seeds 0 1 2]

Each seed runs ``--worlds`` independent worlds for min(``--steps``, task max_steps) ticks
without reset. food/slot = food units eaten per agent slot over the rollout. Reports
per-world means with SD and a normal-approximation 95% CI over all worlds (n = worlds x seeds).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from agents.baselines.evaluate import POLICIES, rollout_metrics, summarize
from mocks import make_env

TASKS = (
    "food_collection",
    "obstacle_navigation",
    "partial_observability",
    "delayed_reward",
    "multi_agent",
    "cue_memory",
    "information_sharing",
    "information_sharing_rival",
    "reproduction",
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = p.parse_args()
    results = []
    for task in TASKS:
        env = make_env(task)
        steps = min(args.steps, env.cfg.max_steps)
        for policy in POLICIES:
            per = {}
            for seed in args.seeds:
                m = rollout_metrics(env, policy, args.worlds, steps, seed)
                for k, v in m.items():
                    per.setdefault(k, []).append(v)
            row = {"task": task, "policy": policy, "steps": steps}
            row.update({k: summarize(np.concatenate(v)) for k, v in per.items()})
            print(json.dumps(row), flush=True)
            results.append(row)
    cmd = (
        f"python benchmarks/learning/baseline_gap.py --worlds {args.worlds} "
        f"--steps {args.steps} --seeds {' '.join(map(str, args.seeds))}"
    )
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "baseline_gap.json"), "w") as f:
        json.dump({"command": cmd, "results": results}, f, indent=2)
    lines = [
        "| task | policy | ticks | food/slot (mean ± 95% CI) | alive frac | deaths/world | n |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        fa, al, de = r["food_per_agent"], r["mean_alive_frac"], r["deaths"]
        name = "HEURISTIC BASELINE" if r["policy"] == "heuristic" else "random (masked uniform)"
        lines.append(
            f"| {r['task']} | {name} | {r['steps']} | {fa['mean']:.2f} ± {fa['ci95']:.2f} | "
            f"{al['mean']:.3f} | {de['mean']:.2f} | {fa['n']} |"
        )
    with open(os.path.join(args.out, "baseline_gap.md"), "w") as f:
        f.write(f"Measured with `{cmd}`.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
