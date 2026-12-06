"""Benchmark mock-env throughput (CPU). Measured, not projected.

Usage: python benchmarks/learning/bench_mock_env.py [--steps 256] [--repeats 3] [--out DIR]

For each W (worlds) x A (agent slots) it times a jitted ``lax.scan`` of ``--steps`` calls to
``step_autoreset_batch`` on the food_collection task in two modes:
- ``env_only``: a fixed action pytree (sampled once by the random policy) is fed every tick
  (a checksum over every observation tensor is taken each tick so XLA cannot skip building
  observations);
- ``env+random``: the uniform-random masked policy samples actions every tick.
Reports compile time and the median over repeats of world-steps/s and agent-steps/s
(world-steps x A, counting every slot).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import jax
import numpy as np

from agents.baselines import random_policy
from mocks import make_env


def bench(W: int, A: int, steps: int, repeats: int, mode: str, seed: int = 0) -> dict:
    env = make_env("food_collection", num_slots=A, initial_agents=A, max_steps=steps)

    def run(key):
        k0, key = jax.random.split(key)
        state, obs, _ = env.reset_batch(k0, W)
        fixed = random_policy(jax.random.key(1), obs)

        def body(carry, k):
            state, obs = carry
            ka, ks = jax.random.split(k)
            act = random_policy(ka, obs) if mode == "env+random" else fixed
            state, obs, info, _ = env.step_autoreset_batch(state, act, ks)
            checksum = (
                obs.spatial_grid.sum()
                + obs.nearby_agents.sum()
                + obs.nearby_objects.sum()
                + obs.received_signal_features.sum()
            )
            return (state, obs), info.alive.sum() + checksum

        (state, _), alive = jax.lax.scan(body, (state, obs), jax.random.split(key, steps))
        return alive.sum() + state.tick.sum()

    fn = jax.jit(run)
    t0 = time.perf_counter()
    fn(jax.random.key(seed)).block_until_ready()
    compile_s = time.perf_counter() - t0
    times = []
    for r in range(repeats):
        t0 = time.perf_counter()
        fn(jax.random.key(seed + r + 1)).block_until_ready()
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    return {
        "W": W,
        "A": A,
        "mode": mode,
        "steps": steps,
        "compile_plus_first_run_s": round(compile_s, 3),
        "median_run_s": round(med, 4),
        "world_steps_per_s": round(W * steps / med, 1),
        "agent_steps_per_s": round(W * A * steps / med, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = p.parse_args()
    rows = []
    for mode in ("env_only", "env+random"):
        for A in (8, 32):
            for W in (1, 16, 64):
                row = bench(W, A, args.steps, args.repeats, mode)
                print(json.dumps(row), flush=True)
                rows.append(row)
    meta = {
        "command": "python benchmarks/learning/bench_mock_env.py "
        f"--steps {args.steps} --repeats {args.repeats}",
        "task": "food_collection",
        "jax": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "mock_env_throughput.json"), "w") as f:
        json.dump({"meta": meta, "results": rows}, f, indent=2)
    lines = [
        "| mode | W | A | world-steps/s | agent-steps/s | compile+first run (s) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['W']} | {r['A']} | {r['world_steps_per_s']:,.0f} | "
            f"{r['agent_steps_per_s']:,.0f} | {r['compile_plus_first_run_s']} |"
        )
    with open(os.path.join(args.out, "mock_env_throughput.md"), "w") as f:
        f.write(
            f"Measured with `{meta['command']}` on {meta['devices']} "
            f"({meta['cpu_count']} CPUs), jax {meta['jax']}.\n\n" + "\n".join(lines) + "\n"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
