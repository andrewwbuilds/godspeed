"""Simulation throughput benchmark.

Measures, separately for each configuration:
    * compile time of a jitted ``lax.scan`` rollout (first call minus a warm call)
    * steady-state world ticks per second (all batched worlds)
    * agent transitions per second (living agents x ticks)
    * world-state memory footprint (bytes of all state leaves)

The policy is the ``random_policy`` fixture, which runs inside the scan, so
the numbers include observation and mask construction (the full
environment loop a learner would see) but no neural network.

Usage:
    python benchmarks/simulation/bench_step.py --quick
    python benchmarks/simulation/bench_step.py --out benchmarks/simulation/results/cpu.json

Only report numbers produced by running this script. Projections for other
hardware must be labelled as such.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from simulation import fixtures  # noqa: E402
from simulation import observe as obs_mod  # noqa: E402
from simulation.config import WorldConfig  # noqa: E402
from simulation.env import _reset, _step  # noqa: E402


def build(cfg: WorldConfig, worlds: int, steps: int):
    def body(carry, _):
        st, key = carry
        key, kp, ks = jax.random.split(key, 3)
        o = obs_mod.observe(cfg, st)
        a = fixtures.random_policy(o, kp)
        st, tr, _, _ = _step(cfg, st, a, ks)
        return (st, key), st.agents.alive.sum()

    def rollout(state, key):
        (state, _), pop = jax.lax.scan(body, (state, key), None, length=steps)
        return state, pop

    reset = jax.jit(jax.vmap(lambda k: _reset(cfg, k)))
    run = jax.jit(jax.vmap(rollout))
    return reset, run


def bench(size: int, agents: int, worlds: int, steps: int, repeats: int) -> dict:
    cfg = WorldConfig(height=size, width=size, max_agents=agents,
                      initial_agents=max(agents // 4, 1), max_objects=max(agents, 64),
                      initial_object_fraction=0.1)
    reset, run = build(cfg, worlds, steps)
    keys = jax.random.split(jax.random.PRNGKey(0), worlds)
    state = jax.block_until_ready(reset(keys))
    rkeys = jax.random.split(jax.random.PRNGKey(1), worlds)

    t0 = time.perf_counter()
    out = jax.block_until_ready(run(state, rkeys))
    first = time.perf_counter() - t0
    times = []
    pops = []
    for r in range(repeats):
        rk = jax.random.split(jax.random.PRNGKey(10 + r), worlds)
        t0 = time.perf_counter()
        out = jax.block_until_ready(run(state, rk))
        times.append(time.perf_counter() - t0)
        pops.append(float(np.asarray(out[1]).mean()))
    steady = float(np.median(times))
    state_bytes = sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(state)) // worlds
    ticks = worlds * steps
    mean_pop = float(np.mean(pops))
    return {
        "world": f"{size}x{size}",
        "max_agents": agents,
        "worlds": worlds,
        "steps": steps,
        "compile_s": round(first - steady, 3),
        "steady_s": round(steady, 4),
        "world_ticks_per_s": round(ticks / steady, 1),
        "mean_living_agents": round(mean_pop, 1),
        "agent_transitions_per_s": round(ticks * mean_pop / steady, 1),
        "slot_transitions_per_s": round(ticks * agents / steady, 1),
        "state_bytes_per_world": int(state_bytes),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="small matrix for CI / laptops")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=str, default="")
    args = p.parse_args()
    if args.quick:
        matrix = [(32, 64, 1), (64, 64, 1), (64, 64, 8)]
    else:
        matrix = [(32, 64, 1), (64, 64, 1), (128, 64, 1), (128, 256, 1), (256, 256, 1),
                  (64, 64, 8), (64, 64, 32), (128, 256, 8)]
    results = []
    for size, agents, worlds in matrix:
        r = bench(size, agents, worlds, args.steps, args.repeats)
        print(json.dumps(r), flush=True)
        results.append(r)
    meta = {
        "kind": "measured",
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "jax_version": jax.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "policy": "random_policy fixture (in-scan)",
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
