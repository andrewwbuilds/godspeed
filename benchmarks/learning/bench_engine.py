"""CPU benchmarks of the recurrent actor-critic and IPPO engine.

Each configuration runs in a fresh subprocess so compile time and peak RSS are clean.
Measured: compile time (act, rollout+update), inference throughput (policy only, random
contract-shaped observations), agent-transitions/s of rollouts (policy + env), PPO update
duration, peak RSS. GPU numbers are NOT measured (no GPU on the dev machine).

    python benchmarks/learning/bench_engine.py --out benchmarks/learning/results_cpu.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

GRID_H = (32, 64, 128, 256)
GRID_A = (8, 32, 128)


def run_one(hidden: int, slots: int, worlds: int, rollout_len: int, env_name: str) -> dict:
    import resource

    import jax

    from agents.config import AgentConfig
    from agents.network import param_count
    from learning.api import act, initialize_policy
    from learning.config import PPOConfig, TrainConfig
    from learning.ppo import ppo_update
    from learning.rollout import collect_rollout, reset_envs

    env = make_env(env_name, slots)
    cfg = TrainConfig(
        agent=AgentConfig(hidden_size=hidden),
        ppo=PPOConfig(
            num_worlds=worlds,
            num_slots=slots,
            rollout_len=rollout_len,
            seq_len=min(32, rollout_len),
            num_minibatches=4,
            num_epochs=4,
        ),
    )
    st = initialize_policy(cfg, jax.random.PRNGKey(0))
    res = {
        "hidden": hidden,
        "slots": slots,
        "worlds": worlds,
        "rollout_len": rollout_len,
        "params": param_count(jax.tree.map(lambda x: x[0], st.params)),
        "env": env_name,
    }

    rs = reset_envs(env, jax.random.PRNGKey(1), worlds)
    obs, mem = rs.obs, st.memory
    t = time.perf_counter()
    jax.block_until_ready(act(st, obs, mem, jax.random.PRNGKey(2)))
    res["compile_act_s"] = time.perf_counter() - t
    reps = 20
    t = time.perf_counter()
    for i in range(reps):
        out = act(st, obs, mem, jax.random.PRNGKey(i))
    jax.block_until_ready(out)
    dt = (time.perf_counter() - t) / reps
    res["inference_agent_steps_per_s"] = worlds * slots / dt

    roll = jax.jit(lambda s, r, k: collect_rollout(s, r, env, k))
    upd = jax.jit(ppo_update)
    t = time.perf_counter()
    st2, rs2, traj, _ = jax.block_until_ready(roll(st, rs, jax.random.PRNGKey(3)))
    res["compile_rollout_s"] = time.perf_counter() - t
    t = time.perf_counter()
    jax.block_until_ready(upd(st2, traj, jax.random.PRNGKey(4)))
    res["compile_update_s"] = time.perf_counter() - t

    t = time.perf_counter()
    st3, rs3, traj, _ = jax.block_until_ready(roll(st2, rs2, jax.random.PRNGKey(5)))
    roll_s = time.perf_counter() - t
    t = time.perf_counter()
    jax.block_until_ready(upd(st3, traj, jax.random.PRNGKey(6)))
    upd_s = time.perf_counter() - t
    n = rollout_len * worlds * slots
    res["rollout_s"] = roll_s
    res["rollout_agent_transitions_per_s"] = n / roll_s
    res["update_s"] = upd_s
    res["train_step_s"] = roll_s + upd_s
    res["train_agent_transitions_per_s"] = n / (roll_s + upd_s)
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return res


def make_env(name: str, slots: int):
    from mocks import make_env as mk

    return mk(
        name,
        num_slots=slots,
        initial_agents=slots,
        initial_food=min(24, slots + 8),
        max_food=min(24, slots + 8),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/learning/results_cpu.json")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--rollout-len", type=int, default=64)
    ap.add_argument("--env", default="food_collection")
    ap.add_argument("--hidden", type=int, nargs="*", default=list(GRID_H))
    ap.add_argument("--slots", type=int, nargs="*", default=list(GRID_A))
    ap.add_argument("--one", nargs=2, type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(
            json.dumps(run_one(args.one[0], args.one[1], args.worlds, args.rollout_len, args.env))
        )
        return
    rows = []
    for a in args.slots:
        for h in args.hidden:
            cmd = [
                sys.executable,
                __file__,
                "--one",
                str(h),
                str(a),
                "--worlds",
                str(args.worlds),
                "--rollout-len",
                str(args.rollout_len),
                "--env",
                args.env,
            ]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
            row = json.loads(out.stdout.strip().splitlines()[-1])
            rows.append(row)
            print(json.dumps(row), flush=True)
    import jax

    meta = {
        "machine": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "gpu": "not measured",
        "command": " ".join(sys.argv),
    }
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
