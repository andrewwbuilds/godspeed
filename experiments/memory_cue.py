"""Plan criterion 2.8: memory on M2 cue_memory (T-maze-like), GRU vs feedforward PPO.

A cue at tick 0 marks which of two food sites is real; MOVE is masked for ``cue_delay`` ticks,
then the agent must walk to the real site and CONSUME. Success = the episode's food_consumed
> 0 (chance = 50% for a policy that commits to one site). Unit = independent training run.

    python -m experiments.memory_cue --delay 16 --seeds 0 1 2 3 4 --updates 100 \\
        --out experiments/results/memory_cue_d16.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from agents.config import SMALL
from experiments.survival_baselines import EVAL_SEED_OFFSET, ci95, evaluate_policy
from learning.api import act
from learning.config import PPOConfig, TrainConfig
from learning.train import make_train
from mocks import make_env


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value of Student's t via numerical integration of the density."""
    if not np.isfinite(t):
        return 0.0
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0.0, abs(t), 20001)
    pdf = c * (1 + x**2 / df) ** (-(df + 1) / 2)
    area = float(np.sum((pdf[1:] + pdf[:-1]) * np.diff(x)) / 2)
    return max(0.0, 1.0 - 2.0 * area)


def welch_t(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb) if va + vb > 0 else float("inf")
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1)) if va + vb > 0 else 0
    p = t_two_sided_p(float(t), float(df)) if df > 0 else float("nan")
    return {"t": float(t), "df": float(df), "p_two_sided": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--eval-worlds", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    env = make_env("cue_memory", cue_delay=args.delay)
    ep = env.cfg.max_steps
    out = {
        "meta": {
            "task": "cue_memory",
            "env_config": dataclasses.asdict(env.cfg),
            "args": vars(args),
            "success": "food_consumed > 0 in the episode",
            "chance": 0.5,
            "unit": "independent training run",
            "data_label": "REAL (mock environment)",
        },
        "arms": {},
    }
    for arm, recurrent in (("recurrent_ppo", True), ("feedforward_ppo", False)):
        cfg = TrainConfig(
            agent=SMALL.replace(recurrent=recurrent),
            ppo=PPOConfig(
                num_worlds=args.worlds,
                num_slots=1,
                rollout_len=2 * ep,
                seq_len=ep,
                num_epochs=4,
                num_minibatches=4,
                lr=args.lr,
                total_updates=args.updates,
            ),
        )
        train = jax.jit(make_train(cfg, env, args.updates))
        succ, curves = [], []
        t0 = time.time()
        for seed in args.seeds:
            st, _, m = train(jax.random.PRNGKey(seed))
            curves.append(np.asarray(m["food_per_tick"]).tolist())
            st = st.replace(
                config=cfg.replace(ppo=dataclasses.replace(cfg.ppo, num_worlds=args.eval_worlds)),
                policy_id=jnp.zeros((args.eval_worlds, 1), jnp.int32),
            )

            def pfn(k, obs, info, state, mem, st=st):
                a, mem, _ = act(st, obs, mem, k, reset=info.born)
                return a, mem

            r = evaluate_policy(
                env,
                pfn,
                jax.random.PRNGKey(EVAL_SEED_OFFSET + seed),
                args.eval_worlds,
                ep,
                cfg.agent.hidden_size,
            )
            succ.append(float(np.mean(r["food_per_slot"] > 0)))
            print(arm, seed, "success", succ[-1], flush=True)
        out["arms"][arm] = {
            "success_rate": ci95(succ),
            "wall_clock_s": time.time() - t0,
            "food_per_tick_curves": curves,
        }
    rec = out["arms"]["recurrent_ppo"]["success_rate"]["runs"]
    ff = out["arms"]["feedforward_ppo"]["success_rate"]["runs"]
    out["welch_recurrent_minus_feedforward"] = welch_t(rec, ff)
    out["criterion_2_8"] = {
        "gru_ge_0.9_in_4_of_5": int(sum(x >= 0.9 for x in rec)) >= 4,
        "ff_le_0.6_all": all(x <= 0.6 for x in ff),
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))
    for arm, r in out["arms"].items():
        s = r["success_rate"]
        print(f"{arm}: success {s['mean']:.3f} ± {s['ci95']:.3f} runs={s['runs']}")


if __name__ == "__main__":
    main()
