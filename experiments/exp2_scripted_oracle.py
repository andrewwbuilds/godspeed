"""Scripted oracle follower: does the M5 survival preset pay for knowing the patch direction?

PRIVILEGED BASELINE, not a learned agent and not a result about communication: a hard-coded
listener that moves in the compass direction the oracle-message channel writes into
``received_signals[0]`` (0..7 = N..NW, 8 = on the patch), and does nothing else. It exists to
separate two questions:

* does the *environment* pay for the information? (this script; if not, the preset is broken)
* can a *randomly initialised policy* learn to use it within a CPU budget? (`exp2_gate.py`)

    python -m experiments.exp2_scripted_oracle --task information_sharing_survival --episodes 16

Reported: food per listener per tick and listener lifetime. Nothing pays for speaking here; the
channel is written by the environment, so emission is silent and free.
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

import contracts as c
from experiments.exp2_comm import make_env_for


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="information_sharing_survival")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=128)
    args = ap.parse_args()

    env = make_env_for("oracle_messages", args.task)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    food, life, dist = [], [], []
    for e in range(args.episodes):
        state, obs, _ = reset(jax.random.key(5000 + e))
        seer = np.asarray(state.seer)
        ticks = np.zeros(env.cfg.num_slots)
        eaten = np.zeros(env.cfg.num_slots)
        d_trace = []
        for t in range(args.horizon):
            sym = np.asarray(obs.received_signals[:, 0])
            act = c.noop_action((env.cfg.num_slots,)).replace(
                action_type=jnp.where(jnp.asarray(seer), 0, 1).astype(jnp.int32),
                direction=jnp.where(jnp.asarray(seer), 8, sym).astype(jnp.int32),
            )
            state, obs, info = step(state, act, jax.random.key(10_000 * e + t))
            alive = np.asarray(info.alive)
            ticks += alive
            eaten += np.asarray(info.food_consumed) * alive
            offset = np.asarray(state.pos) - np.asarray(state.patch_center)
            d_trace.append(np.max(np.abs(offset), axis=-1))
        n_list = max(int((~seer).sum()), 1)
        food.append(float(eaten[~seer].sum() / (n_list * args.horizon)))
        life.append(float(ticks[~seer].mean()))
        dist.append(float(np.mean(np.asarray(d_trace)[:, ~seer])))
    out = {
        "task": args.task,
        "episodes": args.episodes,
        "food_listener_per_tick": float(np.mean(food)),
        "lifetime_listener_mean": float(np.mean(life)),
        "mean_distance_to_patch": float(np.mean(dist)),
        "label": "PRIVILEGED SCRIPTED BASELINE",
    }
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
