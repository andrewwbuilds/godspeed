"""M2 memory-requirement gate: does `cue_memory` (and its gated variant) demand memory?

Three scripted policies are scored on the same episodes, so the ceiling a memoryless learner can
reach is measured rather than assumed:

* ``privileged``  - walks to the site the cue marked (reads the true food map): the memory ceiling.
* ``blind``       - commits to one fixed site and never reads the cue: the memoryless ceiling.
* ``random``      - uniform-random valid actions: a no-strategy floor.

Success = the episode's ``food_consumed > 0``. Both sites are equidistant (4 diagonal moves) and
only the cued site ever yields food, so a blind policy should land on ~0.5 (half the worlds cued to
its chosen site) and never higher: that number is the gate.

    python -m benchmarks.learning.and27_cue_gate --out docs/learning/and27_cue_gate.md
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from agents.baselines.heuristic import _distance_field, heuristic_policy
from agents.baselines.random_policy import random_policy
from contracts.config import DIRECTION_DELTAS, DIRECTION_NONE, SILENT, ActionType
from contracts.types import AgentAction
from mocks import make_env

_DELTAS = jnp.array(DIRECTION_DELTAS[:8], jnp.int32)
_INF = 1e6
EVAL_SEED_OFFSET = 6000


def cue_sites(cfg) -> jax.Array:
    n = cfg.cue_num_sites
    cols = jnp.linspace(cfg.cue_site_margin, cfg.width - 1 - cfg.cue_site_margin, n).astype(
        jnp.int32
    )
    return jnp.stack([jnp.zeros(n, jnp.int32), cols], axis=-1)


def current_cue(state, cfg) -> jax.Array:
    """Index of the site the latest cue names (the switch preset updates it mid-episode)."""
    if cfg.cue_switch_tick <= 0:
        return state.cue_site
    return jnp.where(state.tick >= cfg.cue_switch_tick, state.cue_site2, state.cue_site)


def target_policy(key, obs, state, cfg, kind: str) -> AgentAction:
    """Walk to the chosen site and CONSUME there, ignoring everything else.

    ``blind`` commits to site 0 in every episode, ``stale`` commits to the site the first cue
    named, ``cue`` re-aims at the site the latest cue names (the memory ceiling).
    """
    H, W = cfg.height, cfg.width
    A = cfg.num_slots
    sites = cue_sites(cfg)
    idx = jnp.int32(0) if kind == "blind" else current_cue(state, cfg)
    if kind == "stale":
        idx = state.cue_site
    cell = sites[idx]
    target = jnp.zeros((H, W), jnp.float32).at[cell[0], cell[1]].set(1.0)
    dist = _distance_field(target, state.walls)
    m = obs.action_mask
    move_ok = m.direction[:, ActionType.MOVE, :8] & m.action_type[:, ActionType.MOVE, None]
    nxt = state.pos[:, None, :] + _DELTAS[None]
    nxt = jnp.clip(nxt, 0, jnp.array([H - 1, W - 1]))
    nd = jnp.where(move_ok, dist[nxt[..., 0], nxt[..., 1]], _INF + 1)
    best = jnp.argmin(nd, axis=-1).astype(jnp.int32)
    here = dist[state.pos[:, 0], state.pos[:, 1]]
    arrived = here == 0
    can_move = jnp.min(nd, -1) < here
    at = jnp.where(
        arrived, ActionType.CONSUME, jnp.where(can_move, ActionType.MOVE, ActionType.NOOP)
    )
    return AgentAction(
        action_type=at.astype(jnp.int32),
        target_id=jnp.full(A, cfg.contract.no_target, jnp.int32),
        direction=jnp.where(at == ActionType.MOVE, best, DIRECTION_NONE).astype(jnp.int32),
        parameter=jnp.zeros(A, jnp.int32),
        emitted_symbol=jnp.full(A, SILENT, jnp.int32),
    )


def score(env, kind: str, key, num_worlds: int) -> dict:
    cfg = env.cfg
    ticks = cfg.max_steps

    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        state, obs, info = env.reset_batch(k0, num_worlds)
        mem = jnp.zeros((num_worlds, cfg.num_slots, 1))

        def body(carry, k):
            state, obs, info, mem = carry
            ka, ks = jax.random.split(k)
            if kind == "privileged":
                action = heuristic_policy(ka, obs, state, cfg)
            elif kind in ("blind", "stale", "cue"):
                action = jax.vmap(
                    lambda o, s, kind=kind: target_policy(ka, o, s, cfg, kind)
                )(obs, state)
            else:
                action = random_policy(ka, obs)
            state, nobs, ninfo = env.step_batch(state, action, ks)
            out = (
                ninfo.food_consumed.sum(-1),
                ninfo.alive.sum(-1),
            )
            return (state, nobs, ninfo, mem), out

        (_, _, info_T, _), (food, alive) = jax.lax.scan(
            body, (state, obs, info, mem), jax.random.split(key, ticks)
        )
        # ticks each initial agent was alive, so a truncated episode censors at the horizon
        return food.sum(0), alive.sum(0), info_T.alive.sum(-1)

    food, ticks_alive, final_alive = (np.asarray(x) for x in run(key))
    A = cfg.num_slots
    episode_success = (food > 0).astype(np.float64)
    return {
        "success": float(episode_success.mean()),
        "mean_lifespan": float((ticks_alive / A).mean()),
        "censoring": float((final_alive / A).mean()),
        "worlds": int(num_worlds),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delays", type=int, nargs="+", default=[16, 64])
    ap.add_argument(
        "--presets",
        nargs="+",
        default=["cue_memory", "cue_memory_gated", "cue_memory_switch"],
    )
    ap.add_argument("--worlds", type=int, default=512)
    ap.add_argument("--episodes", type=int, default=4, help="independent evaluation episodes")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    out = {
        "meta": {
            "success": "food_consumed > 0 in the episode",
            "episodes": args.episodes,
            "worlds_per_episode": args.worlds,
            "unit": "episode (world), cue_site sampled per world",
            "data_label": "REAL (mock environment)",
            "args": vars(args),
        },
        "cells": {},
    }
    for preset in args.presets:
        for delay in args.delays:
            env = make_env(preset, cue_delay=delay)
            kinds = ("privileged", "blind", "random")
            if env.cfg.cue_switch_tick > 0:
                kinds = ("cue", "blind", "stale", "random")
            for kind in kinds:
                vals = [
                    score(env, kind, jax.random.PRNGKey(EVAL_SEED_OFFSET + e), args.worlds)
                    for e in range(args.episodes)
                ]
                agg = {
                    k: (float(np.mean([v[k] for v in vals])), float(np.std([v[k] for v in vals])))
                    for k in ("success", "mean_lifespan", "censoring")
                }
                out["cells"][f"{preset}|d{delay}|{kind}"] = {
                    k: {"mean": a, "sd": s} for k, (a, s) in agg.items()
                }
                print(
                    f"{preset:18s} D={delay:3d} {kind:10s} success {agg['success'][0]:.3f} "
                    f"(sd {agg['success'][1]:.3f}) lifespan {agg['mean_lifespan'][0]:.1f} "
                    f"censoring {agg['censoring'][0]:.3f}",
                    flush=True,
                )
    out["meta"]["wall_clock_s"] = time.time() - t0
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
