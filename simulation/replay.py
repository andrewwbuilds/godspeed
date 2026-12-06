"""Record a compact replay of a run for quick visual inspection (dev tool).

    python -m simulation.replay --config configs/worlds/medium_64.yaml \
        --ticks 600 --every 2 --policy heuristic --out replay.json

Output (JSON):
    meta:      config summary, policy label, seed
    terrain:   string of terrain codes, row-major (one char per tile)
    veg:       list of [tick, string] vegetation levels 0-9, every ``veg_every`` frames
    frames:    list of {t, pop, births, deaths, agents: [[id, r, c, orient, energy%,
               hydration%, holding, symbol], ...], objects: [[r, c, material], ...],
               hazards: [[r, c, radius], ...]}
    events:    per-frame counts of selected event types

This is not the production renderer (that is Engineer 3's client). Agents are
driven by a development policy fixture, not learned behaviour.
"""

from __future__ import annotations

import argparse
import json

import jax
import numpy as np

from simulation import spec

from . import env
from .config import WorldConfig, load_config
from .run import POLICIES


def record(cfg: WorldConfig, policy_name: str, ticks: int, every: int, seed: int,
           veg_every: int = 10) -> dict:
    policy = POLICIES[policy_name]
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    state = env.reset(cfg, k0)
    terrain = "".join(str(int(x)) for x in np.asarray(state.terrain.terrain).ravel())

    @jax.jit
    def advance(state, key):
        def body(carry, _):
            st, k = carry
            k, kp, ks = jax.random.split(k, 3)
            a = policy(env.obs_mod.observe(cfg, st), kp)
            st, tr, ev, _ = env._step(cfg, st, a, ks)
            et = ev.event_type
            counts = jax.numpy.stack([
                (ev.valid & (et == e)).sum() for e in
                (spec.EventType.CONSUME, spec.EventType.PICK_UP, spec.EventType.SIGNAL,
                 spec.EventType.TRANSFER, spec.EventType.MODIFY)])
            return (st, k), (tr.born.sum(), tr.died.sum(), counts)
        (state, _), out = jax.lax.scan(body, (state, key), None, length=every)
        return state, out

    frames, veg, events = [], [], []
    births, deaths, ev_counts = 0, 0, [0] * 5
    cap = cfg.vegetation_capacity
    for f in range(ticks // every + 1):
        ag, ob, hz = state.agents, state.objects, state.hazards
        alive = np.asarray(ag.alive)
        rows = []
        held = np.asarray(ag.held_object)
        for i in np.nonzero(alive)[0]:
            rows.append([
                int(ag.agent_id[i]), int(ag.pos[i, 0]), int(ag.pos[i, 1]),
                int(ag.orientation[i]), int(round(float(ag.energy[i]))),
                int(round(float(ag.hydration[i]))), int(held[i] >= 0),
                int(ag.signal[i]),
            ])
        onmap = np.asarray(ob.alive) & (np.asarray(ob.held_by) < 0)
        objs = [[int(ob.pos[j, 0]), int(ob.pos[j, 1]), int(ob.material[j])]
                for j in np.nonzero(onmap)[0]]
        hzs = [[int(hz.center[z, 0]), int(hz.center[z, 1]), int(hz.radius[z])]
               for z in np.nonzero(np.asarray(hz.active))[0]]
        if f % veg_every == 0:
            v = np.clip(np.asarray(state.resources.vegetation) / cap * 9.99, 0, 9).astype(int)
            veg.append([int(state.tick), "".join(map(str, v.ravel()))])
        frame = {"t": int(state.tick), "pop": int(alive.sum()), "agents": rows,
                 "objects": objs, "hazards": hzs}
        if f > 0:
            frame["births"], frame["deaths"] = births, deaths
            events.append(ev_counts)
        frames.append(frame)
        if f == ticks // every:
            break
        key, k = jax.random.split(key)
        state, (b, d, c) = advance(state, k)
        births, deaths = int(np.asarray(b).sum()), int(np.asarray(d).sum())
        ev_counts = np.asarray(c).sum(0).astype(int).tolist()
    return {
        "meta": {"height": cfg.height, "width": cfg.width, "max_agents": cfg.max_agents,
                 "resource_mode": cfg.resource_mode, "policy": policy_name, "seed": seed,
                 "every": every, "day_length": cfg.day_length, "year_length": cfg.year_length,
                 "event_columns": ["consume", "pick_up", "signal", "transfer", "modify"]},
        "terrain": terrain,
        "veg": veg,
        "frames": frames,
        "events": events,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="")
    p.add_argument("--ticks", type=int, default=600)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--policy", choices=sorted(POLICIES), default="heuristic")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="replay.json")
    args = p.parse_args(argv)
    cfg = load_config(args.config) if args.config else WorldConfig(height=64, width=64)
    data = record(cfg, args.policy, args.ticks, args.every, args.seed)
    with open(args.out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"wrote {args.out}: {len(data['frames'])} frames")


if __name__ == "__main__":
    main()
