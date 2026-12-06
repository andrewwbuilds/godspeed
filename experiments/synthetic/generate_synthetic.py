"""Write SYNTHETIC-labelled Parquet files for Engineer 3 (dashboards/analytics development).

Usage: python -m experiments.synthetic.generate_synthetic [--seed 0] [--out DIR]

Nothing here is a training result.
- SYNTHETIC_training_metrics.parquet: curves drawn from a hand-written parametric formula plus
  noise. NO TRAINING HAPPENED. Schema: contracts TrainingMetric.
- SYNTHETIC_simulation_events / _birth_events / _world_snapshots .parquet: produced by running
  the MOCK gridworld (mocks/, not Engineer 1's simulation) with the uniform-random BASELINE
  policy. Schemas: contracts SimulationEvent / BirthEvent / WorldSnapshot.
- SYNTHETIC_world_interventions.parquet: hand-written example rows. Schema: WorldIntervention.

Every file is labelled SYNTHETIC three ways: file name prefix, a ``data_label`` column whose
value is "SYNTHETIC", and Parquet key-value metadata ``data_label=SYNTHETIC``.
"""

from __future__ import annotations

import argparse
import os

import jax
import numpy as np
import pyarrow as pa

from agents.baselines import random_policy
from contracts import SILENT, ActionType, action_is_valid
from contracts import schemas as S
from mocks import make_env

LABEL = "SYNTHETIC"
EXTRA = {"data_label": pa.string()}


def _meta(seed: int, source: str) -> dict:
    return {
        "data_label": LABEL,
        "source": source,
        "seed": str(seed),
        "generator": "experiments/synthetic/generate_synthetic.py",
        "warning": "SYNTHETIC data for pipeline development; not a training or simulation result",
    }


def synthetic_metrics(seed: int, runs: int = 3, updates: int = 200) -> pa.Table:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(runs):
        run_id = f"SYNTHETIC-run-{r}"
        tau = rng.uniform(40, 90)
        for u in range(updates):
            prog = 1.0 - np.exp(-u / tau)
            vals = {
                "episode_return": -1.0 + 1.8 * prog + rng.normal(0, 0.08),
                "mean_lifespan": 60 + 180 * prog + rng.normal(0, 6),
                "policy_entropy": 3.0 - 1.4 * prog + rng.normal(0, 0.03),
                "value_loss": 0.5 * np.exp(-u / 50) + abs(rng.normal(0, 0.02)),
                "approx_kl": abs(rng.normal(0.01, 0.003)),
                "population": float(rng.integers(20, 33)),
            }
            for name, v in vals.items():
                rows.append(
                    dict(
                        run_id=run_id,
                        seed=seed * 100 + r,
                        world_id=None,
                        update_step=u,
                        env_steps=(u + 1) * 256 * 16 * 32,
                        wall_time_s=float(u * 1.7),
                        metric=name,
                        value=float(v),
                        data_label=LABEL,
                    )
                )
    return S.to_table("TrainingMetric", rows)


def mock_rollout(seed: int, worlds: int, steps: int):
    env = make_env(
        "reproduction",
        max_steps=steps,
        comm_enabled=True,
        enable_inventory_actions=True,
        enable_attack=True,
    )

    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        state, obs, info0 = env.reset_batch(k0, worlds)

        def body(carry, k):
            state, obs = carry
            ka, ks = jax.random.split(k)
            act = random_policy(ka, obs)
            valid = action_is_valid(act, obs.action_mask) & state.alive
            rec = dict(
                pos=state.pos,
                agent_id=state.agent_id,
                slots=state.obs_agent_slots,
                act=act,
                valid=valid,
                food=state.food,
                energy=state.energy,
                walls=state.walls,
            )
            state, obs, info = env.step_batch(state, act, ks)
            rec["parent_after"] = state.parent_id
            return (state, obs), (rec, info)

        _, out = jax.lax.scan(body, (state, obs), jax.random.split(key, steps))
        return info0, out

    info0, (rec, info) = run(jax.random.key(seed))
    return (
        env,
        jax.tree.map(np.asarray, info0),
        jax.tree.map(np.asarray, rec),
        jax.tree.map(np.asarray, info),
    )


def events_from_rollout(env, info0, rec, info):
    T, W, A = info.alive.shape
    ka = env.cfg.contract.max_nearby_agents
    sim, births, snaps = [], [], []
    for w in range(W):
        for s in np.nonzero(info0.born[w])[0]:
            births.append(
                dict(
                    world_id=w,
                    tick=0,
                    parent_id=None,
                    offspring_id=int(info0.agent_id[w, s]),
                    parent_genome_id=None,
                    offspring_slot=int(s),
                    data_label=LABEL,
                )
            )
    for t in range(T):
        tick = t + 1
        for w in range(W):
            for s in range(A):
                aid = int(rec["agent_id"][t, w, s])
                loc = [float(x) for x in rec["pos"][t, w, s]]
                a = {
                    k: int(getattr(rec["act"], k)[t, w, s])
                    for k in ("action_type", "target_id", "emitted_symbol", "parameter")
                }
                if rec["valid"][t, w, s]:
                    at = a["action_type"]
                    tgt = None
                    if a["target_id"] < ka:
                        slot = int(rec["slots"][t, w, s, a["target_id"]])
                        tgt = int(rec["agent_id"][t, w, slot]) if slot >= 0 else None
                    if at in (ActionType.GIVE, ActionType.ATTACK) and tgt is not None:
                        name = "give" if at == ActionType.GIVE else "attack"
                        sim.append(_ev(w, t, name, aid, tgt, loc, {"parameter": a["parameter"]}))
                    if a["emitted_symbol"] != SILENT:
                        sim.append(
                            _ev(w, t, "emit", aid, None, loc, {"symbol": a["emitted_symbol"]})
                        )
                if info.food_consumed[t, w, s] > 0:
                    sim.append(
                        _ev(
                            w,
                            t,
                            "consume",
                            aid,
                            None,
                            loc,
                            {"units": float(info.food_consumed[t, w, s])},
                        )
                    )
                if info.terminated[t, w, s]:
                    sim.append(_ev(w, tick, "death", aid, None, loc, {"cause": "energy_depleted"}))
                if info.born[t, w, s]:
                    parent = int(rec["parent_after"][t, w, s])
                    births.append(
                        dict(
                            world_id=w,
                            tick=tick,
                            parent_id=parent if parent >= 0 else None,
                            offspring_id=int(info.agent_id[t, w, s]),
                            parent_genome_id=None,
                            offspring_slot=s,
                            data_label=LABEL,
                        )
                    )
            if t % 16 == 0:
                alive = rec["agent_id"][t, w] >= 0
                snaps.append(
                    dict(
                        world_id=w,
                        tick=t,
                        terrain=rec["walls"][t, w].astype(np.int32).tolist(),
                        resources=rec["food"][t, w][..., None].astype(np.float32).tolist(),
                        agent_ids=rec["agent_id"][t, w][alive].astype(np.int64).tolist(),
                        agent_positions=rec["pos"][t, w][alive].astype(np.float32).tolist(),
                        agent_visual_states=rec["energy"][t, w][alive][:, None].tolist(),
                        object_states=[],
                        population=int(alive.sum()),
                        data_label=LABEL,
                    )
                )
    return sim, births, snaps


def _ev(w, tick, kind, aid, tgt, loc, payload):
    return dict(
        world_id=w,
        tick=tick,
        event_type=kind,
        agent_id=aid,
        target_id=tgt,
        location=loc,
        payload=S.encode_payload(payload),
        data_label=LABEL,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worlds", type=int, default=2)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "data"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def write(kind, rows, name, source):
        table = S.to_table(kind, rows, extra_columns=EXTRA)
        path = os.path.join(args.out, f"SYNTHETIC_{name}.parquet")
        S.write_table(kind, table, path, metadata=_meta(args.seed, source))
        print(f"wrote {path}: {table.num_rows} rows")

    m = synthetic_metrics(args.seed)
    path = os.path.join(args.out, "SYNTHETIC_training_metrics.parquet")
    S.write_table(
        "TrainingMetric", m, path, metadata=_meta(args.seed, "parametric formula, no training")
    )
    print(f"wrote {path}: {m.num_rows} rows")

    env, info0, rec, info = mock_rollout(args.seed, args.worlds, args.steps)
    sim, births, snaps = events_from_rollout(env, info0, rec, info)
    src = "mocks/ gridworld task=reproduction (+comm, inventory, attack), random baseline policy"
    write("SimulationEvent", sim, "simulation_events", src)
    write("BirthEvent", births, "birth_events", src)
    write("WorldSnapshot", snaps, "world_snapshots", src)
    interventions = [
        dict(
            world_id=0,
            scheduled_tick=64,
            intervention_type="drought",
            region=[0, 0, 5, 5],
            parameters=S.encode_payload({"food_spawn_multiplier": 0.25}),
            data_label=LABEL,
        ),
        dict(
            world_id=1,
            scheduled_tick=96,
            intervention_type="food_drop",
            region=None,
            parameters=S.encode_payload({"units": 10}),
            data_label=LABEL,
        ),
    ]
    write("WorldIntervention", interventions, "world_interventions", "hand-written examples")


if __name__ == "__main__":
    main()
