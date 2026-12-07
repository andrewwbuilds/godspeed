"""Validation gate for the redesigned M5 preset: the oracle must beat no-comm.

Runs n independent runs of the privileged oracle-message arm and of the no-comm arm on the same
task, evaluates 32 held-out episodes per run, and reports food/listener/tick with Hedges' g and
a Welch test. The gate passes only if g > 1, the oracle's mean exceeds no-comm's, and the
**uncorrected** Welch p is below 0.01.

The gate is a single comparison, so no family correction is applied to it. The five-contrast Holm
family belongs to the campaign (§7.6, §8.4); an earlier version of this file reported the gate's
single-comparison p under the label "Holm-adjusted over the family of five", which was wrong: with
one test, Holm's adjustment is the identity, so that number was the raw p. Both values are now
written to ``gate.json``: ``p_uncorrected`` and ``p_if_one_of_five`` (= 5p, i.e. what the gate's p
would be if it were treated as one member of the campaign's five-contrast family). The verdict is
unchanged either way (3.8e-07 < 0.01).

    python -m experiments.exp2_gate --task information_sharing_survival --runs 10 \\
        --updates 300 --worlds 8 --rollout-len 64 --out benchmarks/learning/results/exp2_survival

If the gate fails, that is the result: report the attempted preset and the measured numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import jax
import numpy as np

from experiments.exp2_comm import make_env_for
from learning.arms import train_config
from learning.comm_analysis import mean_ci95, welch_t
from learning.comm_eval import EpisodeProtocol, make_episode_fn
from learning.eval_export import write_table
from learning.interventions import NONE
from learning.train import make_train

GATE_SCHEMA = {
    "schema_version": "string",
    "task": "string",
    "arm": "string",
    "run_id": "string",
    "seed": "int64",
    "food_listener_per_tick": "float64",
    "lifetime_listener_mean": "float64",
    "data_label": "string",
}


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("inf") if a.mean() != b.mean() else 0.0
    d = (a.mean() - b.mean()) / sp
    j = 1 - 3 / (4 * (na + nb) - 9)  # small-sample correction
    return float(d * j)


def train_and_eval(arm: str, task: str, seed: int, updates: int, worlds: int,
                   rollout_len: int, protocol: EpisodeProtocol, train_fn) -> dict:
    env = make_env_for(arm, task)
    cfg = train_config(arm, num_worlds=worlds, num_slots=env.cfg.num_slots,
                       rollout_len=rollout_len, seq_len=32, total_updates=updates,
                       num_epochs=1, num_minibatches=2)
    state, _, _ = train_fn(jax.random.key(seed))
    run = make_episode_fn(env, cfg, protocol.horizon, NONE, do_cic=False)
    food, life = [], []
    for e in range(protocol.episodes):
        rec = run(jax.random.key(5000 + e), jax.random.fold_in(jax.random.key(seed + 70000), e),
                  state.params, jnp_zeros())
        arr = jax.tree.map(np.asarray, rec)
        alive, seer = arr["alive"], arr["seer"][0]
        li = ~seer
        food.append(float((arr["food"] * alive * li[None, :]).sum() / (li.sum() * alive.shape[0])))
        life.append(float((alive & li[None, :]).sum() / li.sum()))
    return {"food": food, "life": life}


def jnp_zeros():
    import jax.numpy as jnp

    return jnp.zeros(17, jnp.int32)


def recompute_gate(out: str) -> dict:
    """Rewrite gate.json from gate_<arm>.parquet, so a corrected statistic needs no re-run."""
    import pyarrow.parquet as pq

    def foods(arm: str) -> np.ndarray:
        rows = pq.read_table(os.path.join(out, f"gate_{arm}.parquet")).to_pylist()
        return np.array([r["food_listener_per_tick"] for r in rows], np.float64)

    a, b = foods("oracle_messages"), foods("no_comm")
    g = hedges_g(a, b)
    welch = welch_t(a, b)
    p = float(welch["p"])
    m_a, lo_a, hi_a = mean_ci95(a)
    m_b, lo_b, hi_b = mean_ci95(b)
    summary = {
        "task": "information_sharing_survival", "runs": int(a.size), "updates": 600,
        "worlds": 8, "rollout_len": 64,
        "oracle_food": m_a, "oracle_ci": [lo_a, hi_a],
        "no_comm_food": m_b, "no_comm_ci": [lo_b, hi_b],
        "hedges_g": g, "welch_p": p, "p_uncorrected": p,
        "p_if_one_of_five": min(1.0, 5.0 * p),
        "correction_note": "single gate comparison: no family correction applied; the "
                           "five-contrast Holm family belongs to the campaign",
        "gate_pass": bool(g > 1.0 and p < 0.01 and m_a > m_b),
    }
    with open(os.path.join(out, "gate.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="information_sharing_survival")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--rollout-len", type=int, default=64)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=128)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--arm", default=None, choices=["no_comm", "oracle_messages"],
                    help="run one arm only (shard across processes); analyse reads both files")
    ap.add_argument("--out", default="benchmarks/learning/results/exp2_survival")
    ap.add_argument("--recompute", action="store_true",
                    help="rewrite gate.json from the committed per-arm Parquet, no training")
    args = ap.parse_args()

    if args.recompute:
        print(json.dumps(recompute_gate(args.out), indent=1), flush=True)
        return
    protocol = EpisodeProtocol(episodes=args.episodes, horizon=args.horizon)
    rows, values = [], {}
    arms = (args.arm,) if args.arm else ("no_comm", "oracle_messages")
    for arm in arms:
        env = make_env_for(arm, args.task)
        cfg = train_config(arm, num_worlds=args.worlds, num_slots=env.cfg.num_slots,
                           rollout_len=args.rollout_len, seq_len=32,
                           total_updates=args.updates, num_epochs=1, num_minibatches=2)
        train_fn = make_train(cfg, env, num_updates=args.updates)
        for r in range(args.runs):
            seed = args.seed_base + 100 * (arm == "oracle_messages") + r
            res = train_and_eval(arm, args.task, seed, args.updates, args.worlds,
                                 args.rollout_len, protocol, train_fn)
            values.setdefault(arm, {"food": [], "life": []})
            values[arm]["food"].append(float(np.mean(res["food"])))
            values[arm]["life"].append(float(np.mean(res["life"])))
            rows.append(dict(schema_version="0.1.0", task=args.task, arm=arm,
                             run_id=f"{arm}-s{seed}", seed=seed,
                             food_listener_per_tick=float(np.mean(res["food"])),
                             lifetime_listener_mean=float(np.mean(res["life"])),
                             data_label="REAL"))
            print(json.dumps({"arm": arm, "seed": seed,
                              "food": round(float(np.mean(res["food"])), 4),
                              "life": round(float(np.mean(res["life"])), 1)}), flush=True)

    os.makedirs(args.out, exist_ok=True)
    name = f"gate_{args.arm}.parquet" if args.arm else "gate.parquet"
    write_table(rows, os.path.join(args.out, name), GATE_SCHEMA)
    if args.arm:
        mean_food = float(np.mean([r["food_listener_per_tick"] for r in rows]))
        print(json.dumps({"arm": args.arm, "runs": args.runs, "mean_food": mean_food}),
              flush=True)
        return
    a = np.array(values["oracle_messages"]["food"])
    b = np.array(values["no_comm"]["food"])
    g = hedges_g(a, b)
    welch = welch_t(a, b)
    p_uncorrected = float(welch["p"])
    p_if_one_of_five = min(1.0, 5.0 * p_uncorrected)  # Holm for a single member of a 5-family
    m_a, lo_a, hi_a = mean_ci95(a)
    m_b, lo_b, hi_b = mean_ci95(b)
    passed = bool(g > 1.0 and p_uncorrected < 0.01 and m_a > m_b)
    summary = {
        "task": args.task, "runs": args.runs, "updates": args.updates,
        "worlds": args.worlds, "rollout_len": args.rollout_len,
        "oracle_food": m_a, "oracle_ci": [lo_a, hi_a],
        "no_comm_food": m_b, "no_comm_ci": [lo_b, hi_b],
        "hedges_g": g, "welch_p": p_uncorrected,
        "p_uncorrected": p_uncorrected,
        "p_if_one_of_five": p_if_one_of_five,
        "correction_note": "single gate comparison: no family correction applied; the "
                           "five-contrast Holm family belongs to the campaign",
        "gate_pass": passed,
    }
    with open(os.path.join(args.out, "gate.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
