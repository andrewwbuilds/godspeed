"""Hybrid RL + evolution: Darwinian vs Lamarckian vs cultural-control inheritance (exploratory).

Within-lifetime recurrent PPO on the mock M6-style reproduction world, between-generation
selection with genomes and inheritance (`learning/evolution/hybrid.py`). Five seeds per regime,
one world per seed, 40 generations of 64 ticks.

Reported per run:
(i) trait distribution of living agents (time-averaged mean and variance, final mean/sd);
(ii) survivorship (deaths, births, fraction of generations alive, alive at the end, extinction);
(iii) learned-policy divergence within a generation (mean pairwise L2 over living agents' params),
      plus how far each newborn's weights sit from its parent's birth params and its parent's
      current learned params -- the weight-level signature that separates the three regimes.

Cultural control shares no weights with the parent: the newborn is an independent random draw, so a
behavioural difference there cannot be inheritance. A shared or per-lineage policy would make a
newborn act with a jointly trained parameter set, which is weight sharing, not cultural
transmission; `HybridConfig.validate` refuses that combination.

    python -m experiments.exp2.hybrid_inheritance --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agents.config import SMALL
from learning.config import PPOConfig, RewardConfig, TrainConfig
from learning.evolution import (
    DEFAULT_TRAIT_TABLE,
    InheritanceConfig,
    NeuralMutationConfig,
    TraitMutationConfig,
)
from learning.evolution.hybrid import HybridConfig, make_train
from learning.evolution.selection import SelectionConfig, build_env, population_config
from learning.policy import init_single

REGIMES = ("darwinian", "lamarckian", "cultural_control")
TRAIT = "metabolic_efficiency"
OUT_DIR = os.path.join("benchmarks", "learning", "results")

WORLD = dict(
    num_slots=8,
    initial_agents=4,
    max_lineages=32,
    lineage_capacity=2048,
    energy_decay=0.003,
    food_energy=0.25,
    reproduce_threshold=0.8,
    reproduce_cost=0.3,
    offspring_energy=0.3,
    max_energy=1.0,
    initial_energy=0.6,
    trait_name=TRAIT,
    traits_active=True,
)
FOOD = dict(food=30, spawn_attempts=3, spawn_prob=0.5)


def build_config(
    regime: str, rollout_len: int, seq_len: int, lr: float = 3e-4
) -> tuple[HybridConfig, object]:
    sel = SelectionConfig(**WORLD)
    pc = population_config(sel)
    inh = InheritanceConfig(
        trait_mutation=TraitMutationConfig.from_table(DEFAULT_TRAIT_TABLE),
        regime=regime,
        neural_mutation=NeuralMutationConfig(sigma=0.02),
        init_fn=lambda k: init_single(SMALL, k),
    )
    cfg = HybridConfig(
        selection=sel,
        train=TrainConfig(
            agent=SMALL,
            ppo=PPOConfig(
                num_worlds=1,
                num_slots=sel.num_slots,
                rollout_len=rollout_len,
                seq_len=seq_len,
                num_epochs=4,
                num_minibatches=1,
                lr=lr,
                ent_coef=0.01,
                sharing="independent",
                num_policies=sel.num_slots,
            ),
            reward=RewardConfig(kind="survival"),
        ),
        population=pc,
        inheritance=inh,
    )
    cfg.validate()
    env = build_env(sel.num_slots, sel.initial_agents, **FOOD)
    return cfg, env


def run(
    regime: str,
    seed: int,
    generations: int,
    rollout_len: int,
    seq_len: int,
    lr: float = 3e-4,
) -> dict:
    cfg, env = build_config(regime, rollout_len, seq_len, lr)
    train = make_train(cfg, env, generations)
    t0 = time.time()
    state, metrics = train(jax.random.PRNGKey(100 + seed))
    jax.block_until_ready(state)
    m = {k: np.asarray(v) for k, v in metrics.items()}
    alive = np.asarray(state.pop.alive)
    trait = np.asarray(state.pop.genomes.traits[..., DEFAULT_TRAIT_TABLE.index(TRAIT)])
    depth = int(np.max(np.asarray(state.pop.generation)[alive])) if alive.any() else -1
    finite = lambda k: np.isfinite(m[k]).astype(np.float32)  # noqa: E731
    row = {
        "regime": regime,
        "seed": seed,
        "generations": generations,
        "rollout_len": rollout_len,
        "wall_s": round(time.time() - t0, 1),
        "trait_mean_timeavg": float(
            np.nanmean(np.where(m["alive_end"] > 0, m["trait_mean"], np.nan))
        ),
        "trait_var_timeavg": float(
            np.nanmean(np.where(m["alive_end"] > 0, m["trait_var"], np.nan))
        ),
        "trait_mean_final": float(trait[alive].mean()) if alive.any() else float("nan"),
        "trait_sd_final": float(trait[alive].std()) if alive.any() else float("nan"),
        "deaths_total": float(m["deaths"].sum()),
        "births_total": float(m["births"].sum()),
        "generations_with_a_death": float(np.mean(m["deaths"] > 0)),
        "alive_end": float(m["alive_end"][-1]),
        "alive_mean": float(m["alive"].mean()),
        "extinct": bool(m["alive_end"][-1] == 0),
        "generation_depth": depth,
        "policy_divergence_first": float(m["policy_divergence"][0]),
        "policy_divergence_mean": float(np.nanmean(m["policy_divergence"])),
        "policy_divergence_last": float(m["policy_divergence"][-1]),
        "birth_to_parent_birth_distance": float(
            np.nansum(m["birth_to_parent_birth_distance"] * m["births"])
            / max(float(m["births"].sum()), 1.0)
        ),
        "param_drift_mean": float(np.nanmean(m["param_drift"])),
        "param_drift_last": float(m["param_drift"][-1]),
        "birth_to_parent_learned_distance": float(
            np.nansum(m["birth_to_parent_learned_distance"] * m["births"])
            / max(float(m["births"].sum()), 1.0)
        ),
        "kl_mean": float(np.nanmean(np.where(finite("approx_kl") > 0, m["approx_kl"], np.nan))),
        "nan_skips_total": float(m["nan_skips"][-1]),
        "food_per_generation": float(m["food"].mean()),
    }
    trace = {
        k: m[k]
        for k in (
            "trait_mean",
            "trait_var",
            "deaths",
            "births",
            "alive_end",
            "policy_divergence",
            "food",
            "approx_kl",
            "param_drift",
        )
    }
    return {"row": row, "trace": trace, "state": state}


def summarize(rows: list[dict]) -> dict:
    keys = [
        "trait_mean_timeavg",
        "trait_var_timeavg",
        "trait_mean_final",
        "deaths_total",
        "births_total",
        "generations_with_a_death",
        "alive_end",
        "policy_divergence_first",
        "policy_divergence_mean",
        "policy_divergence_last",
        "birth_to_parent_birth_distance",
        "birth_to_parent_learned_distance",
        "kl_mean",
        "param_drift_mean",
        "food_per_generation",
    ]
    out = {}
    for regime in sorted({r["regime"] for r in rows}):
        sel = [r for r in rows if r["regime"] == regime]
        out[regime] = {
            k: {
                "mean": float(np.nanmean([r[k] for r in sel])),
                "sd": float(np.nanstd([r[k] for r in sel])),
            }
            for k in keys
        }
        out[regime]["extinction_rate"] = float(np.mean([r["extinct"] for r in sel]))
        out[regime]["n"] = len(sel)
    return out


def markdown(rows: list[dict], summary: dict, command: str) -> str:
    lines = [
        command,
        "",
        "### Hybrid RL+evolution: Darwinian vs Lamarckian vs cultural control (exploratory)",
        "",
        "Within-lifetime recurrent PPO (independent per-slot policies, one PPO update per"
        " generation) plus between-generation selection through genome inheritance on the mock"
        f" M6-style reproduction world. {len(rows) // 3} seeds per regime, "
        f"{rows[0]['generations']} generations of {rows[0]['rollout_len']} ticks.",
        "",
        "| regime | trait (time-avg) | trait var | trait (final) | births | deaths | gens w/ death "
        "| alive end | extinct | policy divergence first -> last | newborn vs parent birth params "
        "| newborn vs parent learned params |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for regime, s in summary.items():
        cells = [
            regime,
            f"{s['trait_mean_timeavg']['mean']:.3f} +- {s['trait_mean_timeavg']['sd']:.3f}",
            f"{s['trait_var_timeavg']['mean']:.4f} +- {s['trait_var_timeavg']['sd']:.4f}",
            f"{s['trait_mean_final']['mean']:.3f} +- {s['trait_mean_final']['sd']:.3f}",
            f"{s['births_total']['mean']:.0f}",
            f"{s['deaths_total']['mean']:.0f}",
            f"{s['generations_with_a_death']['mean']:.2f}",
            f"{s['alive_end']['mean']:.1f}",
            f"{s['extinction_rate']:.1f}",
            f"{s['policy_divergence_first']['mean']:.1f} -> "
            f"{s['policy_divergence_last']['mean']:.1f}",
            f"{s['birth_to_parent_birth_distance']['mean']:.3f}",
            f"{s['birth_to_parent_learned_distance']['mean']:.3f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Per-run values are in `benchmarks/learning/results/hybrid_inheritance.parquet` and the"
        " per-generation trajectories in `hybrid_inheritance_trace.parquet`.",
        "",
        "Cultural control shares no weights with the parent: the newborn is an independent random"
        " draw, so any behavioural resemblance in that arm cannot be inheritance. A shared or"
        " per-lineage policy would hand a newborn a jointly trained parameter set, which is weight"
        " sharing rather than cultural transmission; `HybridConfig.validate` refuses it.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--regimes", nargs="+", default=list(REGIMES))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--out-dir", default=OUT_DIR)
    args = p.parse_args(argv)

    rows, traces = [], []
    for regime in args.regimes:
        for seed in args.seeds:
            res = run(regime, seed, args.generations, args.rollout_len, args.seq_len)
            rows.append(res["row"])
            for g in range(len(res["trace"]["trait_mean"])):
                traces.append(
                    {
                        "regime": regime,
                        "seed": seed,
                        "generation": g,
                        **{k: float(res["trace"][k][g]) for k in res["trace"]},
                    }
                )
            print(json.dumps(res["row"]), flush=True)
    summary = summarize(rows)
    command = (
        "python -m experiments.exp2.hybrid_inheritance --seeds "
        f"{' '.join(map(str, args.seeds))} --generations {args.generations}"
    )
    os.makedirs(args.out_dir, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows), os.path.join(args.out_dir, "hybrid_inheritance.parquet")
    )
    pq.write_table(
        pa.Table.from_pylist(traces), os.path.join(args.out_dir, "hybrid_inheritance_trace.parquet")
    )
    with open(os.path.join(args.out_dir, "hybrid_inheritance.json"), "w") as fh:
        json.dump(
            {
                "command": command,
                "summary": summary,
                "rows": rows,
                "world": WORLD,
                "food": FOOD,
                "data_label": "MEASURED on the mock M6-style world; not the production simulation",
            },
            fh,
            indent=2,
        )
    md = markdown(rows, summary, command)
    with open(os.path.join(args.out_dir, "hybrid_inheritance.md"), "w") as fh:
        fh.write(md)
    print(md)
    return rows, summary


if __name__ == "__main__":
    main()
