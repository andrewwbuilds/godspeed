"""Evolution experiments on the mock M6 (reproduction) world: plan criteria 4.3, 4.4, 4.5.

    python -m experiments.learning.evolution_selection --criterion 43 --seeds 0 1 2 3 4 5 6 7 8 9
    python -m experiments.learning.evolution_selection --criterion 44 --seeds 0 1 2 3 4 5 6 7 8 9
    python -m experiments.learning.evolution_selection --criterion 45 --seeds 0 1 2 3 4

Each criterion writes per-run rows to Parquet plus a markdown table under
``benchmarks/learning/results/``. A run is the experimental unit: one seed is one world in 4.4
and one world group in 4.3/4.5 (mean over its worlds is stored alongside the per-world rows).

4.3 selection sanity
    One heritable trait (``metabolic_efficiency``) multiplies the energy an agent gets from food.
    Arm A (selection): the trait acts on the energy ledger, so survival and reproduction depend on
    it and the predicted direction is "up". Arm B (control): identical worlds, seeds, policy and
    mutation, but every agent's trait effect is 1.0, so deaths are independent of the heritable
    trait and it only drifts. DV: mean trait over living agents, time-averaged over the run.

4.4 evolution-only persistence
    No gradients anywhere: one world per seed, T = 1e5 ticks, no learning signal. Report which
    worlds still have agents at the end, the extinction tick of the others, and the trait trend.

4.5 per-regime runs
    Darwinian, Lamarckian and cultural-control, 5 seeds each, on the same world. Each agent also
    runs a gradient-free lifetime hill-climb on its own action bias ((1+1) search, accepted when
    energy improved), so Lamarckian inheritance has something acquired to transmit. Reports trait
    and behaviour distributions plus how far learned params drift from birth params.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa

from learning.evolution import (
    DEFAULT_TRAIT_TABLE,
    InheritanceConfig,
    NeuralMutationConfig,
    TraitMutationConfig,
)
from learning.evolution.selection import (
    SelectionConfig,
    bias_init,
    build_env,
    final_report,
    population_config,
    rollout_metrics,
    run_worlds,
)
from learning.evolution.stats import welch_ttest

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks", "learning", "results")
TRAIT = "metabolic_efficiency"

# Tuned on tuning seed 7 only (both arms), see docs/learning/evolution.md.
WORLD = dict(
    energy_decay=0.0025,
    food_energy=0.25,
    reproduce_threshold=0.7,
    reproduce_cost=0.3,
    offspring_energy=0.3,
    initial_agents=8,
    initial_energy=0.6,
    max_energy=1.0,
    num_slots=16,
    max_lineages=64,
    lineage_capacity=20000,
)
FOOD = dict(food=22, spawn_attempts=2, spawn_prob=0.10)


def selection_config(traits_active: bool, adapt_period: int = 0, **overrides) -> SelectionConfig:
    base = dict(WORLD)
    base.update(
        traits_active=traits_active, trait_name=TRAIT, adapt_period=adapt_period, adapt_sigma=0.1
    )
    base.update(overrides)
    return SelectionConfig(**base)


def inheritance_config(regime: str) -> InheritanceConfig:
    return InheritanceConfig(
        trait_mutation=TraitMutationConfig.from_table(DEFAULT_TRAIT_TABLE),
        regime=regime,
        neural_mutation=NeuralMutationConfig(sigma=0.02),
        init_fn=bias_init,
    )


def run_once(
    cfg: SelectionConfig, regime: str, seeds, ticks: int, worlds_per_seed: int, record_every: int
):
    pc = population_config(cfg)
    inh = inheritance_config(regime)
    env = build_env(cfg.num_slots, cfg.initial_agents, **FOOD)
    jitted = jax.jit(
        lambda s: run_worlds(
            worlds_per_seed, ticks, s, env, cfg, pc, inh, record_every=record_every
        )
    )
    per_seed = []
    for seed in seeds:
        t0 = time.time()
        ws, traces = jitted(seed)
        jax.block_until_ready(ws)
        metrics = rollout_metrics(ws, traces, ticks)
        fin = final_report(ws, cfg)
        per_seed.append(
            {
                "seed": seed,
                "wall_s": round(time.time() - t0, 2),
                "worlds": worlds_per_seed,
                "metrics": {k: np.asarray(v) for k, v in metrics.items()},
                "final": {k: np.asarray(v) for k, v in fin.items()},
                "pop": ws.pop,
                "traces": {k: np.asarray(v) for k, v in traces.__dict__.items()},
            }
        )
    return per_seed


def _rows_43(per_seed, arm):
    rows = []
    for run in per_seed:
        m = run["metrics"]
        for w in range(run["worlds"]):
            rows.append(
                {
                    "experiment": "4.3",
                    "arm": arm,
                    "seed": run["seed"],
                    "world": w,
                    "ticks": 2000,
                    "trait_mean_timeavg": float(m["trait_mean_timeavg"][w]),
                    "trait_var_timeavg": float(m["trait_var_timeavg"][w]),
                    "trait_mean_final": float(run["final"]["trait_mean"][w]),
                    "alive_frac": float(m["alive_frac"][w]),
                    "alive_final": int(run["final"]["alive"][w].sum()),
                    "births": float(m["births"][w]),
                    "deaths": float(m["deaths"][w]),
                    "mean_lifetime": float(m["mean_lifetime"][w]),
                    "generations_max": int(run["final"]["generations_max"][w]),
                }
            )
    return rows


def criterion_43(seeds, ticks=2000, worlds_per_seed=4, out_dir=OUT_DIR):
    arms = {}
    for arm, active in (("selection", True), ("control", False)):
        cfg = selection_config(active)
        arms[arm] = _rows_43(run_once(cfg, "darwinian", seeds, ticks, worlds_per_seed, 100), arm)
    rows = arms["selection"] + arms["control"]
    per_run = {}
    for arm, rs in arms.items():
        per_run[arm] = [
            np.mean([r["trait_mean_timeavg"] for r in rs if r["seed"] == s]) for s in seeds
        ]
    test = welch_ttest(per_run["selection"], per_run["control"])
    for arm in ("selection", "control"):
        v = np.asarray(per_run[arm])
        test["mean_" + arm] = float(v.mean())
        test["sd_" + arm] = float(v.std(ddof=1)) if v.size > 1 else 0.0
    test["direction"] = "selection > control" if test["t"] > 0 else "selection < control"
    test["criterion_met"] = bool(test["p"] < 0.01 and test["t"] > 0)
    summary = {
        "criterion": "4.3",
        "trait": TRAIT,
        "dv": "mean trait over living agents, time-averaged (2000 ticks)",
        "experimental_unit": "run (seed); per-run value = mean over 4 worlds",
        "per_run_selection": [round(float(x), 4) for x in per_run["selection"]],
        "per_run_control": [round(float(x), 4) for x in per_run["control"]],
        "welch": test,
        "world": WORLD,
        "food": FOOD,
        "seeds": list(seeds),
    }
    tables = {"evolution_selection_43": pa.Table.from_pylist(rows)}
    return rows, summary, tables, _md_43(summary, rows)


def _md_43(summary, rows):
    w = summary["welch"]
    sel = ", ".join(f"{x:.3f}" for x in summary["per_run_selection"])
    ctl = ", ".join(f"{x:.3f}" for x in summary["per_run_control"])
    births = np.mean([r["births"] for r in rows if r["arm"] == "selection"])
    deaths = np.mean([r["deaths"] for r in rows if r["arm"] == "selection"])
    n = len(summary["per_run_selection"])
    return "\n".join(
        [
            "### Criterion 4.3 - selection sanity (trait `metabolic_efficiency`)",
            "",
            "Arm A: the trait multiplies energy gained from food (predicted direction: up). Arm B "
            "(control): identical worlds/seeds/policy/mutation, every agent's trait effect fixed "
            "at 1.0, so deaths are independent of the heritable trait. DV: mean trait over living "
            "agents, time-averaged over 2000 ticks. Unit: run (seed), 4 worlds per run.",
            "",
            f"| arm | per-run DV (n={n}) | mean +- sd |",
            "|---|---|---|",
            f"| selection | {sel} | {w['mean_selection']:.3f} +- {w['sd_selection']:.3f} |",
            f"| control | {ctl} | {w['mean_control']:.3f} +- {w['sd_control']:.3f} |",
            "",
            f"Welch t = {w['t']:.2f}, df = {w['df']:.1f}, p = {w['p']:.2e}; "
            f"direction {w['direction']}; criterion met: "
            f"{'yes' if w['criterion_met'] else 'no'}.",
            "",
            f"Turnover per world over 2000 ticks in the selection arm: {births:.0f} births, "
            f"{deaths:.0f} deaths.",
            "",
        ]
    )


def _rows_44(per_seed, record_every):
    rows = []
    trace_rows = []
    for run in per_seed:
        m = run["metrics"]
        traces = run["traces"]
        alive_final = int(run["final"]["alive"][0].sum())
        # extinction tick: first chunk after which the cumulative alive count stays 0
        alive_counts = traces["alive"][0]
        cum = np.cumsum(alive_counts[::-1])[::-1]
        extinct_idx = np.flatnonzero(cum == 0)
        extinction_tick = int(extinct_idx[0] * record_every) if extinct_idx.size else -1
        rows.append(
            {
                "experiment": "4.4",
                "seed": run["seed"],
                "ticks": int(record_every * alive_counts.size),
                "survived": bool(alive_final > 0),
                "extinction_tick": extinction_tick,
                "alive_final": alive_final,
                "births": float(m["births"][0]),
                "deaths": float(m["deaths"][0]),
                "alive_frac": float(m["alive_frac"][0]),
                "trait_mean_timeavg": float(m["trait_mean_timeavg"][0]),
                "trait_mean_final": float(run["final"]["trait_mean"][0]),
                "generations_max": int(run["final"]["generations_max"][0]),
                "lineages_alive": int(run["final"]["lineages_alive"][0]),
                "lineage_records": int(run["final"]["lineage_records"][0]),
                "lineage_dropped": int(run["final"]["lineage_dropped"][0]),
            }
        )
        for i, a in enumerate(alive_counts):
            trace_rows.append(
                {
                    "experiment": "4.4",
                    "seed": run["seed"],
                    "tick": int((i + 1) * record_every),
                    "alive_slot_steps": float(a),
                    "births": float(traces["births"][0][i]),
                    "deaths": float(traces["deaths"][0][i]),
                    "trait_sum": float(traces["trait_sum"][0][i]),
                }
            )
    return rows, trace_rows


def criterion_44(seeds, ticks=100_000, record_every=200, out_dir=OUT_DIR):
    cfg = selection_config(True)
    per_seed = run_once(cfg, "darwinian", seeds, ticks, 1, record_every)
    rows, trace_rows = _rows_44(per_seed, record_every)
    survivors = sum(r["survived"] for r in rows)
    summary = {
        "criterion": "4.4",
        "ticks": ticks,
        "worlds": len(rows),
        "survivors": survivors,
        "extinction_rate": 1.0 - survivors / max(len(rows), 1),
        "extinction_ticks": [r["extinction_tick"] for r in rows if not r["survived"]],
        "criterion_met": bool(survivors >= 8),
        "world": WORLD,
        "food": FOOD,
        "seeds": list(seeds),
    }
    tables = {
        "evolution_selection_44": pa.Table.from_pylist(rows),
        "evolution_selection_44_trace": pa.Table.from_pylist(trace_rows),
    }
    md = [
        f"### Criterion 4.4 - evolution-only persistence, no gradients (T = {ticks} ticks)",
        "",
        f"One world per seed, {len(rows)} seeds. Criterion: population survives in >= 8/10 worlds.",
        "",
        "| seed | survived | extinction tick | alive final | births | deaths | mean trait | "
        "max gen |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ext = "-" if r["extinction_tick"] < 0 else str(r["extinction_tick"])
        md.append(
            f"| {r['seed']} | {'yes' if r['survived'] else 'no'} | {ext} | {r['alive_final']} | "
            f"{r['births']:.0f} | {r['deaths']:.0f} | {r['trait_mean_timeavg']:.3f} | "
            f"{r['generations_max']} |"
        )
    md += [
        "",
        f"Survivors: {survivors}/{len(rows)} (extinction rate "
        f"{summary['extinction_rate']:.2f}); criterion met: "
        f"{'yes' if summary['criterion_met'] else 'no'}.",
        "",
    ]
    return rows, summary, tables, "\n".join(md)


def criterion_45(seeds, ticks=3000, worlds_per_seed=4, adapt_period=8, out_dir=OUT_DIR):
    regimes = ("darwinian", "lamarckian", "cultural_control")
    rows = []
    summaries = {}
    for regime in regimes:
        cfg = selection_config(True, adapt_period=adapt_period)
        per_seed = run_once(cfg, regime, seeds, ticks, worlds_per_seed, 100)
        for run in per_seed:
            m, fin, pop = run["metrics"], run["final"], run["pop"]
            birth = pop.genomes.neural
            learned = pop.policy_params
            bias = learned["bias"] - birth["bias"]
            bias = bias.reshape((-1,) + bias.shape[-2:]) if bias.ndim > 2 else bias
            drift = jnp.mean(jnp.abs(bias), axis=-1).reshape((run["worlds"], -1)).mean(axis=-1)
            for w in range(run["worlds"]):
                rows.append(
                    {
                        "experiment": "4.5",
                        "regime": regime,
                        "seed": run["seed"],
                        "world": w,
                        "ticks": ticks,
                        "trait_mean_timeavg": float(m["trait_mean_timeavg"][w]),
                        "trait_var_timeavg": float(m["trait_var_timeavg"][w]),
                        "trait_mean_final": float(fin["trait_mean"][w]),
                        "trait_sd_final": float(fin["trait_sd"][w]),
                        "alive_frac": float(m["alive_frac"][w]),
                        "alive_final": int(fin["alive"][w].sum()),
                        "births": float(m["births"][w]),
                        "deaths": float(m["deaths"][w]),
                        "food_per_slot": float(m["food_per_slot"][w]),
                        "mean_lifetime": float(m["mean_lifetime"][w]),
                        "generations_max": int(fin["generations_max"][w]),
                        "lineages_alive": int(fin["lineages_alive"][w]),
                        "learned_birth_param_distance": float(drift[w]),
                        "birth_to_parent_birth_distance": float(
                            m["birth_to_parent_birth_distance"][w]
                        ),
                        "birth_to_parent_learned_distance": float(
                            m["birth_to_parent_learned_distance"][w]
                        ),
                    }
                )
        sel = [r for r in rows if r["regime"] == regime]
        summaries[regime] = {
            k: {
                "mean": float(np.nanmean([r[k] for r in sel])),
                "sd": float(np.nanstd([r[k] for r in sel])),
            }
            for k in (
                "trait_mean_timeavg",
                "trait_sd_final",
                "alive_frac",
                "births",
                "deaths",
                "food_per_slot",
                "mean_lifetime",
                "generations_max",
                "learned_birth_param_distance",
                "birth_to_parent_birth_distance",
                "birth_to_parent_learned_distance",
            )
        }
    tables = {"evolution_selection_45": pa.Table.from_pylist(rows)}
    summary = {
        "criterion": "4.5",
        "regimes": summaries,
        "adapt_period": adapt_period,
        "ticks": ticks,
        "seeds": list(seeds),
        "worlds_per_seed": worlds_per_seed,
        "world": WORLD,
        "food": FOOD,
    }
    md = [
        f"### Criterion 4.5 - per-regime exploratory runs ({ticks} ticks, {len(seeds)} seeds x "
        f"{worlds_per_seed} worlds)",
        "",
        "Each agent runs a gradient-free (1+1) lifetime hill-climb on its action bias every "
        f"{adapt_period} ticks, so Lamarckian inheritance has an acquired component to transmit.",
        "",
        "| regime | trait (time-avg) | trait sd (final) | alive frac | births | deaths | "
        "food/slot | mean lifetime | max gen | newborn vs parent birth params | "
        "newborn vs parent learned params |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for regime, s in summaries.items():
        cells = [
            regime,
            "{:.3f} ± {:.3f}".format(
                s["trait_mean_timeavg"]["mean"], s["trait_mean_timeavg"]["sd"]
            ),
            "{:.3f} ± {:.3f}".format(s["trait_sd_final"]["mean"], s["trait_sd_final"]["sd"]),
            "{:.2f} ± {:.2f}".format(s["alive_frac"]["mean"], s["alive_frac"]["sd"]),
            "{:.0f} ± {:.0f}".format(s["births"]["mean"], s["births"]["sd"]),
            "{:.0f} ± {:.0f}".format(s["deaths"]["mean"], s["deaths"]["sd"]),
            "{:.3f} ± {:.3f}".format(s["food_per_slot"]["mean"], s["food_per_slot"]["sd"]),
            "{:.1f} ± {:.1f}".format(s["mean_lifetime"]["mean"], s["mean_lifetime"]["sd"]),
            "{:.1f} ± {:.1f}".format(s["generations_max"]["mean"], s["generations_max"]["sd"]),
            "{:.3f} ± {:.3f}".format(
                s["birth_to_parent_birth_distance"]["mean"],
                s["birth_to_parent_birth_distance"]["sd"],
            ),
            "{:.3f} ± {:.3f}".format(
                s["birth_to_parent_learned_distance"]["mean"],
                s["birth_to_parent_learned_distance"]["sd"],
            ),
        ]
        md.append("| " + " | ".join(cells) + " |")
    md.append("")
    return rows, summary, tables, "\n".join(md)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--criterion", choices=["43", "44", "45"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--ticks", type=int, default=None)
    p.add_argument("--worlds-per-seed", type=int, default=None)
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    seeds = a.seeds or ([0, 1, 2, 3, 4] if a.criterion == "45" else list(range(10)))
    t0 = time.time()
    if a.criterion == "43":
        rows, summary, tables, md = criterion_43(
            seeds, ticks=a.ticks or 2000, worlds_per_seed=a.worlds_per_seed or 4
        )
        name = "43"
    elif a.criterion == "44":
        rows, summary, tables, md = criterion_44(seeds, ticks=a.ticks or 100_000)
        name = "44"
    else:
        rows, summary, tables, md = criterion_45(
            seeds, ticks=a.ticks or 3000, worlds_per_seed=a.worlds_per_seed or 4
        )
        name = "45"
    summary["command"] = (
        "python -m experiments.learning.evolution_selection --criterion {} --seeds {}".format(
            name,
            " ".join(map(str, seeds)),
        )
    )
    summary["wall_s"] = round(time.time() - t0, 1)
    summary["data_label"] = "MEASURED on mocks/ M6-style world, not the production simulation"
    for stem, table in tables.items():
        import pyarrow.parquet as pq

        pq.write_table(table, os.path.join(a.out_dir, stem + ".parquet"))
    with open(os.path.join(a.out_dir, f"evolution_selection_{name}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(a.out_dir, f"evolution_selection_{name}.md"), "w") as fh:
        fh.write(summary["command"] + "\n\n" + md)
    print(md)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("world", "food")}, indent=2))
    return rows, summary


if __name__ == "__main__":
    main()
