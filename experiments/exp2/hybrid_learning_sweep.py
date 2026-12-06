"""Stronger within-lifetime learning: where does Lamarckian inheritance stop being a no-op?

AND-21's hybrid found Darwinian and Lamarckian near-equivalent, with the likely reason that a
parent's lifetime PPO drift (KL ~1e-3 per update, one update per 64-tick lifetime) is far smaller
than the neural mutation scale (sigma 0.02, L2 norm ~6.8 over 114k parameters). This sweep raises
the drift by moving two knobs and measures the drift directly:

* learning rate: 3e-4 (AND-21 default), 3e-3, 1e-2;
* lifetime length: 1x (64 ticks, AND-21 default), 2x (128), 4x (256) -- still one PPO update per
  lifetime, so a longer lifetime means more steps per update, not more updates;

for Darwinian and Lamarckian inheritance. `param_drift` is the mean L2 distance between each living
agent's learned parameters and the parameters it was born with (learning/evolution/hybrid.py); the
mutation distance is the realised L2 norm of the heredity noise, taken from the Darwinian runs'
`birth_to_parent_birth_distance`, so the ratio `param_drift / mutation distance` is a direct measure
of whether inheritance of learned weights can carry anything the mutation does not.

A cultural-control arm at the strongest setting (highest lr, longest lifetime) is the reference for
"no weight inheritance at all": if drift is large but Lamarckian still matches Darwinian, the
explanation is not the drift size.

    python -m experiments.exp2.hybrid_learning_sweep --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.exp2.hybrid_inheritance import run

LRS = (3e-4, 3e-3, 1e-2)
LIFETIME_MULTIPLIERS = (1, 2, 4)
BASE_ROLLOUT = 64
REGIMES = ("darwinian", "lamarckian")
OUT_DIR = os.path.join("benchmarks", "learning", "results")
KEYS = (
    "param_drift_mean",
    "param_drift_last",
    "birth_to_parent_birth_distance",
    "birth_to_parent_learned_distance",
    "policy_divergence_first",
    "policy_divergence_last",
    "deaths_total",
    "births_total",
    "alive_end",
    "kl_mean",
    "nan_skips_total",
    "food_per_generation",
    "trait_mean_timeavg",
)


def cells(args) -> list[tuple[float, int, str]]:
    """(lr, rollout_len, regime) cells, plus the cultural control at the strongest setting."""
    lrs = args.lrs or list(LRS)
    lifetimes = [BASE_ROLLOUT * m for m in (args.lifetimes or LIFETIME_MULTIPLIERS)]
    out = []
    for lr, rollout in itertools.product(lrs, lifetimes):
        for regime in REGIMES:
            out.append((lr, rollout, regime))
        if rollout == max(lifetimes) and lr == max(lrs):
            out.append((lr, rollout, "cultural_control"))
    return out


CONTRAST_KEYS = (
    "policy_divergence_last",
    "deaths_total",
    "births_total",
    "alive_end",
    "food_per_generation",
    "param_drift_mean",
    "birth_to_parent_learned_distance",
    "birth_to_parent_birth_distance",
)


def contrasts(rows: list[dict]) -> dict:
    """Per-seed paired Lamarckian - Darwinian differences, per cell and pooled."""
    idx = {(r["lr"], r["lifetime_ticks"], r["regime"], r["seed"]): r for r in rows}
    acc: dict[str, dict[str, list]] = {"pooled": {k: [] for k in CONTRAST_KEYS}}
    for lr, rollout in sorted({(r["lr"], r["lifetime_ticks"]) for r in rows}):
        cell = f"lr{lr:g}_len{rollout}"
        acc[cell] = {k: [] for k in CONTRAST_KEYS}
        for s in sorted({r["seed"] for r in rows}):
            a = idx.get((lr, rollout, "darwinian", s))
            b = idx.get((lr, rollout, "lamarckian", s))
            if a is None or b is None:
                continue
            for k in CONTRAST_KEYS:
                acc[cell][k].append(b[k] - a[k])
                acc["pooled"][k].append(b[k] - a[k])
    stats = {}
    for name, per in acc.items():
        stats[name] = {}
        for k, v in per.items():
            if not v:
                continue
            stats[name][k] = {
                "mean": float(np.mean(v)),
                "ci95": float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))
                if len(v) > 1
                else float("nan"),
                "n": len(v),
            }
    return stats


def summarize(rows: list[dict]) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["lr"], r["rollout_len"], r["regime"]), []).append(r)
    out = {}
    for (lr, rollout, regime), sel in sorted(groups.items()):
        key = f"lr{lr:g}_len{rollout}_{regime}"
        entry = {
            k: {
                "mean": float(np.nanmean([r[k] for r in sel])),
                "sd": float(np.nanstd([r[k] for r in sel])),
            }
            for k in KEYS
        }
        entry["extinction_rate"] = float(np.mean([r["extinct"] for r in sel]))
        entry["lr"] = lr
        entry["lifetime_ticks"] = rollout
        entry["n"] = len(sel)
        out[key] = entry
    # Drift/mutation ratio per (lr, rollout): drift from each regime, mutation distance from the
    # Darwinian run at the same setting (identical noise, so it is the same scale in both).
    for (lr, rollout, regime), _sel in groups.items():
        ref = out.get(f"lr{lr:g}_len{rollout}_darwinian") or out[f"lr{lr:g}_len{rollout}_{regime}"]
        mut = ref["birth_to_parent_birth_distance"]["mean"]
        key = f"lr{lr:g}_len{rollout}_{regime}"
        out[key]["mutation_distance"] = mut
        out[key]["drift_over_mutation"] = (
            out[key]["param_drift_mean"]["mean"] / mut if mut > 0.5 else None
        )
    return out


def n_desc(summary: dict) -> str:
    ns = sorted({s["n"] for s in summary.values()})
    return str(ns[0]) if len(ns) == 1 else f"{ns[0]}-{ns[-1]} (per cell in the JSON)"


def markdown(summary: dict, contrast: dict, seeds, generations: int, command: str) -> str:
    lines = [
        command,
        "",
        "### Where Lamarckian inheritance stops being a no-op",
        "",
        f"Mock M6-style hybrid world (one world per run), {n_desc(summary)} seeds per cell, "
        f"{generations} generations, one PPO update per lifetime. `drift` is the mean L2 distance "
        "between a living agent's learned and birth parameters, averaged over generations; "
        "`mutation` is the realised L2 norm of the heredity noise (Darwinian arm, same setting); "
        "`ratio` = drift / mutation.",
        "",
        "| lr | lifetime ticks | regime | drift | mutation | ratio | learned-policy divergence "
        "first -> last | births | deaths | alive end | KL/update | food/gen |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, s in summary.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{s['lr']:g}",
                    str(s["lifetime_ticks"]),
                    key.split("_")[-1],
                    f"{s['param_drift_mean']['mean']:.2f} +- {s['param_drift_mean']['sd']:.2f}",
                    f"{s['mutation_distance']:.2f}",
                    "n/a"
                    if s["drift_over_mutation"] is None
                    else f"{s['drift_over_mutation']:.2f}",
                    f"{s['policy_divergence_first']['mean']:.1f} -> "
                    f"{s['policy_divergence_last']['mean']:.1f}",
                    f"{s['births_total']['mean']:.0f}",
                    f"{s['deaths_total']['mean']:.0f}",
                    f"{s['alive_end']['mean']:.1f}",
                    f"{s['kl_mean']['mean']:.1e}",
                    f"{s['food_per_generation']['mean']:.2f}",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Per-run values: `benchmarks/learning/results/hybrid_learning_sweep.parquet`; "
        "per-generation trajectories: `hybrid_learning_sweep_trace.parquet`.",
        "",
        "Sanity arm: Lamarckian minus Darwinian, paired per seed. If weight inheritance does "
        "anything, it should first show as a newborn born closer to its parent's *learned* "
        "parameters (`newborn vs parent learned`), and only then, if at all, in behaviour and "
        "survivorship.",
        "",
        "| cell | newborn vs parent learned | learned-policy divergence (last gen) | deaths | "
        "births | alive end | food/gen |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in contrast.items():

        def cell(k, c=c):
            if k not in c:
                return "n/a"
            return f"{c[k]['mean']:+.2f} +- {c[k]['ci95']:.2f}"

        lines.append(
            f"| {name} | {cell('birth_to_parent_learned_distance')} | "
            f"{cell('policy_divergence_last')} | {cell('deaths_total')} | "
            f"{cell('births_total')} | {cell('alive_end')} | {cell('food_per_generation')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lrs", type=float, nargs="+", default=None, help="default: the full grid")
    p.add_argument("--lifetimes", type=int, nargs="+", default=None, help="multipliers of 64")
    p.add_argument("--generations", type=int, default=20)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--out-dir", default=OUT_DIR)
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    partial = os.path.join(args.out_dir, "hybrid_learning_sweep.partial.jsonl")
    rows = []
    if os.path.exists(partial):
        with open(partial) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    done = {(r["lr"], r["lifetime_ticks"], r["regime"], r["seed"]) for r in rows}
    trace_partial = os.path.join(args.out_dir, "hybrid_learning_sweep_trace.partial.jsonl")
    traces = []
    if os.path.exists(trace_partial):
        with open(trace_partial) as fh:
            traces = [json.loads(line) for line in fh if line.strip()]
    for lr, rollout, regime in cells(args):
        for seed in args.seeds:
            if (lr, rollout, regime, seed) in done:
                continue
            res = run(regime, seed, args.generations, rollout, args.seq_len, lr=lr)
            row = res["row"]
            row.update(lr=lr, lifetime_ticks=rollout, agents=8)
            rows.append(row)
            for g in range(len(res["trace"]["trait_mean"])):
                trace = {
                    "lr": lr,
                    "lifetime_ticks": rollout,
                    "regime": regime,
                    "seed": seed,
                    "generation": g,
                    **{k: float(res["trace"][k][g]) for k in res["trace"]},
                }
                traces.append(trace)
                with open(trace_partial, "a") as fh:
                    fh.write(json.dumps(trace) + "\n")
            with open(partial, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    summary = summarize(rows)
    contrast = contrasts(rows)
    command = (
        "python -m experiments.exp2.hybrid_learning_sweep --seeds "
        f"{' '.join(map(str, args.seeds))} --generations {args.generations}"
    )
    os.makedirs(args.out_dir, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows), os.path.join(args.out_dir, "hybrid_learning_sweep.parquet")
    )
    pq.write_table(
        pa.Table.from_pylist(traces),
        os.path.join(args.out_dir, "hybrid_learning_sweep_trace.parquet"),
    )
    with open(os.path.join(args.out_dir, "hybrid_learning_sweep.json"), "w") as fh:
        json.dump(
            {
                "command": command,
                "summary": summary,
                "lamarckian_minus_darwinian": contrast,
                "rows": rows,
                "lrs": list(LRS),
                "lifetime_ticks": [BASE_ROLLOUT * m for m in LIFETIME_MULTIPLIERS],
                "generations": args.generations,
                "seeds": args.seeds,
                "data_label": "MEASURED on the mock M6-style world; not the production simulation",
            },
            fh,
            indent=2,
        )
    md = markdown(summary, contrast, args.seeds, args.generations, command)
    with open(os.path.join(args.out_dir, "hybrid_learning_sweep.md"), "w") as fh:
        fh.write(md)
    print(md)
    return rows, summary


if __name__ == "__main__":
    main()
