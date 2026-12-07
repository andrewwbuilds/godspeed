"""Build the Experiment-1 report tables from the exported Parquet runs (no hand-typed numbers).

    python -m experiments.exp1_tables --root benchmarks/learning/results/exp1 \
        --out docs/learning/exp1_tables.md

Every table cell comes from a committed export written by ``experiments/exp1_run.py``; a cell
with no data is printed as ``unavailable`` with the reason, never filled in by hand. The unit is
one independent run (a training seed for learned arms, an evaluation seed set for baselines),
and nothing is pooled across agents or ticks for a p-value.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re

import numpy as np
import pyarrow.parquet as pq

PRIMARY_METRIC = "lifespan_rmst_ticks"
ARM_ORDER = ["a_random", "b_heuristic", "c_ff_ppo", "d_gru_ppo", "g_mappo", "e_evo", "f_hybrid"]
ARM_LABEL = {
    "a_random": "a: random (masked uniform)",
    "b_heuristic": "b: heuristic (HEURISTIC BASELINE, privileged)",
    "c_ff_ppo": "c: feedforward PPO",
    "d_gru_ppo": "d: recurrent PPO (GRU)",
    "g_mappo": "g: MAPPO (pooled centralized critic)",
    "e_evo": "e: evolution-only (GODS-5)",
    "f_hybrid": "f: hybrid RL+evolution (GODS-5)",
}


# ---------------------------------------------------------------- small statistics library
def bootstrap_ci(values, n_resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, float)
    if v.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_resamples, v.size), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def welch(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return {"t": float("nan"), "df": float("nan"), "p": float("nan")}
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if va + vb == 0:
        return {"t": float("nan"), "df": float("nan"), "p": float("nan")}
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    return {"t": float(t), "df": float(df), "p": t_two_sided_p(float(t), float(df))}


def t_two_sided_p(t: float, df: float) -> float:
    if not np.isfinite(t) or df <= 0:
        return float("nan")
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0.0, abs(t), 20001)
    pdf = c * (1 + x**2 / df) ** (-(df + 1) / 2)
    area = float(np.sum((pdf[1:] + pdf[:-1]) * np.diff(x)) / 2)
    return max(0.0, min(1.0, 1.0 - 2.0 * area))


def mann_whitney(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return {"u": float("nan"), "p": float("nan")}
    allv = np.concatenate([a, b])
    ranks = allv.argsort().argsort().astype(float) + 1.0
    r1 = ranks[: a.size].sum()
    u1 = r1 - a.size * (a.size + 1) / 2
    mu = a.size * b.size / 2
    sd = math.sqrt(a.size * b.size * (a.size + b.size + 1) / 12)
    z = (u1 - mu) / sd if sd > 0 else float("nan")
    p = math.erfc(abs(z) / math.sqrt(2)) if np.isfinite(z) else float("nan")
    return {"u": float(u1), "p": float(p)}


def hedges_g(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return float("nan")
    d = (a.mean() - b.mean()) / sp
    return float(d * (1 - 3 / (4 * (n1 + n2) - 9)))


def holm(pvalues: list[float]) -> list[float]:
    idx = [i for i, p in enumerate(pvalues) if np.isfinite(p)]
    order = sorted(idx, key=lambda i: pvalues[i])
    m, out = len(order), [float("nan")] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pvalues[i])
        running = max(running, adj)
        out[i] = running
    return out


# ------------------------------------------------------------------------------ data loading
def load_runs(root: str) -> list[dict]:
    runs = []
    for manifest_path in sorted(
        glob.glob(os.path.join(root, "runs", "arm=*", "run_id=*", "run_manifest.parquet"))
    ):
        manifest = pq.read_table(manifest_path).to_pylist()[0]
        run_dir = os.path.dirname(manifest_path)
        metrics = pq.read_table(os.path.join(run_dir, "run_metrics.parquet")).to_pylist()
        audit = []
        for f in glob.glob(os.path.join(run_dir, "reward_audit_*.parquet")):
            audit += pq.read_table(f).to_pylist()
        episodes = []
        for f in glob.glob(os.path.join(run_dir, "eval_episode_*.parquet")):
            episodes += pq.read_table(f).to_pylist()
        runs.append(
            dict(
                manifest=manifest,
                metrics=metrics,
                audit=audit,
                episodes=episodes,
                run_id=manifest["run_id"],
                arm=manifest["arm"],
            )
        )
    return runs


def metric_values(runs, arm: str, metric: str, distribution: str = "train") -> np.ndarray:
    vals = [
        r["value"]
        for run in runs
        if run["arm"] == arm
        for r in run["metrics"]
        if r["metric"] == metric and r["eval_distribution"] == distribution
    ]
    return np.asarray(vals, float)


def task_of(run_id: str) -> str:
    """``<arm>-<task>-s<seed>[-g<gamma>]``; arms contain no hyphen, so field 1 is the task."""
    return run_id.split("-")[1]


def fmt(values) -> str:
    v = np.asarray(values, float)
    if v.size == 0:
        return "unavailable"
    if v.size == 1:
        return f"{v[0]:.2f}"
    lo, hi = bootstrap_ci(v)
    return f"{v.mean():.2f} [{lo:.2f}, {hi:.2f}] (n={v.size})"


# ---------------------------------------------------------------------------------- tables
def table_inventory(runs, arms) -> list[str]:
    out = [
        "| arm | runs | status | agent-steps per learned run | wall clock s (median) | notes |",
        "|---|---|---|---|---|---|",
    ]
    for arm in arms:
        sel = [r for r in runs if r["arm"] == arm]
        if not sel:
            out.append(
                f"| {ARM_LABEL.get(arm, arm)} | 0 | unavailable | unavailable | "
                "unavailable | no runs exported |"
            )
            continue
        statuses = ",".join(sorted({r["manifest"]["status"] for r in sel}))
        budgets = {
            r["manifest"]["agent_step_budget"] for r in sel if r["manifest"]["agent_step_budget"]
        }
        budget = f"{min(budgets):,}" if budgets else "0 (baseline, no training)"
        wall = float(np.median([r["manifest"]["wall_time_s"] for r in sel]))
        out.append(
            f"| {ARM_LABEL.get(arm, arm)} | {len(sel)} | {statuses} | {budget} | {wall:.0f} | |"
        )
    return out


def table_primary(runs, arms) -> list[str]:
    out = [
        "| arm | lifespan RMST to tau, train | censoring fraction | mean lifespan "
        "(survey-biased) | deaths-only mean | held-out RMST | gen. gap (train - held out) |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        rmst = metric_values(runs, arm, PRIMARY_METRIC)
        if rmst.size == 0:
            out.append(f"| {ARM_LABEL.get(arm, arm)} | unavailable | | | | | |")
            continue
        censor = metric_values(runs, arm, "lifespan_censoring_fraction")
        mean_life = metric_values(runs, arm, "lifespan_mean_ticks")
        held = metric_values(runs, arm, PRIMARY_METRIC, "held_out")
        gap = metric_values(runs, arm, "generalization_gap_rmst")
        deaths_only = [
            e["lifetime_ticks"]
            for r in runs
            if r["arm"] == arm
            for e in r["episodes"]
            if e["eval_distribution"] == "train" and e["deaths"]
        ]
        dmean = f"{np.mean(deaths_only):.2f}" if deaths_only else "no deaths"
        out.append(
            f"| {ARM_LABEL.get(arm, arm)} | {fmt(rmst)} | {fmt(censor)} | "
            f"{fmt(mean_life)} | {dmean} | {fmt(held)} | {fmt(gap)} |"
        )
    return out


def table_audit(runs, arms) -> list[str]:
    out = [
        "| arm | episodes | energy ledger error (max) | ledger closed (<1e-4) | NOOP "
        "fraction | inventory saturation | death at low energy |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        sel = [
            a
            for r in runs
            if r["arm"] == arm
            for a in r["audit"]
            if a["eval_distribution"] == "train"
        ]
        if not sel:
            out.append(f"| {ARM_LABEL.get(arm, arm)} | 0 | unavailable | unavailable | | | |")
            continue
        ledger = np.array([a["energy_ledger_error"] for a in sel], float)
        noop = np.array([a["noop_fraction"] for a in sel], float)
        sat = np.array([a["inventory_saturation"] for a in sel], float)
        low = np.array([a["death_at_low_energy_rate"] for a in sel], float)
        out.append(
            f"| {ARM_LABEL.get(arm, arm)} | {len(sel)} | {ledger.max():.2e} | "
            f"{'yes' if ledger.max() < 1e-4 else 'NO'} | {noop.mean():.3f} | "
            f"{np.nanmean(sat) if np.isfinite(sat).any() else float('nan'):.3f} | "
            f"{low.mean():.3f} |"
        )
    return out


def table_contrasts(runs, arms, metric=PRIMARY_METRIC, reference="a_random") -> list[str]:
    contrasts = []
    for arm in arms:
        if arm == reference:
            continue
        a, b = metric_values(runs, arm, metric), metric_values(runs, reference, metric)
        if a.size < 2 or b.size < 2:
            continue
        w, m = welch(a, b), mann_whitney(a, b)
        contrasts.append((arm, reference, w, m, hedges_g(a, b)))
    if not contrasts:
        return ["unavailable: need at least 2 runs per arm"]
    adj = holm([c[2]["p"] for c in contrasts])
    out = [
        "| contrast | n (arm / ref) | mean diff | Hedges g | Welch t | Welch p | Holm p | MWU p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (arm, ref, w, m, g), p_adj in zip(contrasts, adj, strict=True):
        a, b = metric_values(runs, arm, metric), metric_values(runs, ref, metric)
        out.append(
            f"| {arm} − {ref} | {a.size} / {b.size} | {a.mean() - b.mean():.2f} | "
            f"{g:.2f} | {w['t']:.2f} | {w['p']:.4f} | {p_adj:.4f} | {m['p']:.4f} |"
        )
    return out


DEFAULT_GAMMA = 0.99


def parsed_gamma(run_id: str) -> float:
    """Gamma from a ``-g<value>`` field; runs written before gamma tagging are the default."""
    for field in run_id.split("-")[3:]:
        if not field.startswith("g"):
            continue
        try:
            return float(field[1:])
        except ValueError:
            continue
    return DEFAULT_GAMMA


def table_gamma(runs) -> list[str]:
    swept = {
        (r["arm"], task_of(r["run_id"]))
        for r in runs
        if parsed_gamma(r["run_id"]) != DEFAULT_GAMMA
    }
    by = {}
    for r in runs:
        if (r["arm"], task_of(r["run_id"])) not in swept:
            continue
        gamma = parsed_gamma(r["run_id"])
        by.setdefault((r["arm"], gamma), []).append(
            [
                m["value"]
                for m in r["metrics"]
                if m["metric"] == PRIMARY_METRIC and m["eval_distribution"] == "train"
            ]
        )
    if not by:
        return ["unavailable: no gamma-sweep runs exported"]
    out = ["| arm | gamma | lifespan RMST (mean [95% CI], n) |", "|---|---|---|"]
    for (arm, gamma), vals in sorted(by.items()):
        flat = [v[0] for v in vals if v]
        out.append(f"| {ARM_LABEL.get(arm, arm)} | {gamma} | {fmt(flat)} |")
    return out


def fingerprint(root: str) -> str:
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(root, "runs", "**", "*.parquet"), recursive=True)):
        h.update(os.path.basename(path).encode())
        h.update(str(os.path.getsize(path)).encode())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="benchmarks/learning/results/exp1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="Experiment 1 tables (generated)")
    ap.add_argument("--task", default="", help="keep only runs of this task")
    ap.add_argument(
        "--run-id-tag",
        "--run-id-suffix",
        dest="run_id_tag",
        default="",
        help="keep only runs whose run_id carries this tag field (e.g. D4 matches "
        "''...-s1000-D4-b819200''); 'none' keeps runs with no tag field, so a tagged sweep is "
        "never pooled with the confirmatory cells",
    )
    args = ap.parse_args()

    runs = load_runs(args.root)
    if args.task:
        runs = [r for r in runs if task_of(r["run_id"]) == args.task]
    if args.task:
        runs = [r for r in runs if task_of(r["run_id"]) == args.task]
    if args.run_id_tag == "none":
        runs = [r for r in runs if re.search(r"-s\d+(-g[0-9.]+)?-b\d+$", r["run_id"])]
    elif args.run_id_tag:
        tag = args.run_id_tag.lstrip("-")
        # a trailing `*` matches a family of numbered tags, e.g. `hp*` selects hp0..hp7, which an
        # exact `-hp-` match cannot because the suffix is part of the field
        pattern = re.compile("-" + re.escape(tag).replace(r"\*", "[A-Za-z0-9.]*") + "-")
        runs = [
            r for r in runs if pattern.search(r["run_id"]) or r["run_id"].endswith(tag)
        ]
    arms = [a for a in ARM_ORDER if any(r["arm"] == a for r in runs)]
    tasks = sorted({task_of(r["run_id"]) for r in runs})
    lines = [
        f"# {args.title}",
        "",
        f"Generated by `python -m experiments.exp1_tables --root {args.root}"
        + (f" --task {args.task}" if args.task else "")
        + (f" --run-id-tag={args.run_id_tag}" if args.run_id_tag else "")
        + f"` from "
        f"{len(runs)} exported runs (fingerprint `{fingerprint(args.root)}`). Every cell is "
        "computed from the Parquet exports; `unavailable` means no run covered it.",
        "",
        "Runs included: " + (
            f"run ids carrying the `{args.run_id_tag}` tag." if args.run_id_tag
            and args.run_id_tag != "none" else
            "runs with no extra tag field." if args.run_id_tag == "none" else
            "all exported runs."),
        "",
        "Arms present: " + ", ".join(arms) + ".",
        "",
    ]
    for task in tasks:
        subset = [r for r in runs if f"-{task}-" in r["run_id"]]
        lines += [f"## Task `{task}`", "", "### Run inventory", ""]
        lines += table_inventory(subset, [a for a in arms if any(r["arm"] == a for r in subset)])
        lines += ["", "### Primary and secondary endpoints (unit = run)", ""]
        lines += table_primary(subset, [a for a in arms if any(r["arm"] == a for r in subset)])
        lines += ["", "### Reward-hacking audit (criterion 3.3)", ""]
        lines += table_audit(subset, [a for a in arms if any(r["arm"] == a for r in subset)])
        lines += [
            "",
            "### Pre-registered contrasts against random (primary DV, Holm within this family)",
            "",
        ]
        lines += table_contrasts(subset, [a for a in arms if any(r["arm"] == a for r in subset)])
        lines += ["", "### Gamma sweep (exploratory)", ""]
        lines += table_gamma(subset)
        lines.append("")
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
    print(text)
    print(json.dumps({"runs": len(runs), "tasks": tasks}))


if __name__ == "__main__":
    main()
