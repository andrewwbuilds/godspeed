"""Generate the research report's summary tables from committed run exports.

    python -m benchmarks.learning.report_tables --out docs/learning/tables

Every cell is computed here from the Parquet/JSON exports under
``benchmarks/learning/results/<campaign>/runs/...``; nothing is hand-typed, and a cell with no
data prints ``unavailable: <reason>`` instead of a number. The experimental unit is one
independent run (a training seed), never an agent, an episode or a tick: every interval is a
percentile bootstrap over runs (10,000 resamples, seed 20261206) and every p-value is computed
from per-run values.

Authority order for each field, repeated in the table headers where it matters:

* ``arm``, ``seed``, ``agent_step_budget``, ``wall_time_s``, ``status``, ``reward_structure``
  come from ``run_manifest.parquet`` (never from a directory name).
* ``task`` and the cell tag come from ``config.json`` / ``run_id`` because schema 0.1.0
  manifests carry no task column.
* ``lifespan_rmst_ticks`` and friends come from ``run_metrics.parquet`` filtered to one
  ``eval_distribution``: that table holds one row per metric *and* distribution, so an
  unfiltered read returns two rows per run and doubles n.
* reward-audit maxima come from ``reward_audit_train.parquet``.

Outputs: ``coverage.md``, ``exp1_endpoints.md``, ``exp1_contrasts.md``, ``exp1_gamma.md``,
``exp1_m2.md``, ``exp2_arms.md``, ``exp2_contrasts.md``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pyarrow.parquet as pq

RESULTS = "benchmarks/learning/results"
CAMPAIGNS = ("exp1", "exp2", "exp2_survival", "exp2b")

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261206

# Minimum detectable standardised effect: two-sided two-sample t, 80 % power, equal n per arm.
# statsmodels is not a project dependency, so these are hard-coded from the documented command:
#   uv run --with statsmodels python -c "from statsmodels.stats.power import TTestIndPower as T;
#   print([(n, a, round(T().solve_power(nobs1=n, alpha=a, power=0.8), 3))
#          for a in (0.05, 0.01) for n in (3, 5, 6, 10, 20)])"
#   -> [(3,0.05,3.071),(5,0.05,2.024),(6,0.05,1.796),(10,0.05,1.325),(20,0.05,0.909),
#       (3,0.01,4.800),(5,0.01,2.744),(6,0.01,2.376),(10,0.01,1.686),(20,0.01,1.130)]
# Caveat: docs/learning/known_limitations.md quotes d = 2.6 at n = 3 and 1.97 at n = 6, and
# docs/learning/communication.md quotes 1.62 at n = 3; none of those reproduce from the
# documented command. This generator uses the reproduced, more conservative values.
MDE_ALPHA_05 = {3: 3.07, 5: 2.02, 6: 1.80, 10: 1.32, 20: 0.91}
MDE_HOLM_WORST = {3: 4.80, 5: 2.74, 6: 2.38, 10: 1.69, 20: 1.13}

ARM_LABEL = {
    "a_random": "a: random (masked uniform)",
    "b_heuristic": "b: heuristic (HEURISTIC BASELINE, privileged)",
    "c_ff_ppo": "c: feedforward PPO",
    "d_gru_ppo": "d: recurrent PPO (GRU)",
    "g_mappo": "g: MAPPO (pooled centralized critic)",
    "e_evo": "e: evolution-only",
    "f_hybrid": "f: hybrid RL+evolution",
    "no_comm": "(i) no_comm",
    "random_messages": "(ii) random_messages",
    "learned_ff": "(iii) learned_ff",
    "learned_recurrent": "(iv) learned_recurrent",
    "oracle_messages": "(v) oracle_messages (PRIVILEGED)",
    "frozen_symbol_head": "(vi) frozen_symbol_head (ARTIFACT CONTROL)",
}
ARM_ORDER = [
    "a_random",
    "b_heuristic",
    "c_ff_ppo",
    "d_gru_ppo",
    "g_mappo",
    "no_comm",
    "random_messages",
    "learned_ff",
    "learned_recurrent",
    "oracle_messages",
    "frozen_symbol_head",
]
CAMPAIGN_TASK = {
    "exp2": "information_sharing",
    "exp2_survival": "information_sharing_survival",
    "exp2b": "information_sharing_survival_inherit",
}
LADDER_RE = re.compile(r"AND27-d(?P<d>\d+)-u(?P<u>\d+)")
SEED_RE = re.compile(r"^s(\d+)$")
BUDGET_RE = re.compile(r"^b\d+$")
GAMMA_RE = re.compile(r"(?:^|-)(g\d+(?:\.\d+)?)(?:-|$)")


# --------------------------------------------------------------------------- data containers
@dataclass
class Run:
    campaign: str
    run_id: str
    arm: str
    task: str
    seed: int
    tag: str
    budget: int
    wall_time_s: float
    status: str
    structure: str
    horizon: int
    dir: str
    metrics: dict[tuple[str, str], float] = field(default_factory=dict)
    ledger_max: float = float("nan")
    noop_mean: float = float("nan")
    noop_max: float = float("nan")

    def value(self, metric: str, distribution: str = "train") -> float:
        return self.metrics.get((distribution, metric), float("nan"))

    @property
    def cell(self) -> str:
        return f"{self.task} / {self.tag or 'no tag'} / {self.budget:,}"


def parse_identity(run_id: str, arm: str, task_field: bool) -> tuple[str, int, str]:
    """``<arm>-[<task>-]s<seed>[-g<gamma>][-b<budget>][-<tag>...]`` -> (task, seed, tag).

    The ``b<budget>`` field is dropped from the tag because the manifest carries the budget
    authoritatively. ``task_field`` says whether field 2 of the run id is the task (Exp 1) or a
    cell tag such as ``kin``/``team`` (Exp 2b), in which case the task comes from config.json.
    """
    fields = run_id.split("-")
    if fields[0] != arm:
        fields = [arm, *fields]
    body = fields[1:]
    task = ""
    if task_field and body and not SEED_RE.match(body[0]):
        task = body.pop(0)
    seed = 0
    rest = []
    for part in body:
        match = SEED_RE.match(part)
        if match:
            seed = int(match.group(1))
            continue
        if BUDGET_RE.match(part):
            continue
        rest.append(part)
    return task, seed, "-".join(rest)


def load_campaign(campaign: str) -> list[Run]:
    root = os.path.join(RESULTS, campaign)
    runs: list[Run] = []
    pattern = os.path.join(root, "runs", "arm=*", "run_id=*", "run_manifest.parquet")
    for manifest_path in sorted(glob.glob(pattern)):
        manifest = pq.read_table(manifest_path).to_pylist()[0]
        run_dir = os.path.dirname(manifest_path)
        arm = manifest["arm"]
        run_id = manifest["run_id"]
        config = {}
        config_path = os.path.join(run_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as handle:
                config = json.load(handle)
        task, seed, tag = parse_identity(run_id, arm, task_field=campaign == "exp1")
        metrics: dict[tuple[str, str], float] = {}
        metrics_path = os.path.join(run_dir, "run_metrics.parquet")
        if os.path.exists(metrics_path):
            for row in pq.read_table(metrics_path).to_pylist():
                metrics[(row["eval_distribution"], row["metric"])] = float(row["value"])
        ledger, noop = [], []
        audit_path = os.path.join(run_dir, "reward_audit_train.parquet")
        if os.path.exists(audit_path):
            audit = pq.read_table(audit_path).to_pylist()
            ledger = [row["energy_ledger_error"] for row in audit]
            noop = [row["noop_fraction"] for row in audit]
        runs.append(
            Run(
                campaign=campaign,
                run_id=run_id,
                arm=arm,
                task=config.get("task") or task or CAMPAIGN_TASK.get(campaign, "unknown"),
                seed=int(manifest.get("seed", seed)),
                tag=tag,
                budget=int(manifest["agent_step_budget"]),
                wall_time_s=float(manifest["wall_time_s"]),
                status=str(manifest.get("status")),
                structure=manifest.get("reward_structure")
                or config.get("reward_structure")
                or "independent",
                horizon=int(config.get("horizon") or 0),
                dir=run_dir,
                metrics=metrics,
                ledger_max=float(np.max(ledger)) if ledger else float("nan"),
                noop_mean=float(np.mean(noop)) if noop else float("nan"),
                noop_max=float(np.max(noop)) if noop else float("nan"),
            )
        )
    return runs


def load_all() -> dict[str, list[Run]]:
    return {campaign: load_campaign(campaign) for campaign in CAMPAIGNS}


# --------------------------------------------------------------------------- episode helpers
def episode_horizon(run: Run) -> int:
    path = os.path.join(run.dir, "eval_episode_train.parquet")
    if not os.path.exists(path):
        return 0
    table = pq.read_table(path, columns=["horizon"])
    return int(table.column("horizon")[0].as_py()) if table.num_rows else 0


def task_tau(runs: list[Run]) -> dict[str, int]:
    """Episode horizon (tau, the RMST cap) per task, from the exports themselves."""
    taus: dict[str, int] = {}
    for run in runs:
        if run.task in taus and taus[run.task]:
            continue
        horizon = run.horizon or episode_horizon(run)
        if horizon:
            taus[run.task] = horizon
    for run in runs:
        taus.setdefault(run.task, 0)
        if not taus[run.task]:
            value = max(
                run.value("lifespan_rmst_ticks", "train"),
                run.value("lifespan_rmst_ticks", "held_out"),
            )
            if np.isfinite(value):
                taus[run.task] = int(round(value))
    return taus


def episode_success(run: Run, distribution: str) -> float:
    """Share of evaluation episodes in which at least one food unit was consumed.

    Same definition as ``benchmarks/learning/and27_ladder_summary.py``: success is a property of
    the episode (any agent ate), so a memoryless policy that commits to a site scores 0.5 by
    luck, not 0.
    """
    path = os.path.join(run.dir, f"eval_episode_{distribution}.parquet")
    if not os.path.exists(path):
        return float("nan")
    table = pq.read_table(path, columns=["episode_index", "food_consumed"]).to_pandas()
    if table.empty:
        return float("nan")
    return float(table.groupby("episode_index").food_consumed.sum().gt(0).mean())


def episode_rmst(run: Run, distribution: str) -> tuple[float, float]:
    path = os.path.join(run.dir, f"eval_episode_{distribution}.parquet")
    if not os.path.exists(path):
        return (float("nan"), float("nan"))
    table = pq.read_table(path, columns=["lifetime_ticks", "censored", "horizon"]).to_pandas()
    if table.empty:
        return (float("nan"), float("nan"))
    horizon = int(table.horizon.iloc[0])
    return (
        float(np.minimum(table.lifetime_ticks.to_numpy(float), horizon).mean()),
        float(table.censored.to_numpy(float).mean()),
    )


def rmst(run: Run, distribution: str = "train") -> float:
    value = run.value("lifespan_rmst_ticks", distribution)
    if np.isfinite(value):
        return value
    return episode_rmst(run, distribution)[0]


def censoring(run: Run, distribution: str = "train") -> float:
    value = run.value("lifespan_censoring_fraction", distribution)
    if np.isfinite(value):
        return value
    return episode_rmst(run, distribution)[1]


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(v, size=(BOOTSTRAP_RESAMPLES, v.size), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def bootstrap_diff_ci(a, b) -> tuple[float, float]:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    da = rng.choice(a, size=(BOOTSTRAP_RESAMPLES, a.size), replace=True).mean(axis=1)
    db = rng.choice(b, size=(BOOTSTRAP_RESAMPLES, b.size), replace=True).mean(axis=1)
    difference = da - db
    return (float(np.percentile(difference, 2.5)), float(np.percentile(difference, 97.5)))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    if not np.isfinite(t) or not np.isfinite(df) or df <= 0:
        return float("nan")
    return min(1.0, max(0.0, _betai(df / 2.0, 0.5, df / (df + t * t))))


def welch(a, b) -> dict:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {"t": float("nan"), "df": float("nan"), "p": float("nan")}
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    if va + vb <= 0:
        return {"t": float("nan"), "df": float("nan"), "p": float("nan")}
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    return {"t": float(t), "df": float(df), "p": t_two_sided_p(float(t), float(df))}


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    size = values.size
    ranks = np.empty(size, float)
    i = 0
    while i < size:
        j = i
        while j + 1 < size and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def mann_whitney(a, b) -> dict:
    """U for the first sample; normal approximation, tie and continuity corrected."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {"u": float("nan"), "p": float("nan")}
    pooled = np.concatenate([a, b])
    ranks = _average_ranks(pooled)
    u1 = float(ranks[: a.size].sum() - a.size * (a.size + 1) / 2.0)
    n = a.size + b.size
    _, counts = np.unique(pooled, return_counts=True)
    tie = float(np.sum(counts**3 - counts)) / (n * (n - 1))
    sd = math.sqrt(a.size * b.size / 12.0 * ((n + 1) - tie))
    if sd <= 0:
        return {"u": u1, "p": float("nan")}
    centre = u1 - a.size * b.size / 2.0
    z = (centre - 0.5 * math.copysign(1.0, centre)) / sd if centre else 0.0
    return {"u": u1, "p": math.erfc(abs(z) / math.sqrt(2.0))}


def cliffs_delta(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    result = mann_whitney(a, b)
    if not np.isfinite(result["u"]) or a.size == 0 or b.size == 0:
        return float("nan")
    return float(2.0 * result["u"] / (a.size * b.size) - 1.0)


def hedges_g(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    sp = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp <= 0:
        return float("nan")
    d = (a.mean() - b.mean()) / sp
    return float(d * (1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)))


def one_sample(diffs) -> dict:
    v = np.asarray(diffs, float)
    v = v[np.isfinite(v)]
    if v.size < 2 or v.std(ddof=1) == 0:
        return {"t": float("nan"), "df": float("nan"), "p": float("nan"), "g": float("nan")}
    t = float(v.mean() / (v.std(ddof=1) / math.sqrt(v.size)))
    df = v.size - 1.0
    g = float(v.mean() / v.std(ddof=1) * (1.0 - 3.0 / (4.0 * v.size - 5.0)))
    return {"t": t, "df": df, "p": t_two_sided_p(t, df), "g": g}


def paired_delta(diffs) -> float:
    """Cliff's delta for paired differences against zero (one-sample analogue)."""
    v = np.asarray(diffs, float)
    v = v[np.isfinite(v)]
    if v.size == 0 or np.all(v == 0):
        return 0.0
    positive = float(np.sum(v > 0))
    negative = float(np.sum(v < 0))
    return (positive - negative) / v.size


def holm(pvalues: list[float]) -> list[float]:
    order = [i for i, p in enumerate(pvalues) if np.isfinite(p)]
    out = [float("nan")] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(sorted(order, key=lambda i: pvalues[i])):
        adjusted = min(1.0, (len(order) - rank) * pvalues[index])
        running = max(running, adjusted)
        out[index] = running
    return out


def mde(n: int, alpha: float = 0.05) -> float:
    table = MDE_ALPHA_05 if alpha == 0.05 else MDE_HOLM_WORST
    return table.get(n, float("nan"))


def verdict(g: float, p_corrected: float, n: int, saturated: bool = False) -> str:
    """The repo's own rule (docs/learning/known_limitations.md §5).

    Below the n-specific MDE the contrast is `inconclusive`, never a null. Rejection needs both
    a corrected p < 0.05 and |g| at or above the alpha = 0.05 MDE.
    """
    if n < 3:
        return "unavailable: n < 3"
    if not np.isfinite(g):
        return "inconclusive (all paired differences are zero, g undefined)"
    bar = mde(n, 0.05)
    if not np.isfinite(bar):
        return f"inconclusive (|g| {abs(g):.2f}; no MDE for n = {n})"
    if abs(g) < bar:
        return "below MDE (inconclusive)"
    if np.isfinite(p_corrected) and p_corrected < 0.05:
        return "rejects H0" + (" (ceiling-limited)" if saturated else "")
    return "inconclusive (|g| >= MDE but p >= 0.05)"


def directional(text: str, supports: str, holds: bool) -> str:
    """Attach the pre-registration's direction to a verdict, without softening it."""
    if not holds:
        return text + " — point estimate opposite to the hypothesis"
    if text.startswith("rejects H0"):
        return text + f" — supports {supports}"
    return text


# --------------------------------------------------------------------------- formatting
def fmt(value: float, digits: int = 3) -> str:
    return "unavailable" if not np.isfinite(value) else f"{value:.{digits}f}"


def fmt_g(value: float) -> str:
    return "unavailable: g undefined (zero variance)" if not np.isfinite(value) else f"{value:.2f}"


def fmt_sci(value: float) -> str:
    if not np.isfinite(value):
        return "unavailable"
    if value == 0:
        return "0"
    return f"{value:.2e}"


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "unavailable"
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def fmt_ci(values, digits: int = 3) -> str:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "unavailable: no runs"
    if v.size == 1:
        return f"{v[0]:.{digits}f} (n=1)"
    lo, hi = bootstrap_ci(v)
    return f"{v.mean():.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}] (n={v.size})"


def fmt_ci_sci(values) -> str:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "unavailable: no runs"
    if v.size == 1:
        return f"{fmt_sci(v[0])} (n=1)"
    lo, hi = bootstrap_ci(v)
    return f"{fmt_sci(v.mean())} [{fmt_sci(lo)}, {fmt_sci(hi)}] (n={v.size})"


def seeds_text(seeds) -> str:
    """Sorted seed list, contiguous runs collapsed to ranges."""
    values = sorted({int(s) for s in seeds})
    if not values:
        return "none"
    runs: list[list[int]] = []
    for value in values:
        if runs and value == runs[-1][1] + 1:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    parts = [f"{a}–{b}" if b > a else str(a) for a, b in runs]
    return f"{', '.join(parts)} ({len(values)} seeds)"


def campaign_command() -> str:
    return "python -m benchmarks.learning.report_tables --out docs/learning/tables"


def header(
    title: str,
    table: str,
    seeds: str,
    budget: str,
    cannot: str,
    source: str,
    extra: tuple[str, ...] = (),
) -> list[str]:
    lines = [
        f"# {title}",
        "",
        f"Generated by `{campaign_command()}` (table `{table}`); every cell is read from committed "
        f"Parquet/JSON, never typed by hand. Source: {source.rstrip('.')}.",
        "",
        f"- Command: `{campaign_command()}`",
        f"- Seeds (experimental unit = one run): {seeds}",
        f"- Budget: {budget}",
        f"- Bootstrap: {BOOTSTRAP_RESAMPLES:,} resamples over runs, percentile 95 % interval, "
        f"seed {BOOTSTRAP_SEED}.",
    ]
    lines += [f"- {line}" for line in extra]
    lines += [f"- **What this table cannot support:** {cannot}", ""]
    return lines


def arm_label(arm: str) -> str:
    return ARM_LABEL.get(arm, arm)


def sorted_arms(arms) -> list[str]:
    return sorted(arms, key=lambda a: ARM_ORDER.index(a) if a in ARM_ORDER else 99)


# --------------------------------------------------------------------------- 1. coverage
def build_coverage(data: dict[str, list[Run]]) -> tuple[str, str]:
    total = sum(len(runs) for runs in data.values())
    lines = header(
        "Run inventory: every committed campaign",
        "coverage.md",
        "per row (listed in the seeds line of each campaign)",
        "per row (listed in the agent-steps column)",
        "any claim about what a campaign *showed*: this is the inventory of what exists, and an "
        "absent cell stays absent rather than being inferred from a neighbouring one.",
        "`benchmarks/learning/results/<campaign>/runs/arm=*/run_id=*/run_manifest.parquet`",
        extra=(
            f"{total} committed runs across {len(data)} campaigns. `arm`, `agent_step_budget`, "
            "`wall_time_s` and `status` are manifest values; `task` and the cell tag come from "
            "`config.json` / `run_id` because schema 0.1.0 manifests carry no task column.",
        ),
    )
    for campaign in CAMPAIGNS:
        runs = data[campaign]
        lines += [f"## `{campaign}` ({len(runs)} runs)", ""]
        if not runs:
            lines += ["unavailable: no exported runs", ""]
            continue
        groups: dict[tuple[str, str, str, int], list[Run]] = {}
        for run in runs:
            groups.setdefault((run.arm, run.task, run.tag, run.budget), []).append(run)
        lines += [
            "| arm | task | cell / run-id tag | n runs | agent-steps per run | "
            "wall-clock median s | status |",
            "|---|---|---|---|---|---|---|",
        ]
        for key in sorted(
            groups,
            key=lambda k: (k[1], k[3], k[2], ARM_ORDER.index(k[0]) if k[0] in ARM_ORDER else 99),
        ):
            arm, task, tag, budget = key
            sel = groups[key]
            statuses = ",".join(sorted({run.status for run in sel}))
            median = float(np.median([run.wall_time_s for run in sel]))
            steps = "0 (baseline, no training)" if budget == 0 else f"{budget:,}"
            lines.append(
                f"| {arm_label(arm)} | {task} | {tag or '—'} | {len(sel)} | {steps} | "
                f"{median:.0f} | {statuses} |"
            )
        excluded = [run for run in runs if run.status not in {"done", "ok"}]
        lines += [
            "",
            f"Seeds in `{campaign}`: {seeds_text([run.seed for run in runs])}. "
            f"Runs whose manifest status is not `done`/`ok`: {len(excluded)}"
            + (
                " — " + ", ".join(sorted({f"{run.run_id}={run.status}" for run in excluded}))
                if excluded
                else " (every committed run in this campaign has a success status)."
            ),
            "",
        ]
    summary = f"{total} runs in {len(data)} campaigns"
    return "\n".join(lines), summary


# --------------------------------------------------------------------------- 2. exp1 endpoints
def build_exp1_endpoints(runs: list[Run]) -> tuple[str, str]:
    taus = task_tau(runs)
    grid = ", ".join(f"{task} τ = {tau}" for task, tau in sorted(taus.items()))
    lines = header(
        "Experiment 1: primary endpoints per arm and cell",
        "exp1_endpoints.md",
        "per row (n column; baselines use evaluation seed sets, learned arms training seeds "
        "1000–1009 or the cell's own sweep seeds 0–2)",
        "per row (agent-steps column, from `run_manifest.parquet`)",
        "an ordering between learned arms where the cell is marked SATURATED: RMST is at τ on "
        "every run there and the column carries no information; nor any statement pooled across "
        "cells — the 24 hyperparameter-sweep runs at 491,520 steps and the confirmatory runs at "
        "655,360 steps are separate cells, and the budget-mismatched `g_mappo` cell is not an "
        "architecture comparison.",
        "`benchmarks/learning/results/exp1/runs/*/run_metrics.parquet` (metric "
        "`lifespan_rmst_ticks` / `lifespan_censoring_fraction`, rows filtered to "
        "`eval_distribution == 'train'` or `'held_out'` — one row per run per distribution — "
        "with `eval_episode_*.parquet` as the fallback where a run has no metric row) and "
        "`reward_audit_train.parquet` for the audit maxima.",
        extra=(
            f"Episode horizon per task: {grid or 'unavailable'}. A value at τ means every agent "
            "survived the whole episode; censoring is then 1.00 and the row is flagged.",
        ),
    )
    groups: dict[tuple[str, str, int, str], list[Run]] = {}
    for run in runs:
        groups.setdefault((run.task, run.tag, run.budget, run.arm), []).append(run)
    order = sorted(
        groups,
        key=lambda k: (k[0], k[2], k[1], ARM_ORDER.index(k[3]) if k[3] in ARM_ORDER else 99),
    )
    lines += [
        "| task | cell / run-id tag | agent-steps | arm | n | lifespan RMST to τ, train | "
        "censoring | held-out RMST | gen. gap (train − held-out, ticks) | energy ledger error "
        "(max) | NOOP fraction (mean) | NOOP fraction (max) | flag |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    headline = ""
    flags = 0
    for key in order:
        task, tag, budget, arm = key
        sel = groups[key]
        tau = taus.get(task) or 0
        train = np.array([rmst(run, "train") for run in sel], float)
        censor = np.array([censoring(run) for run in sel], float)
        held = np.array([rmst(run, "held_out") for run in sel], float)
        ledger = np.array([run.ledger_max for run in sel], float)
        noop_mean = np.array([run.noop_mean for run in sel], float)
        noop_max = np.array([run.noop_max for run in sel], float)
        saturated = bool(
            train.size
            and tau
            and np.all(np.isfinite(train))
            and np.all(train >= tau - 1e-9)
            and np.all(censor >= 0.999)
        )
        flag = (
            "SATURATED: RMST == τ on every run, censoring 1.00 — no information"
            if saturated
            else ""
        )
        flags += int(saturated)
        if task == "food_collection" and arm == "d_gru_ppo" and budget == 655360:
            headline = f"d food_collection RMST {fmt_ci(train, 2)}"
        lines.append(
            f"| {task} | {tag or '—'} | {budget:,} | {arm_label(arm)} | {train.size} | "
            f"{fmt_ci(train, 2)} | {fmt_ci(censor, 2)} | {fmt_ci(held, 2)} | "
            f"{fmt_ci(train - held, 2)} | "
            + (f"{np.nanmax(ledger):.2e} | " if np.isfinite(ledger).any() else "unavailable | ")
            + (
                f"{np.nanmean(noop_mean):.3f} | "
                if np.isfinite(noop_mean).any()
                else "unavailable | "
            )
            + (f"{np.nanmax(noop_max):.3f} | " if np.isfinite(noop_max).any() else "unavailable | ")
            + f"{flag} |"
        )
    lines += [
        "",
        "Cells are `(task, run-id tag, agent-steps)` and never span a budget change: the "
        "`hp0`–`hp7` food_collection rows are the eight-configuration hyperparameter sweep at "
        "491,520 steps (3 seeds each), kept apart from the confirmatory 655,360-step cell "
        "(10 seeds). `g_mappo` ran 983,040 steps against 655,360 for `c`/`d`, so its row is "
        "budget-mismatched.",
        "",
    ]
    summary = f"{len(order)} arm-cells, {flags} saturated; {headline}"
    return "\n".join(lines), summary


# --------------------------------------------------------------------------- cell selection
def select(
    runs: list[Run], arm: str, task: str, budget: int | None = None, tag: str = ""
) -> list[Run]:
    return sorted(
        [
            run
            for run in runs
            if run.arm == arm
            and run.task == task
            and (budget is None or run.budget == budget)
            and run.tag == tag
        ],
        key=lambda run: run.seed,
    )


def available_cells(runs: list[Run], task: str) -> str:
    cells = sorted({f"{run.tag or 'no tag'}@{run.budget:,}" for run in runs if run.task == task})
    return ", ".join(cells) if cells else "none"


# --------------------------------------------------------------------------- 3. exp1 contrasts
def build_exp1_contrasts(runs: list[Run]) -> tuple[str, str]:
    taus = task_tau(runs)
    food_tau = taus.get("food_collection", 0)
    d_food = select(runs, "d_gru_ppo", "food_collection", 655360, "")
    a_food = select(runs, "a_random", "food_collection", 0, "")
    d_mem = select(runs, "d_gru_ppo", "cue_memory", 245760, "")
    c_mem = select(runs, "c_ff_ppo", "cue_memory", 245760, "")

    lines = header(
        "Experiment 1: pre-registered contrasts",
        "exp1_contrasts.md",
        "1000–1009 for H1.1 (d vs a, food_collection) and H1.4; 1000–1009 for H1.2 (d vs c, "
        "cue_memory D = 16); H1.3 has no run at any seed",
        "655,360 agent-steps per learned run for H1.1/H1.4; 245,760 for the cue_memory "
        "confirmatory cell of H1.2; baselines take no training steps",
        "any reading of a saturated row as an arm ordering: on food_collection both learned arms "
        "sit at τ = 256 on every run, so d−a measures 'learned vs random', not 'recurrent vs "
        "feedforward'. Nor a null from any row marked below MDE.",
        "`benchmarks/learning/results/exp1/runs/*/run_metrics.parquet` "
        "(`lifespan_rmst_ticks`, `eval_distribution == 'train'` / `'held_out'`; one row per run "
        "per distribution).",
        extra=(
            "Holm step-down covers the three pre-registered tests this campaign can run "
            "(H1.1, H1.2, H1.4); H1.3 is not run and is outside the family.",
            "Hedges' g is the standardised mean difference with the small-sample correction "
            "J = 1 − 3/(4(n₁+n₂) − 9), the same estimator as `experiments/exp1_tables.py`; J is "
            "0.96 at n = 10 per arm and 0.80 at n = 3.",
            f"MDE: two-sided two-sample t, 80 % power — α = 0.05 gives d = 1.32 at n = 10, and "
            f"the Holm-worst α = 0.01 gives d = 1.69. The verdict uses the α = 0.05 bar and needs "
            f"the corrected p < 0.05. Signs are (first − second). τ: food_collection = "
            f"{food_tau}, cue_memory = {taus.get('cue_memory', 0)}.",
        ),
    )

    two_sample = [
        ("H1.1: d > a on food_collection (train)", "d_gru_ppo", "a_random", d_food, a_food),
        ("H1.2: d > c on cue_memory, D = 16 (train)", "d_gru_ppo", "c_ff_ppo", d_mem, c_mem),
    ]
    rows: list[dict] = []
    for label, first_arm, second_arm, first, second in two_sample:
        row = {"label": label, "first_arm": first_arm, "second_arm": second_arm, "kind": "two"}
        if first and second:
            row["x"] = np.array([rmst(run, "train") for run in first], float)
            row["y"] = np.array([rmst(run, "train") for run in second], float)
            tau = taus.get(first[0].task, 0)
            row["saturated"] = bool(
                tau and np.all(row["x"] >= tau - 1e-9) and np.all(row["y"] >= tau - 1e-9)
            )
            row["p"] = welch(row["x"], row["y"])["p"]
        else:
            row["missing"] = True
            row["p"] = float("nan")
        rows.append(row)

    gap_row: dict = {
        "label": "H1.4: d's relative generalization gap < 0.5 (one-sample)",
        "first_arm": "d_gru_ppo",
        "second_arm": "0.5",
        "kind": "one",
    }
    if d_food:
        train = np.array([rmst(run, "train") for run in d_food], float)
        held = np.array([rmst(run, "held_out") for run in d_food], float)
        relative = (train - held) / train
        gap_row["x"] = relative
        gap_row["p"] = one_sample(relative - 0.5)["p"]
        gap_row["saturated"] = bool(food_tau and np.all(train >= food_tau - 1e-9))
        rows.append(gap_row)
    else:
        gap_row["missing"] = True
        gap_row["p"] = float("nan")
        rows.append(gap_row)

    adjusted = holm([row["p"] for row in rows])

    lines += [
        "| hypothesis | contrast | n (first / second) | difference [95 % CI] | Welch t | "
        "Welch p | Mann-Whitney p | Hedges g | Cliff's δ | MDE (α = 0.05 / Holm α = 0.01) | "
        "Holm p | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    headline_parts = []
    for row, p_holm in zip(rows, adjusted, strict=True):
        if row.get("missing"):
            lines.append(
                f"| {row['label']} | unavailable: no committed cell for this pair | — | — | — | "
                f"— | — | — | — | — | — | unavailable |"
            )
            continue
        if row["kind"] == "two":
            x, y = row["x"], row["y"]
            test = welch(x, y)
            lo, hi = bootstrap_diff_ci(x, y)
            g = hedges_g(x, y)
            delta = cliffs_delta(x, y)
            n = min(x.size, y.size)
            difference = f"{x.mean() - y.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
            n_text = f"{x.size} / {y.size}"
            headline_parts.append(f"{row['label'].split(':')[0]} g={fmt(g, 2)}")
            direction = directional(
                verdict(g, p_holm, n, row.get("saturated", False)),
                row["label"].split(":")[0],
                x.mean() > y.mean(),
            )
        else:
            x = row["x"]
            test = one_sample(x - 0.5)
            lo, hi = bootstrap_ci(x)
            g = test["g"]
            delta = paired_delta(x - 0.5)
            n = x.size
            difference = (
                f"mean gap {x.mean():.3f} [{lo:.3f}, {hi:.3f}] vs 0.5 = "
                f"{x.mean() - 0.5:+.3f} [{lo - 0.5:+.3f}, {hi - 0.5:+.3f}]"
            )
            n_text = str(n)
            headline_parts.append(f"H1.4 g={fmt(g, 2)}")
            direction = directional(
                verdict(g, p_holm, n, row.get("saturated", False)),
                "H1.4 (gap < 0.5)",
                x.mean() < 0.5,
            )
        lines.append(
            f"| {row['label']} | {row['first_arm']} − {row['second_arm']} | {n_text} | "
            f"{difference} | {fmt(test['t'], 2)} | {fmt_p(test['p'])} | "
            f"{fmt_p(mann_whitney(row['x'], row['y'])['p']) if row['kind'] == 'two' else '—'} | "
            f"{fmt(g, 2)} | {fmt(delta, 2)} | {fmt(mde(n, 0.05), 2)} / {fmt(mde(n, 0.01), 2)} | "
            f"{fmt_p(p_holm)} | {direction} |"
        )
    lines.append(
        "| H1.3: f ≥ e at equal agent-steps | unavailable: no `f_hybrid` run and no `e_evo` run "
        "exist under `benchmarks/learning/results/exp1/runs` (arms present: "
        f"{', '.join(sorted({run.arm for run in runs}))}); the evolution campaigns store their "
        "results as `benchmarks/learning/results/evolution_*.parquet`, a different campaign with "
        "no matched agent-step budget | — | — | — | — | — | — | — | — | — | unavailable (not "
        "run) |"
    )
    lines += [
        "",
        "H1.4 is a one-sample test of the per-run relative gap `(train − held-out) / train` "
        'against 0.5 (the pre-registration\'s "retains more than half"), not of the stored '
        "`generalization_gap_rmst` metric, which is in ticks and is not comparable with 0.5. Its "
        "train arm is the saturated 256-tick cell, so the gap is measured off a ceiling; the "
        "metric still separates train from held-out worlds (206 vs 256 ticks).",
        "",
    ]
    summary = "; ".join(headline_parts)
    return "\n".join(lines), summary


# --------------------------------------------------------------------------- 4. exp1 gamma
def parsed_gamma(run: Run, default: float = 0.99) -> float:
    match = GAMMA_RE.search(run.run_id)
    return float(match.group(1)[1:]) if match else default


def gamma_values(runs: list[Run], arm: str, gamma: float) -> np.ndarray:
    return np.array(
        [rmst(run, "train") for run in runs if run.arm == arm and parsed_gamma(run) == gamma],
        float,
    )


def build_exp1_gamma(runs: list[Run]) -> tuple[str, str]:
    taus = task_tau(runs)
    cell = [run for run in runs if run.task == "delayed_reward_hard"]
    tau = taus.get("delayed_reward_hard", 0)
    lines = header(
        "Experiment 1: γ sweep on delayed_reward_hard (AND-28, exploratory)",
        "exp1_gamma.md",
        "1000–1004 (5 seeds per arm and γ)",
        "655,360 agent-steps per run, equal across arms and γ cells",
        "any confirmatory claim: the sweep is exploratory (no pre-registered hypothesis), and at "
        "n = 5 per cell only d = 2.02 (2.74 under the Holm-worst α = 0.01) could have been "
        "detected, so a small γ effect would be invisible here.",
        "`benchmarks/learning/results/exp1/runs/arm=*/run_id=*-delayed_reward_hard-*`",
        extra=(
            "Row filter: `run_metrics.parquet` rows with `metric == 'lifespan_rmst_ticks'` **and** "
            "`eval_distribution == 'train'`. That table stores one row per (metric, distribution) "
            "pair, so an unfiltered read returns two `lifespan_rmst_ticks` rows per run and "
            "reports n = 10 where the campaign has 5 seeds; every n in this table is 5.",
            f"γ is parsed from the `-g<value>` field of `run_id`; every AND-28 run carries it "
            f"explicitly. τ = {tau} ticks.",
        ),
    )
    if not cell:
        lines += ["unavailable: no delayed_reward_hard runs exported", ""]
        return "\n".join(lines), "unavailable: no runs"
    gammas = sorted({parsed_gamma(run) for run in cell})
    arms = ["c_ff_ppo", "d_gru_ppo"]
    lines += [
        "## Per arm and γ (unit = run)",
        "",
        "| arm | γ | n | lifespan RMST to τ, train [95 % CI] | censoring | held-out RMST | "
        "gen. gap (ticks) |",
        "|---|---|---|---|---|---|---|",
    ]
    headline_parts = []
    for gamma in gammas:
        for arm in arms:
            sel = sorted(
                [run for run in cell if run.arm == arm and parsed_gamma(run) == gamma],
                key=lambda run: run.seed,
            )
            if not sel:
                lines.append(f"| {arm_label(arm)} | {gamma} | 0 | unavailable | — | — | — |")
                continue
            train = np.array([rmst(run, "train") for run in sel], float)
            held = np.array([rmst(run, "held_out") for run in sel], float)
            censor = np.array([censoring(run) for run in sel], float)
            headline_parts.append(f"{arm}@{gamma} {train.mean():.1f}")
            lines.append(
                f"| {arm_label(arm)} | {gamma} | {train.size} | {fmt_ci(train, 2)} | "
                f"{fmt_ci(censor, 2)} | {fmt_ci(held, 2)} | {fmt_ci(train - held, 2)} |"
            )
    lines += [
        "",
        "## c − d contrast per γ (Welch, unit = run; Holm over the three γ)",
        "",
        "| γ | n (c / d) | c − d [95 % CI] | Welch t | Welch p | Mann-Whitney p | Hedges g | "
        "Cliff's δ | MDE (α = 0.05 / Holm α = 0.01) | Holm p | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    pairs = []
    pvalues = []
    for gamma in gammas:
        first, second = (
            gamma_values(cell, "c_ff_ppo", gamma),
            gamma_values(cell, "d_gru_ppo", gamma),
        )
        if first.size < 2 or second.size < 2:
            continue
        pairs.append((gamma, first, second))
        pvalues.append(welch(first, second)["p"])
    adjusted = holm(pvalues)
    contrast_parts = []
    for (gamma, first, second), p_holm in zip(pairs, adjusted, strict=True):
        test = welch(first, second)
        lo, hi = bootstrap_diff_ci(first, second)
        g = hedges_g(first, second)
        n = min(first.size, second.size)
        contrast_parts.append(f"{gamma}: c−d {first.mean() - second.mean():+.2f}, g={fmt(g, 2)}")
        lines.append(
            f"| {gamma} | {first.size} / {second.size} | "
            f"{first.mean() - second.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {fmt(test['t'], 2)} | "
            f"{fmt_p(test['p'])} | {fmt_p(mann_whitney(first, second)['p'])} | {fmt(g, 2)} | "
            f"{fmt(cliffs_delta(first, second), 2)} | {fmt(mde(n, 0.05), 2)} / "
            f"{fmt(mde(n, 0.01), 2)} | {fmt_p(p_holm)} | {verdict(g, p_holm, n)} |"
        )
    if not pairs:
        lines.append("| unavailable | — | — | — | — | — | — | — | — | — | unavailable |")
    lines.append("")
    summary = "arm means " + ", ".join(headline_parts) + " | " + "; ".join(contrast_parts)
    return "\n".join(lines), summary


# --------------------------------------------------------------------------- 5. exp1 m2 ladder
def build_exp1_m2(runs: list[Run]) -> tuple[str, str]:
    taus = task_tau(runs)
    ladder = [run for run in runs if LADDER_RE.search(run.tag)]
    tau = taus.get("cue_memory", 0)
    lines = header(
        "Experiment 1: the AND-27 delay/budget ladder on cue_memory (feedforward and recurrent)",
        "exp1_m2.md",
        "1000–1004 (5 seeds per cell and arm). The confirmatory D = 16 cell at 245,760 steps is a "
        "separate 10-seed cell and is never pooled with the ladder",
        "per row, 245,760 (60 updates) to 3,932,160 (960 updates) agent-steps",
        "any claim that either architecture remembers the cue: success is the share of episodes "
        "in which at least one food unit was eaten, which a memoryless policy that commits to a "
        "site scores 0.5 on by luck, and the pre-registered confirmation clause "
        "(train success ≥ 0.9) is reached by no cell.",
        "`benchmarks/learning/results/exp1/runs/arm={c_ff_ppo,d_gru_ppo}/run_id=*AND27-*`: "
        "success recomputed per episode from `eval_episode_{train,held_out}.parquet` (episode "
        "success = any agent consumed ≥ 1 food unit, the definition of "
        "`benchmarks/learning/and27_ladder_summary.py`), RMST and censoring from "
        "`run_metrics.parquet` filtered to one `eval_distribution` at a time.",
        extra=(
            f"τ = {tau} ticks. The D = 64 old-preset cell of the earlier campaign is excluded: "
            "every run in it dies at exactly tick 76 by preset construction "
            "(docs/learning/known_limitations.md §4).",
        ),
    )
    if not ladder:
        lines += ["unavailable: no AND-27 ladder runs exported", ""]
        return "\n".join(lines), "unavailable: no ladder runs"
    cells: dict[str, list[Run]] = {}
    for run in ladder:
        cells.setdefault(LADDER_RE.search(run.tag).group(0), []).append(run)
    lines += [
        "| arm | cell | D | updates | agent-steps | n | success train [95 % CI] | "
        "success held-out [95 % CI] | RMST train | RMST held-out | censoring train | "
        "median wall s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = ["AND27-d16-u60", "AND27-d16-u240", "AND27-d16-u960", "AND27-d64-u960"]
    for tag in [*order, *sorted(set(cells) - set(order))]:
        sel = cells.get(tag, [])
        if not sel:
            lines.append(
                f"| unavailable | {tag} | — | — | — | 0 | unavailable | unavailable | — "
                "| — | — | — |"
            )
            continue
        match = LADDER_RE.search(tag)
        for arm in ["c_ff_ppo", "d_gru_ppo"]:
            subset = sorted([run for run in sel if run.arm == arm], key=lambda run: run.seed)
            if not subset:
                continue
            success_train = [episode_success(run, "train") for run in subset]
            success_held = [episode_success(run, "held_out") for run in subset]
            train = [rmst(run, "train") for run in subset]
            hold = [rmst(run, "held_out") for run in subset]
            censor = [censoring(run) for run in subset]
            wall = float(np.median([run.wall_time_s for run in subset]))
            lines.append(
                f"| {arm_label(arm)} | {tag} | {match.group('d')} | {match.group('u')} | "
                f"{subset[0].budget:,} | {len(subset)} | {fmt_ci(success_train, 3)} | "
                f"{fmt_ci(success_held, 3)} | {fmt_ci(train, 1)} | {fmt_ci(hold, 1)} | "
                f"{np.nanmean(censor):.3f} | {wall:.0f} |"
            )
    lines += [
        "",
        "Confirmation clause: train success ≥ 0.9. No cell reaches it: the best is 0.381 "
        "(d, D = 16, 960 updates) and the feedforward companion peaks at 0.275. Because a "
        "site-committing memoryless policy scores 0.5 by luck, these values are at or below "
        "chance rather than 'partially learned'. The paired 240 → 960 delta and the log-budget "
        "slope are published in `docs/learning/exp1_ladder_and27_gru.md` from the same runs.",
        "",
    ]
    confirmatory = [
        run
        for run in runs
        if run.task == "cue_memory"
        and run.tag == ""
        and run.arm in {"a_random", "b_heuristic", "c_ff_ppo", "d_gru_ppo"}
    ]
    if confirmatory:
        lines += [
            "## Confirmatory D = 16 cell (245,760 agent-steps, 10 seeds; never pooled with the "
            "ladder)",
            "",
            "| arm | n | success train [95 % CI] | success held-out [95 % CI] | RMST train | "
            "RMST held-out |",
            "|---|---|---|---|---|---|",
        ]
        for arm in ["a_random", "b_heuristic", "c_ff_ppo", "d_gru_ppo"]:
            subset = sorted(
                [run for run in confirmatory if run.arm == arm], key=lambda run: run.seed
            )
            if not subset:
                continue
            lines.append(
                f"| {arm_label(arm)} | {len(subset)} | "
                f"{fmt_ci([episode_success(run, 'train') for run in subset], 3)} | "
                f"{fmt_ci([episode_success(run, 'held_out') for run in subset], 3)} | "
                f"{fmt_ci([rmst(run, 'train') for run in subset], 1)} | "
                f"{fmt_ci([rmst(run, 'held_out') for run in subset], 1)} |"
            )
        lines.append("")
    top = cells.get("AND27-d16-u960", [])
    headline = ""
    if top:
        best = max(
            (
                (arm, np.mean([episode_success(run, "train") for run in top if run.arm == arm]))
                for arm in ("c_ff_ppo", "d_gru_ppo")
                if any(run.arm == arm for run in top)
            ),
            key=lambda item: item[1],
        )
        headline = f"top rung train success {best[0]} {best[1]:.3f} (clause 0.9 not met)"
    return "\n".join(lines), headline


# --------------------------------------------------------------------------- exp2 io
def summary_rows(campaign: str, structure: str | None = None) -> list[dict]:
    rows = pq.read_table(os.path.join(RESULTS, campaign, "summary.parquet")).to_pylist()
    rows = [row for row in rows if row.get("intervention") == "none"]
    if structure is not None:
        rows = [row for row in rows if row.get("reward_structure", "independent") == structure]
    return rows


def stat_rows(campaign: str, structure: str | None = None) -> list[dict]:
    rows = pq.read_table(os.path.join(RESULTS, campaign, "comm_stats.parquet")).to_pylist()
    if structure is not None:
        rows = [row for row in rows if row.get("reward_structure", "independent") == structure]
    return rows


def statistic(rows: list[dict], arm: str, name: str, column: str) -> np.ndarray:
    return np.array(
        [row[column] for row in rows if row["arm"] == arm and row["statistic"] == name], float
    )


# --------------------------------------------------------------------------- 6. exp2 arms
def arm_block(
    campaign: str,
    structure: str | None,
    runs: list[Run],
    title: str,
    budget_text: str,
) -> list[str]:
    summaries = summary_rows(campaign, structure)
    stats = stat_rows(campaign, structure)
    lines = [f"## {title}", ""]
    if not summaries:
        return [*lines, "unavailable: no summary rows", ""]
    arms = sorted_arms({row["arm"] for row in summaries})
    arm_pool = [
        run
        for run in runs
        if run.campaign == campaign
        and (structure is None or run.structure == structure)
        and run.tag in {"", "kin", "team"}
    ]
    lines += [
        "| arm | n runs | food/listener/tick [95 % CI] | listener lifetime [95 % CI] | "
        "emitter rate [95 % CI] | delivery rate [95 % CI] | CIC nats [95 % CI] | ceiling H(m) "
        "| I(m; x_priv) | structure | flag |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        sel = [row for row in summaries if row["arm"] == arm]
        food = [row["food_listener_per_tick"] for row in sel]
        lifetime = [row["lifetime_listener_mean"] for row in sel]
        emit = [row["emit_rate"] for row in sel]
        message = [row["message_rate"] for row in sel]
        cic = statistic(stats, arm, "cic", "observed")
        ceiling = statistic(stats, arm, "cic", "ceiling")
        private = [row["task_mi"] for row in sel]
        structure_text = structure or sel[0].get("reward_structure", "independent")
        lines.append(
            f"| {arm_label(arm)} | {len(sel)} | {fmt_ci(food, 4)} | {fmt_ci(lifetime, 1)} | "
            f"{fmt_ci(emit, 4)} | {fmt_ci(message, 4)} | {fmt_ci_sci(cic)} | "
            f"{fmt_sci(float(np.nanmean(ceiling))) if ceiling.size else 'unavailable'} | "
            f"{fmt_ci_sci(private)} | "
            f"{structure_text} | {CONFIGURED_ARTIFACTS.get(arm, '—')} |"
        )
    lines += [
        "",
        f"- Seeds: {seeds_text([run.seed for run in arm_pool])}; budget: {budget_text}.",
        "- Rates are per agent-tick over living slots, averaged over the runs of the arm: emitter "
        "rate = emitted non-SILENT symbols / alive slot-ticks, delivery rate = slot-ticks holding "
        "a received symbol / alive slot-ticks (`emit_rate` / `message_rate` in `summary.parquet`). "
        "CIC is the per-run `comm_stats.parquet` `cic` statistic averaged over runs, and the "
        "ceiling is the mean of the per-run H(m) of the delivered messages. I(m; x_priv) is the "
        "message-to-private-state mutual information `task_mi` in `summary.parquet`, averaged over "
        "runs: the raw `listening_mi` statistic in `comm_stats.parquet` (0.25-0.29 nats in the "
        "Exp 2 arms) sits at its own episode-permutation null, so it is not an effect and is not "
        "reported here. The committed `analysis.md` prints one run's emit rate, delivery rate, "
        "CIC and I(m) (first run for the rates, last run for the CIC/I(m) rows of that table) "
        "instead of the arm mean, so its digits differ from this one.",
        "",
    ]
    return lines


CONFIGURED_ARTIFACTS = {"frozen_symbol_head": "ARTIFACT: frozen head, emits without learning"}


def build_exp2_arms(runs: list[Run]) -> tuple[str, str]:
    lines = header(
        "Experiment 2: arm summaries (six-arm campaign, validated preset, incentive ablation)",
        "exp2_arms.md",
        "7000–7509 in `exp2` (n = 10 per arm); 7000–7002 in `exp2_survival` and in each structure "
        "of `exp2b` (n = 3 per arm and structure, identical seeds across structures)",
        "409,600 agent-steps per run in `exp2`; 1,228,800 in `exp2_survival` and `exp2b`",
        "a signalling claim: CIC sits 3–5 orders of magnitude below its own ceiling in every arm, "
        "the artifact arm emits most while performing exactly like no-comm, and at n = 3 only "
        "d ≥ 3.07 is detectable. Emission statistics alone are not evidence of communication.",
        "`benchmarks/learning/results/{exp2,exp2_survival,exp2b}/summary.parquet` "
        "(`intervention == 'none'` rows) and `comm_stats.parquet`",
    )
    blocks = [
        (
            "exp2",
            None,
            "Six-arm campaign (`exp2`, n = 10, information_sharing, non-rival)",
            "409,600 agent-steps per run",
        ),
        (
            "exp2_survival",
            None,
            "Validated preset (`exp2_survival`, n = 3, information_sharing_survival)",
            "1,228,800 agent-steps per run",
        ),
        (
            "exp2b",
            "independent",
            "Exp 2b, structure `independent` (INDEPENDENT REWARD, NO BIAS; n = 3)",
            "1,228,800 agent-steps per run",
        ),
        (
            "exp2b",
            "team",
            "Exp 2b, structure `team` (TEAM REWARD, INDUCTIVE BIAS; n = 3)",
            "1,228,800 agent-steps per run",
        ),
        (
            "exp2b",
            "kin",
            "Exp 2b, structure `kin` (KIN REWARD, INDUCTIVE BIAS; n = 3)",
            "1,228,800 agent-steps per run",
        ),
    ]
    parts = []
    for campaign, structure, title, budget in blocks:
        lines += arm_block(campaign, structure, runs, title, budget)
        rows = summary_rows(campaign, structure)
        if rows:
            learned = [
                row["food_listener_per_tick"] for row in rows if row["arm"] == "learned_recurrent"
            ]
            silent = [row["food_listener_per_tick"] for row in rows if row["arm"] == "no_comm"]
            emit = [row["emit_rate"] for row in rows if row["arm"] == "learned_recurrent"]
            parts.append(
                f"{title.split('(')[0].strip()}: learned {np.mean(learned):.4f} vs no_comm "
                f"{np.mean(silent):.4f} food/listener/tick, emitter {np.mean(emit):.4f}"
            )
    return "\n".join(lines), "; ".join(parts)


# --------------------------------------------------------------------------- 7. exp2 contrasts
def per_run_values(campaign: str, structure: str | None, hypothesis: str) -> tuple:
    stats = stat_rows(campaign, structure)

    def food(arm: str, intervention: str = "none") -> dict[str, float]:
        raw = pq.read_table(os.path.join(RESULTS, campaign, "summary.parquet")).to_pylist()
        return {
            row["run_id"]: row["food_listener_per_tick"]
            for row in raw
            if row["arm"] == arm
            and row["intervention"] == intervention
            and (structure is None or row.get("reward_structure", "independent") == structure)
        }

    def subtract(arm: str, name: str) -> dict[str, float]:
        return {
            row["run_id"]: row["shuffle_subtracted"]
            for row in stats
            if row["arm"] == arm and row["statistic"] == name
        }

    if hypothesis == "H2.1":
        return food("learned_recurrent"), food("no_comm")
    if hypothesis == "H2.2":
        return food("learned_recurrent"), food("learned_recurrent", "removal")
    if hypothesis == "H2.3":
        return subtract("learned_recurrent", "cic"), subtract("frozen_symbol_head", "cic")
    if hypothesis == "H2.4":
        return (
            subtract("learned_recurrent", "listening_mi"),
            subtract("frozen_symbol_head", "listening_mi"),
        )
    raise ValueError(hypothesis)


def as_arrays(first: dict, second: dict, paired: bool) -> tuple[np.ndarray, np.ndarray]:
    if paired:
        keys = sorted(set(first) & set(second))
        return (
            np.array([first[key] for key in keys], float),
            np.array([second[key] for key in keys], float),
        )
    return (np.array(list(first.values()), float), np.array(list(second.values()), float))


def contrast_block(campaign: str, structure: str | None, title: str, note: str = "") -> list[str]:
    path = os.path.join(RESULTS, campaign, "contrasts.parquet")
    lines = [f"## {title}", ""]
    if not os.path.exists(path):
        return [*lines, "unavailable: no contrasts.parquet", ""]
    rows = pq.read_table(path).to_pylist()
    if structure is not None:
        rows = [row for row in rows if row.get("reward_structure", "independent") == structure]
    if not rows:
        return [*lines, "unavailable: no committed contrast rows", ""]
    lines += [
        "| hypothesis | contrast | n (a / b) | difference | Welch p | Holm p | Hedges g | "
        "Cliff's δ | MDE (α = 0.05 / Holm α = 0.01) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda item: item["hypothesis"]):
        hypothesis = row["hypothesis"].split("[")[0]
        try:
            first_map, second_map = per_run_values(campaign, structure, hypothesis)
        except (KeyError, ValueError):
            first_map, second_map = {}, {}
        if not first_map or not second_map:
            lines.append(
                f"| {row['hypothesis']} | {row['contrast']} | {row['n_a']} / {row['n_b']} | "
                f"{row['diff']:+.5f} | {fmt_p(row['p'])} | {fmt_p(row['p_holm'])} | "
                "unavailable | unavailable | — | unavailable |"
            )
            continue
        paired = hypothesis == "H2.2"
        first, second = as_arrays(first_map, second_map, paired)
        if paired:
            n = first.size
            test = one_sample(first - second)
            g = test["g"]
            delta = paired_delta(first - second)
            difference = f"{(first - second).mean():+.5f} (one-sample)"
        else:
            n = min(first.size, second.size)
            g = hedges_g(first, second)
            delta = cliffs_delta(first, second)
            difference = f"{row['diff']:+.5f}"
        lines.append(
            f"| {row['hypothesis']} | {row['contrast']} | {row['n_a']} / {row['n_b']} | "
            f"{difference} | {fmt_p(row['p'])} | {fmt_p(row['p_holm'])} | {fmt_g(g)} | "
            f"{fmt(delta, 2)} | {fmt(mde(n, 0.05), 2)} / {fmt(mde(n, 0.01), 2)} | "
            f"{verdict(g, row['p_holm'], n)} |"
        )
    summaries = summary_rows(campaign, structure)
    oracle = np.array(
        [row["food_listener_per_tick"] for row in summaries if row["arm"] == "oracle_messages"],
        float,
    )
    silent = np.array(
        [row["food_listener_per_tick"] for row in summaries if row["arm"] == "no_comm"], float
    )
    if oracle.size >= 2 and silent.size >= 2:
        test = welch(oracle, silent)
        g = hedges_g(oracle, silent)
        n = min(oracle.size, silent.size)
        passed = bool(
            np.isfinite(test["p"])
            and test["p"] < 0.01
            and g > 1.0
            and oracle.mean() > silent.mean()
        )
        literal = min(1.0, 5.0 * test["p"])
        caveat = (
            f" (the gate script's own p x 5 threshold gives {literal:.3f}"
            + (", so it would miss there)" if literal >= 0.01 else ")")
            if np.isfinite(test["p"])
            else ""
        )
        lines.append(
            f"| oracle gate (sanity check, outside the Holm family) | oracle_messages vs no_comm, "
            f"food/listener/tick | {oracle.size} / {silent.size} | "
            f"{oracle.mean() - silent.mean():+.5f} | {fmt_p(test['p'])} | unavailable: one "
            f"comparison, uncorrected (`gate.json`'s `p_holm` field is mislabelled) | "
            f"{fmt(g, 2)} | {fmt(cliffs_delta(oracle, silent), 2)} | "
            f"{fmt(mde(n, 0.05), 2)} / {fmt(mde(n, 0.01), 2)} | "
            f"{'gate passes' if passed else 'gate FAILS'}{caveat} |"
        )
    else:
        lines.append(
            "| oracle gate | unavailable: oracle_messages or no_comm rows missing | — | "
            "— | — | — | — | — | — | unavailable |"
        )
    if note:
        lines += ["", note]
    lines.append("")
    return lines


def build_exp2_contrasts(runs: list[Run]) -> tuple[str, str]:
    del runs
    lines = header(
        "Experiment 2: pre-registered contrasts and the oracle gate",
        "exp2_contrasts.md",
        "`exp2` 7000–7509 (n = 10); `exp2_survival` 7000–7002 (n = 3); `exp2b` 7000–7002 per "
        "structure (n = 3), identical seeds across structures",
        "409,600 agent-steps per run in `exp2`; 1,228,800 in `exp2_survival` and `exp2b`",
        "any positive communication claim: no contrast survives Holm in any campaign or "
        "structure, every |g| is far below the MDE for its n, and the `exp2` campaign's own "
        "oracle gate fails, which makes its null uninterpretable rather than informative.",
        "`benchmarks/learning/results/{exp2,exp2_survival,exp2b}/contrasts.parquet` for the "
        "committed difference, p and Holm p, with `summary.parquet` and `comm_stats.parquet` "
        "re-read for the Hedges' g and Cliff's δ that the committed files do not store.",
        extra=(
            "H2.1 = food/listener/tick, learned_recurrent vs no_comm (Welch). H2.2 = intact minus "
            "removal (one-sample per run, paired by run id). H2.3 = CIC (shuffle-subtracted), "
            "learned_recurrent vs frozen_symbol_head. H2.4 = I(m; x_priv) (shuffle-subtracted), "
            "same pair. H2.5 (cross-play protocol diversity) was not attempted at CPU scale.",
            "Hedges' g carries the small-sample correction J = 1 − 3/(4(n₁+n₂) − 9), so at n = 3 "
            "per arm it is 0.80× the uncorrected Cohen's d printed in "
            "docs/learning/communication.md §8.4 and in `gate.json` (13.5 there = 10.8 here): "
            "the two numbers are the same effect under different estimators, and this table's "
            "is the more conservative.",
            "Gate rule, from `experiments/exp2_gate.py`: the oracle must beat no_comm with "
            "Hedges' g > 1.0 and p < 0.01. The script then multiplies that p by five "
            "(`p_holm_over_family_of_5`) although it is one comparison, which is the mislabel "
            "recorded in docs/learning/known_limitations.md §6; the rows above also print what "
            "that literal x5 threshold would do.",
            "Verdict rule: `rejects H0` needs Holm p < 0.05 **and** |g| at or above the "
            "α = 0.05 MDE for that n; any |g| below the MDE is `below MDE (inconclusive)`, "
            "never a null result.",
        ),
    )
    lines += contrast_block(
        "exp2",
        None,
        "`exp2` — six-arm campaign, n = 10 (information_sharing, non-rival)",
        "This campaign's oracle gate failed (oracle 0.0462 vs no-comm 0.0429 food/listener/tick, "
        "overlapping CIs), so its confirmatory contrasts are not interpretable in either "
        "direction: they are a negative result about learnability at 409,600 agent-steps, not "
        "about the possibility of communication.",
    )
    lines += contrast_block(
        "exp2_survival",
        None,
        "`exp2_survival` — validated preset, n = 3 (information_sharing_survival)",
        "The standalone gate (`python -m experiments.exp2_gate`, 4 runs per arm — 8 runs, seeds "
        "9000–9003 and 9100–9103, "
        "`benchmarks/learning/results/exp2_survival/gate.json`) measures oracle 0.627 "
        "[0.607, 0.648] against no-comm 0.092 [0.078, 0.105], Hedges' g = 26.4, Welch "
        "p = 7.6e-08: the preset pays for the information. Its `p_holm` field is a single "
        "uncorrected comparison carrying a Holm label.",
    )
    for structure, label in (
        ("independent", "INDEPENDENT REWARD (NO BIAS)"),
        ("team", "TEAM REWARD (INDUCTIVE BIAS)"),
        ("kin", "KIN REWARD (INDUCTIVE BIAS)"),
    ):
        lines += contrast_block("exp2b", structure, f"`exp2b` — {structure}: {label}, n = 3")
    parts = []
    for campaign, structure in (("exp2", None), ("exp2_survival", None)) + tuple(
        ("exp2b", s) for s in ("independent", "team", "kin")
    ):
        rows = pq.read_table(os.path.join(RESULTS, campaign, "contrasts.parquet")).to_pylist()
        label = campaign if structure is None else f"{campaign}/{structure}"
        rejected = [
            row["hypothesis"]
            for row in rows
            if (structure is None or row.get("reward_structure", "independent") == structure)
            and row.get("reject")
        ]
        parts.append(f"{label}: {len(rejected)} rejections")
    return "\n".join(lines), "; ".join(parts)


# --------------------------------------------------------------------------- main
BUILDERS = {
    "coverage.md": ("run inventory", lambda data: build_coverage(data)),
    "exp1_endpoints.md": ("Exp 1 endpoints", lambda data: build_exp1_endpoints(data["exp1"])),
    "exp1_contrasts.md": ("Exp 1 contrasts", lambda data: build_exp1_contrasts(data["exp1"])),
    "exp1_gamma.md": ("Exp 1 gamma sweep", lambda data: build_exp1_gamma(data["exp1"])),
    "exp1_m2.md": ("Exp 1 AND-27 ladder", lambda data: build_exp1_m2(data["exp1"])),
    "exp2_arms.md": ("Exp 2 arm summaries", lambda data: build_exp2_arms(all_runs(data))),
    "exp2_contrasts.md": ("Exp 2 contrasts", lambda data: build_exp2_contrasts(all_runs(data))),
}


def all_runs(data: dict[str, list[Run]]) -> list[Run]:
    return [run for campaign in CAMPAIGNS for run in data[campaign]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/learning/tables", help="output directory")
    args = parser.parse_args()

    data = load_all()
    os.makedirs(args.out, exist_ok=True)
    for name, (label, builder) in BUILDERS.items():
        text, summary = builder(data)
        path = os.path.join(args.out, name)
        with open(path, "w") as handle:
            handle.write(text if text.endswith("\n") else text + "\n")
        rows = sum(1 for line in text.splitlines() if line.startswith("| "))
        print(f"{path}: {rows} table rows | {label}: {summary}")


if __name__ == "__main__":
    main()
