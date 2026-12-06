"""Per-run evaluation metrics from agent-episode rows (exp1_analysis_plan.md §2c).

The unit is the run: each metric is one number per (run, evaluation distribution). Reductions
are over the run's agent-episodes unless a metric says otherwise. Kaplan-Meier restricted mean
survival time to tau = horizon (Royston & Parmar 2013) is used instead of the mean lifetime so
censored agents are not dropped; with administrative censoring at tau only, it equals
``mean(min(T, tau))``.

All nine metric names are fixed by the plan: ``lifespan_mean_ticks``, ``lifespan_rmst_ticks``,
``lifespan_censoring_fraction``, ``energy_efficiency``, ``food_per_tick_alive``,
``population_integral``, ``reproductive_success``, ``generalization_gap_rmst``,
``eval_episodes_n``.
"""

from __future__ import annotations

import numpy as np


def km_rmst(lifetimes, censored, tau: float) -> float:
    """Area under the Kaplan-Meier survival curve from 0 to ``tau`` (ticks)."""
    t = np.asarray(lifetimes, float)
    c = np.asarray(censored, bool)
    if t.size == 0:
        return float("nan")
    order = np.argsort(t)
    t, c = t[order], c[order]
    n = t.size
    surv, rmst, prev, i = 1.0, 0.0, 0.0, 0
    while i < n and prev < tau:
        now = min(float(t[i]), tau)
        rmst += surv * (now - prev)
        prev = now
        if prev >= tau:
            break
        same = t == t[i]
        deaths = float(np.sum(~c[same]))
        if deaths > 0:
            surv *= 1.0 - deaths / float(n - i)
        i += int(np.sum(same))
    if prev < tau:
        rmst += surv * (tau - prev)
    return float(min(rmst, tau))


def run_metrics(rows: list[dict], horizon: float) -> dict:
    """The plan's nine numbers for one run on one evaluation distribution."""
    life = np.array([r["lifetime_ticks"] for r in rows], float)
    cens = np.array([r["censored"] for r in rows], bool)
    spent = sum(r["energy_spent"] for r in rows)
    food = sum(r["food_consumed"] for r in rows)
    alive_ticks = life.sum()
    slots = max(len({r["agent_slot"] for r in rows}), 1)
    episodes = max(len({r["episode_index"] for r in rows}), 1)
    return {
        "lifespan_mean_ticks": float(life.mean()) if life.size else float("nan"),
        "lifespan_rmst_ticks": km_rmst(life, cens, horizon),
        "lifespan_censoring_fraction": float(cens.mean()) if cens.size else float("nan"),
        "energy_efficiency": float(food / spent) if spent > 0 else float("nan"),
        "food_per_tick_alive": float(food / alive_ticks) if alive_ticks > 0 else float("nan"),
        "population_integral": float(alive_ticks / (episodes * horizon * slots)),
        "reproductive_success": float(sum(r["offspring"] for r in rows) / max(len(rows), 1)),
        "eval_episodes_n": float(episodes),
    }


def run_metric_rows(
    rows: list[dict],
    run_id: str,
    seed: int,
    distribution: str,
    env_steps: int,
    wall_time_s: float,
    horizon: float | None = None,
    extra: dict | None = None,
    notes: str = "",
    score_source: str = "observed",
) -> list[dict]:
    """Long-format rows for the ``run_metrics`` table (plan §2c)."""
    if horizon is None:
        horizon = max(r["horizon"] for r in rows) if rows else 1
    values = run_metrics(rows, float(horizon))
    values.update(extra or {})
    return [
        dict(
            schema_version="0.1.0",
            run_id=run_id,
            seed=int(seed),
            world_id=None,
            update_step=-1,
            env_steps=int(env_steps),
            wall_time_s=float(wall_time_s),
            metric=name,
            value=float(value),
            data_label="REAL",
            eval_distribution=distribution,
            n_units=int(values["eval_episodes_n"]),
            notes=notes,
            score_source=score_source,
        )
        for name, value in values.items()
    ]
