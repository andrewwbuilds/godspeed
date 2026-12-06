"""Reward-hacking audit (implementation plan criterion 3.3).

Every reported learned-policy result carries these measurements, computed from the evaluation
episodes themselves (per agent-episode rows plus the per-tick action/inventory trace):

* ``energy_ledger_error`` - relative closure error of the energy ledger,
  ``|gained - spent - (end - start)| / (gained + spent)``. Below 1e-4 means the rewards the
  learner saw are fully explained by the physics the environment reports. A combat world whose
  ``StepInfo`` folds damage into ``energy_delta`` shows a non-zero residual instead of a false
  pass (exp1_analysis_plan.md §5).
* ``noop_fraction`` - share of valid ticks spent on NOOP. Degenerate inactivity shows up here.
* ``action_ngram_top10`` - the ten most frequent action-type trigrams per agent-episode, as a
  JSON list of ``[trigram, count]`` (behavioural mode collapse detector).
* ``inventory_saturation`` - share of valid ticks with a full inventory (hoarding detector).
* ``death_at_low_energy_rate`` - share of deaths at or below 5% of maximum energy (starvation vs
  damage detector).

The audit never changes behaviour and never gates training; it is a measurement attached to
results. See docs/learning/reward_design.md for the risk table these columns implement.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

NOOP = 0
LOW_ENERGY = 0.05
SATURATION = 0.99
LEDGER_TOLERANCE = 1e-4


def _trigrams(actions: np.ndarray) -> list[list]:
    a = np.asarray(actions, dtype=np.int64)
    if a.size < 3:
        return []
    grams = Counter(map(tuple, np.lib.stride_tricks.sliding_window_view(a, 3)))
    return [[[int(x) for x in g], int(c)] for g, c in grams.most_common(10)]


def episode_audit(
    rows: list[dict],
    trace: dict,
    episode_index: int,
    run_id: str,
    arm: str,
    eval_distribution: str,
    reference_arm: str,
    notes: str = "",
) -> dict:
    """Audit row for one episode (exp1_analysis_plan.md §2e column set)."""
    action_type = np.asarray(trace["action_type"])
    inventory = np.asarray(trace["inventory"])
    segment = np.asarray(trace["segment"])
    valid = action_type >= 0

    gained = sum(r["energy_gained"] for r in rows)
    spent = sum(r["energy_spent"] for r in rows)
    drift = sum(r["end_energy"] - r["start_energy"] for r in rows)
    denom = max(gained + spent, 1e-12)
    ledger = abs(gained - spent - drift) / denom

    noop = float(np.mean(action_type[valid] == NOOP)) if valid.any() else float("nan")
    inv = inventory[valid]
    saturation = float(np.mean(inv >= SATURATION)) if inv.size else float("nan")

    deaths = [r for r in rows if r["deaths"]]
    low = float(np.mean([r["end_energy"] <= LOW_ENERGY for r in deaths])) if deaths else 0.0

    grams: Counter = Counter()
    for slot in range(action_type.shape[1]):
        for seg in np.unique(segment[:, slot]):
            if seg < 0:
                continue
            m = segment[:, slot] == seg
            for g, c in _trigrams(action_type[m, slot]):
                grams[tuple(g)] += c
    top = [[[int(x) for x in g], int(c)] for g, c in grams.most_common(10)]

    return {
        "schema_version": "0.1.0",
        "run_id": run_id,
        "arm": arm,
        "eval_distribution": eval_distribution,
        "episode_index": int(episode_index),
        "energy_ledger_error": float(ledger),
        "noop_fraction": noop,
        "action_ngram_top10": json.dumps(top),
        "inventory_saturation": saturation,
        "death_at_low_energy_rate": low,
        "reference_arm": reference_arm,
        "notes": notes,
        "data_label": "REAL",
    }


def summarize_audit(rows: list[dict]) -> dict:
    """Per-run aggregates used by the report tables."""

    def col(k):
        return np.array([r[k] for r in rows if r[k] == r[k]], dtype=float)

    ledger, noop = col("energy_ledger_error"), col("noop_fraction")
    sat, low = col("inventory_saturation"), col("death_at_low_energy_rate")
    return {
        "episodes": len(rows),
        "energy_ledger_error_max": float(ledger.max()) if ledger.size else float("nan"),
        "energy_ledger_closed": bool(ledger.size and ledger.max() < LEDGER_TOLERANCE),
        "noop_fraction_mean": float(noop.mean()) if noop.size else float("nan"),
        "inventory_saturation_mean": float(sat.mean()) if sat.size else float("nan"),
        "death_at_low_energy_rate_mean": float(low.mean()) if low.size else float("nan"),
    }
