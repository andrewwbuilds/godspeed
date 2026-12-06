"""Scaled SYNTHETIC store combining every fixture family, for latency benchmarks.

``generate_scaled(n_events)`` splits the requested row budget across the domain fixtures
(planted variants) and merges them into one multi-world bundle with disjoint agent ids per
family. SYNTHETIC; for benchmarking only.
"""

from __future__ import annotations

import importlib

import polars as pl

from mocks.analytics_fixtures.base import FixtureBundle, concat_events

N_WORLDS = 4
# family -> (module, share of row budget, function mapping a row budget to generate() params)
FAMILIES = {
    "communication": (
        "mocks.analytics_fixtures.communication",
        1.0,
        lambda rows: {"n_episodes": max(50, int(rows / 13.6 / N_WORLDS))},
    ),
}


def generate_scaled(n_events: int, seed: int = 0, n_worlds: int = N_WORLDS) -> FixtureBundle:
    frames, births, params = [], [], {}
    total_share = sum(s for _, s, _ in FAMILIES.values())
    for i, (name, (modname, share, to_params)) in enumerate(FAMILIES.items()):
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError:
            continue
        p = to_params(n_events * share / total_share)
        b = mod.generate("planted", seed=seed + i, n_worlds=n_worlds, **p)
        off = (i + 1) * 10**9
        frames.append(b.events.with_columns(pl.col("agent_id") + off, pl.col("target_id") + off))
        if b.births is not None:
            births.append(
                b.births.with_columns(pl.col("parent_id") + off, pl.col("offspring_id") + off)
            )
        params[name] = p
    return FixtureBundle(
        name="mixed",
        variant="planted",
        seed=seed,
        params={"n_events": n_events, "families": params},
        truth={},
        events=concat_events(frames),
        births=pl.concat(births) if births else None,
    )
