"""Scaled SYNTHETIC store combining every planted fixture family, for integration tests,
benchmarks and latency measurements.

``generate_scaled(n_events)`` allocates a row budget across the families, generates each planted
variant with a distinct agent-id offset (so ids never collide across families), and merges the
events and births into one multi-world bundle. ``generate_combined()`` does the same at the
families' default sizes, so every detector in the pipeline has its events present.

SYNTHETIC; the numbers in a combined store are fixtures, never a simulation result.
"""

from __future__ import annotations

import importlib

import polars as pl

from mocks.analytics_fixtures.base import FixtureBundle, concat_events

N_WORLDS = 4
KINDS = ("communication", "social", "economic", "technology", "culture", "lineage")
OFFSET = 10**9
# family -> row-budget -> generate() params (planted variants only)
BUDGET_PARAMS = {
    "communication": lambda rows: {"n_episodes": max(50, int(rows / 40 / N_WORLDS))},
    "social": lambda rows: {"n_agents": max(20, int(rows / 500)), "n_ticks": 160},
    "economic": lambda rows: {"n_agents": max(20, int(rows / 300)), "n_ticks": 160},
    "technology": lambda rows: {"n_instances": max(4, int(rows / 4000))},
    "culture": lambda rows: {},
    "lineage": lambda rows: {"n_ticks": 120},
}
DEFAULT_PARAMS = {
    "communication": {},
    "social": {},
    "economic": {},
    "technology": {},
    "culture": {},
    "lineage": {},
}
# relative share of the row budget when scaling
SHARE = {
    "communication": 0.35,
    "social": 0.25,
    "economic": 0.15,
    "technology": 0.15,
    "culture": 0.07,
    "lineage": 0.03,
}


def _merge(bundles: dict[str, FixtureBundle], seed: int, n_events: int | None) -> FixtureBundle:
    frames, births, params = [], [], {}
    for i, (name, b) in enumerate(bundles.items()):
        off = (i + 1) * OFFSET
        frames.append(
            b.events.with_columns(
                pl.col("agent_id") + off,
                pl.col("target_id") + off,
            )
        )
        if b.births is not None:
            births.append(
                b.births.with_columns(pl.col("parent_id") + off, pl.col("offspring_id") + off)
            )
        params[name] = b.params
    return FixtureBundle(
        name="mixed",
        variant="planted",
        seed=seed,
        params={"n_events": n_events, "families": params},
        truth={},
        events=concat_events(frames).sort(["world_id", "tick"], maintain_order=True),
        births=pl.concat(births) if births else None,
    )


def generate_combined(seed: int = 0, n_worlds: int = N_WORLDS, families=KINDS) -> FixtureBundle:
    bundles = {}
    for i, name in enumerate(families):
        mod = importlib.import_module(f"mocks.analytics_fixtures.{name}")
        bundles[name] = mod.generate(
            "planted", seed=seed + i, n_worlds=n_worlds, **DEFAULT_PARAMS[name]
        )
    return _merge(bundles, seed, None)


def generate_scaled(n_events: int, seed: int = 0, n_worlds: int = N_WORLDS) -> FixtureBundle:
    totals = sum(SHARE[k] for k in KINDS)
    bundles = {}
    for i, name in enumerate(KINDS):
        mod = importlib.import_module(f"mocks.analytics_fixtures.{name}")
        params = BUDGET_PARAMS[name](n_events * SHARE[name] / totals)
        bundles[name] = mod.generate("planted", seed=seed + i, n_worlds=n_worlds, **params)
    return _merge(bundles, seed, n_events)
