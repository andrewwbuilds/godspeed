"""SYNTHETIC genealogy fixture: branching-process family trees with births and deaths.

Each world starts with ``n_founders`` founders. Every tick each living agent dies with
probability ``p_death`` and otherwise reproduces with probability ``p_birth`` (one offspring). The
process is near-critical, so some lineages go extinct and others persist. Agent ids are random,
non-contiguous and deliberately reused across worlds, so analytics must key agents by
``(world_id, agent_id)``. ``truth`` holds the exact parent map, founders, extinct lineages with
their extinction ticks and the last-dying agent, so genealogy queries can be checked exactly.

Genealogy has no inferential detector, so there are no null variants and no calibration cases.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from mocks.analytics_fixtures.base import (
    FixtureBundle,
    concat_events,
    make_births,
    make_events,
    rng_for,
)

VARIANTS = ("planted",)
CALIBRATION_CASES: list = []


def _world(world: int, seed: int, n_founders: int, n_ticks: int, p_birth, p_death, log_founders):
    rng = rng_for(seed, world)
    cap = n_founders * 64 + 16 * n_ticks
    ids = rng.choice(np.arange(10_000, 10_000 + 50 * cap), size=cap, replace=False).astype(np.int64)
    ids[:n_founders] = 1000 + np.arange(n_founders)  # founder ids repeat across worlds
    n = n_founders
    parent = np.full(cap, -1, dtype=np.int64)
    birth = np.zeros(cap, dtype=np.int64)
    death = np.full(cap, -1, dtype=np.int64)
    alive = np.zeros(cap, dtype=bool)
    alive[:n] = True
    for t in range(1, n_ticks):
        live = np.flatnonzero(alive[:n])
        if live.size == 0:
            break
        u = rng.random(live.size)
        dying = live[u < p_death]
        alive[dying] = False
        death[dying] = t
        mothers = live[(u >= p_death) & (u < p_death + p_birth)]
        k = min(mothers.size, cap - n)
        mothers = mothers[:k]
        new = np.arange(n, n + k)
        parent[new] = mothers
        birth[new] = t
        alive[new] = True
        n += k
    parent, birth, death, ids = parent[:n], birth[:n], death[:n], ids[:n]
    root = np.arange(n)
    while np.any(parent[root] >= 0):
        root = np.where(parent[root] >= 0, parent[root], root)
    first = 0 if log_founders else n_founders
    births = make_births(
        world,
        birth[first:],
        [None if p < 0 else int(ids[p]) for p in parent[first:]],
        ids[first:],
    )
    dead = np.flatnonzero(death >= 0)
    rng_pos = rng.random((dead.size, 2)) * 32
    deaths = make_events(
        world, death[dead], "death", ids[dead], row=rng_pos[:, 0], col=rng_pos[:, 1]
    )
    # a heartbeat event so the store's tick range covers the whole run
    beat = make_events(world, [0, n_ticks - 1], "tick_marker")
    truth: dict[str, Any] = {
        "parent": {int(ids[i]): (None if parent[i] < 0 else int(ids[parent[i]])) for i in range(n)},
        "founders": [int(x) for x in ids[:n_founders]],
        "root": {int(ids[i]): int(ids[root[i]]) for i in range(n)},
        "birth_tick": {int(ids[i]): int(birth[i]) for i in range(n)},
        "death_tick": {int(ids[i]): int(death[i]) for i in range(n) if death[i] >= 0},
        "extinct": {},
    }
    for f in range(n_founders):
        members = np.flatnonzero(root == f)
        if np.all(death[members] >= 0):
            last = members[np.argmax(death[members])]
            truth["extinct"][int(ids[f])] = {
                "tick": int(death[last]),
                "size": int(members.size),
            }
    return births, concat_events([deaths, beat]), truth


def generate(
    variant: str = "planted",
    seed: int = 0,
    n_worlds: int = 4,
    *,
    n_founders: int = 12,
    n_ticks: int = 120,
    p_birth: float = 0.06,
    p_death: float = 0.045,
    log_founders: bool = True,
) -> FixtureBundle:
    """Branching-process genealogy. ``log_founders=False`` omits the founders' birth rows (they
    then appear only as parents, like agents present at world creation)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    births, events, truth = [], [], {}
    for w in range(n_worlds):
        b, e, t = _world(w, seed, n_founders, n_ticks, p_birth, p_death, log_founders)
        births.append(b)
        events.append(e)
        truth[w] = t
    return FixtureBundle(
        name="lineage",
        variant=variant,
        seed=seed,
        params={
            "n_worlds": n_worlds,
            "n_founders": n_founders,
            "n_ticks": n_ticks,
            "p_birth": p_birth,
            "p_death": p_death,
            "log_founders": log_founders,
        },
        truth=truth,
        events=concat_events(events),
        births=pl.concat(births),
    )
