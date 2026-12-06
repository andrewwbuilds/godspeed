"""SYNTHETIC social-organization fixtures (brief section 15) with planted truth and matched nulls.

Every world has ``n_agents`` agents that random-walk (mean-reverting, integer grid cells) around
the centre of a home camp; a fraction relocate to another camp once, at a random tick. Each
agent also carries a *community* label that matches its camp with probability ``overlap`` and
is uniform otherwise, so communities and spatial clusters overlap only partially. A ``move``
event with the location is logged for every agent at every tick, and lineage (births) follows
the community label in every variant.

At each tick the number of interactions is Poisson(``rate`` x #co-located pairs), co-located
meaning Euclidean distance <= ``radius``; every interaction is a ``give`` (item) or a
``receive`` (communication) event with a random direction.

Variants:

* ``planted``: partners are drawn among co-located pairs with weight ``1 + beta`` (default 8) for
  same-community pairs (social preference beyond co-location), and each interaction is
  returned by the partner on the next tick with probability ``p_return`` (reciprocity).
* ``null:proximity``: identical movement and counts, partners drawn uniformly among co-located
  pairs (interactions purely proportional to co-location exposure, no preference, no returns).
* ``null:erdos_renyi``: identical movement and counts, partners uniform among all agents.

The nulls use ``rate * (1 + p_return)`` so the expected number of interactions matches the
planted variant. All rows are labeled SYNTHETIC; none of this is simulation output.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.signal import lfilter

from mocks.analytics_fixtures.base import (
    FixtureBundle,
    concat_events,
    make_births,
    make_events,
    rng_for,
)
from mocks.analytics_fixtures.calibration import CalibrationCase

NAME = "social"
VARIANTS = ("planted", "null:proximity", "null:erdos_renyi")
DEFAULTS = dict(
    n_agents=40,
    n_camps=4,
    grid=24,
    ticks=160,
    radius=2.0,
    theta=0.3,
    sigma=1.0,
    overlap=0.5,
    p_relocate=0.3,
    rate=0.03,
    beta=8.0,
    p_return=0.4,
)


def ou_walk(x0, home, theta, sigma, grid, rng) -> np.ndarray:
    """[T, n, 2] integer cells of a mean-reverting walk x_t = x_{t-1} + theta (home_t - x_{t-1})
    + sigma eps_t (vectorized linear recursion), clipped to the grid and rounded."""
    drive = theta * home + sigma * rng.normal(0, 1, home.shape)
    x = lfilter([1.0], [1.0, -(1.0 - theta)], drive, axis=0, zi=(1.0 - theta) * x0[None])[0]
    return np.round(np.clip(x, 0, grid - 1))


def _camp_centres(n_camps: int, grid: int) -> np.ndarray:
    k = int(np.ceil(np.sqrt(n_camps)))
    cells = [(i, j) for i in range(k) for j in range(k)][:n_camps]
    step = grid / k
    return np.array([((i + 0.5) * step, (j + 0.5) * step) for i, j in cells])


def _world(variant: str, seed: int, w: int, p: dict) -> tuple[list[pl.DataFrame], dict]:
    rng = rng_for(seed, w)
    n, t_n, r = p["n_agents"], p["ticks"], p["radius"]
    centres = _camp_centres(p["n_camps"], p["grid"])
    camp = rng.integers(0, p["n_camps"], n)
    comm = np.where(rng.random(n) < p["overlap"], camp, rng.integers(0, p["n_camps"], n))
    reloc_tick = np.where(rng.random(n) < p["p_relocate"], rng.integers(1, t_n, n), t_n + 1)
    new_camp = (camp + rng.integers(1, p["n_camps"], n)) % p["n_camps"]
    x = centres[camp] + rng.normal(0, 1.0, (n, 2))
    home = centres[np.where(np.arange(t_n)[:, None] >= reloc_tick, new_camp, camp)]
    xy = ou_walk(x, home, p["theta"], p["sigma"], p["grid"], rng)
    same = comm[:, None] == comm[None, :]
    planted = variant == "planted"
    rate = p["rate"] if planted else p["rate"] * (1 + p["p_return"])
    iu, ju = np.triu_indices(n, 1)
    close = ((xy[:, iu] - xy[:, ju]) ** 2).sum(-1) <= r * r  # [T, pairs]
    m_t = rng.poisson(rate * close.sum(1))
    tick = np.repeat(np.arange(t_n), m_t)
    m = tick.size
    if variant == "null:erdos_renyi":
        src = rng.integers(0, n, m)
        dst = (src + rng.integers(1, n, m)) % n
    else:
        wgt = close * (1.0 + p["beta"] * same[iu, ju] * planted)
        tot = wgt.sum(1)
        cw = np.cumsum(wgt.ravel())
        start = np.concatenate([[0.0], np.cumsum(tot)[:-1]])
        flat = np.searchsorted(cw, start[tick] + rng.random(m) * tot[tick], side="right")
        k = np.minimum(flat, cw.size - 1) % iu.size
        flip = rng.random(m) < 0.5
        src = np.where(flip, ju[k], iu[k])
        dst = np.where(flip, iu[k], ju[k])
    if planted:
        ret = (rng.random(m) < p["p_return"]) & (tick + 1 < t_n)
        src, dst, tick = (
            np.concatenate([src, dst[ret]]),
            np.concatenate([dst, src[ret]]),
            np.concatenate([tick, tick[ret] + 1]),
        )
    kind = rng.random(src.size) < 0.5
    tt = np.repeat(np.arange(t_n), n)
    aa = np.tile(np.arange(n), t_n)
    frames = [
        make_events(w, tt, "move", aa, row=xy[tt, aa, 0], col=xy[tt, aa, 1]),
        make_events(
            w,
            tick[kind],
            "give",
            src[kind],
            dst[kind],
            row=xy[tick[kind], src[kind], 0],
            col=xy[tick[kind], src[kind], 1],
            payload={"item": "food", "amount": np.ones(int(kind.sum()))},
        ),
        make_events(
            w,
            tick[~kind],
            "receive",
            dst[~kind],
            src[~kind],
            row=xy[tick[~kind], dst[~kind], 0],
            col=xy[tick[~kind], dst[~kind], 1],
            payload={"symbol": rng.integers(0, 8, int((~kind).sum()))},
        ),
    ]
    truth = {
        "community": comm.tolist(),
        "camp": camp.tolist(),
        "n_interactions": int(src.size),
        "social_preference": planted,
        "reciprocal_returns": planted,
    }
    return frames, truth


def generate(variant: str, seed: int, n_worlds: int = 4, **params) -> FixtureBundle:
    """SYNTHETIC social fixture; ``variant`` in :data:`VARIANTS`, ``params`` override DEFAULTS."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    p = {**DEFAULTS, **params}
    frames, births, truth = [], [], {}
    for w in range(n_worlds):
        f, t = _world(variant, seed, w, p)
        frames += f
        truth[w] = t
        comm = np.asarray(t["community"])
        births.append(make_births(w, 0, 1000 + comm, np.arange(comm.size)))
    return FixtureBundle(
        name=NAME,
        variant=variant,
        seed=seed,
        params={**p, "n_worlds": n_worlds},
        truth={"worlds": truth, "lineage_root": "1000 + community"},
        events=concat_events(frames),
        births=pl.concat(births),
    )


_FIX = "mocks.analytics_fixtures.social:generate"
# calibration size (smaller than DEFAULTS so 200-fixture runs stay CPU-cheap)
CALIBRATION_PARAMS = {"n_agents": 30, "ticks": 160, "n_worlds": 2}
CALIBRATION_N_PERM = 99


def _case(detector: str, variant: str, expect: bool, label: str = "", **dp) -> CalibrationCase:
    return CalibrationCase(
        f"{detector}/{variant}{label}",
        _FIX,
        variant,
        f"emergence.social:detect_{detector}",
        expect,
        fixture_params=dict(CALIBRATION_PARAMS),
        detector_params={"n_perm": CALIBRATION_N_PERM, **dp},
    )


CALIBRATION_CASES: list[CalibrationCase] = [
    *[
        _case(d, v, v == "planted")
        for d in ("community_beyond_proximity", "reciprocity", "assortativity")
        for v in VARIANTS
    ],
    _case("modularity", "planted", True, n_perm=24),
    _case("modularity", "null:erdos_renyi", False, n_perm=24),
]
# Documented expected positive, not a false positive: proximity-only clustering is modular, and
# detect_modularity does not control for proximity.
PROXIMITY_MODULARITY_CASE = _case(
    "modularity", "null:proximity", True, label="(expected: proximity is modular)", n_perm=49
)
