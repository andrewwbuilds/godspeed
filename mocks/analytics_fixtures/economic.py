"""SYNTHETIC economic fixtures (brief section 16) with planted truth and matched nulls.

Agents random-walk (mean-reverting, integer cells) around one of ``n_camps`` camps, one camp
per square region of side ``grid / 2``; a fraction relocate once, so regions hold residents and
newcomers. Every agent logs a ``move`` event each tick. All variants log ``harvest``
(production), ``consume``, ``give`` (transfer) and a few ``drop``/``pickup`` storage pairs.

Transfer variants (production follows the region's resources):

* ``planted``: each tick an agent gives with probability ``p_give`` to a random agent within
  ``radius``; the recipient returns a different item ``1..window`` ticks later with
  probability ``p_return`` if the original giver is still within ``radius``.
* ``null:geographic``: agents give to a uniformly random agent within ``radius`` (persistent
  co-location makes raw returns common, but no return beyond the spatial null).
* ``null:unilateral``: agents only give to nearby agents of lower random rank: flows go one
  way, so nothing is ever returned.

Production variants (transfers as in ``null:geographic``):

* ``planted:specialization``: each harvest is the agent's specialty item with probability
  ``p_specialty``, otherwise drawn from the region's resource distribution.
* ``null:region``: every harvest is drawn from the region's resource distribution only
  (production fully explained by where the agent is).

Region resources: region r yields item r with probability ``p_dominant``, else uniform. Null
giving rates are scaled so expected transfer counts match ``planted``. All rows are SYNTHETIC.
"""

from __future__ import annotations

import numpy as np

from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events, rng_for
from mocks.analytics_fixtures.calibration import CalibrationCase
from mocks.analytics_fixtures.social import ou_walk

NAME = "economic"
VARIANTS = (
    "planted",
    "null:unilateral",
    "null:geographic",
    "planted:specialization",
    "null:region",
)
ITEMS = np.array(["food", "wood", "stone", "fiber"])
DEFAULTS = dict(
    n_agents=30,
    grid=20,
    ticks=150,
    radius=2.0,
    theta=0.3,
    sigma=0.8,
    p_relocate=0.3,
    p_give=0.04,
    p_return=0.6,
    window=5,
    p_harvest=0.15,
    p_dominant=0.6,
    p_specialty=0.6,
    p_consume=0.05,
    p_store=0.01,
)


def _world(variant: str, seed: int, w: int, p: dict):
    rng = rng_for(seed, w)
    n, t_n, r2 = p["n_agents"], p["ticks"], p["radius"] ** 2
    half = p["grid"] / 2
    centres = np.array(
        [
            [half / 2, half / 2],
            [half / 2, 1.5 * half],
            [1.5 * half, half / 2],
            [1.5 * half, 1.5 * half],
        ]
    )
    camp = rng.integers(0, 4, n)
    reloc = np.where(rng.random(n) < p["p_relocate"], rng.integers(1, t_n, n), t_n + 1)
    new_camp = (camp + rng.integers(1, 4, n)) % 4
    x = centres[camp] + rng.normal(0, 1.0, (n, 2))
    home = centres[np.where(np.arange(t_n)[:, None] >= reloc, new_camp, camp)]
    xy = ou_walk(x, home, p["theta"], p["sigma"], p["grid"], rng)
    region = (xy[..., 0] >= half).astype(int) * 2 + (xy[..., 1] >= half).astype(int)

    # transfers
    mode = variant if variant in ("planted", "null:unilateral") else "null:geographic"
    p_give = p["p_give"] if mode == "planted" else p["p_give"] * (1 + 0.6 * p["p_return"])
    rank = rng.permutation(n)
    near = ((xy[:, :, None, :] - xy[:, None, :, :]) ** 2).sum(-1) <= r2  # [T, n, n]
    near &= ~np.eye(n, dtype=bool)[None]
    if mode == "null:unilateral":
        near &= rank[None, None, :] < rank[None, :, None]
    cnt = near.sum(2)
    tt, g = np.nonzero((rng.random((t_n, n)) < p_give) & (cnt > 0))
    pick = (rng.random(tt.size) * cnt[tt, g]).astype(np.int64)
    rcp = np.argmax(near[tt, g].cumsum(1) > pick[:, None], axis=1)
    it = rng.integers(0, ITEMS.size, tt.size)
    if mode == "planted":
        tr = tt + rng.integers(1, p["window"] + 1, tt.size)
        ok = (rng.random(tt.size) < p["p_return"]) & (tr < t_n)
        trc = np.minimum(tr, t_n - 1)
        ok &= ((xy[trc, g] - xy[trc, rcp]) ** 2).sum(-1) <= r2
        other = (it + rng.integers(1, ITEMS.size, tt.size)) % ITEMS.size
        g, rcp, tt, it = (
            np.concatenate([g, rcp[ok]]),
            np.concatenate([rcp, g[ok]]),
            np.concatenate([tt, tr[ok]]),
            np.concatenate([it, other[ok]]),
        )

    # production
    ht, ha = np.nonzero(rng.random((t_n, n)) < p["p_harvest"])
    hreg = region[ht, ha]
    item = np.where(
        rng.random(ht.size) < p["p_dominant"], hreg, rng.integers(0, ITEMS.size, ht.size)
    )
    specialty = rng.integers(0, ITEMS.size, n)
    if variant == "planted:specialization":
        item = np.where(rng.random(ht.size) < p["p_specialty"], specialty[ha], item)

    ct, ca = np.nonzero(rng.random((t_n, n)) < p["p_consume"])
    citem = rng.integers(0, ITEMS.size, ct.size)
    st, sa = np.nonzero(rng.random((t_n - 10, n)) < p["p_store"])
    sdelay = rng.integers(1, 10, st.size)
    sitem = rng.integers(0, ITEMS.size, st.size)

    tt_m = np.repeat(np.arange(t_n), n)
    aa_m = np.tile(np.arange(n), t_n)

    def ev(ticks, kind, agents, target=None, items=None):
        payload = None if items is None else {"item": ITEMS[items], "amount": np.ones(len(ticks))}
        return make_events(
            w,
            ticks,
            kind,
            agents,
            target,
            row=xy[ticks, agents, 0],
            col=xy[ticks, agents, 1],
            payload=payload,
        )

    frames = [
        make_events(w, tt_m, "move", aa_m, row=xy[tt_m, aa_m, 0], col=xy[tt_m, aa_m, 1]),
        ev(tt, "give", g, rcp, it),
        ev(ht, "harvest", ha, items=item),
        ev(ct, "consume", ca, items=citem),
        ev(st, "drop", sa, items=sitem),
        make_events(
            w,
            st + sdelay,
            "pickup",
            sa,
            row=xy[st, sa, 0],
            col=xy[st, sa, 1],
            payload={"item": ITEMS[sitem], "amount": np.ones(st.size)},
        ),
    ]
    truth = {
        "transfer_mode": mode,
        "n_transfers": int(g.size),
        "specialty": specialty.tolist() if variant == "planted:specialization" else None,
        "reciprocal_exchange": mode == "planted",
        "specialization": variant == "planted:specialization",
    }
    return frames, truth


def generate(variant: str, seed: int, n_worlds: int = 4, **params) -> FixtureBundle:
    """SYNTHETIC economic fixture; ``variant`` in :data:`VARIANTS`, ``params`` override DEFAULTS."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    p = {**DEFAULTS, **params}
    frames, truth = [], {}
    for w in range(n_worlds):
        f, t = _world(variant, seed, w, p)
        frames += f
        truth[w] = t
    return FixtureBundle(
        name=NAME,
        variant=variant,
        seed=seed,
        params={**p, "n_worlds": n_worlds},
        truth={"worlds": truth},
        events=concat_events(frames),
    )


_FIX = "mocks.analytics_fixtures.economic:generate"
CALIBRATION_N_PERM = 99  # per-world permutations in calibration runs (CPU budget)
CALIBRATION_PARAMS = {"n_worlds": 2}


def _case(detector: str, variant: str, expect: bool) -> CalibrationCase:
    return CalibrationCase(
        f"{detector}/{variant}",
        _FIX,
        variant,
        f"emergence.economic:detect_{detector}",
        expect,
        fixture_params=dict(CALIBRATION_PARAMS),
        detector_params={"n_perm": CALIBRATION_N_PERM},
    )


CALIBRATION_CASES: list[CalibrationCase] = [
    *[
        _case("reciprocal_exchange", v, v == "planted")
        for v in ("planted", "null:unilateral", "null:geographic")
    ],
    *[
        _case("specialization", v, v == "planted:specialization")
        for v in ("planted:specialization", "null:region", "null:geographic")
    ],
]
