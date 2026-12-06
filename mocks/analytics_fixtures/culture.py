"""SYNTHETIC behaviour-spread fixtures: contagion vs shared-environment vs shared-weights nulls.

Per world ``n_agents`` agents, each with a home region (``n_regions`` boxes of
``region_size`` x ``region_size`` cells side by side), a policy id (``n_policies``, logged as
'policy_assign') and a lineage (``n_lineages`` founders born at tick 0 with null parent, every
other agent their offspring at tick 0). Region, policy and lineage are assigned independently.
Every tick each agent acts with probability ``p_act`` (an 'action' event at a random position in
its home box) choosing from ``BASE_ACTIONS`` with the probabilities of its behavioural type
(``N_TYPES`` types, ``truth['behaviour_type']``, for clustering tests). After adopting the variant
``VARIANT`` an agent performs it instead with probability ``p_variant``; its adoption tick is the
first such action.

Contacts are co-location (positions within 1 cell at the same tick, from the action events) plus
``contact_rate`` explicit 'give' interactions per tick (agent -> target).

* ``planted``: explicit contacts are uniform over all agents (not aligned with region, policy or
  lineage). ``n_seeds`` agents adopt spontaneously in the first ticks; afterwards the adoption
  hazard is ``base_hazard + beta * (#contacts with prior adopters in the last window ticks)``.
* ``null:environment``: explicit contacts are within the home region with probability
  ``assortativity``; adoption tick = region-wide trigger (uniform in the run) + Exp(``noise``).
* ``null:shared_weights``: explicit contacts are within the policy group with probability
  ``assortativity``; adoption tick = policy-wide trigger + Exp(``noise``), regardless of contact.

In both nulls adopters and contacts are correlated only through the shared stratum.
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
from mocks.analytics_fixtures.calibration import CalibrationCase

VARIANTS = ("planted", "null:environment", "null:shared_weights")
VARIANT = "X"
BASE_ACTIONS = np.array(["forage", "rest", "move", "build", "groom"])
N_TYPES = 3
TYPE_PROBS = np.array(
    [
        [0.6, 0.1, 0.1, 0.1, 0.1],
        [0.1, 0.6, 0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1, 0.35, 0.35],
    ]
)

_CUM = np.cumsum(TYPE_PROBS, axis=1)


def _pairs(rng, n_pairs, n, group, assortativity):
    """Explicit contact pairs; with prob ``assortativity`` both agents share ``group``."""
    a = rng.integers(0, n, n_pairs)
    b = rng.integers(0, n, n_pairs)
    if group is not None:
        assort = rng.random(n_pairs) < assortativity
        for i in np.flatnonzero(assort):
            mates = np.flatnonzero(group == group[a[i]])
            b[i] = mates[rng.integers(0, mates.size)]
    ok = a != b
    return a[ok], b[ok]


def _world(w: int, seed: int, variant: str, p: dict[str, Any]):
    rng = rng_for(seed, w)
    n, t_max, win = p["n_agents"], p["n_ticks"], p["window"]
    ids = 100 + np.arange(n) * 3
    region = rng.permutation(np.arange(n) % p["n_regions"])
    policy = rng.permutation(np.arange(n) % p["n_policies"])
    lineage = rng.permutation(np.arange(n) % p["n_lineages"])
    btype = rng.integers(0, N_TYPES, n)
    rs = p["region_size"]
    adopt = np.full(n, np.iinfo(np.int64).max)
    if variant != "planted":
        grp = region if variant == "null:environment" else policy
        k = int(grp.max()) + 1
        trig = rng.uniform(0, 1.2 * t_max, k)
        adopt = np.floor(trig[grp] + rng.exponential(p["noise"], n)).astype(np.int64)
        adopt[adopt >= t_max] = np.iinfo(np.int64).max
    seeds = rng.choice(n, p["n_seeds"], replace=False)
    seed_t = rng.integers(0, 10, p["n_seeds"])
    recent = np.zeros((win, n))  # ring buffer of per-tick prior-adopter contact counts
    act_t, act_a, act_x, act_r, act_c = [], [], [], [], []
    give_t, give_a, give_b = [], [], []
    group = {"planted": None, "null:environment": region, "null:shared_weights": policy}[variant]
    for t in range(t_max):
        acting = rng.random(n) < p["p_act"]
        if variant == "planted":
            hazard = p["base_hazard"] + p["beta"] * recent.sum(0)
            new = (adopt > t) & (rng.random(n) < hazard)
            new[seeds[seed_t == t]] = True
            adopt[new & (adopt > t)] = t
        adopting = adopt == t
        acting |= adopting
        idx = np.flatnonzero(acting)
        rows = rng.uniform(0, rs, idx.size)
        cols = region[idx] * rs + rng.uniform(0, rs, idx.size)
        choice = (rng.random(idx.size)[:, None] > _CUM[btype[idx]][:, :-1]).sum(1)
        acts = BASE_ACTIONS[choice].astype(object)
        uses_x = (adopt[idx] < t) & (rng.random(idx.size) < p["p_variant"])
        acts[uses_x | (adopt[idx] == t)] = VARIANT
        act_t.append(np.full(idx.size, t))
        act_a.append(idx)
        act_x.append(acts)
        act_r.append(rows)
        act_c.append(cols)
        # contacts at tick t: co-location among acting agents + explicit interactions
        d2 = (rows[:, None] - rows[None, :]) ** 2 + (cols[:, None] - cols[None, :]) ** 2
        ci, cj = np.nonzero(np.triu(d2 <= 1.0, 1))
        ca, cb = idx[ci], idx[cj]
        ea, eb = _pairs(rng, rng.poisson(p["contact_rate"]), n, group, p["assortativity"])
        give_t.append(np.full(ea.size, t))
        give_a.append(ea)
        give_b.append(eb)
        u = np.concatenate([ca, cb, ea, eb])
        v = np.concatenate([cb, ca, eb, ea])
        cnt = np.bincount(u[adopt[v] < t], minlength=n)
        recent[t % win] = cnt
    at = np.concatenate(act_a)
    events = [
        make_events(
            w,
            np.concatenate(act_t),
            "action",
            ids[at],
            row=np.concatenate(act_r),
            col=np.concatenate(act_c),
            payload={"action": np.concatenate(act_x).astype(str)},
        ),
        make_events(
            w,
            np.concatenate(give_t),
            "give",
            ids[np.concatenate(give_a)],
            ids[np.concatenate(give_b)],
            payload={"item": "food", "amount": 1.0},
        ),
        make_events(
            w, np.zeros(n), "policy_assign", ids, payload={"policy_id": policy.astype(str)}
        ),
    ]
    founders = np.flatnonzero(np.arange(n) < p["n_lineages"])
    lineage[founders] = np.arange(founders.size)
    parent = [None if i in founders else int(ids[lineage[i]]) for i in range(n)]
    births = make_births(w, np.zeros(n, dtype=np.int64), parent, ids)
    adopted = adopt < t_max
    truth = {
        "agent_ids": ids.tolist(),
        "adoption_tick": {int(ids[i]): int(adopt[i]) for i in np.flatnonzero(adopted)},
        "region": region.tolist(),
        "policy": policy.tolist(),
        "lineage_root": [int(ids[lineage[i]]) for i in range(n)],
        "behaviour_type": btype.tolist(),
    }
    return concat_events(events), births, truth


def generate(
    variant: str,
    seed: int,
    n_worlds: int = 4,
    *,
    n_agents: int = 64,
    n_ticks: int = 120,
    n_regions: int = 2,
    n_policies: int = 2,
    n_lineages: int = 2,
    region_size: float = 32.0,
    p_act: float = 0.4,
    p_variant: float = 0.3,
    window: int = 20,
    contact_rate: float = 4.0,
    assortativity: float = 0.85,
    n_seeds: int = 2,
    base_hazard: float = 0.0005,
    beta: float = 0.02,
    noise: float = 15.0,
) -> FixtureBundle:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    params = {
        "n_worlds": n_worlds,
        "n_agents": n_agents,
        "n_ticks": n_ticks,
        "n_regions": n_regions,
        "n_policies": n_policies,
        "n_lineages": n_lineages,
        "region_size": region_size,
        "p_act": p_act,
        "p_variant": p_variant,
        "window": window,
        "contact_rate": contact_rate,
        "assortativity": assortativity,
        "n_seeds": n_seeds,
        "base_hazard": base_hazard,
        "beta": beta,
        "noise": noise,
    }
    evs, births, truth = [], [], {}
    for w in range(n_worlds):
        e, b, t = _world(w, seed, variant, params)
        evs.append(e)
        births.append(b)
        truth[w] = t
    return FixtureBundle(
        "culture", variant, seed, params, truth, concat_events(evs), births=pl.concat(births)
    )


_FIX = "mocks.analytics_fixtures.culture:generate"
_DET = "emergence.culture:detect_social_transmission"
_DP = {"variant": VARIANT, "n_perm": 99}  # 99 permutations keep 200-fixture CI runs fast
CALIBRATION_CASES = [
    CalibrationCase("social_transmission/planted", _FIX, "planted", _DET, True, {}, _DP),
    CalibrationCase(
        "social_transmission/null:environment", _FIX, "null:environment", _DET, False, {}, _DP
    ),
    CalibrationCase(
        "social_transmission/null:shared_weights", _FIX, "null:shared_weights", _DET, False, {}, _DP
    ),
]
