"""SYNTHETIC cross-implementation fixture: a channel with an analytically known CIC.

Both analytics implementations in this repository estimate the same communication statistics from
the same data, in different forms: the learning side (`learning/comm_analysis.py`) from per-episode
sufficient statistics, the engine (`emergence/`) from logged events. This fixture is the shared
ground truth both are run on.

Construction (per episode of ``episode_len`` ticks)::

    context   x_t   : persistent Markov chain over K values (stay, i.e. patch persistence)
    message   m_t   = x_t                           (planted)   |  independent chain (null)
    listener  a_t   = g(m_t) with probability q, else uniform over K actions, at tick t+1
    receiver  z_t   : an independent noise value; the listener's own view carries no information

so p(a | m) is known exactly and every statistic below has a closed form:

    H(m)   = -sum_m p(m) log2 p(m)
    CIC    = sum_m p(m) sum_a p(a|m) log2( p(a|m) / p(a) ),  p(a) = sum_m p(m) p(a|m)
    I(m;a) = CIC                       (a depends on m only)
    I(m;x) = H(m) if planted (m = perm(x)), else 0

``variant``: ``planted:uniform`` (uniform message marginal), ``planted:skewed`` (message marginal
``skew``), ``planted:noisy`` (q = 0.5), ``null:independent`` (messages and actions independent).
Each bundle carries the analytic values in ``truth``; data are SYNTHETIC.
"""

from __future__ import annotations

import numpy as np

from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events, rng_for

VARIANTS = ("planted:uniform", "planted:skewed", "planted:noisy", "null:independent")
DEFAULTS = dict(
    n_agents_per_world=1,
    n_episodes=4,
    episode_len=128,
    n_symbols=4,
    n_actions=4,
    fidelity=1.0,
    stay=0.5,
    skew=None,  # e.g. (0.7, 0.1, 0.1, 0.1) for the skewed variant
)
SKEW = (0.7, 0.1, 0.1, 0.1)


def analytic(marginal: np.ndarray, fidelity: float, n_actions: int) -> dict:
    """Closed-form speaker entropy, CIC and listening MI (bits) for this protocol."""
    p = np.asarray(marginal, dtype=np.float64)
    p = p / p.sum()
    k = p.size
    pa_given_m = np.full((k, n_actions), (1.0 - fidelity) / n_actions)
    for m in range(k):
        pa_given_m[m, m % n_actions] += fidelity
    pa = p @ pa_given_m
    cic = 0.0
    for m in range(k):
        for a in range(n_actions):
            if pa_given_m[m, a] > 0 and pa[a] > 0:
                cic += p[m] * pa_given_m[m, a] * np.log2(pa_given_m[m, a] / pa[a])
    h = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    return {
        "speaker_entropy_bits": h,
        "cic_bits": float(cic),
        "listening_mi_bits": float(cic),
        "marginal": p.tolist(),
    }


def _chain(rng, n: int, k: int, stay: float, marginal: np.ndarray | None = None) -> np.ndarray:
    """Persistent chain: keep the previous value with probability ``stay``, else redraw from
    ``marginal`` (uniform by default), so the stationary marginal is ``marginal``."""
    out = np.empty(n, dtype=np.int64)
    p = np.full(k, 1.0 / k) if marginal is None else np.asarray(marginal, dtype=np.float64)
    p = p / p.sum()
    out[0] = int(rng.choice(k, p=p))
    changes = rng.random(n) >= stay
    draws = rng.choice(k, size=n, p=p)
    for i in range(1, n):
        out[i] = draws[i] if changes[i] else out[i - 1]
    return out


def _world(variant: str, seed: int, w: int, p: dict):
    rng = rng_for(seed, w)
    k, na = p["n_symbols"], p["n_actions"]
    marginal = np.full(k, 1.0 / k) if p["skew"] is None else np.asarray(p["skew"], dtype=np.float64)
    marginal = marginal / marginal.sum()
    # the message is the context label itself, so the emitted marginal is exactly the configured
    # marginal and the closed-form CIC below applies to the realised data without relabelling
    perm = np.arange(k)
    frames = []
    for ep in range(p["n_episodes"]):
        ctx = _chain(rng, p["episode_len"], k, p["stay"], marginal)
        if variant == "null:independent":
            msg = _chain(rng, p["episode_len"], k, p["stay"])
        else:
            msg = perm[ctx]
        u = rng.random(p["episode_len"])
        acts = np.where(
            u < p["fidelity"], msg % na, rng.integers(0, na, p["episode_len"]).astype(np.int64)
        )
        if variant == "null:independent":
            acts = rng.integers(0, na, p["episode_len"])
        own = rng.integers(0, k, p["episode_len"])  # listener's own view: uninformative
        tick = ep * p["episode_len"] + np.arange(p["episode_len"], dtype=np.int64)
        pos = rng.random((p["episode_len"], 2)).astype(np.float32) * 16
        sender = 1000 * w + 2 * ep
        listener = sender + 1
        frames += [
            make_events(
                w,
                tick,
                "context",
                sender,
                None,
                pos[:, 0],
                pos[:, 1],
                {"name": "local", "value": ctx, "episode": ep},
            ),
            make_events(
                w,
                tick,
                "context",
                listener,
                None,
                pos[:, 0],
                pos[:, 1],
                {"name": "local", "value": own, "episode": ep},
            ),
            make_events(
                w, tick, "emit", sender, None, pos[:, 0], pos[:, 1], {"symbol": msg, "episode": ep}
            ),
            make_events(
                w,
                tick + 1,
                "receive",
                listener,
                sender,
                pos[:, 0],
                pos[:, 1],
                {"symbol": msg, "episode": ep},
            ),
            make_events(
                w,
                tick + 1,
                "action",
                listener,
                None,
                pos[:, 0],
                pos[:, 1],
                {"action": acts.astype(str), "episode": ep},
            ),
        ]
    truth = analytic(marginal, p["fidelity"] if variant != "null:independent" else 0.0, na)
    truth.update(
        {
            "variant": variant,
            "world_id": w,
            "symbol_carries_context": variant != "null:independent",
            "listener_uses_symbol": variant != "null:independent",
            "episodes": p["n_episodes"],
            "episode_len": p["episode_len"],
            "fidelity": p["fidelity"] if variant != "null:independent" else 0.0,
        }
    )
    return frames, truth


def generate(variant: str, seed: int, n_worlds: int = 2, **params) -> FixtureBundle:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    p = {**DEFAULTS, **params}
    if variant == "planted:skewed" and p["skew"] is None:
        p["skew"] = SKEW
    if variant == "planted:noisy":
        p["fidelity"] = 0.5
    frames, truths = [], {}
    for w in range(n_worlds):
        f, t = _world(variant, seed, w, p)
        frames += f
        truths[w] = t
    return FixtureBundle(
        name="crosscheck_cic",
        variant=variant,
        seed=seed,
        params={**p, "n_worlds": n_worlds, "skew": list(p["skew"]) if p["skew"] else None},
        truth={"analytic_per_world": truths, "n_worlds": n_worlds},
        events=concat_events(frames),
    )
