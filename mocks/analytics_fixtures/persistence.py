"""SYNTHETIC autocorrelated communication fixtures: independent persistent Markov chains.

Each world's senders emit symbols from a Markov chain that keeps its previous value with
probability ``stay`` (mean run length 1/(1-stay)), and each sender's local context is an
*independent* chain with the same persistence. Nothing is communicated: symbol and context are
independent by construction, but each series is heavily autocorrelated.

This is the fixture that shows why an i.i.d. time permutation is the wrong null for
autocorrelated event data: it labels nearly every independent world "informative", while a
circular-shift (or block) null keeps the false positive rate near alpha. See
docs/analytics/methods.md §A2.2 and [calibration.md].

Variants: ``null:independent`` (both chains independent -- the calibration null),
``planted:bigram`` (the symbol depends on the sender's previous symbol, no context dependence),
``planted:context`` (the symbol is a fixed function of the context with prob ``fidelity``).
"""

from __future__ import annotations

import numpy as np

from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events, rng_for
from mocks.analytics_fixtures.calibration import CalibrationCase

VARIANTS = ("null:independent", "planted:bigram", "planted:context")
DEFAULTS = dict(
    n_agents=8,
    n_ticks=2000,
    n_symbols=17,
    n_context=9,
    stay=0.9,
    fidelity=0.8,
)


def _chain(rng, n: int, k: int, stay: float) -> np.ndarray:
    out = np.empty(n, dtype=np.int64)
    out[0] = rng.integers(0, k)
    changes = rng.random(n) >= stay
    draws = rng.integers(0, k, n)
    for i in range(1, n):  # cheap: n=2000 per sender
        out[i] = draws[i] if changes[i] else out[i - 1]
    return out


def _world(variant: str, seed: int, w: int, p: dict):
    rng = rng_for(seed, w)
    frames = []
    truth = {"variants": {}, "stay": p["stay"]}
    for a in range(p["n_agents"]):
        agent = 1000 * w + a
        ctx = _chain(rng, p["n_ticks"], p["n_context"], p["stay"])
        if variant == "planted:bigram":
            prev = _chain(rng, p["n_ticks"], p["n_symbols"], p["stay"])
            sym = np.where(
                rng.random(p["n_ticks"]) < p["fidelity"],
                prev,
                rng.integers(0, p["n_symbols"], p["n_ticks"]),
            )
        elif variant == "planted:context":
            mapping = rng.permutation(p["n_symbols"])[: p["n_context"]]
            sym = np.where(
                rng.random(p["n_ticks"]) < p["fidelity"],
                mapping[ctx],
                rng.integers(0, p["n_symbols"], p["n_ticks"]),
            )
            truth["variants"][agent] = mapping.tolist()
        else:
            sym = _chain(rng, p["n_ticks"], p["n_symbols"], p["stay"])
        ticks = np.arange(p["n_ticks"], dtype=np.int64)
        pos = rng.random((p["n_ticks"], 2)).astype(np.float32) * 32
        frames.append(
            make_events(
                w,
                ticks,
                "context",
                agent,
                None,
                pos[:, 0],
                pos[:, 1],
                {"name": "local", "value": ctx},
            )
        )
        frames.append(
            make_events(w, ticks, "emit", agent, None, pos[:, 0], pos[:, 1], {"symbol": sym})
        )
        truth.setdefault("series", {})[agent] = {
            "symbol_icf": float(np.mean(sym[1:] == sym[:-1])),
            "context_icf": float(np.mean(ctx[1:] == ctx[:-1])),
        }
    return frames, truth


def generate(variant: str, seed: int, n_worlds: int = 4, **params) -> FixtureBundle:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    p = {**DEFAULTS, **params}
    frames, truths = [], {}
    for w in range(n_worlds):
        f, t = _world(variant, seed, w, p)
        frames += f
        truths[w] = t
    return FixtureBundle(
        name="persistence",
        variant=variant,
        seed=seed,
        params={**p, "n_worlds": n_worlds},
        truth={
            "variant": variant,
            "worlds": truths,
            "symbol_context_independent": variant == "null:independent",
        },
        events=concat_events(frames),
    )


_D = "emergence.communication:"
_F = "mocks.analytics_fixtures.persistence:generate"
CALIBRATION_CASES = [
    # the calibrated null on autocorrelated data: FPR must stay near alpha
    CalibrationCase(
        "seq.circular_null/null:independent(stay=0.9)",
        _F,
        "null:independent",
        _D + "detect_sequential_dependence",
        False,
        {"stay": 0.9},
        {"null": "circular"},
    ),
    CalibrationCase(
        "seq.block_null/null:independent(stay=0.9)",
        _F,
        "null:independent",
        _D + "detect_sequential_dependence",
        False,
        {"stay": 0.9},
        {"null": "block"},
    ),
    CalibrationCase(
        "seq.circular_null/null:independent(stay=0.98)",
        _F,
        "null:independent",
        _D + "detect_sequential_dependence",
        False,
        {"stay": 0.98},
        {"null": "circular"},
    ),
    # power on real sequential structure
    CalibrationCase(
        "seq.circular_null/planted:bigram",
        _F,
        "planted:bigram",
        _D + "detect_sequential_dependence",
        True,
        {"stay": 0.9},
        {"null": "circular"},
    ),
]
