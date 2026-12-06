"""SYNTHETIC communication fixtures: a planted signaling convention and two matched nulls.

Each world has ``n_agents`` agents and ``n_episodes`` sender->receiver episodes. In an episode a
sender perceives a hidden local context ``c`` (e.g. where food is); the receiver's own view ``o``
equals ``c`` only with probability ``q_own`` (else uniform). Context events record what each
agent could perceive (analyst-side features), so analyses can condition on the receiver's view.

Variants (identical marginals: same agents, episodes, symbols, contexts, action rates):

* ``planted``: sender emits ``mapping_w[c]`` with probability ``fidelity`` (else a random symbol);
  the mapping is an arbitrary per-world convention. The receiver decodes the symbol and acts on
  the decoded context with probability ``p_use``, on its own view with ``p_own``, else randomly.
* ``null:random``: symbols are uniform and independent of context; receivers act on own view.
* ``null:correlated``: symbols follow the context exactly as in ``planted`` but receivers ignore
  them and act on their own view, which correlates with the context. Symbol and response are
  marginally associated, but the symbol adds nothing beyond the receiver's own observation.

Background ``action`` and ``move`` events from every agent make response latency non-trivial.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events, rng_for
from mocks.analytics_fixtures.calibration import CalibrationCase

VARIANTS = ("planted", "null:random", "null:correlated")
DEFAULTS = dict(
    n_agents=12,
    n_episodes=300,
    n_context=4,
    n_symbols=6,
    fidelity=0.8,
    q_own=0.35,
    p_use=0.6,
    p_own=0.2,
    background_rate=0.02,
    max_lag=3,
    grid=24,
)


_KIND_CODE = {"none": 0, "removal": 1, "shuffle": 2, "substitution": 3, "delay": 4}


@dataclass(frozen=True)
class CommIntervention:
    """Channel manipulation applied by the synthetic runner (stand-in for the simulation)."""

    kind: str = "none"  # none | removal | shuffle | substitution | delay
    delay: int = 0


def _world(variant: str, rng: np.random.Generator, w: int, p: dict, iv: CommIntervention):
    na, ne, K, V = p["n_agents"], p["n_episodes"], p["n_context"], p["n_symbols"]
    ids = np.arange(na, dtype=np.int64) + 1000 * w
    mapping = rng.permutation(V)[:K]
    decode = np.full(V, -1)
    decode[mapping] = np.arange(K)
    ticks = np.sort(rng.choice(np.arange(5, 5 + ne * 6), ne, replace=False))
    send = rng.integers(0, na, ne)
    recv = (send + rng.integers(1, na, ne)) % na
    c = rng.integers(0, K, ne)
    o = np.where(rng.random(ne) < p["q_own"], c, rng.integers(0, K, ne))
    if variant == "null:random":
        s = rng.integers(0, V, ne)
    else:
        s = np.where(rng.random(ne) < p["fidelity"], mapping[c], rng.integers(0, V, ne))
    delivered = s.copy()
    deliver_tick = ticks.copy()
    if iv.kind == "shuffle":
        delivered = rng.permutation(s)
    elif iv.kind == "substitution":
        delivered = rng.integers(0, V, ne)
    elif iv.kind == "delay":
        deliver_tick = ticks + iv.delay
    has_msg = np.full(ne, iv.kind != "removal")
    u = rng.random(ne)
    rand_a = rng.integers(0, K, ne)
    if variant == "planted":
        dec = decode[delivered]
        use_ok = has_msg & (dec >= 0)
        if iv.kind == "delay":
            use_ok &= iv.delay <= 1
        a = np.where(
            (u < p["p_use"]) & use_ok,
            dec,
            np.where(u < p["p_use"] + p["p_own"], o, rand_a),
        )
        a = np.where((u < p["p_use"]) & ~use_ok, o, a)
    else:
        a = np.where(u < p["p_use"] + p["p_own"], o, rand_a)
    lag = rng.integers(1, p["max_lag"] + 1, ne)
    pos = rng.integers(0, p["grid"], (na, 2)).astype(np.float32)
    frames = [
        make_events(
            w,
            ticks,
            "context",
            ids[send],
            None,
            pos[send, 0],
            pos[send, 1],
            {"name": "local", "value": c},
        ),
        make_events(
            w,
            ticks,
            "context",
            ids[recv],
            None,
            pos[recv, 0],
            pos[recv, 1],
            {"name": "local", "value": o},
        ),
        make_events(w, ticks, "emit", ids[send], None, pos[send, 0], pos[send, 1], {"symbol": s}),
        make_events(
            w,
            deliver_tick + lag,
            "action",
            ids[recv],
            None,
            pos[recv, 0],
            pos[recv, 1],
            {"action": a.astype(str)},
        ),
    ]
    if has_msg.any():
        m = has_msg
        frames.append(
            make_events(
                w,
                deliver_tick[m],
                "receive",
                ids[recv[m]],
                ids[send[m]],
                pos[recv[m], 0],
                pos[recv[m], 1],
                {"symbol": delivered[m]},
            )
        )
    t_end = int(ticks.max()) + p["max_lag"] + 2 + iv.delay
    nb = rng.binomial(na * t_end, p["background_rate"])
    bt = rng.integers(0, t_end, nb)
    ba = rng.integers(0, na, nb)
    frames.append(
        make_events(
            w,
            bt,
            "action",
            ids[ba],
            None,
            pos[ba, 0],
            pos[ba, 1],
            {"action": rng.integers(0, K, nb).astype(str)},
        )
    )
    mt = np.repeat(np.arange(0, t_end, 10), na)
    ma = np.tile(np.arange(na), mt.size // na)
    frames.append(make_events(w, mt, "move", ids[ma], None, pos[ma, 0], pos[ma, 1]))
    truth = {
        "mapping": mapping.tolist(),
        "receiver_success": float(np.mean(a == c)),
        "n_messages": int(ne),
    }
    return frames, truth


def generate(
    variant: str,
    seed: int,
    n_worlds: int = 4,
    intervention: CommIntervention | None = None,
    **params,
) -> FixtureBundle:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    p = {**DEFAULTS, **params}
    iv = intervention or CommIntervention()
    frames, truths = [], {}
    for w in range(n_worlds):
        f, t = _world(variant, rng_for(seed, w, _KIND_CODE[iv.kind], iv.delay), w, p, iv)
        frames += f
        truths[w] = t
    truth = {
        "variant": variant,
        "symbols_carry_context": variant in ("planted", "null:correlated"),
        "receivers_use_symbols": variant == "planted",
        "intervention": iv.kind,
        "worlds": truths,
    }
    return FixtureBundle(
        name="communication",
        variant=variant,
        seed=seed,
        params={**p, "n_worlds": n_worlds, "intervention": iv.kind, "delay": iv.delay},
        truth=truth,
        events=concat_events(frames),
    )


class SyntheticCommExecutor:
    """Executes communication interventions by regenerating SYNTHETIC worlds.

    A stand-in for the simulation/learning side, for tests and docs only (implements
    ``emergence.interventions.InterventionExecutor``). Each run is one independent SYNTHETIC
    world; the outcome is the receivers' success rate (action == hidden context).
    """

    KIND = {
        "channel_removal": "removal",
        "symbol_shuffle": "shuffle",
        "symbol_substitution": "substitution",
        "delayed_delivery": "delay",
        "randomized_control": "none",
    }

    def __init__(self, variant: str = "planted", **params):
        self.variant = variant
        self.params = params

    def run(self, spec, arm: str) -> list[float]:
        kind = spec.kind if arm == "treatment" else spec.control
        iv_kind = self.KIND[str(kind)]
        delay = int(spec.params.get("delay_ticks", 0)) if iv_kind == "delay" else 0
        offset = 0 if arm == "treatment" else 100_000
        out = []
        for r in range(spec.n_runs_per_arm):
            b = generate(
                self.variant,
                seed=spec.seed + offset + r,
                n_worlds=1,
                intervention=CommIntervention(iv_kind, delay),
                **self.params,
            )
            out.append(float(b.truth["worlds"][0]["receiver_success"]))
        return out


def receiver_success_table(bundle: FixtureBundle) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "world_id": list(bundle.truth["worlds"]),
            "receiver_success": [t["receiver_success"] for t in bundle.truth["worlds"].values()],
        }
    )


_D = "emergence.communication:"
_F = "mocks.analytics_fixtures.communication:generate"
CALIBRATION_CASES = [
    CalibrationCase(
        "comm.association/planted", _F, "planted", _D + "detect_symbol_context_association", True
    ),
    CalibrationCase(
        "comm.association/null:random",
        _F,
        "null:random",
        _D + "detect_symbol_context_association",
        False,
    ),
    CalibrationCase(
        "comm.association/null:correlated(true positive)",
        _F,
        "null:correlated",
        _D + "detect_symbol_context_association",
        True,
    ),
    CalibrationCase(
        "comm.beyond_own_obs/planted",
        _F,
        "planted",
        _D + "detect_information_beyond_own_observation",
        True,
    ),
    CalibrationCase(
        "comm.beyond_own_obs/null:random",
        _F,
        "null:random",
        _D + "detect_information_beyond_own_observation",
        False,
    ),
    CalibrationCase(
        "comm.beyond_own_obs/null:correlated",
        _F,
        "null:correlated",
        _D + "detect_information_beyond_own_observation",
        False,
    ),
    CalibrationCase(
        "comm.candidate_protocol/planted",
        _F,
        "planted",
        _D + "detect_candidate_signaling_protocol",
        True,
    ),
    CalibrationCase(
        "comm.candidate_protocol/null:random",
        _F,
        "null:random",
        _D + "detect_candidate_signaling_protocol",
        False,
    ),
    CalibrationCase(
        "comm.candidate_protocol/null:correlated",
        _F,
        "null:correlated",
        _D + "detect_candidate_signaling_protocol",
        False,
    ),
]
