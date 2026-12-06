"""SYNTHETIC assembly fixtures: recurring designs vs junk assemblies, with and without a yield
effect.

Each world has ``n_agents`` builders and three kinds of assemblies (parts are fresh ids, typed
from ``TYPE_FREQ``; edges are attached one per tick in a random order, so instances of one design
differ in part ids and construction order):

* design instances: ``n_designs`` designs per world drawn from a pool shared by all worlds
  (random connected graphs of 4-6 parts, sometimes with a cycle), ``n_instances`` copies each;
* junk: ``n_junk`` random connected graphs whose part counts are drawn from the world's design
  sizes (so every size stratum has both designs and junk);
* ``n_pairs`` two-part assemblies (these recur by chance and must not count).

About ``p_detach`` of assemblies lose an edge later (finite lifetime). Every assembly is used
1 + Poisson(``mean_uses``) times; yield ~ Normal(1, ``yield_sd``) plus ``effect`` for the first
``n_functional`` designs of the world.

Variants:

* ``planted``: recurring designs, functional designs raise yield.
* ``null:recurring_nonfunctional``: same recurring designs, no yield effect.
* ``null:junk``: every design instance replaced by a random graph with the same number of parts
  and edges and iid types from ``TYPE_FREQ``; no yield effect.

``truth[world]`` lists the designs (edge lists with types), their assembly ids and which are
functional.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mocks.analytics_fixtures.base import FixtureBundle, concat_events, make_events, rng_for
from mocks.analytics_fixtures.calibration import CalibrationCase

VARIANTS = ("planted", "null:junk", "null:recurring_nonfunctional")
TYPES = np.array(["A", "B", "C", "D", "E", "F"])
TYPE_FREQ = np.array([0.3, 0.25, 0.15, 0.12, 0.1, 0.08])


def random_graph(rng: np.random.Generator, n_parts: int, n_edges: int | None = None):
    """Random connected graph: random tree plus extra edges. Returns (edges, n_edges)."""
    edges = [(i, int(rng.integers(0, i))) for i in range(1, n_parts)]
    if n_edges is None:
        n_edges = n_parts - 1 + int(rng.random() < 0.5 and n_parts >= 3)
    have = {tuple(sorted(e)) for e in edges}
    while len(edges) < n_edges:
        a, b = (int(x) for x in rng.choice(n_parts, 2, replace=False))
        if (min(a, b), max(a, b)) not in have:
            have.add((min(a, b), max(a, b)))
            edges.append((a, b))
    return edges


def _types(rng: np.random.Generator, n: int) -> np.ndarray:
    return TYPES[rng.choice(TYPES.size, n, p=TYPE_FREQ)]


def _design_pool(seed: int, n_pool: int):
    rng = rng_for(seed, 99_991)
    pool = []
    for _ in range(n_pool):
        n = int(rng.integers(4, 7))
        pool.append({"edges": random_graph(rng, n), "types": _types(rng, n)})
    return pool


def _world(w: int, seed: int, variant: str, p: dict[str, Any]):
    rng = rng_for(seed, w)
    pool = _design_pool(seed, p["n_pool"])
    chosen = rng.choice(len(pool), p["n_designs"], replace=False)
    specs = []  # (edges, types, design index or -1)
    for j, k in enumerate(chosen):
        d = pool[k]
        for _ in range(p["n_instances"]):
            if variant == "null:junk":
                n = len(d["types"])
                specs.append((random_graph(rng, n, len(d["edges"])), _types(rng, n), -1))
            else:
                specs.append((d["edges"], d["types"], j))
    sizes = [len(pool[k]["types"]) for k in chosen]
    for _ in range(p["n_junk"]):
        n = int(rng.choice(sizes))
        specs.append((random_graph(rng, n), _types(rng, n), -1))
    for _ in range(p["n_pairs"]):
        specs.append(([(0, 1)], _types(rng, 2), -1))
    order = rng.permutation(len(specs))
    effect = p["effect"] if variant == "planted" else 0.0
    att: dict[str, list] = {k: [] for k in ("tick", "agent", "asm", "a", "b", "ta", "tb")}
    det: dict[str, list] = {k: [] for k in ("tick", "agent", "asm", "a", "b", "ta", "tb")}
    use: dict[str, list] = {k: [] for k in ("tick", "agent", "asm", "y")}
    next_part = 1
    truth_designs: dict[int, dict[str, Any]] = {}
    for asm_id, s in enumerate(order.tolist(), start=1):
        edges, types, dj = specs[s]
        n = len(types)
        relabel = rng.permutation(n)
        pid = next_part + relabel
        next_part += n
        start = int(rng.integers(0, p["n_ticks"] // 2))
        builder = int(rng.integers(0, p["n_agents"]))
        e_order = rng.permutation(len(edges))
        for t, ei in enumerate(e_order.tolist()):
            a, b = edges[ei]
            att["tick"].append(start + t)
            att["agent"].append(builder)
            att["asm"].append(asm_id)
            att["a"].append(int(pid[a]))
            att["b"].append(int(pid[b]))
            att["ta"].append(types[a])
            att["tb"].append(types[b])
        built = start + len(edges) - 1
        end = p["n_ticks"] - 1
        if rng.random() < p["p_detach"]:
            end = built + int(rng.integers(20, 100))
            a, b = edges[int(rng.integers(0, len(edges)))]
            det["tick"].append(end)
            det["agent"].append(int(rng.integers(0, p["n_agents"])))
            det["asm"].append(asm_id)
            det["a"].append(int(pid[a]))
            det["b"].append(int(pid[b]))
            det["ta"].append(types[a])
            det["tb"].append(types[b])
        k_use = 1 + int(rng.poisson(p["mean_uses"]))
        functional = dj >= 0 and dj < p["n_functional"]
        y = rng.normal(1.0, p["yield_sd"], k_use) + (effect if functional else 0.0)
        use["tick"] += rng.integers(built + 1, max(end, built + 2), k_use).tolist()
        use["agent"] += rng.integers(0, p["n_agents"], k_use).tolist()
        use["asm"] += [asm_id] * k_use
        use["y"] += np.round(y, 4).tolist()
        if dj >= 0:
            td = truth_designs.setdefault(
                dj,
                {
                    "edges": [(int(a), int(b)) for a, b in edges],
                    "types": [str(t) for t in types],
                    "functional": bool(functional and effect > 0),
                    "assembly_ids": [],
                },
            )
            td["assembly_ids"].append(asm_id)
    frames = []
    for name, d in (("attach", att), ("detach", det)):
        if d["tick"]:
            pos = rng.random((len(d["tick"]), 2)) * 64
            frames.append(
                make_events(
                    w,
                    d["tick"],
                    name,
                    d["agent"],
                    row=pos[:, 0],
                    col=pos[:, 1],
                    payload={
                        "assembly_id": np.asarray(d["asm"]),
                        "part_a": np.asarray(d["a"]),
                        "part_b": np.asarray(d["b"]),
                        "type_a": np.asarray(d["ta"]),
                        "type_b": np.asarray(d["tb"]),
                    },
                )
            )
    frames.append(
        make_events(
            w,
            use["tick"],
            "use",
            use["agent"],
            payload={"assembly_id": np.asarray(use["asm"]), "yield": np.asarray(use["y"])},
        )
    )
    return concat_events(frames), {"designs": truth_designs, "n_assemblies": len(specs)}


def generate(
    variant: str,
    seed: int,
    n_worlds: int = 4,
    *,
    n_agents: int = 20,
    n_ticks: int = 400,
    n_pool: int = 5,
    n_designs: int = 3,
    n_instances: int = 6,
    n_junk: int = 18,
    n_pairs: int = 4,
    n_functional: int = 2,
    effect: float = 0.5,
    yield_sd: float = 0.5,
    mean_uses: float = 2.0,
    p_detach: float = 0.3,
) -> FixtureBundle:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    params = {
        "n_worlds": n_worlds,
        "n_agents": n_agents,
        "n_ticks": n_ticks,
        "n_pool": n_pool,
        "n_designs": n_designs,
        "n_instances": n_instances,
        "n_junk": n_junk,
        "n_pairs": n_pairs,
        "n_functional": n_functional,
        "effect": effect,
        "yield_sd": yield_sd,
        "mean_uses": mean_uses,
        "p_detach": p_detach,
    }
    frames, truth = [], {}
    for w in range(n_worlds):
        ev, t = _world(w, seed, variant, params)
        frames.append(ev)
        truth[w] = t
    return FixtureBundle("technology", variant, seed, params, truth, concat_events(frames))


_FIX = "mocks.analytics_fixtures.technology:generate"
_REC = "emergence.technology:detect_recurring_designs"
_FUN = "emergence.technology:detect_functional_association"
CALIBRATION_CASES = [
    CalibrationCase("recurring_designs/planted", _FIX, "planted", _REC, True),
    CalibrationCase("recurring_designs/null:junk", _FIX, "null:junk", _REC, False),
    CalibrationCase(
        "recurring_designs/recurring_nonfunctional",
        _FIX,
        "null:recurring_nonfunctional",
        _REC,
        True,
    ),
    CalibrationCase("functional/planted", _FIX, "planted", _FUN, True),
    CalibrationCase("functional/null:junk", _FIX, "null:junk", _FUN, False),
    CalibrationCase(
        "functional/null:recurring_nonfunctional",
        _FIX,
        "null:recurring_nonfunctional",
        _FUN,
        False,
    ),
]
