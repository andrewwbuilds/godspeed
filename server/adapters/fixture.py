"""Deterministic NumPy fixture world and labeled baseline policies (SYNTHETIC, mock=true).

This is NOT the GODSEED simulation (Engineer 1 owns that) and not Engineer 2's JAX mock env.
It is a tiny vectorised gridworld whose only purpose is to exercise orchestration, streaming,
storage, checkpointing and branching end to end with deterministic, seeded behaviour. Every
session that uses it is flagged ``mock=true`` and ``data_label=SYNTHETIC``.

Physics (primitive only): energy and hydration decay; eating food restores energy; standing
next to water restores hydration; death at zero energy, zero hydration or maximum age;
reproduction above an energy threshold into a free slot. Symbols can be emitted at an energy
cost and carry no built-in meaning.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from server.adapters.base import (
    AppliedIntervention,
    BirthBatch,
    EventBatch,
    InterventionSpec,
    ParamSpec,
    PolicyInfo,
    RenderState,
    SimCapabilities,
    StatePart,
    TickResult,
    hash_files,
)

FIXTURE_SIM_VERSION = "fixture-0.1.0"
OBS_FORMAT = "fixture-0"

WATER, SAND, GRASS, FOREST, ROCK = 0, 1, 2, 3, 4
TERRAIN_LEGEND = {WATER: "water", SAND: "sand", GRASS: "grass", FOREST: "forest", ROCK: "rock"}
FOOD_CAPACITY = np.array([0.0, 0.0, 1.0, 2.0, 0.0], np.float32)
FOOD_REGROWTH = np.array([0.0, 0.0, 0.004, 0.006, 0.0], np.float32)
PASSABLE = np.array([False, True, True, True, False])
FOOD_RENDER_MAX = 2.0

NOOP, MOVE, CONSUME = 0, 1, 2
SILENT = 16
DELTAS = np.array(
    [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (0, 0)], np.int32
)
VISUAL_FIELDS = (
    "energy", "hydration", "health", "lineage_id", "age", "last_action", "last_symbol",
)
EVENT_TYPES = ("consume", "emit", "death", "birth", "intervention_applied")


@dataclasses.dataclass(frozen=True)
class FixtureParams:
    height: int = 64
    width: int = 64
    population: int = 64
    capacity: int = 0  # 0 -> 2 * population
    base_cost: float = 0.006
    move_cost: float = 0.004
    emit_cost: float = 0.002
    hydration_cost: float = 0.004
    hydration_gain: float = 0.08
    bite: float = 0.25
    max_age: int = 2000
    repro_energy: float = 0.85
    repro_age: int = 50
    repro_prob: float = 0.02


def _value_noise(rng: np.random.Generator, h: int, w: int, cell: int) -> np.ndarray:
    gh, gw = h // cell + 2, w // cell + 2
    grid = rng.random((gh, gw), dtype=np.float32)
    ys = np.arange(h, dtype=np.float32) / cell
    xs = np.arange(w, dtype=np.float32) / cell
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = grid[y0][:, x0]
    b = grid[y0][:, x0 + 1]
    c = grid[y0 + 1][:, x0]
    d = grid[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def generate_terrain(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    base = max(4, min(h, w) // 6)
    n = 0.65 * _value_noise(rng, h, w, base) + 0.35 * _value_noise(rng, h, w, max(2, base // 3))
    n = (n - n.min()) / max(float(n.max() - n.min()), 1e-6)
    terrain = np.full((h, w), ROCK, np.uint8)
    terrain[n < 0.82] = FOREST
    terrain[n < 0.62] = GRASS
    terrain[n < 0.30] = SAND
    terrain[n < 0.24] = WATER
    return terrain


def _water_adjacent(terrain: np.ndarray) -> np.ndarray:
    water = terrain == WATER
    out = water.copy()
    padded = np.pad(water, 1)
    h, w = water.shape
    for dr, dc in DELTAS[:8]:
        out |= padded[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
    return out


def fixture_capabilities() -> SimCapabilities:
    region_note = "Region is (row0, col0, row1, col1), half-open; omitted = whole world."
    return SimCapabilities(
        adapter="fixture",
        sim_version=FIXTURE_SIM_VERSION,
        mock=True,
        data_label="SYNTHETIC",
        observation_format=OBS_FORMAT,
        interventions=(
            InterventionSpec(
                "set_terrain",
                f"Change terrain type in a region. {region_note}",
                region="required",
                parameters={
                    "terrain": ParamSpec(
                        "enum", "Terrain type", choices=tuple(TERRAIN_LEGEND.values())
                    )
                },
            ),
            InterventionSpec(
                "add_resource",
                f"Add food to every cell of a region (capped at 5 per cell). {region_note}",
                parameters={
                    "amount": ParamSpec("number", "Food added per cell", minimum=0.0, maximum=5.0)
                },
            ),
            InterventionSpec(
                "remove_resource",
                f"Remove a fraction of the food in a region. {region_note}",
                parameters={
                    "fraction": ParamSpec("number", "Fraction removed", minimum=0.0, maximum=1.0)
                },
            ),
            InterventionSpec(
                "set_regrowth_rate",
                f"Scale food regrowth (environmental fertility) in a region. {region_note}",
                parameters={
                    "multiplier": ParamSpec(
                        "number", "Regrowth multiplier", minimum=0.0, maximum=10.0
                    )
                },
            ),
        ),
        terrain_legend=TERRAIN_LEGEND,
        resource_channels=("food",),
        agent_visual_fields=VISUAL_FIELDS,
        event_types=EVENT_TYPES,
        notes="Deterministic NumPy fixture world for orchestration tests. SYNTHETIC; not a "
        "simulation result.",
    )


class FixtureSimulation:
    """Seeded, vectorised fixture world implementing ``SimulationAdapter``."""

    def __init__(self, params: FixtureParams):
        if params.height < 8 or params.width < 8:
            raise ValueError("fixture world must be at least 8x8")
        self.p = params
        self.capacity = params.capacity or 2 * params.population
        self._caps = fixture_capabilities()
        self._tick = 0
        self.rng = np.random.default_rng(0)

    def capabilities(self) -> SimCapabilities:
        return self._caps

    @property
    def tick(self) -> int:
        return self._tick

    def reset(self, seed: int) -> TickResult:
        p, c = self.p, self.capacity
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
        self.terrain = generate_terrain(self.rng, p.height, p.width)
        self.food = FOOD_CAPACITY[self.terrain] * self.rng.random(self.terrain.shape).astype(
            np.float32
        )
        self.regrowth_mult = np.ones(self.terrain.shape, np.float32)
        self._refresh_terrain()
        self.alive = np.zeros(c, bool)
        self.ids = np.full(c, -1, np.int64)
        self.pos = np.zeros((c, 2), np.int32)
        self.energy = np.zeros(c, np.float32)
        self.hydration = np.zeros(c, np.float32)
        self.health = np.zeros(c, np.float32)
        self.age = np.zeros(c, np.int32)
        self.parent = np.full(c, -1, np.int64)
        self.lineage = np.full(c, -1, np.int64)
        self.last_action = np.zeros(c, np.int8)
        self.last_symbol = np.full(c, SILENT, np.int8)
        n = min(p.population, c)
        cells = np.flatnonzero(PASSABLE[self.terrain].ravel())
        chosen = self.rng.choice(cells, size=n, replace=len(cells) < n)
        self.alive[:n] = True
        self.ids[:n] = np.arange(n)
        self.pos[:n, 0], self.pos[:n, 1] = np.divmod(chosen, p.width)
        self.energy[:n] = self.rng.uniform(0.5, 1.0, n)
        self.hydration[:n] = self.rng.uniform(0.6, 1.0, n)
        self.health[:n] = 1.0
        self.age[:n] = self.rng.integers(0, p.max_age // 4, n)
        self.lineage[:n] = self.ids[:n]
        self.next_id = n
        self._tick = 0
        births = BirthBatch(
            tick=np.zeros(n, np.int64),
            parent_id=np.full(n, -1, np.int64),
            offspring_id=self.ids[:n].copy(),
            parent_genome_id=np.full(n, -1, np.int64),
            offspring_slot=np.arange(n, dtype=np.int32),
        )
        return TickResult(0, EventBatch.empty(), births)

    def _refresh_terrain(self) -> None:
        self.cap = FOOD_CAPACITY[self.terrain]
        self.rate = FOOD_REGROWTH[self.terrain]
        self.passable = PASSABLE[self.terrain]
        self.water_adj = _water_adjacent(self.terrain)

    def observe(self) -> dict[str, np.ndarray]:
        slots = np.flatnonzero(self.alive)
        r, c = self.pos[slots, 0], self.pos[slots, 1]
        h, w = self.terrain.shape
        nr = np.clip(r[:, None] + DELTAS[None, :, 0], 0, h - 1)
        nc = np.clip(c[:, None] + DELTAS[None, :, 1], 0, w - 1)
        return {
            "format": OBS_FORMAT,
            "slots": slots,
            "agent_ids": self.ids[slots],
            "energy": self.energy[slots],
            "hydration": self.hydration[slots],
            "food": self.food[nr, nc],  # [N, 9] in direction order, index 8 = own cell
            "passable": self.passable[nr, nc],
            "water": self.terrain[nr, nc] == WATER,
        }

    def step(self, actions: Mapping[str, np.ndarray]) -> TickResult:
        p = self.p
        h, w = self.terrain.shape
        tick = self._tick + 1
        slots = np.asarray(actions["slots"], np.int64)
        keep = self.alive[slots]
        slots = slots[keep]
        atype = np.asarray(actions["action_type"])[keep].astype(np.int8)
        direc = np.asarray(actions["direction"])[keep].astype(np.int32)
        symbol = np.asarray(actions["symbol"])[keep].astype(np.int8)
        direc = np.where((direc < 0) | (direc > 8), 8, direc)
        symbol = np.where((symbol < 0) | (symbol > SILENT), SILENT, symbol)
        batches: list[EventBatch] = []

        moving = atype == MOVE
        tr = np.clip(self.pos[slots, 0] + DELTAS[direc, 0], 0, h - 1)
        tc = np.clip(self.pos[slots, 1] + DELTAS[direc, 1], 0, w - 1)
        ok = moving & self.passable[tr, tc]
        self.pos[slots[ok], 0] = tr[ok]
        self.pos[slots[ok], 1] = tc[ok]

        eat = atype == CONSUME
        if eat.any():
            es = slots[eat]
            cell = self.pos[es, 0].astype(np.int64) * w + self.pos[es, 1]
            prio = self.rng.permutation(len(es))
            order = np.lexsort((prio, cell))
            es, cell = es[order], cell[order]
            starts = np.r_[True, cell[1:] != cell[:-1]]
            group_start = np.maximum.accumulate(np.where(starts, np.arange(len(cell)), 0))
            k = np.arange(len(cell)) - group_start
            avail = self.food.ravel()[cell]
            got = np.clip(avail - k * p.bite, 0.0, p.bite).astype(np.float32)
            np.subtract.at(self.food.ravel(), cell, got)
            np.maximum(self.food, 0.0, out=self.food)
            self.energy[es] = np.minimum(1.0, self.energy[es] + got)
            fed = got > 0
            if fed.any():
                batches.append(EventBatch.build(
                    tick, "consume", agent_id=self.ids[es[fed]],
                    row=self.pos[es[fed], 0], col=self.pos[es[fed], 1],
                    payload=[{"amount": round(float(a), 4), "resource": "food"}
                             for a in got[fed]],
                ))

        emit = symbol != SILENT
        if emit.any():
            em = slots[emit]
            batches.append(EventBatch.build(
                tick, "emit", agent_id=self.ids[em], row=self.pos[em, 0], col=self.pos[em, 1],
                payload=[{"symbol": int(s)} for s in symbol[emit]],
            ))

        cost = np.full(len(slots), p.base_cost, np.float32)
        cost += ok * np.float32(p.move_cost) + emit * np.float32(p.emit_cost)
        self.energy[slots] -= cost
        self.last_action[slots] = atype
        self.last_symbol[slots] = symbol
        live = np.flatnonzero(self.alive)
        self.age[live] += 1
        wet = self.water_adj[self.pos[live, 0], self.pos[live, 1]]
        self.hydration[live] = np.clip(
            self.hydration[live] - p.hydration_cost + wet * np.float32(p.hydration_gain), 0, 1
        )
        starving = (self.energy[live] <= 0) | (self.hydration[live] <= 0)
        self.health[live] = np.clip(self.health[live] - starving * np.float32(0.2), 0, 1)

        dead = (self.energy[live] <= 0) | (self.hydration[live] <= 0) | (
            self.age[live] >= p.max_age
        )
        if dead.any():
            ds = live[dead]
            cause = np.where(
                self.energy[ds] <= 0, "energy",
                np.where(self.hydration[ds] <= 0, "hydration", "age"),
            )
            batches.append(EventBatch.build(
                tick, "death", agent_id=self.ids[ds], row=self.pos[ds, 0], col=self.pos[ds, 1],
                payload=[{"cause": str(x), "age": int(a)} for x, a in zip(cause, self.age[ds],
                                                                          strict=True)],
            ))
            self.alive[ds] = False
            self.ids[ds] = -1

        births = BirthBatch.empty()
        live = np.flatnonzero(self.alive)
        fertile = live[(self.energy[live] >= p.repro_energy) & (self.age[live] >= p.repro_age)]
        if len(fertile):
            fertile = fertile[self.rng.random(len(fertile)) < p.repro_prob]
            free = np.flatnonzero(~self.alive)
            m = min(len(fertile), len(free))
            if m:
                par, kid = fertile[:m], free[:m]
                new_ids = np.arange(self.next_id, self.next_id + m, dtype=np.int64)
                self.next_id += m
                self.alive[kid] = True
                self.ids[kid] = new_ids
                self.pos[kid] = self.pos[par]
                self.energy[par] -= 0.45
                self.energy[kid] = 0.4
                self.hydration[kid] = self.hydration[par]
                self.health[kid] = 1.0
                self.age[kid] = 0
                self.parent[kid] = self.ids[par]
                self.lineage[kid] = self.lineage[par]
                self.last_action[kid] = NOOP
                self.last_symbol[kid] = SILENT
                births = BirthBatch(
                    tick=np.full(m, tick, np.int64),
                    parent_id=self.ids[par].copy(),
                    offspring_id=new_ids,
                    parent_genome_id=np.full(m, -1, np.int64),
                    offspring_slot=kid.astype(np.int32),
                )

        grow = self.cap > 0
        self.food[grow] = np.minimum(
            self.cap[grow],
            np.maximum(self.food[grow], self.food[grow] + self.rate[grow] *
                       self.regrowth_mult[grow]),
        )
        self._tick = tick
        return TickResult(tick, EventBatch.concat(batches), births)

    def render_state(self) -> RenderState:
        live = np.flatnonzero(self.alive)
        order = np.argsort(self.ids[live], kind="stable")
        s = live[order]
        visual = np.stack(
            [self.energy[s], self.hydration[s], self.health[s], self.lineage[s].astype(np.float32),
             self.age[s].astype(np.float32), self.last_action[s].astype(np.float32),
             self.last_symbol[s].astype(np.float32)], axis=1,
        ).astype(np.float32)
        food = np.clip(self.food / FOOD_RENDER_MAX * 255.0, 0, 255).astype(np.uint8)
        return RenderState(
            tick=self._tick,
            terrain=self.terrain.copy(),
            resources=food[None],
            agent_ids=self.ids[s].copy(),
            agent_pos=self.pos[s].astype(np.float32),
            agent_visual=visual,
            objects=np.zeros((0, 0), np.float32),
            resource_scale=np.array([FOOD_RENDER_MAX / 255.0], np.float32),
        )

    def agent_info(self, agent_id: int) -> dict[str, Any] | None:
        hit = np.flatnonzero(self.alive & (self.ids == agent_id))
        if not len(hit):
            return None
        s = int(hit[0])
        return {
            "agent_id": int(agent_id),
            "alive": True,
            "position": [int(self.pos[s, 0]), int(self.pos[s, 1])],
            "energy": float(self.energy[s]),
            "hydration": float(self.hydration[s]),
            "health": float(self.health[s]),
            "age": int(self.age[s]),
            "parent_id": int(self.parent[s]) if self.parent[s] >= 0 else None,
            "lineage_id": int(self.lineage[s]),
            "inventory": {},
            "last_action": int(self.last_action[s]),
            "last_symbol": int(self.last_symbol[s]) if self.last_symbol[s] != SILENT else None,
        }

    def apply_intervention(
        self, intervention_type: str, region: tuple[int, int, int, int] | None,
        parameters: Mapping[str, Any],
    ) -> AppliedIntervention:
        h, w = self.terrain.shape
        r0, c0, r1, c1 = region if region is not None else (0, 0, h, w)
        sl = (slice(r0, r1), slice(c0, c1))
        cells = (r1 - r0) * (c1 - c0)
        if intervention_type == "set_terrain":
            code = {v: k for k, v in TERRAIN_LEGEND.items()}[parameters["terrain"]]
            self.terrain[sl] = code
            self._refresh_terrain()
            np.minimum(self.food, np.maximum(self.cap, 0), out=self.food)
            summary = {"cells": cells, "terrain": parameters["terrain"]}
        elif intervention_type == "add_resource":
            amount = float(parameters["amount"])
            self.food[sl] = np.minimum(self.food[sl] + amount, 5.0)
            summary = {"cells": cells, "amount": amount}
        elif intervention_type == "remove_resource":
            frac = float(parameters["fraction"])
            removed = float(self.food[sl].sum() * frac)
            self.food[sl] *= 1.0 - frac
            summary = {"cells": cells, "removed": round(removed, 4)}
        elif intervention_type == "set_regrowth_rate":
            mult = float(parameters["multiplier"])
            self.regrowth_mult[sl] = mult
            summary = {"cells": cells, "multiplier": mult}
        else:
            raise ValueError(f"unsupported intervention {intervention_type!r}")
        return AppliedIntervention(summary=summary)

    _ARRAYS = (
        "terrain", "food", "regrowth_mult", "alive", "ids", "pos", "energy", "hydration",
        "health", "age", "parent", "lineage", "last_action", "last_symbol",
    )

    def save_state(self, directory: Path) -> StatePart:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "state.npz", **{k: getattr(self, k) for k in self._ARRAYS})
        rng_state = self.rng.bit_generator.state
        meta = {
            "tick": self._tick, "next_id": int(self.next_id), "params": dataclasses.asdict(self.p),
            "capacity": self.capacity, "rng": rng_state,
        }
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True))
        return StatePart(
            owner="simulation", version=FIXTURE_SIM_VERSION, files=hash_files(directory),
            rng={"bit_generator": rng_state["bit_generator"]},
        )

    def load_state(self, directory: Path, part: StatePart) -> None:
        meta = json.loads((directory / "meta.json").read_text())
        if meta["params"] != dataclasses.asdict(self.p) or meta["capacity"] != self.capacity:
            raise ValueError("checkpoint was made with different fixture parameters")
        with np.load(directory / "state.npz") as data:
            for k in self._ARRAYS:
                setattr(self, k, data[k].copy())
        self._refresh_terrain()
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = meta["rng"]
        self._tick = int(meta["tick"])
        self.next_id = int(meta["next_id"])


class _FixturePolicyBase:
    kind = "baseline_random"
    notes = ""

    def __init__(self, policy_id: str):
        self.policy_id = policy_id
        self.rng = np.random.default_rng(0)

    def info(self) -> PolicyInfo:
        return PolicyInfo(
            policy_id=self.policy_id, kind=self.kind, version=FIXTURE_SIM_VERSION,
            observation_format=OBS_FORMAT, supports_learning=False, is_baseline=True,
            notes=self.notes,
        )

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0xB0B]))

    def set_learning(self, enabled: bool) -> None:
        if enabled:
            raise ValueError("baseline policies are fixed; continued learning is unsupported")

    def save_state(self, directory: Path) -> StatePart:
        directory.mkdir(parents=True, exist_ok=True)
        state = self.rng.bit_generator.state
        (directory / "policy.json").write_text(
            json.dumps({"policy_id": self.policy_id, "kind": self.kind, "rng": state})
        )
        return StatePart(owner="policy", version=FIXTURE_SIM_VERSION,
                         files=hash_files(directory), rng={"bit_generator": state["bit_generator"]})

    def load_state(self, directory: Path, part: StatePart) -> None:
        meta = json.loads((directory / "policy.json").read_text())
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = meta["rng"]


class FixtureRandomPolicy(_FixturePolicyBase):
    """BASELINE: uniformly random actions. No learning, no strategy."""

    kind = "baseline_random"
    notes = "Labeled baseline: random actions."

    def act(self, obs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        n = len(obs["slots"])
        atype = self.rng.choice(np.array([NOOP, MOVE, CONSUME], np.int8), size=n, p=[0.1, 0.6, 0.3])
        direction = self.rng.integers(0, 8, n)
        symbol = np.where(self.rng.random(n) < 0.9, SILENT, self.rng.integers(0, 16, n))
        return {"slots": obs["slots"], "action_type": atype, "direction": direction,
                "symbol": symbol}


class FixtureHeuristicPolicy(_FixturePolicyBase):
    """BASELINE: hand-written forager (eat if food here, else walk to the richest neighbour).

    A clearly labeled privileged baseline for orchestration tests; it never emits symbols.
    """

    kind = "baseline_heuristic"
    notes = "Labeled baseline: hand-written greedy forager; never emits symbols."

    def act(self, obs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        n = len(obs["slots"])
        food, passable, water = obs["food"], obs["passable"], obs["water"]
        thirsty = (obs["hydration"] < 0.35) & ~water.any(axis=1)
        here = food[:, 8]
        score = np.where(passable[:, :8], food[:, :8], -1.0) + self.rng.random((n, 8)) * 1e-3
        best = np.argmax(score, axis=1)
        wander = self.rng.integers(0, 8, n)
        direction = np.where(thirsty | (score.max(axis=1) <= 0.01), wander, best)
        eat = (here > 0.05) & (obs["energy"] < 0.95) & ~thirsty
        atype = np.where(eat, CONSUME, MOVE).astype(np.int8)
        return {"slots": obs["slots"], "action_type": atype, "direction": direction,
                "symbol": np.full(n, SILENT, np.int8)}
