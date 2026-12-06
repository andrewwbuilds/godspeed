"""MOCK adapter driving Engineer 2's pure-JAX gridworld (mocks/) with agents/baselines policies.

SYNTHETIC, ``mock=true``: the mock env is a learning-development fixture, not the GODSEED
simulation. The server runs one world per session (unbatched ``env.step`` under ``jax.jit``);
per-tick keys are ``fold_in(key(seed), tick)`` so a checkpoint needs only the env state, the
seed and the tick to continue bit-identically.

Events are derived from ``StepInfo`` and the state diff: ``consume`` (food_consumed > 0),
``emit`` (non-silent symbol), ``death`` (terminated) and births (``born`` with
``EnvState.parent_id``). GIVE/ATTACK outcomes are not reported by the mock, so no transfer or
attack events are emitted.
"""

from __future__ import annotations

import dataclasses
import functools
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

OBS_FORMAT = "mock_jax-0"
SCALABLE_TASKS = (
    "food_collection", "obstacle_navigation", "partial_observability", "delayed_reward",
    "multi_agent", "reproduction",
)
VISUAL_FIELDS = ("energy", "lineage_id", "age", "inventory", "last_symbol", "parent_id")
SILENT = 16


def _version() -> str:
    from contracts.config import SCHEMA_VERSION

    return f"mocks-gridworld@contract-{SCHEMA_VERSION}"


def mock_capabilities(task: str = "food_collection") -> SimCapabilities:
    region_note = "Region is (row0, col0, row1, col1), half-open; omitted = whole world."
    return SimCapabilities(
        adapter="mock_jax",
        sim_version=_version(),
        mock=True,
        data_label="SYNTHETIC",
        observation_format=OBS_FORMAT,
        interventions=(
            InterventionSpec(
                "set_terrain", f"Place or clear walls. {region_note}", region="required",
                parameters={"terrain": ParamSpec("enum", "Cell type", choices=("floor", "wall"))},
            ),
            InterventionSpec(
                "add_resource", f"Add food units to every non-wall cell. {region_note}",
                parameters={"amount": ParamSpec("integer", "Food units per cell", minimum=1,
                                                maximum=10)},
            ),
            InterventionSpec(
                "remove_resource", f"Remove a fraction of food (rounded down). {region_note}",
                parameters={"fraction": ParamSpec("number", "Fraction removed", minimum=0.0,
                                                  maximum=1.0)},
            ),
        ),
        terrain_legend={0: "floor", 1: "wall"},
        resource_channels=("food",),
        agent_visual_fields=VISUAL_FIELDS,
        event_types=("consume", "emit", "death", "intervention_applied"),
        notes=f"Engineer 2 mock gridworld, task {task!r}. SYNTHETIC; not a simulation result.",
    )


def make_mock_env(task: str, height: int, width: int, population: int):
    from mocks import make_config
    from mocks.gridworld import MockGridWorld

    if task not in SCALABLE_TASKS:
        raise ValueError(f"mock task {task!r} is not exposed by the server; choose one of "
                         f"{list(SCALABLE_TASKS)}")
    base = make_config(task)
    scale = (height * width) / (base.height * base.width)
    slots = population * (4 if base.reproduction else 1)
    cfg = dataclasses.replace(
        base, height=height, width=width, num_slots=slots, initial_agents=population,
        max_steps=2**30,
        initial_food=max(1, round(base.initial_food * scale)),
        max_food=max(1, round(base.max_food * scale)),
        food_spawn_attempts=max(1, round(base.food_spawn_attempts * scale)),
    )
    return MockGridWorld(cfg)


@functools.lru_cache(maxsize=32)
def _compiled(env):
    """jit-compiled reset/step/refresh shared by every world with the same env config."""
    import jax

    return jax.jit(env.reset), jax.jit(env.step), jax.jit(env.refresh)


class MockJaxSimulation:
    def __init__(self, task: str, height: int, width: int, population: int):
        self.task = task
        self.env = make_mock_env(task, height, width, population)
        self.cfg = self.env.cfg
        self._caps = mock_capabilities(task)
        self._reset, self._step, self._refresh = _compiled(self.env)
        self.seed = 0
        self.state = None
        self.obs = None
        self.born = np.zeros(self.cfg.num_slots, bool)
        self.lineage: dict[int, int] = {}
        self._host: dict[str, np.ndarray] = {}

    def capabilities(self) -> SimCapabilities:
        return self._caps

    @property
    def tick(self) -> int:
        return int(self._host.get("tick", 0))

    def _pull(self) -> None:
        import jax

        s = self.state
        self._host = jax.device_get({
            "tick": s.tick, "walls": s.walls, "food": s.food, "pos": s.pos, "alive": s.alive,
            "energy": s.energy, "agent_id": s.agent_id, "age": s.age, "inventory": s.inventory,
            "last_symbol": s.last_symbol, "parent_id": s.parent_id,
        })

    def reset(self, seed: int) -> TickResult:
        import jax

        self.seed = seed
        self.state, self.obs, info = self._reset(jax.random.key(seed))
        self.born = np.asarray(info.born)
        self._pull()
        h = self._host
        slots = np.flatnonzero(h["alive"])
        ids = h["agent_id"][slots].astype(np.int64)
        self.lineage = {int(i): int(i) for i in ids}
        return TickResult(0, EventBatch.empty(), BirthBatch(
            tick=np.zeros(len(ids), np.int64), parent_id=np.full(len(ids), -1, np.int64),
            offspring_id=ids, parent_genome_id=np.full(len(ids), -1, np.int64),
            offspring_slot=slots.astype(np.int32)))

    def observe(self) -> dict[str, Any]:
        return {"format": OBS_FORMAT, "obs": self.obs, "state": self.state, "cfg": self.cfg,
                "tick": self.tick, "born": self.born}

    def step(self, actions: Any) -> TickResult:
        import jax

        prev = self._host
        key = jax.random.fold_in(jax.random.key(self.seed), prev["tick"])
        self.state, self.obs, info = self._step(self.state, actions, key)
        self._pull()
        cur = self._host
        tick = int(cur["tick"])
        inf = jax.device_get({"born": info.born, "terminated": info.terminated,
                              "food": info.food_consumed})
        self.born = np.asarray(inf["born"])
        batches = []
        ate = np.flatnonzero(inf["food"] > 0)
        if len(ate):
            batches.append(EventBatch.build(
                tick, "consume", agent_id=prev["agent_id"][ate], row=prev["pos"][ate, 0],
                col=prev["pos"][ate, 1],
                payload=[{"amount": float(a), "resource": "food"} for a in inf["food"][ate]]))
        spoke = np.flatnonzero(prev["alive"] & (cur["last_symbol"] != SILENT))
        if len(spoke):
            batches.append(EventBatch.build(
                tick, "emit", agent_id=prev["agent_id"][spoke], row=cur["pos"][spoke, 0],
                col=cur["pos"][spoke, 1],
                payload=[{"symbol": int(s)} for s in cur["last_symbol"][spoke]]))
        died = np.flatnonzero(inf["terminated"])
        if len(died):
            batches.append(EventBatch.build(
                tick, "death", agent_id=prev["agent_id"][died], row=prev["pos"][died, 0],
                col=prev["pos"][died, 1], payload={"cause": "energy"}))
        born = np.flatnonzero(inf["born"])
        births = BirthBatch.empty()
        if len(born):
            kid = cur["agent_id"][born].astype(np.int64)
            par = cur["parent_id"][born].astype(np.int64)
            for k, p in zip(kid.tolist(), par.tolist(), strict=True):
                self.lineage[k] = self.lineage.get(p, p) if p >= 0 else k
            births = BirthBatch(tick=np.full(len(born), tick, np.int64), parent_id=par,
                                offspring_id=kid, parent_genome_id=np.full(len(born), -1,
                                                                           np.int64),
                                offspring_slot=born.astype(np.int32))
        return TickResult(tick, EventBatch.concat(batches), births)

    def render_state(self) -> RenderState:
        h = self._host
        live = np.flatnonzero(h["alive"])
        order = np.argsort(h["agent_id"][live], kind="stable")
        s = live[order]
        ids = h["agent_id"][s].astype(np.int64)
        lineage = np.array([self.lineage.get(int(i), int(i)) for i in ids], np.float32)
        visual = np.stack([
            h["energy"][s], lineage, h["age"][s].astype(np.float32),
            h["inventory"][s].astype(np.float32), h["last_symbol"][s].astype(np.float32),
            h["parent_id"][s].astype(np.float32)], axis=1).astype(np.float32)
        return RenderState(
            tick=self.tick, terrain=h["walls"].astype(np.uint8),
            resources=np.clip(h["food"], 0, 255).astype(np.uint8)[None], agent_ids=ids,
            agent_pos=h["pos"][s].astype(np.float32), agent_visual=visual,
            objects=np.zeros((0, 0), np.float32), resource_scale=np.ones(1, np.float32))

    def agent_info(self, agent_id: int) -> dict[str, Any] | None:
        h = self._host
        hit = np.flatnonzero(h["alive"] & (h["agent_id"] == agent_id))
        if not len(hit):
            return None
        s = int(hit[0])
        return {
            "agent_id": int(agent_id), "alive": True,
            "position": [int(h["pos"][s, 0]), int(h["pos"][s, 1])],
            "energy": float(h["energy"][s]), "age": int(h["age"][s]),
            "parent_id": int(h["parent_id"][s]) if h["parent_id"][s] >= 0 else None,
            "lineage_id": self.lineage.get(int(agent_id), int(agent_id)),
            "inventory": {"food": int(h["inventory"][s])},
            "last_symbol": int(h["last_symbol"][s]) if h["last_symbol"][s] != SILENT else None,
            "hydration": None, "health": None,
        }

    def apply_intervention(self, intervention_type: str, region, parameters: Mapping[str, Any]
                           ) -> AppliedIntervention:
        import jax.numpy as jnp

        H, W = self.cfg.height, self.cfg.width
        r0, c0, r1, c1 = region if region is not None else (0, 0, H, W)
        mask = np.zeros((H, W), bool)
        mask[r0:r1, c0:c1] = True
        m = jnp.asarray(mask)
        s = self.state
        if intervention_type == "set_terrain":
            wall = parameters["terrain"] == "wall"
            walls = jnp.where(m, wall, s.walls)
            s = s.replace(walls=walls, food=jnp.where(walls, 0, s.food))
            summary = {"cells": int(mask.sum()), "terrain": parameters["terrain"]}
        elif intervention_type == "add_resource":
            amt = int(parameters["amount"])
            s = s.replace(food=jnp.where(m & ~s.walls, s.food + amt, s.food))
            summary = {"cells": int(mask.sum()), "amount": amt}
        elif intervention_type == "remove_resource":
            f = float(parameters["fraction"])
            new = jnp.where(m, jnp.floor(s.food * (1.0 - f)).astype(s.food.dtype), s.food)
            summary = {"removed": int((s.food - new).sum())}
            s = s.replace(food=new)
        else:
            raise ValueError(f"unsupported intervention {intervention_type!r}")
        self.state, self.obs = self._refresh(s)
        self._pull()
        return AppliedIntervention(summary=summary)

    def save_state(self, directory: Path) -> StatePart:
        import jax

        directory.mkdir(parents=True, exist_ok=True)
        leaves = jax.tree_util.tree_leaves(jax.device_get(self.state))
        np.savez(directory / "env_state.npz", *[np.asarray(x) for x in leaves])
        meta = {"seed": self.seed, "tick": self.tick, "task": self.task,
                "config": dataclasses.asdict(self.cfg),
                "lineage": {str(k): v for k, v in self.lineage.items()}}
        (directory / "meta.json").write_text(json.dumps(meta, sort_keys=True, default=str))
        return StatePart(owner="simulation", version=_version(), files=hash_files(directory),
                         rng={"kind": "jax fold_in(key(seed), tick)", "seed": self.seed,
                              "tick": self.tick})

    def load_state(self, directory: Path, part: StatePart) -> None:
        import jax
        import jax.numpy as jnp

        meta = json.loads((directory / "meta.json").read_text())
        if meta["task"] != self.task:
            raise ValueError("checkpoint was made with a different mock task")
        template, _, _ = self._reset(jax.random.key(meta["seed"]))
        leaves, treedef = jax.tree_util.tree_flatten(template)
        with np.load(directory / "env_state.npz") as data:
            loaded = [data[f"arr_{i}"] for i in range(len(leaves))]
        for a, b in zip(leaves, loaded, strict=True):
            if tuple(a.shape) != b.shape:
                raise ValueError("checkpoint env state does not match this world's shape")
        self.state = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in loaded])
        self.state, self.obs = self._refresh(self.state)
        self.seed = int(meta["seed"])
        self.lineage = {int(k): int(v) for k, v in meta["lineage"].items()}
        self._pull()


@functools.cache
def _jit_policy(fn):
    import jax

    return jax.jit(fn, static_argnums=(3,))


class _MockPolicy:
    kind = "baseline_random"
    notes = ""

    def __init__(self, policy_id: str):
        import jax

        self.policy_id = policy_id
        self.seed = 0
        self._jax = jax
        self._act = _jit_policy(type(self)._act_impl)

    def info(self) -> PolicyInfo:
        return PolicyInfo(policy_id=self.policy_id, kind=self.kind, version="agents.baselines",
                          observation_format=OBS_FORMAT, supports_learning=False,
                          is_baseline=True, notes=self.notes)

    def reset(self, seed: int) -> None:
        self.seed = seed

    def set_learning(self, enabled: bool) -> None:
        if enabled:
            raise ValueError("baseline policies are fixed; continued learning is unsupported")

    def act(self, observation: Mapping[str, Any]) -> Any:
        jax = self._jax
        key = jax.random.fold_in(jax.random.key(self.seed ^ 0x5EED), observation["tick"])
        return self._act(key, observation["obs"], observation["state"], observation["cfg"])

    def save_state(self, directory: Path) -> StatePart:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "policy.json").write_text(json.dumps(
            {"policy_id": self.policy_id, "kind": self.kind, "seed": self.seed}))
        return StatePart(owner="policy", version="agents.baselines",
                         files=hash_files(directory),
                         rng={"kind": "jax fold_in(key(seed ^ 0x5EED), tick)", "seed": self.seed})

    def load_state(self, directory: Path, part: StatePart) -> None:
        self.seed = int(json.loads((directory / "policy.json").read_text())["seed"])


class MockRandomPolicy(_MockPolicy):
    """BASELINE (agents.baselines.random_policy): uniform over valid actions."""

    kind = "baseline_random"
    notes = "Labeled baseline: agents.baselines.random_policy (masked uniform)."

    @staticmethod
    def _act_impl(key, obs, state, cfg):
        from agents.baselines import random_policy

        return random_policy(key, obs)


class MockHeuristicPolicy(_MockPolicy):
    """PRIVILEGED BASELINE (agents.baselines.heuristic_policy): reads the true food map."""

    kind = "baseline_heuristic"
    notes = "Labeled privileged baseline: agents.baselines.heuristic_policy (BFS to food)."

    @staticmethod
    def _act_impl(key, obs, state, cfg):
        import jax

        from agents.baselines import heuristic_policy

        add = jax.tree.map(lambda x: x[None], (obs, state))
        out = heuristic_policy(key, add[0], add[1], cfg)
        return jax.tree.map(lambda x: x[0], out)
