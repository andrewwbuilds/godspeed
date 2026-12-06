"""One world session: run-state machine and the worker thread that owns the simulation.

The asyncio loop never touches the simulation. API handlers validate a transition under the
session lock, set the (transitional) state and hand a command to the worker thread; long
commands return a ``concurrent.futures.Future`` the handler awaits without blocking the loop.
The worker ticks at the configured rate whether or not clients are connected.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import queue
import threading
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from server.adapters import AdapterUnavailable, create_policy, create_simulation
from server.adapters.base import (
    BirthBatch,
    EventBatch,
    PolicyAdapter,
    SimCapabilities,
    SimulationAdapter,
    StatePart,
)
from server.branching import new_id
from server.errors import ApiError, invalid_transition, unprocessable
from server.eventstore import BranchMeta, BranchWriter
from server.models import InterventionRequest, RunState, WorldCreate
from server.streaming import StreamHub
from server.telemetry import MovementTelemetry

if TYPE_CHECKING:
    from server.manager import WorldManager

log = logging.getLogger("godspeed.server")

S = RunState
TRANSITIONS: dict[str, tuple[frozenset[RunState], RunState]] = {
    "init": (frozenset({S.created}), S.initializing),
    "start": (frozenset({S.paused}), S.running),
    "pause": (frozenset({S.running}), S.paused),
    "step": (frozenset({S.paused}), S.stepping),
    "checkpoint": (frozenset({S.paused, S.running}), S.checkpointing),
    "restore": (frozenset({S.created, S.paused, S.error}), S.restoring),
}
INTERVENABLE = frozenset({S.paused, S.running, S.stepping, S.checkpointing})
SIM_CONFIG_KEYS = ("adapter", "task", "policy", "height", "width", "population", "seed")
RECENT_TICKS = 256
QUERY_COMMANDS = frozenset({"agent", "barrier"})


def config_hash(cfg: WorldCreate) -> str:
    d = cfg.model_dump()
    key = {k: d[k] for k in SIM_CONFIG_KEYS}
    key["telemetry"] = d["telemetry"]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def caps_to_dict(c: SimCapabilities) -> dict[str, Any]:
    return {
        "adapter": c.adapter, "sim_version": c.sim_version, "mock": c.mock,
        "data_label": c.data_label, "observation_format": c.observation_format,
        "supports_checkpoint": c.supports_checkpoint,
        "interventions": [
            {"intervention_type": s.intervention_type, "description": s.description,
             "region": s.region,
             "parameters": {k: {**dataclasses.asdict(p), "choices": list(p.choices)}
                            for k, p in s.parameters.items()}}
            for s in c.interventions
        ],
        "terrain_legend": {str(k): v for k, v in c.terrain_legend.items()},
        "resource_channels": list(c.resource_channels),
        "agent_visual_fields": list(c.agent_visual_fields),
        "event_types": list(c.event_types), "notes": c.notes,
    }


@dataclasses.dataclass
class Command:
    name: str
    args: dict[str, Any]
    future: concurrent.futures.Future
    resume: RunState | None = None
    revert: RunState | None = None


class WorldSession:
    def __init__(self, manager: WorldManager, world_id: int, config: WorldCreate):
        self.m = manager
        self.world_id = world_id
        self.config = config
        self.config_hash = config_hash(config)
        self.created_at = time.time()
        self.lock = threading.RLock()
        self.state = S.created
        self.error: str | None = None
        self.tick_rate = config.tick_rate_hz
        self.sim, self.policy, self.caps = self._build(config)
        self.mock = self.caps.mock
        self.data_label = "SYNTHETIC" if self.mock else self.caps.data_label
        self.branch: dict[str, Any] = {"branch_id": "", "parent_checkpoint_id": None}
        self.writer: BranchWriter | None = None
        self.hub = StreamHub(world_id, manager.settings.stream_ring,
                             manager.settings.client_queue)
        self.telemetry = MovementTelemetry(config.telemetry.movement,
                                           config.telemetry.movement_every)
        self.pending: list[dict[str, Any]] = []
        self.applied: list[dict[str, Any]] = []
        self._isub = 0
        self.recent: collections.deque[tuple[int, EventBatch, BirthBatch]] = collections.deque(
            maxlen=RECENT_TICKS)
        self.population: int | None = None
        self.ticks_total = 0
        self.last_tick_s = 0.0
        self._rate_window: collections.deque[float] = collections.deque(maxlen=64)
        self.events_stored = 0
        self._q: queue.Queue[Command | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"world-{world_id}", daemon=True)
        self._thread.start()

    # construction helpers

    def _build(self, cfg: WorldCreate) -> tuple[SimulationAdapter, PolicyAdapter, SimCapabilities]:
        try:
            sim = create_simulation(cfg.adapter, cfg.height, cfg.width, cfg.population,
                                    cfg.task)
            caps = sim.capabilities()
            policy = create_policy(cfg.policy, caps.observation_format,
                                   self.m.settings)
        except AdapterUnavailable as exc:
            raise unprocessable("adapter_unavailable", str(exc),
                                {"adapter": cfg.adapter, "policy": cfg.policy}) from exc
        except ValueError as exc:
            raise unprocessable("invalid_world_config", str(exc)) from exc
        try:
            policy.set_learning(cfg.policy_mode == "continued_learning")
        except ValueError as exc:
            raise unprocessable("policy_mode_unsupported", str(exc),
                                {"policy": cfg.policy, "policy_mode": cfg.policy_mode}) from exc
        return sim, policy, caps

    # API-thread surface

    @property
    def tick(self) -> int:
        return int(self.sim.tick) if self.state != S.created else 0

    def transition(self, action: str) -> RunState:
        allowed, target = TRANSITIONS[action]
        with self.lock:
            if self.state not in allowed:
                raise invalid_transition(action, self.state.value, sorted(a.value for a in allowed))
            prev = self.state
            self.state = target
        self._status()
        return prev

    def submit(self, name: str, resume: RunState | None = None,
               revert: RunState | None = None, **args: Any) -> concurrent.futures.Future:
        """Queue a worker command; state becomes ``resume`` (default paused) on success and
        ``revert`` (default ``resume``) when it fails validation."""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._q.put(Command(name, args, fut, resume, revert or resume))
        return fut

    def start(self) -> None:
        self.transition("start")
        self._q.put(Command("wake", {}, concurrent.futures.Future()))

    def pause(self) -> None:
        self.transition("pause")

    def set_speed(self, rate: float | None) -> None:
        with self.lock:
            if self.state == S.error:
                raise invalid_transition("speed", self.state.value,
                                         [s.value for s in S if s != S.error])
            self.tick_rate = rate
        self._q.put(Command("wake", {}, concurrent.futures.Future()))
        self._status()

    def validate_intervention(self, req: InterventionRequest, allow_created: bool = False
                              ) -> InterventionRequest:
        spec = self.caps.intervention(req.intervention_type)
        if spec is None:
            raise unprocessable(
                "unsupported_intervention",
                f"{req.intervention_type!r} is not supported by adapter {self.caps.adapter!r}",
                {"supported": [s.intervention_type for s in self.caps.interventions]},
            )
        h, w = self.config.height, self.config.width
        if spec.region == "required" and req.region is None:
            raise unprocessable("invalid_region", "this intervention requires a region")
        if spec.region == "none" and req.region is not None:
            raise unprocessable("invalid_region", "this intervention takes no region")
        if req.region is not None:
            r0, c0, r1, c1 = req.region
            if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
                raise unprocessable("invalid_region", f"region {req.region} must satisfy "
                                    f"0 <= row0 < row1 <= {h} and 0 <= col0 < col1 <= {w}")
        params = dict(req.parameters)
        unknown = sorted(set(params) - set(spec.parameters))
        if unknown:
            raise unprocessable("invalid_parameters", f"unknown parameters {unknown}",
                                {"allowed": sorted(spec.parameters)})
        for name, p in spec.parameters.items():
            if name not in params:
                if p.required and p.default is None:
                    raise unprocessable("invalid_parameters", f"missing parameter {name!r}")
                if p.default is not None:
                    params[name] = p.default
                continue
            v = params[name]
            if p.kind in ("number", "integer"):
                if isinstance(v, bool) or not isinstance(v, int | float) or (
                        p.kind == "integer" and not isinstance(v, int)):
                    raise unprocessable("invalid_parameters", f"{name!r} must be a {p.kind}")
                if not np.isfinite(v) or (p.minimum is not None and v < p.minimum) or (
                        p.maximum is not None and v > p.maximum):
                    raise unprocessable("invalid_parameters",
                                        f"{name!r}={v} outside [{p.minimum}, {p.maximum}]")
            elif p.kind == "enum" and v not in p.choices:
                raise unprocessable("invalid_parameters", f"{name!r} must be one of "
                                    f"{list(p.choices)}")
        with self.lock:
            if self.state not in INTERVENABLE and not (allow_created and self.state in (
                    S.created, S.restoring)):
                raise invalid_transition("intervene", self.state.value,
                                         sorted(s.value for s in INTERVENABLE))
            if req.scheduled_tick is not None and req.scheduled_tick < self.tick:
                raise unprocessable("scheduled_tick_in_past", f"scheduled_tick "
                                    f"{req.scheduled_tick} is before the current tick {self.tick}")
        return req.model_copy(update={"parameters": params})

    def add_intervention(self, req: InterventionRequest, allow_created: bool = False
                         ) -> dict[str, Any]:
        req = self.validate_intervention(req, allow_created)
        with self.lock:
            self._isub += 1
            rec = {
                "intervention_id": new_id("iv"), "world_id": self.world_id,
                "branch_id": self.branch["branch_id"], "intervention_type": req.intervention_type,
                "region": list(req.region) if req.region else None,
                "parameters": dict(req.parameters), "requested_tick": req.scheduled_tick,
                "applied_tick": None, "status": "pending", "submitted_at": time.time(),
                "result": None, "mock": self.mock, "data_label": self.data_label,
                "_order": self._isub,
            }
            self.pending.append(rec)
        return self._public(rec)

    @staticmethod
    def _public(rec: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if not k.startswith("_")}

    def interventions(self) -> list[dict[str, Any]]:
        with self.lock:
            return [self._public(r) for r in self.applied + self.pending]

    def status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value, "tick": self.tick, "tick_rate_hz": self.tick_rate,
            "population": self.population, "branch_id": self.branch["branch_id"],
            "error": self.error,
        }

    def _status(self) -> None:
        self.hub.publish_status(self.status_dict())

    def stats(self) -> dict[str, Any]:
        hs = self.hub.stats()
        w = list(self._rate_window)
        tps = (len(w) - 1) / (w[-1] - w[0]) if len(w) > 1 and w[-1] > w[0] else 0.0
        return {
            "ticks_total": self.ticks_total, "ticks_per_second": round(tps, 2),
            "last_tick_ms": round(self.last_tick_s * 1000, 3), "stream_clients": hs["clients"],
            "stream_seq": hs["seq"], "stream_messages": hs["messages"],
            "stream_bytes": hs["bytes_encoded"], "dropped_messages": hs["dropped_messages"],
            "keyframes_sent": hs["keyframes_sent"], "pending_interventions": len(self.pending),
            "events_stored": self.events_stored,
        }

    def recent_agent_events(self, agent_id: int, limit: int = 50) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _, ev, births in reversed(list(self.recent)):
            for i in np.flatnonzero((ev.agent_id == agent_id) | (ev.target_id == agent_id))[::-1]:
                out.append({"tick": int(ev.tick[i]), "event_type": ev.event_type[i],
                            "agent_id": int(ev.agent_id[i]) if ev.agent_id[i] >= 0 else None,
                            "target_id": int(ev.target_id[i]) if ev.target_id[i] >= 0 else None,
                            "payload": json.loads(ev.payload[i])})
            for i in np.flatnonzero((births.parent_id == agent_id) |
                                    (births.offspring_id == agent_id)):
                out.append({"tick": int(births.tick[i]), "event_type": "birth",
                            "agent_id": int(births.offspring_id[i]),
                            "target_id": None,
                            "payload": {"parent_id": int(births.parent_id[i])
                                        if births.parent_id[i] >= 0 else None}})
            if len(out) >= limit:
                break
        return out[:limit]

    def close(self) -> None:
        self._stop.set()
        self._q.put(None)
        self._thread.join(timeout=10)
        while True:
            try:
                cmd = self._q.get_nowait()
            except queue.Empty:
                break
            if cmd is not None and not cmd.future.done():
                cmd.future.set_exception(ApiError(409, "world_closed",
                                                  f"world {self.world_id} was deleted"))
        if self.writer is not None:
            self.writer.flush()
        self.hub.close()

    # worker thread

    def _run(self) -> None:
        deadline = time.perf_counter()
        while not self._stop.is_set():
            with self.lock:
                running = self.state == S.running
                rate = self.tick_rate
            timeout = None
            if running:
                timeout = 0.0 if rate is None else max(0.0, deadline - time.perf_counter())
            try:
                cmd = self._q.get(timeout=timeout) if timeout != 0.0 else self._q.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is None and self._stop.is_set():
                break
            if cmd is not None:
                if cmd.name != "wake":
                    self._execute(cmd)
                deadline = time.perf_counter() if not running else deadline
                continue
            with self.lock:
                if self.state != S.running:
                    continue
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001
                self._fail(exc)
                continue
            if rate is not None:
                deadline += 1.0 / rate
                now = time.perf_counter()
                if deadline < now - 1.0:
                    deadline = now

    def _fail(self, exc: BaseException) -> None:
        log.error("world %s failed: %s", self.world_id, "".join(
            traceback.format_exception(exc)))
        with self.lock:
            self.state = S.error
            self.error = f"{type(exc).__name__}: {exc}"
        self._status()

    def _execute(self, cmd: Command) -> None:
        if cmd.name in QUERY_COMMANDS:
            try:
                cmd.future.set_result(getattr(self, f"_cmd_{cmd.name}")(**cmd.args))
            except Exception as exc:  # noqa: BLE001
                cmd.future.set_exception(exc)
            return
        try:
            result = getattr(self, f"_cmd_{cmd.name}")(**cmd.args)
        except ApiError as exc:
            with self.lock:
                self.state = cmd.revert or S.paused
            self._status()
            cmd.future.set_exception(exc)
            return
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
            cmd.future.set_exception(exc)
            return
        with self.lock:
            if self.state != S.error:
                self.state = cmd.resume or S.paused
        self._status()
        cmd.future.set_result(result)

    def _apply_due(self) -> None:
        t = self.sim.tick
        with self.lock:
            due = [r for r in self.pending if r["requested_tick"] is None or
                   r["requested_tick"] <= t]
            if not due:
                return
            self.pending = [r for r in self.pending if r not in due]
            self.applied.extend(due)
        due.sort(key=lambda r: (r["requested_tick"] if r["requested_tick"] is not None else t,
                                r["_order"]))
        batches = []
        for rec in due:
            region = tuple(rec["region"]) if rec["region"] else None
            try:
                res = self.sim.apply_intervention(rec["intervention_type"], region,
                                                  rec["parameters"])
                with self.lock:
                    rec.update(status="applied", applied_tick=t, result=dict(res.summary),
                               branch_id=self.branch["branch_id"])
                self.writer.append_intervention(rec)
                payload = {"intervention_id": rec["intervention_id"],
                           "intervention_type": rec["intervention_type"],
                           "region": json.dumps(rec["region"]),
                           "parameters": json.dumps(rec["parameters"], sort_keys=True),
                           **{f"result_{k}": v for k, v in res.summary.items()}}
                batches.append(EventBatch.build(t, "intervention_applied", payload=payload))
                if res.events is not None:
                    batches.append(res.events)
                self.m.registry.record_intervention(self.branch["branch_id"],
                                                    self._public(rec))
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    rec.update(status="failed", applied_tick=t, result={"error": str(exc)})
        ev = EventBatch.concat(batches)
        self._store(ev, BirthBatch.empty())
        self._pending_stream_events = ev

    def _store(self, events: EventBatch, births: BirthBatch) -> None:
        if self.writer is None:
            return
        self.writer.append_events(events)
        self.writer.append_births(births)
        self.events_stored += len(events) + len(births)

    def _tick(self) -> None:
        t0 = time.perf_counter()
        self._pending_stream_events = EventBatch.empty()
        self._apply_due()
        pre = self._pending_stream_events
        obs = self.sim.observe()
        actions = self.policy.act(obs)
        res = self.sim.step(actions)
        rs = self.sim.render_state()
        movement = self.telemetry.observe(rs)
        self._store(EventBatch.concat([res.events, movement]), res.births)
        snap_every = self.config.telemetry.snapshot_every
        if snap_every and rs.tick % snap_every == 0:
            self.writer.append_snapshot(rs)
        stream_events = EventBatch.concat([pre, res.events])
        self.hub.publish_tick(rs, stream_events, res.births)
        self.recent.append((rs.tick, stream_events, res.births))
        self.population = rs.population
        self.ticks_total += 1
        now = time.perf_counter()
        self.last_tick_s = now - t0
        self._rate_window.append(now)

    def _open_branch(self, cfg: WorldCreate, parent: dict[str, Any] | None, mode: str,
                     name: str | None) -> None:
        if self.writer is not None:
            self.writer.flush()
        b = self.m.registry.new_branch(
            world_id=self.world_id, name=name, parent_branch_id=parent and parent["branch_id"],
            parent_checkpoint_id=parent and parent["checkpoint_id"],
            fork_tick=parent["tick"] if parent else 0, experiment_id=cfg.experiment_id,
            seed=cfg.seed, config_hash=self.config_hash, policy_mode=cfg.policy_mode,
            mock=self.mock, data_label=self.data_label, origin=mode,
        )
        pinfo = self.policy.info()
        kv = {
            "world_id": str(self.world_id), "branch_id": b["branch_id"],
            "experiment_id": str(cfg.experiment_id), "seed": str(cfg.seed),
            "config_hash": self.config_hash, "sim_version": self.caps.sim_version,
            "policy_version": f"{pinfo.policy_id}@{pinfo.version}",
            "checkpoint_ref": str(b["parent_checkpoint_id"]), "data_label": self.data_label,
            "mock": str(self.mock).lower(), "adapter": self.caps.adapter,
        }
        self.branch = b
        self.writer = self.m.store.open_branch(
            BranchMeta(self.world_id, b["branch_id"], cfg.experiment_id, self.data_label,
                       self.mock, self.caps.adapter, kv),
            cfg.telemetry.flush_rows,
        )
        self.hub.configure(b["branch_id"], self.mock, self.data_label)
        t = self.sim.tick
        self._store(EventBatch.build(t, "branch_created", payload={
            "origin": mode, "parent_branch_id": b["parent_branch_id"] or "",
            "parent_checkpoint_id": b["parent_checkpoint_id"] or "", "name": name or ""}),
            BirthBatch.empty())
        self._store(EventBatch.build(t, "policy_assigned", payload={
            "policy_id": pinfo.policy_id, "kind": pinfo.kind, "version": pinfo.version,
            "is_baseline": pinfo.is_baseline, "policy_mode": cfg.policy_mode}), BirthBatch.empty())
        with self.lock:
            for r in self.pending:
                r["branch_id"] = b["branch_id"]

    def _after_reset(self) -> None:
        rs = self.sim.render_state()
        self.population = rs.population
        self.telemetry.prime(rs)
        self.recent.clear()
        with self.lock:
            self.state = S.paused
        self.hub.status = self.status_dict()
        self.hub.publish_keyframe(rs)

    def _cmd_init(self) -> dict[str, Any]:
        cfg = self.config
        r0 = self.sim.reset(cfg.seed)
        self.policy.reset(cfg.seed)
        self._open_branch(cfg, None, "init", "root")
        self._store(r0.events, r0.births)
        self._after_reset()
        return {"tick": self.sim.tick}

    def _cmd_barrier(self) -> int:
        return self.sim.tick

    def _cmd_agent(self, agent_id: int) -> tuple[dict[str, Any] | None, int]:
        return self.sim.agent_info(agent_id), self.sim.tick

    def _cmd_step(self, ticks: int) -> dict[str, Any]:
        for _ in range(ticks):
            if self._stop.is_set():
                break
            self._tick()
        return {"tick": self.sim.tick}

    def _cmd_checkpoint(self, label: str | None) -> dict[str, Any]:
        if not self.caps.supports_checkpoint:
            raise unprocessable("checkpoint_unsupported", "adapter cannot checkpoint")
        ck = new_id("ck")
        tmp = self.m.registry.checkpoint_tmp_dir(ck)
        sim_part = self.sim.save_state(tmp / "simulation")
        pol_part = self.policy.save_state(tmp / "policy")
        with self.lock:
            pending = [self._public(r) for r in self.pending]
        orch = {"pending_interventions": pending, "config": self.config.model_dump(),
                "tick_rate_hz": self.tick_rate, "ticks_total": self.ticks_total}
        (tmp / "orchestrator.json").write_text(json.dumps(orch, sort_keys=True, default=str))
        if self.writer is not None:
            self.writer.flush(wait=False)
        pinfo = self.policy.info()
        manifest = {
            "checkpoint_id": ck, "schema_version": "0.1.0", "created_at": time.time(),
            "label": label, "world_id": self.world_id, "branch_id": self.branch["branch_id"],
            "tick": self.sim.tick, "seed": self.config.seed, "config_hash": self.config_hash,
            "world_config": self.config.model_dump(), "policy_mode": self.config.policy_mode,
            "owners": {"simulation": dataclasses.asdict(sim_part),
                       "policy": dataclasses.asdict(pol_part)},
            "rng": {"simulation": sim_part.rng, "policy": pol_part.rng},
            "pending_interventions": pending,
            "versions": {"sim": self.caps.sim_version, "policy": pinfo.version,
                         "policy_id": pinfo.policy_id, "adapter": self.caps.adapter},
            "history_ref": {"store": "events", "segments": [
                {"world_id": w, "branch_id": b, "max_tick": mt if mt is not None else
                 self.sim.tick} for w, b, mt in self.m.registry.ancestry(self.branch["branch_id"])
            ]},
            "mock": self.mock, "data_label": self.data_label,
            "not_included": ["render state (never a checkpoint)",
                             "optimizer/learning state beyond what the policy adapter saved"],
        }
        manifest = self.m.registry.commit_checkpoint(tmp, manifest)
        self._store(EventBatch.build(self.sim.tick, "checkpoint_created", payload={
            "checkpoint_id": ck, "label": label or ""}), BirthBatch.empty())
        return manifest

    def _cmd_restore(self, checkpoint_id: str, branch_name: str | None, mode: str,
                     policy_mode: str | None = None) -> dict[str, Any]:
        m = self.m.registry.verify(checkpoint_id)
        cfg = WorldCreate.model_validate(m["world_config"])
        cfg = cfg.model_copy(update={
            "name": self.config.name, "tick_rate_hz": self.tick_rate,
            "experiment_id": self.config.experiment_id if mode == "fork" else cfg.experiment_id,
            "policy_mode": policy_mode or cfg.policy_mode, "initialize": False,
        })
        sim, policy, caps = self._build(cfg)
        d = self.m.registry.checkpoint_path(checkpoint_id)
        sim.load_state(d / "simulation", StatePart(**m["owners"]["simulation"]))
        policy.load_state(d / "policy", StatePart(**m["owners"]["policy"]))
        with self.lock:
            self.sim, self.policy, self.caps, self.config = sim, policy, caps, cfg
            self.config_hash = config_hash(cfg)
            self.mock = caps.mock
            self.data_label = "SYNTHETIC" if self.mock else caps.data_label
            self.pending = []
            self.applied = []
            for r in m["pending_interventions"]:
                self._isub += 1
                self.pending.append({**r, "_order": self._isub})
            self.error = None
        parent = {"branch_id": m["branch_id"], "checkpoint_id": checkpoint_id, "tick": m["tick"]}
        self.telemetry = MovementTelemetry(cfg.telemetry.movement, cfg.telemetry.movement_every)
        self._open_branch(cfg, parent, mode, branch_name)
        self._after_reset()
        return {"tick": self.sim.tick, "branch_id": self.branch["branch_id"]}

    def export_dir(self) -> Path:
        return self.m.settings.data_dir / "exports"
