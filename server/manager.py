"""World manager: sessions, ids, branches, checkpoints, experiments, event queries."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from server.branching import Registry, new_id
from server.errors import ApiError, conflict, not_found, unprocessable
from server.eventstore import TABLES, EventStore
from server.models import ExperimentCreate, InterventionRequest, RunState, WorldCreate
from server.session import WorldSession
from server.settings import Settings


class WorldManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = EventStore(settings.data_dir / "events")
        self.registry = Registry(settings.data_dir)
        self.exp_dir = settings.data_dir / "experiments"
        self.exp_dir.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.sessions: dict[int, WorldSession] = {}
        self._state_path = settings.data_dir / "server_state.json"
        state = json.loads(self._state_path.read_text()) if self._state_path.exists() else {}
        self._next_world = int(state.get("next_world_id", 1))
        self.experiments: dict[str, dict[str, Any]] = {
            json.loads(p.read_text())["experiment_id"]: json.loads(p.read_text())
            for p in self.exp_dir.glob("*.json")
        }

    def _alloc_world_id(self) -> int:
        with self.lock:
            wid = self._next_world
            self._next_world += 1
            self._state_path.write_text(json.dumps({"next_world_id": self._next_world}))
            return wid

    def create_world(self, cfg: WorldCreate) -> WorldSession:
        with self.lock:
            if len(self.sessions) >= self.settings.max_worlds:
                raise conflict("too_many_worlds", f"at most {self.settings.max_worlds} live "
                               "worlds; delete one first")
            wid = self._alloc_world_id()
            session = WorldSession(self, wid, cfg)
            self.sessions[wid] = session
        return session

    def get(self, world_id: int) -> WorldSession:
        s = self.sessions.get(world_id)
        if s is None:
            raise not_found("world", world_id)
        return s

    def delete_world(self, world_id: int) -> None:
        with self.lock:
            s = self.get(world_id)
            del self.sessions[world_id]
        s.close()

    def live_branches(self) -> set[str]:
        return {s.branch["branch_id"] for s in self.sessions.values() if s.branch["branch_id"]}

    def fork(self, source: WorldSession, checkpoint_id: str, name: str | None,
             branch_name: str | None, policy_mode: str | None, tick_rate: float | None,
             interventions: list[InterventionRequest]):
        m = self.registry.checkpoint(checkpoint_id)
        cfg = WorldCreate.model_validate(m["world_config"]).model_copy(update={
            "name": name or f"fork of world {m['world_id']} @ tick {m['tick']}",
            "tick_rate_hz": tick_rate if tick_rate is not None else source.tick_rate,
            "policy_mode": policy_mode or m["policy_mode"], "initialize": False,
        })
        child = self.create_world(cfg)
        try:
            for iv in interventions:
                if iv.scheduled_tick is not None and iv.scheduled_tick < m["tick"]:
                    raise unprocessable("scheduled_tick_in_past",
                                        f"scheduled_tick {iv.scheduled_tick} is before the fork "
                                        f"tick {m['tick']}")
            child.transition("restore")
            fut = child.submit("restore", resume=None, checkpoint_id=checkpoint_id,
                               branch_name=branch_name, mode="fork", policy_mode=policy_mode)
        except ApiError:
            self.delete_world(child.world_id)
            raise
        return child, fut

    # queries

    def segments(self, session: WorldSession, branch_id: str | None, ancestry: bool
                 ) -> list[tuple[int, str, int | None]]:
        bid = branch_id or session.branch["branch_id"]
        b = self.registry.branch(bid)
        if b["world_id"] != session.world_id and not ancestry:
            raise not_found("branch", bid)
        if ancestry:
            return self.registry.ancestry(bid)
        return [(b["world_id"], bid, None)]

    def flush(self, session: WorldSession) -> None:
        if session.writer is not None:
            session.writer.flush()

    def query_events(self, session: WorldSession, table: str, branch_id: str | None,
                     ancestry: bool, tick_from: int | None, tick_to: int | None,
                     event_types: list[str], agent_id: int | None, limit: int, offset: int):
        if table not in TABLES:
            raise unprocessable("invalid_table", f"table must be one of {sorted(TABLES)}")
        self.flush(session)
        segs = self.segments(session, branch_id, ancestry)
        tick_col = "scheduled_tick" if table == "interventions" else "tick"
        where: list[tuple[str, list[Any]]] = []
        if tick_from is not None:
            where.append((f"{tick_col} >= ?", [tick_from]))
        if tick_to is not None:
            where.append((f"{tick_col} <= ?", [tick_to]))
        if event_types and table == "events":
            where.append(("list_contains(?, event_type)", [event_types]))
        if agent_id is not None:
            if table == "events":
                where.append(("(agent_id = ? OR target_id = ?)", [agent_id, agent_id]))
            elif table == "births":
                where.append(("(offspring_id = ? OR parent_id = ?)", [agent_id, agent_id]))
            else:
                raise unprocessable("invalid_filter", f"agent_id filter unsupported on {table}")
        rows, total = self.store.query(table, segs, where, limit=limit, offset=offset)
        return rows, total, segs

    def export(self, session: WorldSession, table: str, fmt: str, branch_id: str | None,
               ancestry: bool) -> Path | None:
        if table not in TABLES:
            raise unprocessable("invalid_table", f"table must be one of {sorted(TABLES)}")
        self.flush(session)
        segs = self.segments(session, branch_id, ancestry)
        stamp = time.strftime("%Y%m%dT%H%M%S")
        label = "SYNTHETIC" if session.mock else session.data_label
        dest = (self.settings.data_dir / "exports" /
                f"world{session.world_id}_{segs[0][1]}_{table}_{label}_{stamp}_"
                f"{new_id('x')[2:]}.{fmt}")
        return self.store.export(table, segs, fmt, dest)

    # experiments

    def create_experiment(self, req: ExperimentCreate) -> dict[str, Any]:
        n = len(req.arms) * len(req.seeds)
        with self.lock:
            if len(self.sessions) + n > self.settings.max_worlds:
                raise conflict("too_many_worlds", f"experiment needs {n} worlds; "
                               f"{self.settings.max_worlds - len(self.sessions)} slots free")
        eid = new_id("exp")
        arms = []
        created: list[WorldSession] = []
        try:
            for arm in req.arms:
                ids = []
                for seed in req.seeds:
                    data = req.base.model_dump()
                    data.update(arm.overrides)
                    data.update(seed=seed, experiment_id=eid, initialize=False,
                                name=f"{req.name}/{arm.name}/seed{seed}")
                    try:
                        cfg = WorldCreate.model_validate(data)
                    except ValueError as exc:
                        raise unprocessable("invalid_experiment", f"arm {arm.name!r}: {exc}"
                                            ) from exc
                    s = self.create_world(cfg)
                    created.append(s)
                    for iv in arm.interventions:
                        s.validate_intervention(iv, allow_created=True)
                    ids.append(s.world_id)
                arms.append({"name": arm.name, "overrides": arm.overrides,
                             "interventions": [iv.model_dump() for iv in arm.interventions],
                             "world_ids": ids})
        except ApiError:
            for s in created:
                self.delete_world(s.world_id)
            raise
        mock = any(s.mock for s in created)
        rec = {"experiment_id": eid, "name": req.name, "description": req.description,
               "created_at": time.time(), "seeds": req.seeds, "arms": arms,
               "base": req.base.model_dump(), "mock": mock,
               "data_label": "SYNTHETIC" if mock else "REAL"}
        (self.exp_dir / f"{eid}.json").write_text(json.dumps(rec, indent=1, default=str))
        self.experiments[eid] = rec
        return rec

    def experiment(self, eid: str) -> dict[str, Any]:
        rec = self.experiments.get(eid)
        if rec is None:
            raise not_found("experiment", eid)
        return rec

    def close(self) -> None:
        for wid in list(self.sessions):
            self.delete_world(wid)
        self.store.close()


__all__ = ["WorldManager", "RunState"]
