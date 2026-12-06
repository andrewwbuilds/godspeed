"""FastAPI application: REST lifecycle, interventions, history, branching, WS streaming."""


import asyncio
import contextlib
import json
import logging
from typing import Annotated, Any, Literal

import orjson
from fastapi import Depends, FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, JSONResponse
from pydantic import TypeAdapter

from contracts.config import SCHEMA_VERSION
from server import analytics as analytics_mod
from server.adapters import adapter_status
from server.adapters.fixture import fixture_capabilities
from server.errors import ApiError, not_found
from server.manager import WorldManager
from server.models import (
    AdaptersResponse,
    AgentResponse,
    AnalyticsResponse,
    BranchInfo,
    CapabilitiesOut,
    CheckpointInfo,
    CheckpointRequest,
    DeletedResponse,
    ErrorResponse,
    EventsPage,
    ExperimentCreate,
    ExperimentInfo,
    ForkRequest,
    HealthResponse,
    HistoryPage,
    InterventionRecord,
    InterventionRequest,
    RestoreRequest,
    RunState,
    SpeedRequest,
    StepRequest,
    StreamClientMessage,
    StreamEnvelope,
    WorldConfigOut,
    WorldCreate,
    WorldInfo,
)
from server.session import WorldSession, caps_to_dict
from server.settings import Settings
from server.streaming import STREAM_SCHEMA_VERSION

log = logging.getLogger("godspeed.server")

ERRORS: dict[int | str, dict[str, Any]] = {
    404: {"model": ErrorResponse, "description": "Unknown world, branch, checkpoint or agent"},
    409: {"model": ErrorResponse, "description": "Invalid run-state transition or conflict"},
    422: {"model": ErrorResponse, "description": "Validation error"},
}


def policy_out(s: WorldSession) -> dict[str, Any]:
    p = s.policy.info()
    return {"policy_id": p.policy_id, "kind": p.kind, "version": p.version,
            "is_baseline": p.is_baseline, "supports_learning": p.supports_learning,
            "learning_enabled": s.config.policy_mode == "continued_learning",
            "notes": p.notes, "checkpoint_ref": p.checkpoint_ref,
            "metadata": dict(p.metadata)}


def world_info(s: WorldSession) -> dict[str, Any]:
    return {
        "world_id": s.world_id, "name": s.config.name, "branch_id": s.branch["branch_id"],
        "state": s.state, "tick": s.tick, "tick_rate_hz": s.tick_rate,
        "population": s.population, "adapter": s.config.adapter, "policy": s.config.policy,
        "policy_mode": s.config.policy_mode, "seed": s.config.seed,
        "config_hash": s.config_hash, "experiment_id": s.config.experiment_id, "mock": s.mock,
        "data_label": s.data_label, "sim_version": s.caps.sim_version,
        "created_at": s.created_at, "error": s.error,
        "parent_checkpoint_id": s.branch.get("parent_checkpoint_id"),
        "policy_info": policy_out(s), "stats": s.stats(),
    }


def checkpoint_info(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "checkpoint_id": m["checkpoint_id"], "world_id": m["world_id"],
        "branch_id": m["branch_id"], "tick": m["tick"], "label": m.get("label"),
        "created_at": m["created_at"], "size_bytes": m.get("size_bytes", 0),
        "policy_mode": m["policy_mode"], "mock": m["mock"], "data_label": m["data_label"],
        "manifest": m,
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    holder: dict[str, WorldManager] = {}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        holder["m"] = WorldManager(settings)
        app.state.manager = holder["m"]
        try:
            yield
        finally:
            await asyncio.to_thread(holder["m"].close)

    app = FastAPI(
        title="GODSEED world server",
        version="0.1.0",
        description="Engineer 3 orchestration server: world sessions, streaming, interventions, "
        "event history, checkpoints and branching. Sessions on mock adapters are flagged "
        "mock=true and data_label=SYNTHETIC in every payload.",
        lifespan=lifespan,
        responses=ERRORS,
        generate_unique_id_function=lambda route: route.name,
    )
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content={"error": {
            "code": exc.code, "message": exc.message, "details": exc.details}})

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        details = json.loads(json.dumps(exc.errors(), default=str))
        return JSONResponse(status_code=422, content={"error": {
            "code": "validation_error", "message": "request validation failed",
            "details": details}})

    def mgr() -> WorldManager:
        return holder["m"]

    M = Annotated[WorldManager, Depends(mgr)]

    def world(world_id: int, m: M) -> WorldSession:
        return m.get(world_id)

    W = Annotated[WorldSession, Depends(world)]

    async def wait(fut) -> Any:
        try:
            return await asyncio.wrap_future(fut)
        except ApiError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ApiError(500, "world_error", f"{type(exc).__name__}: {exc}") from exc

    # service

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    async def health(m: M):
        return {"status": "ok", "schema_version": SCHEMA_VERSION,
                "stream_schema_version": STREAM_SCHEMA_VERSION, "worlds": len(m.sessions)}

    @app.get("/adapters", response_model=AdaptersResponse, tags=["service"])
    async def adapters(m: M):
        status = await asyncio.to_thread(adapter_status, m.settings)
        caps = {"fixture": caps_to_dict(fixture_capabilities())}
        if status["mock_jax"]["available"]:
            from server.adapters.mock_jax import mock_capabilities

            caps["mock_jax"] = caps_to_dict(mock_capabilities())
        return {"adapters": status, "capabilities": caps}

    # lifecycle

    @app.post("/worlds", response_model=WorldInfo, status_code=201, tags=["worlds"])
    async def create_world(body: WorldCreate, m: M):
        s = await asyncio.to_thread(m.create_world, body)
        if body.initialize:
            s.transition("init")
            await wait(s.submit("init", revert=RunState.created))
        return world_info(s)

    @app.get("/worlds", response_model=list[WorldInfo], tags=["worlds"])
    async def list_worlds(m: M):
        return [world_info(s) for s in list(m.sessions.values())]

    @app.get("/worlds/{world_id}", response_model=WorldInfo, tags=["worlds"])
    async def get_world(s: W):
        return world_info(s)

    @app.delete("/worlds/{world_id}", response_model=DeletedResponse, tags=["worlds"])
    async def delete_world(world_id: int, m: M):
        await asyncio.to_thread(m.delete_world, world_id)
        return {"deleted": str(world_id)}

    @app.get("/worlds/{world_id}/config", response_model=WorldConfigOut, tags=["worlds"])
    async def get_config(s: W):
        return {"world_id": s.world_id, "config": s.config, "config_hash": s.config_hash,
                "capabilities": caps_to_dict(s.caps), "policy": policy_out(s),
                "mock": s.mock, "data_label": s.data_label}

    @app.post("/worlds/{world_id}/init", response_model=WorldInfo, tags=["lifecycle"],
              responses={202: {"model": WorldInfo}})
    async def init_world(s: W, wait_for: Annotated[bool, Query(alias="wait")] = True):
        s.transition("init")
        fut = s.submit("init", revert=RunState.created)
        if not wait_for:
            return JSONResponse(status_code=202, content=json.loads(
                WorldInfo.model_validate(world_info(s)).model_dump_json()))
        await wait(fut)
        return world_info(s)

    @app.post("/worlds/{world_id}/start", response_model=WorldInfo, tags=["lifecycle"])
    async def start_world(s: W):
        s.start()
        return world_info(s)

    @app.post("/worlds/{world_id}/pause", response_model=WorldInfo, tags=["lifecycle"])
    async def pause_world(s: W):
        s.pause()
        await wait(s.submit("barrier"))
        return world_info(s)

    @app.post("/worlds/{world_id}/step", response_model=WorldInfo, tags=["lifecycle"])
    async def step_world(s: W, body: StepRequest | None = None):
        body = body or StepRequest()
        s.transition("step")
        await wait(s.submit("step", ticks=body.ticks))
        return world_info(s)

    @app.post("/worlds/{world_id}/speed", response_model=WorldInfo, tags=["lifecycle"])
    async def set_speed(s: W, body: SpeedRequest):
        s.set_speed(body.tick_rate_hz)
        return world_info(s)

    # observation

    @app.get("/worlds/{world_id}/snapshot", tags=["observation"],
             response_model=StreamEnvelope,
             description="Latest render keyframe (same envelope as the stream). Render state "
             "only; never a checkpoint.")
    async def snapshot(s: W):
        if s.hub.latest is None:
            raise ApiError(409, "not_initialized", "world has no state yet; initialize it first")
        _, data = s.hub.keyframe()
        return JSONResponse(content=orjson.loads(data))

    @app.get("/worlds/{world_id}/agents/{agent_id}", response_model=AgentResponse,
             tags=["observation"])
    async def agent(s: W, agent_id: int):
        if s.hub.latest is None:
            raise ApiError(409, "not_initialized", "world has no state yet; initialize it first")

        info, tick = await wait(s.submit("agent", agent_id=agent_id))
        if info is None:
            raise not_found("agent", agent_id)
        return {"world_id": s.world_id, "branch_id": s.branch["branch_id"], "tick": tick,
                "agent": info, "recent_events": s.recent_agent_events(agent_id),
                "mock": s.mock, "data_label": s.data_label}

    @app.get("/worlds/{world_id}/events", response_model=EventsPage, tags=["history"])
    async def events(
        s: W, m: M,
        tick_from: Annotated[int | None, Query(ge=0)] = None,
        tick_to: Annotated[int | None, Query(ge=0)] = None,
        event_type: Annotated[list[str] | None, Query()] = None,
        agent_id: int | None = None,
        branch_id: str | None = None,
        include_ancestry: bool = False,
        limit: Annotated[int, Query(ge=1, le=10_000)] = 500,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        rows, total, segs = await asyncio.to_thread(
            m.query_events, s, "events", branch_id, include_ancestry, tick_from, tick_to,
            event_type or [], agent_id, limit, offset)
        out = [{"world_id": r["world_id"], "branch_id": r["branch_id"], "tick": r["tick"],
                "event_type": r["event_type"], "agent_id": r["agent_id"],
                "target_id": r["target_id"], "location": r["location"],
                "payload": json.loads(r["payload"]), "data_label": r["data_label"],
                "mock": r["mock"]} for r in rows]
        return {"world_id": s.world_id, "total": total, "limit": limit, "offset": offset,
                "segments": [{"world_id": w, "branch_id": b, "max_tick": t} for w, b, t in segs],
                "rows": out, "mock": s.mock, "data_label": s.data_label}

    @app.get("/worlds/{world_id}/history/{table}", tags=["history"], response_model=HistoryPage,
             description="Raw rows of births, interventions or snapshots (contract columns).")
    async def history(
        s: W, m: M, table: Literal["births", "interventions", "snapshots"],
        tick_from: Annotated[int | None, Query(ge=0)] = None,
        tick_to: Annotated[int | None, Query(ge=0)] = None,
        agent_id: int | None = None, branch_id: str | None = None,
        include_ancestry: bool = False,
        limit: Annotated[int, Query(ge=1, le=10_000)] = 500,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        rows, total, segs = await asyncio.to_thread(
            m.query_events, s, table, branch_id, include_ancestry, tick_from, tick_to, [],
            agent_id, limit, offset)
        return {"world_id": s.world_id, "table": table, "total": total, "rows": rows,
                "segments": [{"world_id": w, "branch_id": b, "max_tick": t} for w, b, t in segs],
                "mock": s.mock, "data_label": s.data_label}

    @app.get("/worlds/{world_id}/export", tags=["history"],
             response_class=FileResponse,
             responses={200: {"content": {"text/csv": {}, "application/json": {},
                                          "application/vnd.apache.parquet": {}}}})
    async def export(
        s: W, m: M,
        table: Literal["events", "births", "interventions", "snapshots"] = "events",
        format: Literal["csv", "parquet", "json"] = "parquet",  # noqa: A002
        branch_id: str | None = None, include_ancestry: bool = False,
    ):
        path = await asyncio.to_thread(m.export, s, table, format, branch_id, include_ancestry)
        if path is None:
            raise ApiError(404, "no_data", f"no {table} rows stored for this timeline yet")
        media = {"csv": "text/csv", "json": "application/json",
                 "parquet": "application/vnd.apache.parquet"}[format]
        return FileResponse(path, media_type=media, filename=path.name)

    # interventions

    @app.post("/worlds/{world_id}/interventions", response_model=InterventionRecord,
              status_code=202, tags=["interventions"])
    async def intervene(s: W, body: InterventionRequest):
        return s.add_intervention(body)

    @app.get("/worlds/{world_id}/interventions", response_model=list[InterventionRecord],
             tags=["interventions"])
    async def list_interventions(s: W):
        return s.interventions()

    @app.get("/worlds/{world_id}/capabilities", tags=["interventions"],
             response_model=CapabilitiesOut)
    async def capabilities(s: W):
        return {**caps_to_dict(s.caps), "policy": policy_out(s)}

    # checkpoints and branching

    @app.post("/worlds/{world_id}/checkpoints", response_model=CheckpointInfo, status_code=201,
              tags=["checkpoints"])
    async def create_checkpoint(s: W, body: CheckpointRequest | None = None):
        body = body or CheckpointRequest()
        prev = s.transition("checkpoint")
        manifest = await wait(s.submit("checkpoint", resume=prev, label=body.label))
        return checkpoint_info(manifest)

    @app.get("/worlds/{world_id}/checkpoints", response_model=list[CheckpointInfo],
             tags=["checkpoints"])
    async def list_checkpoints(s: W, m: M):
        return [checkpoint_info(c) for c in m.registry.world_checkpoints(s.world_id)]

    @app.get("/checkpoints/{checkpoint_id}", response_model=CheckpointInfo, tags=["checkpoints"])
    async def get_checkpoint(checkpoint_id: str, m: M):
        return checkpoint_info(m.registry.checkpoint(checkpoint_id))

    @app.post("/worlds/{world_id}/restore", response_model=WorldInfo, tags=["checkpoints"])
    async def restore(s: W, m: M, body: RestoreRequest):
        m.registry.checkpoint(body.checkpoint_id)
        prev = s.transition("restore")
        await wait(s.submit("restore", revert=prev, checkpoint_id=body.checkpoint_id,
                            branch_name=body.branch_name, mode="restore"))
        return world_info(s)

    @app.post("/worlds/{world_id}/fork", response_model=WorldInfo, status_code=201,
              tags=["checkpoints"])
    async def fork(s: W, m: M, body: ForkRequest):
        child, fut = await asyncio.to_thread(
            m.fork, s, body.checkpoint_id, body.name, body.branch_name, body.policy_mode,
            body.tick_rate_hz, body.interventions)
        try:
            await wait(fut)
            for iv in body.interventions:
                child.add_intervention(iv)
        except ApiError:
            await asyncio.to_thread(m.delete_world, child.world_id)
            raise
        return world_info(child)

    def branch_info(m: WorldManager, b: dict[str, Any]) -> dict[str, Any]:
        return {**{k: b.get(k) for k in BranchInfo.model_fields},
                "children": m.registry.children(b["branch_id"]),
                "live": b["branch_id"] in m.live_branches(),
                "parent_deleted": b.get("parent_deleted", False)}

    @app.get("/branches", response_model=list[BranchInfo], tags=["branches"])
    async def list_branches(m: M, world_id: int | None = None):
        with m.registry.lock:
            items = list(m.registry.branches.values())
        return [branch_info(m, b) for b in sorted(items, key=lambda b: b["created_at"])
                if world_id is None or b["world_id"] == world_id]

    @app.get("/branches/{branch_id}", response_model=BranchInfo, tags=["branches"])
    async def get_branch(branch_id: str, m: M):
        return branch_info(m, m.registry.branch(branch_id))

    @app.delete("/branches/{branch_id}", response_model=DeletedResponse, tags=["branches"])
    async def delete_branch(branch_id: str, m: M, force: bool = False):
        kids = await asyncio.to_thread(m.registry.delete_branch, branch_id, force,
                                       m.live_branches(), m.store.root)
        return {"deleted": branch_id, "orphaned_children": kids}

    # analytics (delegated to emergence/)

    def analytics_route(kind: str):
        async def handler(s: W, m: M, branch_id: str | None = None,
                          include_ancestry: bool = True):
            await asyncio.to_thread(m.flush, s)
            segs = m.segments(s, branch_id, include_ancestry)
            source = {
                "data_dir": str(m.settings.data_dir), "world_id": s.world_id,
                "branch_id": segs[0][1], "data_label": s.data_label, "mock": s.mock,
                "segments": [{"world_id": w, "branch_id": b, "max_tick": t} for w, b, t in segs],
                "tables": {t: [str(p) for w, b, _ in segs for p in m.store.files(t, w, b)]
                           for t in ("events", "births", "interventions", "snapshots")},
            }
            status, result, reason = await asyncio.to_thread(analytics_mod.analyze, kind, source)
            return {"world_id": s.world_id, "branch_id": segs[0][1], "kind": kind,
                    "status": status, "reason": reason, "result": result, "mock": s.mock,
                    "data_label": s.data_label}

        handler.__name__ = f"get_{kind}"
        return handler

    for kind in analytics_mod.KINDS:
        app.get(f"/worlds/{{world_id}}/{kind}", response_model=AnalyticsResponse,
                tags=["analytics"], name=f"get_{kind}")(analytics_route(kind))

    # experiments

    @app.post("/experiments", response_model=ExperimentInfo, status_code=201,
              tags=["experiments"])
    async def create_experiment(body: ExperimentCreate, m: M):
        rec = await asyncio.to_thread(m.create_experiment, body)
        if body.initialize:
            for arm in rec["arms"]:
                for wid in arm["world_ids"]:
                    s = m.get(wid)
                    s.transition("init")
                    await wait(s.submit("init", revert=RunState.created))
        for arm, spec in zip(rec["arms"], body.arms, strict=True):
            for wid in arm["world_ids"]:
                for iv in spec.interventions:
                    m.get(wid).add_intervention(iv, allow_created=True)
        return rec

    @app.get("/experiments", response_model=list[ExperimentInfo], tags=["experiments"])
    async def list_experiments(m: M):
        return list(m.experiments.values())

    @app.get("/experiments/{experiment_id}", response_model=ExperimentInfo,
             tags=["experiments"])
    async def get_experiment(experiment_id: str, m: M):
        return m.experiment(experiment_id)

    # streaming

    @app.websocket("/worlds/{world_id}/stream")
    async def stream(ws: WebSocket, world_id: int, last_seq: int | None = None):
        m = holder["m"]
        s = m.sessions.get(world_id)
        if s is None:
            await ws.close(code=4404, reason="world not found")
            return
        await ws.accept()
        q, _mode = s.hub.subscribe(last_seq, asyncio.get_running_loop())
        client_msg = TypeAdapter(StreamClientMessage)

        async def sender():
            while True:
                batch = await q.get_batch()
                if not batch and q.closed:
                    return
                for _, data in batch:
                    await ws.send_text(data.decode())
                    q.sent += 1
                    q.bytes_sent += len(data)

        async def receiver():
            while True:
                text = await ws.receive_text()
                try:
                    msg = client_msg.validate_json(text)
                except ValueError:
                    continue
                if msg.type == "resync":
                    s.hub.request_keyframe(q)

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    log.debug("stream %s closed: %r", world_id, exc)
        finally:
            for t in tasks:
                t.cancel()
            s.hub.unsubscribe(q)
            with contextlib.suppress(Exception):
                await ws.close()

    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(title=app.title, version=app.version,
                             description=app.description, routes=app.routes)
        extra = TypeAdapter(StreamEnvelope).json_schema(ref_template="#/components/schemas/"
                                                        "{model}")
        defs = extra.pop("$defs", {})
        comps = schema.setdefault("components", {}).setdefault("schemas", {})
        comps.update(defs)
        comps["StreamEnvelope"] = extra
        comps["StreamClientMessage"] = TypeAdapter(StreamClientMessage).json_schema()
        schema["x-websocket"] = {
            "/worlds/{world_id}/stream": {
                "query": {"last_seq": "integer, optional: resume after this seq"},
                "server_messages": {"$ref": "#/components/schemas/StreamEnvelope"},
                "client_messages": {"$ref": "#/components/schemas/StreamClientMessage"},
            }
        }
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi
    return app


app = create_app()
