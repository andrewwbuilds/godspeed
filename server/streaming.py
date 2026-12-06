"""World stream hub: keyframes, deltas, bounded per-client queues, ring-buffer resync.

Every message is one JSON envelope::

    {schema_version, world_id, branch_id, seq, tick, server_time, kind, mock, data_label,
     payload}

``kind`` is ``snapshot`` (keyframe), ``delta``, ``events`` or ``status``. ``seq`` increases by
one per published message of a world. Numeric arrays inside payloads are packed as
``{"dtype", "shape", "b64"}`` (little-endian, row-major) so browsers decode them straight into
typed arrays; the profiling behind that choice is in docs/game/server.md.

Threading: ``publish_*`` run on the world's worker thread. Fan-out appends pre-encoded bytes to
each client's bounded deque and never waits on a socket. A client whose deque is full has it
replaced by one fresh keyframe (drop-to-keyframe), so a slow client costs the simulation one
keyframe encode at most per overflow, never a stall.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import orjson

from server.adapters.base import BirthBatch, EventBatch, RenderState

STREAM_SCHEMA_VERSION = "0.1.0"
FULL_GRID_FRACTION = 0.25


def pack(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    if a.dtype == np.int64:
        a = a.astype(np.int32)
    return {"dtype": a.dtype.name, "shape": list(a.shape),
            "b64": base64.b64encode(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
            .decode("ascii")}


def unpack(d: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d["dtype"]).newbyteorder("<")
                         ).reshape(d["shape"])


def keyframe_payload(rs: RenderState, status: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": status,
        "population": rs.population,
        "terrain": pack(rs.terrain),
        "resources": pack(rs.resources),
        "agents": {"ids": pack(rs.agent_ids), "pos": pack(rs.agent_pos),
                   "visual": pack(rs.agent_visual)},
        "objects": pack(rs.objects),
    }


def _grid_delta(prev: np.ndarray, cur: np.ndarray) -> dict[str, Any] | None:
    if prev.shape != cur.shape:
        return {"full": pack(cur)}
    changed = np.flatnonzero(prev.ravel() != cur.ravel())
    if not len(changed):
        return None
    if len(changed) > FULL_GRID_FRACTION * cur.size:
        return {"full": pack(cur)}
    return {"cells": pack(changed.astype(np.int32)), "values": pack(cur.ravel()[changed])}


def delta_payload(prev: RenderState, cur: RenderState) -> dict[str, Any]:
    ids_p, ids_c = prev.agent_ids, cur.agent_ids
    removed = np.setdiff1d(ids_p, ids_c, assume_unique=True)
    _, a, b = np.intersect1d(ids_p, ids_c, assume_unique=True, return_indices=True)
    changed = np.zeros(len(ids_c), bool)
    changed[~np.isin(ids_c, ids_p, assume_unique=True)] = True
    if len(b):
        diff = np.any(prev.agent_pos[a] != cur.agent_pos[b], axis=1)
        if prev.agent_visual.shape[1:] == cur.agent_visual.shape[1:]:
            diff |= np.any(prev.agent_visual[a] != cur.agent_visual[b], axis=1)
        else:
            diff[:] = True
        changed[b[diff]] = True
    up = np.flatnonzero(changed)
    return {
        "population": cur.population,
        "agents": {
            "upsert": {"ids": pack(ids_c[up]), "pos": pack(cur.agent_pos[up]),
                       "visual": pack(cur.agent_visual[up])},
            "removed": pack(removed),
        },
        "terrain": _grid_delta(prev.terrain, cur.terrain),
        "resources": _grid_delta(prev.resources, cur.resources),
    }


def events_payload(events: EventBatch, births: BirthBatch) -> dict[str, Any]:
    def ids(a):
        return [None if x < 0 else int(x) for x in a.tolist()]

    def loc(v):
        return [None if np.isnan(x) else float(x) for x in v.tolist()]

    return {
        "events": {
            "tick": events.tick.tolist(), "event_type": events.event_type,
            "agent_id": ids(events.agent_id), "target_id": ids(events.target_id),
            "row": loc(events.row), "col": loc(events.col), "payload": events.payload,
        },
        "births": {
            "tick": births.tick.tolist(), "parent_id": ids(births.parent_id),
            "offspring_id": births.offspring_id.tolist(),
            "offspring_slot": births.offspring_slot.tolist(),
        },
    }


class ClientQueue:
    def __init__(self, hub: StreamHub, maxsize: int, loop: asyncio.AbstractEventLoop | None):
        self.hub = hub
        self.maxsize = maxsize
        self.loop = loop
        self.items: collections.deque[tuple[int, bytes]] = collections.deque()
        self.event = asyncio.Event() if loop is not None else None
        self.sent = 0
        self.bytes_sent = 0
        self.dropped = 0
        self.keyframes = 0
        self.closed = False

    def _wake(self) -> None:
        if self.loop is not None and self.event is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.event.set)

    def _put(self, seq: int, data: bytes) -> None:
        if len(self.items) >= self.maxsize:
            self.dropped += len(self.items)
            self.hub.dropped_total += len(self.items)
            self.items.clear()
            self.items.append(self.hub._keyframe_locked())
            self.keyframes += 1
            self.hub.keyframes_total += 1
        else:
            self.items.append((seq, data))
        self._wake()

    def drain(self) -> list[tuple[int, bytes]]:
        with self.hub.lock:
            out = list(self.items)
            self.items.clear()
            if self.event is not None:
                self.event.clear()
        return out

    async def get_batch(self) -> list[tuple[int, bytes]]:
        while True:
            batch = self.drain()
            if batch or self.closed:
                return batch
            await self.event.wait()


class StreamHub:
    def __init__(self, world_id: int, ring_size: int = 1024, client_queue: int = 64,
                 envelope_extra: Callable[[], dict[str, Any]] | None = None):
        self.world_id = world_id
        self.lock = threading.Lock()
        self.seq = 0
        self.ring: collections.deque[tuple[int, bytes]] = collections.deque(maxlen=ring_size)
        self.client_queue = client_queue
        self.clients: set[ClientQueue] = set()
        self.branch_id = ""
        self.mock = True
        self.data_label = "SYNTHETIC"
        self.status: dict[str, Any] = {}
        self.latest: RenderState | None = None
        self._kf: tuple[int, bytes | None] | None = None
        self.dropped_total = 0
        self.keyframes_total = 0
        self.messages = 0
        self.bytes_encoded = 0
        self.encode_seconds = 0.0

    def configure(self, branch_id: str, mock: bool, data_label: str) -> None:
        with self.lock:
            self.branch_id, self.mock, self.data_label = branch_id, mock, data_label

    def _encode(self, payload: Any) -> bytes:
        t0 = time.perf_counter()
        data = orjson.dumps(payload)
        self.encode_seconds += time.perf_counter() - t0
        return data

    def _compose(self, seq: int, tick: int, kind: str, payload: bytes) -> bytes:
        """Wrap an already-encoded payload into the envelope (cheap; no re-encoding)."""
        head = self._head(seq, tick, kind)
        data = head + payload + b"}"
        self.bytes_encoded += len(data)
        return data

    def _head(self, seq: int, tick: int, kind: str) -> bytes:
        return (
            b'{"schema_version":"' + STREAM_SCHEMA_VERSION.encode() +
            b'","world_id":' + str(self.world_id).encode() +
            b',"branch_id":' + orjson.dumps(self.branch_id) +
            b',"seq":' + str(seq).encode() +
            b',"tick":' + str(tick).encode() +
            b',"server_time":' + repr(round(time.time(), 6)).encode() +
            b',"kind":"' + kind.encode() +
            b'","mock":' + (b"true" if self.mock else b"false") +
            b',"data_label":"' + self.data_label.encode() +
            b'","payload":'
        )

    def _publish_locked(self, tick: int, kind: str, payload: bytes) -> None:
        self.seq += 1
        data = self._compose(self.seq, tick, kind, payload)
        self.ring.append((self.seq, data))
        self.messages += 1
        for c in self.clients:
            c._put(self.seq, data)

    def _keyframe_locked(self) -> tuple[int, bytes]:
        """Keyframe envelope for the current seq. The payload is encoded at most once per tick."""
        if self.latest is None:
            payload = self._encode({"status": self.status})
            return self.seq, self._compose(self.seq, 0, "status", payload)
        tick = self.latest.tick
        if self._kf is None or self._kf[0] != tick or self._kf[1] is None:
            payload = self._encode(keyframe_payload(self.latest, self.status))
            self._kf = (tick, payload)
        return self.seq, self._compose(self.seq, tick, "snapshot", self._kf[1])

    def keyframe(self) -> tuple[int, bytes]:
        with self.lock:
            return self._keyframe_locked()

    def publish_keyframe(self, rs: RenderState) -> None:
        """Hard reset (init, restore, fork): every client gets a keyframe in sequence."""
        with self.lock:
            self.latest = rs
            payload = self._encode(keyframe_payload(rs, self.status))
            self._kf = (rs.tick, payload)
            self._publish_locked(rs.tick, "snapshot", payload)

    def publish_tick(self, rs: RenderState, events: EventBatch, births: BirthBatch) -> None:
        prev = self.latest
        delta = delta_payload(prev, rs) if prev is not None else None
        ev = events_payload(events, births) if (len(events) or len(births)) else None
        with self.lock:
            self.latest = rs
            if delta is None:
                self._kf = None
                self._publish_locked(rs.tick, "snapshot",
                                     self._encode(keyframe_payload(rs, self.status)))
            else:
                self._publish_locked(rs.tick, "delta", self._encode(delta))
            if ev is not None:
                self._publish_locked(rs.tick, "events", self._encode(ev))

    def publish_status(self, status: dict[str, Any]) -> None:
        with self.lock:
            self.status = status
            self._kf = None
            tick = int(status.get("tick", 0))
            self._publish_locked(tick, "status", self._encode({"status": status}))

    def subscribe(self, last_seq: int | None, loop: asyncio.AbstractEventLoop | None,
                  maxsize: int | None = None) -> tuple[ClientQueue, str]:
        """Register a client. Replays from the ring when possible, else sends a keyframe."""
        q = ClientQueue(self, maxsize or self.client_queue, loop)
        with self.lock:
            mode = "keyframe"
            if last_seq is not None and last_seq == self.seq:
                mode = "up_to_date"
            elif (last_seq is not None and self.ring and self.ring[0][0] <= last_seq + 1
                  and last_seq < self.seq):
                replay = [(s, d) for s, d in self.ring if s > last_seq]
                if len(replay) <= q.maxsize:
                    q.items.extend(replay)
                    mode = "replay"
            if mode == "keyframe":
                q.items.append(self._keyframe_locked())
                q.keyframes += 1
                self.keyframes_total += 1
            self.clients.add(q)
        q._wake()
        return q, mode

    def request_keyframe(self, q: ClientQueue) -> None:
        with self.lock:
            q.items.clear()
            q.items.append(self._keyframe_locked())
            q.keyframes += 1
            self.keyframes_total += 1
        q._wake()

    def unsubscribe(self, q: ClientQueue) -> None:
        with self.lock:
            q.closed = True
            self.clients.discard(q)
        q._wake()

    def close(self) -> None:
        with self.lock:
            clients = list(self.clients)
            self.clients.clear()
        for q in clients:
            q.closed = True
            q._wake()

    def stats(self) -> dict[str, Any]:
        with self.lock:
            return {
                "seq": self.seq, "clients": len(self.clients), "ring": len(self.ring),
                "messages": self.messages, "bytes_encoded": self.bytes_encoded,
                "encode_seconds": round(self.encode_seconds, 4),
                "dropped_messages": self.dropped_total,
                "keyframes_sent": self.keyframes_total,
            }
