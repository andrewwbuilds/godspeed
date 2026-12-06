from __future__ import annotations

import time

import numpy as np

from server.streaming import unpack


def make_world(client, **kw):
    body = {"seed": 7, "tick_rate_hz": None, "initialize": True, **kw}
    r = client.post("/worlds", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def wait_until(pred, timeout=10.0, interval=0.01):
    end = time.time() + timeout
    while time.time() < end:
        v = pred()
        if v:
            return v
        time.sleep(interval)
    raise AssertionError("condition not met in time")


class StreamMirror:
    """Client-side reconstruction of render state from stream messages."""

    def __init__(self):
        self.seq = None
        self.tick = None
        self.terrain = None
        self.resources = None
        self.agents: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.kinds: list[str] = []

    def apply(self, msg):
        self.kinds.append(msg["kind"])
        if self.seq is not None and msg["kind"] != "snapshot":
            assert msg["seq"] == self.seq + 1, (self.seq, msg["seq"])
        self.seq = msg["seq"]
        p = msg["payload"]
        if msg["kind"] == "snapshot":
            self.tick = msg["tick"]
            self.terrain = unpack(p["terrain"]).copy()
            self.resources = unpack(p["resources"]).copy()
            ids = unpack(p["agents"]["ids"])
            pos = unpack(p["agents"]["pos"])
            vis = unpack(p["agents"]["visual"])
            self.agents = {int(i): (pos[k].copy(), vis[k].copy()) for k, i in enumerate(ids)}
        elif msg["kind"] == "delta":
            self.tick = msg["tick"]
            for name in ("terrain", "resources"):
                d = p[name]
                if d is None:
                    continue
                arr = getattr(self, name)
                if d.get("full") is not None:
                    setattr(self, name, unpack(d["full"]).copy())
                else:
                    flat = arr.reshape(-1)
                    flat[unpack(d["cells"])] = unpack(d["values"])
            for i in unpack(p["agents"]["removed"]):
                self.agents.pop(int(i), None)
            up = p["agents"]["upsert"]
            ids, pos, vis = unpack(up["ids"]), unpack(up["pos"]), unpack(up["visual"])
            for k, i in enumerate(ids):
                self.agents[int(i)] = (pos[k].copy(), vis[k].copy())

    def equals_snapshot(self, snap) -> bool:
        p = snap["payload"]
        if snap["tick"] != self.tick:
            return False
        ids = unpack(p["agents"]["ids"])
        pos = unpack(p["agents"]["pos"])
        vis = unpack(p["agents"]["visual"])
        if sorted(self.agents) != sorted(int(i) for i in ids):
            return False
        for k, i in enumerate(ids):
            mp, mv = self.agents[int(i)]
            if not (np.array_equal(mp, pos[k]) and np.array_equal(mv, vis[k])):
                return False
        return np.array_equal(self.terrain, unpack(p["terrain"])) and np.array_equal(
            self.resources, unpack(p["resources"]))
