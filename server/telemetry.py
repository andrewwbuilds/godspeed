"""Movement telemetry derived from render states (configurable granularity).

Movement is the highest-frequency signal, so it is sampled or aggregated by default; every
other event type is stored in full. Modes:

* ``off``: no movement rows.
* ``full``: one ``move`` row per agent per tick it changed cell.
* ``sampled``: one ``position_sample`` row per living agent every ``every`` ticks.
* ``aggregated``: one ``movement_summary`` row per agent every ``every`` ticks with path length,
  net displacement and ticks observed in the window.
"""

from __future__ import annotations

import numpy as np

from server.adapters.base import EventBatch, RenderState


class MovementTelemetry:
    def __init__(self, mode: str, every: int):
        if mode not in ("off", "full", "sampled", "aggregated"):
            raise ValueError(f"unknown movement telemetry mode {mode!r}")
        self.mode = mode
        self.every = max(1, int(every))
        self.reset()

    def reset(self) -> None:
        self.prev_ids = np.zeros(0, np.int64)
        self.prev_pos = np.zeros((0, 2), np.float32)
        self.acc_ids = np.zeros(0, np.int64)
        self.acc_dist = np.zeros(0, np.float64)
        self.acc_start = np.zeros((0, 2), np.float32)
        self.acc_ticks = np.zeros(0, np.int64)
        self.acc_last = np.zeros((0, 2), np.float32)

    def prime(self, rs: RenderState) -> None:
        self.reset()
        self.prev_ids, self.prev_pos = rs.agent_ids.copy(), rs.agent_pos.copy()
        self.acc_ids = rs.agent_ids.copy()
        self.acc_dist = np.zeros(len(rs.agent_ids))
        self.acc_start = rs.agent_pos.copy()
        self.acc_ticks = np.zeros(len(rs.agent_ids), np.int64)
        self.acc_last = rs.agent_pos.copy()

    def observe(self, rs: RenderState) -> EventBatch:
        if self.mode == "off":
            return EventBatch.empty()
        ids, pos, tick = rs.agent_ids, rs.agent_pos, rs.tick
        out = EventBatch.empty()
        if self.mode == "full":
            _, a, b = np.intersect1d(self.prev_ids, ids, assume_unique=True, return_indices=True)
            moved = np.any(self.prev_pos[a] != pos[b], axis=1)
            a, b = a[moved], b[moved]
            if len(b):
                out = EventBatch.build(
                    tick, "move", agent_id=ids[b], row=pos[b, 0], col=pos[b, 1],
                    payload=[{"from_row": float(r), "from_col": float(c)}
                             for r, c in self.prev_pos[a]],
                )
        elif self.mode == "sampled":
            if tick % self.every == 0 and len(ids):
                out = EventBatch.build(tick, "position_sample", agent_id=ids, row=pos[:, 0],
                                       col=pos[:, 1])
        else:
            self._accumulate(ids, pos)
            if tick % self.every == 0 and len(self.acc_ids):
                keep = self.acc_ticks > 0
                aid, dist = self.acc_ids[keep], self.acc_dist[keep]
                start, nt = self.acc_start[keep], self.acc_ticks[keep]
                end = self.acc_last[keep]
                out = EventBatch.build(
                    tick, "movement_summary", agent_id=aid, row=end[:, 0], col=end[:, 1],
                    payload=[
                        {"path_length": round(float(d), 3), "net_drow": float(e[0] - s[0]),
                         "net_dcol": float(e[1] - s[1]), "ticks": int(t), "window": self.every}
                        for d, s, e, t in zip(dist, start, end, nt, strict=True)
                    ],
                )
                self.acc_ids = ids.copy()
                self.acc_dist = np.zeros(len(ids))
                self.acc_start = pos.copy()
                self.acc_ticks = np.zeros(len(ids), np.int64)
                self.acc_last = pos.copy()
        self.prev_ids, self.prev_pos = ids.copy(), pos.copy()
        return out

    def _accumulate(self, ids: np.ndarray, pos: np.ndarray) -> None:
        _, a, b = np.intersect1d(self.prev_ids, ids, assume_unique=True, return_indices=True)
        step = np.abs(pos[b] - self.prev_pos[a]).max(axis=1)
        merged = np.union1d(self.acc_ids, ids)
        dist = np.zeros(len(merged))
        start = np.zeros((len(merged), 2), np.float32)
        nt = np.zeros(len(merged), np.int64)
        last = np.zeros((len(merged), 2), np.float32)
        if len(self.acc_ids):
            k = np.searchsorted(merged, self.acc_ids)
            dist[k], start[k], nt[k] = self.acc_dist, self.acc_start, self.acc_ticks
            last[k] = self.acc_last
        new = ~np.isin(merged, self.acc_ids, assume_unique=True)
        if new.any():
            k = np.searchsorted(ids, merged[new])
            start[new] = pos[k]
        k = np.searchsorted(merged, ids[b])
        dist[k] += step
        cur = np.searchsorted(merged, ids)
        nt[cur] += 1
        last[cur] = pos
        self.acc_ids, self.acc_dist, self.acc_start, self.acc_ticks = merged, dist, start, nt
        self.acc_last = last
