"""Keyframe size and per-tick stream bandwidth by map size x population (SYNTHETIC fixture data).

For each of map 64/128/256 x population 64/256/1024 a fixture world (policy=random) is created
and initialised through the HTTP API of a real uvicorn server, stepped through a warm-up, then a
test subscriber is attached directly to the world's StreamHub and the world is stepped N ticks
with POST /worlds/{id}/step. Every stream message the hub produced in those N ticks (delta,
events, status) is captured byte-for-byte. Keyframe size is the body of GET
/worlds/{id}/snapshot after the warm-up and after the N ticks.

Every message (and the keyframes) is then re-encoded in alternative formats from the same
decoded payload (server.streaming.unpack):

* json_b64      the server's format: orjson, numeric arrays as {dtype, shape, b64}
* json_lists    orjson, numeric arrays as plain JSON lists (ndarray.tolist())
* json_numpy    orjson OPT_SERIALIZE_NUMPY (lists, float32 printed at float32 precision)
* msgpack_b64   msgpack of the same dict (arrays still base64 strings)
* msgpack_bin   msgpack with arrays as raw little-endian bytes {dtype, shape, data}

and compressed with zlib level 6 per message (no context takeover) and with one raw-deflate
stream across all messages, Z_SYNC_FLUSH per message (permessage-deflate with context
takeover, the browser default). Encode time per message is the median of several repeats.
"""

from __future__ import annotations

import statistics
import time
import zlib
from collections import defaultdict
from typing import Any

import _common as C
import msgpack
import numpy as np
import orjson

from server.streaming import pack, unpack

FORMATS = ("json_b64", "json_lists", "json_numpy", "msgpack_b64", "msgpack_bin")


def _is_packed(o: Any) -> bool:
    return isinstance(o, dict) and len(o) == 3 and "b64" in o and "dtype" in o and "shape" in o


def to_numpy(o: Any) -> Any:
    if _is_packed(o):
        return np.ascontiguousarray(unpack(o)).astype(np.dtype(o["dtype"]))
    if isinstance(o, dict):
        return {k: to_numpy(v) for k, v in o.items()}
    if isinstance(o, list):
        return [to_numpy(v) for v in o]
    return o


def walk(o: Any, f) -> Any:
    if isinstance(o, np.ndarray):
        return f(o)
    if isinstance(o, dict):
        return {k: walk(v, f) for k, v in o.items()}
    if isinstance(o, list):
        return [walk(v, f) for v in o]
    return o


def _bin(a: np.ndarray) -> dict[str, Any]:
    return {"dtype": a.dtype.name, "shape": list(a.shape),
            "data": a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()}


ENCODERS = {
    "json_b64": lambda o: orjson.dumps(walk(o, pack)),
    "json_lists": lambda o: orjson.dumps(walk(o, lambda a: a.tolist())),
    "json_numpy": lambda o: orjson.dumps(o, option=orjson.OPT_SERIALIZE_NUMPY),
    "msgpack_b64": lambda o: msgpack.packb(walk(o, pack)),
    "msgpack_bin": lambda o: msgpack.packb(walk(o, _bin)),
}


def timed(fn, arg, repeats: int) -> tuple[Any, float]:
    ts, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn(arg)
        ts.append(time.perf_counter() - t)
    return out, statistics.median(ts)


def analyse(datas: list[bytes], repeats: int) -> list[dict[str, Any]]:
    """Per message: raw/zlib sizes and encode times in every format, plus a shared deflate."""
    streams = {f: zlib.compressobj(6, zlib.DEFLATED, -15) for f in FORMATS}
    rows = []
    for data in datas:
        env = orjson.loads(data)
        tree = to_numpy(env)
        row: dict[str, Any] = {"kind": env["kind"], "tick": env["tick"], "server_bytes": len(data)}
        for f in FORMATS:
            enc, t_enc = timed(ENCODERS[f], tree, repeats)
            z, t_z = timed(lambda b: zlib.compress(b, 6), enc, repeats)
            s = streams[f]
            pmd = s.compress(enc) + s.flush(zlib.Z_SYNC_FLUSH)
            row[f] = {"bytes": len(enc), "zlib6_bytes": len(z), "pmd_stream_bytes": len(pmd) - 4,
                      "encode_ms": t_enc * 1000, "zlib6_ms": t_z * 1000}
        rows.append(row)
    return rows


def _delta_full_counts(datas: list[bytes]) -> dict[str, int]:
    n = {"deltas": 0, "terrain_full": 0, "resources_full": 0, "resources_cells": 0,
         "resources_none": 0}
    for d in datas:
        env = orjson.loads(d)
        if env["kind"] != "delta":
            continue
        n["deltas"] += 1
        p = env["payload"]
        if p.get("terrain") and "full" in p["terrain"]:
            n["terrain_full"] += 1
        res = p.get("resources")
        if res is None:
            n["resources_none"] += 1
        elif "full" in res:
            n["resources_full"] += 1
        else:
            n["resources_cells"] += 1
    return n


def measure_phase(srv: C.ServerThread, http: Any, wid: int, phase: str, ticks: int,
                  repeats: int) -> dict[str, Any]:
    sess = srv.manager.sessions[wid]
    kf0 = http.get(f"/worlds/{wid}/snapshot")
    kf0.raise_for_status()
    q, _ = sess.hub.subscribe(None, None, maxsize=10**9)
    q.drain()
    tick0 = sess.tick
    enc0 = sess.hub.encode_seconds
    t = time.perf_counter()
    http.post(f"/worlds/{wid}/step", json={"ticks": ticks}).raise_for_status()
    step_s = time.perf_counter() - t
    enc_s = sess.hub.encode_seconds - enc0
    msgs = [d for _, d in q.drain()]
    sess.hub.unsubscribe(q)
    kf1 = http.get(f"/worlds/{wid}/snapshot")
    kf1.raise_for_status()
    kf_get_ms = []
    for _ in range(max(3, repeats)):
        t = time.perf_counter()
        http.get(f"/worlds/{wid}/snapshot").raise_for_status()
        kf_get_ms.append((time.perf_counter() - t) * 1000)
    pop_end = http.get(f"/worlds/{wid}").json()["population"]

    per_msg = analyse(msgs, repeats)
    kf_rows = analyse([kf1.content], repeats)
    in_range = [m for m in per_msg if tick0 < m["tick"] <= tick0 + ticks]
    per_tick: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for m in in_range:
        per_tick["server"][m["tick"]] += m["server_bytes"]
        per_tick[f"server.{m['kind']}"][m["tick"]] += m["server_bytes"]
        for f in FORMATS:
            for k in ("bytes", "zlib6_bytes", "pmd_stream_bytes"):
                per_tick[f"{f}.{k}"][m["tick"]] += m[f][k]
    tick_ids = range(tick0 + 1, tick0 + ticks + 1)
    per_tick_lists = {k: [v.get(i, 0) for i in tick_ids] for k, v in per_tick.items()}
    kinds: dict[str, int] = defaultdict(int)
    for m in in_range:
        kinds[m["kind"]] += 1
    fmt_summary = {}
    for f in FORMATS:
        enc_ms = [m[f]["encode_ms"] for m in in_range]
        z_ms = [m[f]["zlib6_ms"] for m in in_range]
        b = C.summarize(per_tick_lists[f"{f}.bytes"])
        z = C.summarize(per_tick_lists[f"{f}.zlib6_bytes"])
        pmd = C.summarize(per_tick_lists[f"{f}.pmd_stream_bytes"])
        fmt_summary[f] = {
            "bytes_per_tick_mean": b["mean"], "bytes_per_tick_p95": b["p95"],
            "zlib6_bytes_per_tick_mean": z["mean"], "zlib6_bytes_per_tick_p95": z["p95"],
            "pmd_stream_bytes_per_tick_mean": pmd["mean"],
            "zlib6_ratio": b["mean"] / z["mean"] if z["mean"] else None,
            "pmd_stream_ratio": b["mean"] / pmd["mean"] if pmd["mean"] else None,
            "encode_ms_per_message_mean": statistics.fmean(enc_ms) if enc_ms else None,
            "encode_ms_per_message_p95": C.pct(enc_ms, 95) if enc_ms else None,
            "encode_ms_per_tick_mean": sum(enc_ms) / ticks,
            "zlib6_ms_per_tick_mean": sum(z_ms) / ticks,
            "keyframe_bytes": kf_rows[0][f]["bytes"],
            "keyframe_zlib6_bytes": kf_rows[0][f]["zlib6_bytes"],
            "keyframe_encode_ms": kf_rows[0][f]["encode_ms"],
        }
    srv_tick = C.summarize(per_tick_lists["server"])
    by_kind = {k.split(".", 1)[1]: statistics.fmean(v) for k, v in per_tick_lists.items()
               if k.startswith("server.")}
    return {
        "phase": phase, "ticks": ticks, "tick_start": tick0, "population_end": pop_end,
        "keyframe_http_bytes_start": len(kf0.content),
        "keyframe_http_bytes_end": len(kf1.content),
        "keyframe_hub_bytes_end": kf_rows[0]["server_bytes"],
        "keyframe_get_ms": kf_get_ms,
        "keyframe_get_ms_median": statistics.median(kf_get_ms),
        "messages": len(in_range), "message_kinds": dict(kinds),
        "delta_grid_modes": _delta_full_counts(msgs),
        "server_bytes_per_tick": srv_tick,
        "server_bytes_per_tick_by_kind_mean": by_kind,
        "bandwidth_bytes_per_s_at_10hz": srv_tick["mean"] * 10,
        "bandwidth_bytes_per_s_at_30hz": srv_tick["mean"] * 30,
        "bandwidth_p95_bytes_per_s_at_30hz": srv_tick["p95"] * 30,
        "server_encode_ms_per_tick": enc_s * 1000 / ticks,
        "step_wall_ms_per_tick": step_s * 1000 / ticks,
        "formats": fmt_summary,
        "keyframe_formats": kf_rows[0],
        "per_tick_bytes": per_tick_lists,
    }


def run_combo(srv: C.ServerThread, http: Any, size: int, pop: int, seed: int,
              phases: list[tuple[str, int]], ticks: int, repeats: int) -> list[dict[str, Any]]:
    body = {"name": "bench-snapshot", "adapter": "fixture", "policy": "random", "height": size,
            "width": size, "population": pop, "seed": seed, "tick_rate_hz": None,
            "initialize": True}
    r = http.post("/worlds", json=body)
    r.raise_for_status()
    wid = r.json()["world_id"]
    sess = srv.manager.sessions[wid]
    out = []
    for phase, start in phases:
        if start > sess.tick:
            http.post(f"/worlds/{wid}/step", json={"ticks": start - sess.tick}).raise_for_status()
        out.append({"map": size, "population_config": pop,
                    **measure_phase(srv, http, wid, phase, ticks, repeats)})
    http.delete(f"/worlds/{wid}").raise_for_status()
    return out


def main() -> None:
    import httpx

    args = C.parser("bench_snapshot", __doc__).parse_args()
    started = time.time()
    maps = [64, 128, 256]
    pops = [64, 256, 1024]
    phases = [("early", 20), ("late", 200)] if args.quick else [("early", 50), ("late", 1000)]
    ticks = 40 if args.quick else 200
    repeats = 1 if args.quick else 5
    raw = []
    with C.ServerThread() as srv, httpx.Client(base_url=srv.base, timeout=600) as http:
        for size in maps:
            for pop in pops:
                for r in run_combo(srv, http, size, pop, args.seed, phases, ticks, repeats):
                    raw.append(r)
                    f = r["formats"]
                    print(f"map={size} pop={pop} {r['phase']} "
                          f"kf={r['keyframe_http_bytes_end']} "
                          f"tick_mean={r['server_bytes_per_tick']['mean']:.0f} "
                          f"lists={f['json_lists']['bytes_per_tick_mean']:.0f} "
                          f"mp_bin={f['msgpack_bin']['bytes_per_tick_mean']:.0f} "
                          f"zlib={f['json_b64']['zlib6_bytes_per_tick_mean']:.0f} "
                          f"pmd={f['json_b64']['pmd_stream_bytes_per_tick_mean']:.0f}",
                          flush=True)
        server_desc = srv.describe()
    summary = []
    for r in raw:
        row = {"map": r["map"], "population_config": r["population_config"],
               "phase": r["phase"], "tick_start": r["tick_start"],
               "population_end": r["population_end"],
               "keyframe_bytes": r["keyframe_http_bytes_end"],
               "keyframe_get_ms_median": r["keyframe_get_ms_median"],
               "bytes_per_tick_mean": r["server_bytes_per_tick"]["mean"],
               "bytes_per_tick_p95": r["server_bytes_per_tick"]["p95"],
               "kbit_per_s_at_10hz": r["bandwidth_bytes_per_s_at_10hz"] * 8 / 1000,
               "kbit_per_s_at_30hz": r["bandwidth_bytes_per_s_at_30hz"] * 8 / 1000,
               "resources_full_fraction": (r["delta_grid_modes"]["resources_full"]
                                           / max(1, r["delta_grid_modes"]["deltas"])),
               "events_bytes_per_tick_mean": r["server_bytes_per_tick_by_kind_mean"].get(
                   "events", 0.0),
               "delta_bytes_per_tick_mean": r["server_bytes_per_tick_by_kind_mean"].get(
                   "delta", 0.0),
               "server_encode_ms_per_tick": r["server_encode_ms_per_tick"]}
        for f in FORMATS:
            s = r["formats"][f]
            row[f] = {k: s[k] for k in ("bytes_per_tick_mean", "zlib6_bytes_per_tick_mean",
                                        "pmd_stream_bytes_per_tick_mean", "zlib6_ratio",
                                        "encode_ms_per_tick_mean", "zlib6_ms_per_tick_mean",
                                        "encode_ms_per_message_mean", "keyframe_bytes",
                                        "keyframe_zlib6_bytes", "keyframe_encode_ms")}
        summary.append(row)
    config = {"maps": maps, "populations": pops,
              "phases": {name: f"measure {ticks} ticks starting at tick {start}"
                         for name, start in phases}, "ticks": ticks,
              "timing_repeats": repeats, "adapter": "fixture", "policy": "random",
              "formats": list(FORMATS), "zlib_level": 6, **server_desc}
    notes = [
        "bytes_per_tick = all stream messages (delta + events + status) the hub published for "
        "that tick, as encoded by the server (json_b64).",
        "Phases: 'early' starts at tick 50 while fixture food is still regrowing (most food "
        "cells change quantised level every ~2 ticks); 'late' starts at tick 1000.",
        "Bandwidth at 10/30 ticks/s = mean bytes per tick x rate (one client, before transport "
        "compression).",
        "encode_ms for alternative formats starts from decoded numpy arrays, so json_b64 "
        "includes base64 packing; server_encode_ms_per_tick is the hub's own orjson time.",
        "pmd_stream = one raw deflate stream (level 6, 32 KiB window) over all messages with "
        "Z_SYNC_FLUSH per message, like permessage-deflate with context takeover.",
    ]
    C.write_result(args, "bench_snapshot", config, raw, summary, started, notes)


if __name__ == "__main__":
    main()
