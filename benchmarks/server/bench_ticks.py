"""Tick throughput of a live world with 0, 1 and 10 WebSocket clients (SYNTHETIC fixture data).

A real uvicorn server runs create_app(Settings) in a thread of this process. Each case creates
a fixture world (policy=random, tick_rate_hz=null, i.e. as fast as possible), connects the
WebSocket clients, starts the world, waits a warm-up, then measures ticks/s from
GET /worlds/{id} stats.ticks_total deltas over a fixed wall window. Clients run in separate
processes (websockets library) so their decode work does not share the server's GIL; they still
share this machine's CPUs. Per-client messages/s and bytes/s are counted client-side (payload
bytes after permessage-deflate decompression). The slow-client case connects one normal client
and one that sleeps 200 ms per message, and reports the server's dropped_messages and
keyframes_sent counters.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import re
import statistics
import threading
import time
from typing import Any

import _common as C

SEQ_RE = re.compile(r'"seq":(\d+)')
TIME_RE = re.compile(r'"server_time":([0-9.eE+-]+)')
CASES = [
    {"case": "clients_0", "normal": 0, "slow": 0, "compression": "deflate"},
    {"case": "clients_1", "normal": 1, "slow": 0, "compression": "deflate"},
    {"case": "clients_10", "normal": 10, "slow": 0, "compression": "deflate"},
    {"case": "clients_10_no_deflate", "normal": 10, "slow": 0, "compression": None},
    {"case": "slow_1_plus_1", "normal": 1, "slow": 1, "compression": "deflate"},
    {"case": "clients_10_at_30hz", "normal": 10, "slow": 0, "compression": "deflate",
     "tick_rate_hz": 30.0},
]


async def _client(url: str, slow: bool, compression: str | None, stop: Any) -> dict[str, Any]:
    import websockets

    times: list[float] = []
    sizes: list[int] = []
    lags: list[float] = []
    keyframes = 0
    seq_gaps = 0
    last_seq = None
    async with websockets.connect(url, max_size=None, compression=compression,
                                  ping_interval=None, open_timeout=30) as ws:
        ext = [type(e).__name__ for e in getattr(ws.protocol, "extensions", [])]
        while not stop.is_set():
            try:
                msg = await asyncio.wait_for(ws.recv(), 0.25)
            except TimeoutError:
                continue
            now = time.time()
            times.append(time.monotonic())
            sizes.append(len(msg))
            head = msg[:400] if isinstance(msg, str) else msg[:400].decode("ascii", "ignore")
            mt = TIME_RE.search(head)
            lags.append(now - float(mt.group(1)) if mt else float("nan"))
            if '"kind":"snapshot"' in head:
                keyframes += 1
            m = SEQ_RE.search(head)
            if m:
                seq = int(m.group(1))
                if last_seq is not None and seq > last_seq + 1:
                    seq_gaps += seq - last_seq - 1
                last_seq = seq
            if slow:
                await asyncio.sleep(0.2)
    return {"slow": slow, "extensions": ext, "times": times, "sizes": sizes, "lags": lags,
            "keyframes_received": keyframes, "seq_gap_messages": seq_gaps}


def _client_proc(url: str, specs: list[bool], compression: str | None, stop: Any,
                 out: Any) -> None:
    async def main():
        return await asyncio.gather(*[_client(url, s, compression, stop) for s in specs])

    out.put(asyncio.run(main()))


def _window(cl: dict[str, Any], t0: float, t1: float) -> dict[str, Any]:
    n = b = 0
    lags = []
    for t, s, lag in zip(cl["times"], cl["sizes"], cl["lags"], strict=True):
        if t0 <= t < t1:
            n += 1
            b += s
            lags.append(lag * 1000)
    dt = t1 - t0
    lag_s = C.summarize(x for x in lags if x == x)
    return {"slow": cl["slow"], "extensions": cl["extensions"], "messages": n, "bytes": b,
            "messages_per_s": n / dt, "bytes_per_s": b / dt,
            "lag_ms_p50": lag_s["median"], "lag_ms_p95": lag_s["p95"], "lag_ms_max": lag_s["max"],
            "messages_total": len(cl["times"]), "bytes_total": sum(cl["sizes"]),
            "keyframes_received": cl["keyframes_received"],
            "seq_gap_messages": cl["seq_gap_messages"]}


def _poll(http: Any, wid: int, stop: threading.Event, out: list[dict[str, Any]]) -> None:
    while not stop.is_set():
        a = time.monotonic()
        try:
            info = http.get(f"/worlds/{wid}").json()
        except Exception as exc:  # noqa: BLE001
            out.append({"start": a, "end": time.monotonic(), "error": repr(exc)})
            continue
        b = time.monotonic()
        out.append({"start": a, "end": b, "ticks_total": info["stats"]["ticks_total"]})
        stop.wait(0.25)


def _get_rate(polls: list[dict[str, Any]], t0: float, t1: float) -> float | None:
    ok = [p for p in polls if "ticks_total" in p and t0 <= p["start"] and p["end"] <= t1]
    if len(ok) < 2:
        return None
    first, last = ok[0], ok[-1]
    mid0, mid1 = (first["start"] + first["end"]) / 2, (last["start"] + last["end"]) / 2
    return (last["ticks_total"] - first["ticks_total"]) / (mid1 - mid0) if mid1 > mid0 else None


def run_case(srv: C.ServerThread, http: Any, size: int, pop: int, case: dict[str, Any],
             seed: int, warmup: float, window: float) -> dict[str, Any]:
    import httpx

    rate = case.get("tick_rate_hz")
    body = {"name": f"bench-ticks-{case['case']}", "adapter": "fixture", "policy": "random",
            "height": size, "width": size, "population": pop, "seed": seed,
            "tick_rate_hz": rate, "initialize": True}
    r = http.post("/worlds", json=body)
    r.raise_for_status()
    wid = r.json()["world_id"]
    sess = srv.manager.sessions[wid]
    specs = [False] * case["normal"] + [True] * case["slow"]
    nproc = min(len(specs), 2)
    groups = [specs[i::nproc] for i in range(nproc)] if nproc else []
    ctx = mp.get_context("spawn")
    stop, out = ctx.Event(), ctx.Queue()
    url = f"{srv.ws_base}/worlds/{wid}/stream"
    procs = [ctx.Process(target=_client_proc, args=(url, g, case["compression"], stop, out))
             for g in groups]
    for p in procs:
        p.start()
    deadline = time.monotonic() + 60
    while sess.hub.stats()["clients"] < len(specs):
        if time.monotonic() > deadline:
            raise RuntimeError("clients did not connect")
        time.sleep(0.05)
    http.post(f"/worlds/{wid}/start").raise_for_status()

    def read():
        with sess.hub.lock:
            pc = [{"sent": q.sent, "bytes_sent": q.bytes_sent, "dropped": q.dropped,
                   "keyframes": q.keyframes, "queued": len(q.items)} for q in sess.hub.clients]
        return time.monotonic(), sess.stats(), sess.population, sess.hub.encode_seconds, pc

    polls: list[dict[str, Any]] = []
    pstop = threading.Event()
    with httpx.Client(base_url=srv.base, timeout=600) as poll_http:
        poller = threading.Thread(target=_poll, args=(poll_http, wid, pstop, polls), daemon=True)
        poller.start()
        time.sleep(warmup)
        t0, st0, pop0, enc0, pc0 = read()
        time.sleep(window)
        t1, st1, pop1, enc1, pc1 = read()
        pstop.set()
        stop.set()
        clients = []
        for _ in procs:
            clients.extend(out.get(timeout=120))
        for p in procs:
            p.join(timeout=30)
        poller.join(timeout=600)
    http.post(f"/worlds/{wid}/pause").raise_for_status()
    http.delete(f"/worlds/{wid}").raise_for_status()

    dt = t1 - t0
    ticks = st1["ticks_total"] - st0["ticks_total"]
    lat = [(p["end"] - p["start"]) * 1000 for p in polls if "ticks_total" in p]
    return {
        "map": size, "population_config": pop, **case, "tick_rate_hz": rate,
        "window_s": dt, "ticks": ticks, "ticks_per_s": ticks / dt,
        "ticks_per_s_via_get": _get_rate(polls, t0, t1),
        "server_ticks_per_second_rolling": st1["ticks_per_second"],
        "last_tick_ms": st1["last_tick_ms"],
        "population_start": pop0, "population_end": pop1,
        "stream_messages_per_s": (st1["stream_messages"] - st0["stream_messages"]) / dt,
        "stream_bytes_encoded_per_s": (st1["stream_bytes"] - st0["stream_bytes"]) / dt,
        "encode_seconds_per_s": (enc1 - enc0) / dt,
        "dropped_messages_window": st1["dropped_messages"] - st0["dropped_messages"],
        "keyframes_sent_window": st1["keyframes_sent"] - st0["keyframes_sent"],
        "dropped_messages_total": st1["dropped_messages"],
        "keyframes_sent_total": st1["keyframes_sent"],
        "server_per_client_start": pc0, "server_per_client_end": pc1,
        "get_world_latency_ms": lat, "get_world_polls": len(lat),
        "clients": [_window(c, t0, t1) for c in clients],
    }


def _med(values: Any) -> float | None:
    v = [x for x in values if x is not None]
    return statistics.median(v) if v else None


def summarize(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(r["map"], r["population_config"], r["case"]) for r in runs},
                  key=lambda k: (k[0], k[1], [c["case"] for c in CASES].index(k[2])))
    for size, pop, case in keys:
        rs = [r for r in runs if (r["map"], r["population_config"], r["case"]) == (size, pop, case)]
        normal = [c for r in rs for c in r["clients"] if not c["slow"]]
        slow = [c for r in rs for c in r["clients"] if c["slow"]]
        lat = [x for r in rs for x in r["get_world_latency_ms"]] or [float("nan")]
        via_get = [r["ticks_per_s_via_get"] for r in rs if r["ticks_per_s_via_get"] is not None]
        row = {
            "map": size, "population_config": pop, "case": case, "repeats": len(rs),
            "ticks_per_s_median": statistics.median(r["ticks_per_s"] for r in rs),
            "ticks_per_s_min": min(r["ticks_per_s"] for r in rs),
            "ticks_per_s_max": max(r["ticks_per_s"] for r in rs),
            "population_end_median": statistics.median(r["population_end"] for r in rs),
            "last_tick_ms_median": statistics.median(r["last_tick_ms"] for r in rs),
            "encode_cpu_fraction_median": statistics.median(
                r["encode_seconds_per_s"] for r in rs),
            "server_encoded_mb_per_s_median": statistics.median(
                r["stream_bytes_encoded_per_s"] for r in rs) / 1e6,
            "ticks_per_s_via_get_median": statistics.median(via_get) if via_get else None,
            "tick_rate_hz": rs[0]["tick_rate_hz"],
            "get_world_latency_ms_p50": C.pct(lat, 50),
            "get_world_latency_ms_p95": C.pct(lat, 95),
            "get_world_latency_ms_max": max(lat),
            "dropped_messages_window_median": statistics.median(
                r["dropped_messages_window"] for r in rs),
            "keyframes_sent_window_median": statistics.median(
                r["keyframes_sent_window"] for r in rs),
        }
        if normal:
            row["normal_client_msgs_per_s_mean"] = statistics.fmean(
                c["messages_per_s"] for c in normal)
            row["normal_client_mb_per_s_mean"] = statistics.fmean(
                c["bytes_per_s"] for c in normal) / 1e6
            row["normal_client_seq_gap_messages_mean"] = statistics.fmean(
                c["seq_gap_messages"] for c in normal)
            row["normal_client_extensions"] = normal[0]["extensions"]
            row["normal_client_lag_ms_p50_median"] = _med(c["lag_ms_p50"] for c in normal)
            row["normal_client_lag_ms_p95_median"] = _med(c["lag_ms_p95"] for c in normal)
        if slow:
            row["slow_client_msgs_per_s_mean"] = statistics.fmean(
                c["messages_per_s"] for c in slow)
            row["slow_client_keyframes_received_mean"] = statistics.fmean(
                c["keyframes_received"] for c in slow)
            row["slow_client_seq_gap_messages_mean"] = statistics.fmean(
                c["seq_gap_messages"] for c in slow)
            row["slow_client_lag_ms_p50_median"] = _med(c["lag_ms_p50"] for c in slow)
            row["slow_client_lag_ms_max"] = max(
                (c["lag_ms_max"] for c in slow if c["lag_ms_max"] is not None), default=None)
        out.append(row)
    return out


def main() -> None:
    import httpx

    args = C.parser("bench_ticks", __doc__).parse_args()
    started = time.time()
    maps = [64, 128]
    pops = [64, 256]
    window = 2.0 if args.quick else 5.0
    warmup = 0.5 if args.quick else 1.0
    repeats = 1 if args.quick else 3
    runs = []
    with C.ServerThread() as srv, httpx.Client(base_url=srv.base, timeout=600) as http:
        for size in maps:
            for pop in pops:
                for case in CASES:
                    for rep in range(repeats):
                        r = run_case(srv, http, size, pop, case, args.seed, warmup, window)
                        r["repeat"] = rep
                        runs.append(r)
                        print(f"map={size} pop={pop} {case['case']:<22} rep={rep} "
                              f"ticks/s={r['ticks_per_s']:8.1f} pop_end={r['population_end']} "
                              f"dropped={r['dropped_messages_window']} "
                              f"kf={r['keyframes_sent_window']} "
                              + " ".join(f"{c['messages_per_s']:.0f}msg/s" for c in r["clients"]),
                              flush=True)
        server_desc = srv.describe()
    config = {
        "maps": maps, "populations": pops, "cases": CASES, "window_s": window,
        "warmup_s": warmup, "repeats": repeats, "adapter": "fixture", "policy": "random",
        "tick_rate_hz": "null (as fast as possible) unless the case sets tick_rate_hz",
        "client_queue": 64, "stream_ring": 1024,
        "client_processes": "min(n_clients, 2) spawn processes, asyncio clients",
        "slow_client_sleep_s": 0.2, **server_desc,
    }
    notes = [
        "ticks_per_s = delta of stats.ticks_total (WorldSession.stats(), the value GET "
        "/worlds/{id} serves) read in-process at the exact window edges. ticks_per_s_via_get "
        "uses GET /worlds/{id} polls (every 0.25 s) inside the window; it is None when the event "
        "loop is so saturated that fewer than two GETs completed in the window.",
        "get_world_latency_ms: latency of every GET /worlds/{id} poll from world start until "
        "the poller stopped (each poll waits 0.25 s after the previous one returned).",
        "lag_ms: client receive time minus envelope server_time (staleness of the data shown).",
        "Client bytes are WebSocket payload bytes after permessage-deflate decompression.",
        "Server, client processes and the event-store writer share the same 4 vCPUs.",
        "Fixture population grows toward capacity (2x configured population); see "
        "population_end.",
    ]
    C.write_result(args, "bench_ticks", config, runs, summarize(runs), started, notes)


if __name__ == "__main__":
    main()
