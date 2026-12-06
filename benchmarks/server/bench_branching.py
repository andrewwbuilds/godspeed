"""Checkpoint, restore and fork latency and checkpoint size via the HTTP API (SYNTHETIC data).

For each of map 64/128/256 x population 64/256/1024 a fixture world (policy=random) is created
and initialised on a real uvicorn server, stepped through a warm-up, and then, repeated R times:

* POST /worlds/{id}/checkpoints  wall time, manifest size_bytes and bytes on disk
* POST /worlds/{id}/restore      wall time (restore in place: new branch, same world)
* POST /worlds/{id}/fork         wall time (new world initialised from the checkpoint)

The world steps a few ticks between repeats so each checkpoint is new. On the first repeat the
restored world's and the fork's keyframes are compared with the keyframe at checkpoint time
(render arrays must be identical) as a sanity check. Times are client-observed HTTP latency.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

import _common as C
import numpy as np
import orjson

from server.streaming import unpack


def render_arrays(body: bytes) -> dict[str, np.ndarray]:
    p = orjson.loads(body)["payload"]
    return {"terrain": unpack(p["terrain"]), "resources": unpack(p["resources"]),
            "ids": unpack(p["agents"]["ids"]), "pos": unpack(p["agents"]["pos"]),
            "visual": unpack(p["agents"]["visual"]), "tick": np.array(orjson.loads(body)["tick"])}


def same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return all(a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in a)


def timed(fn, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    t = time.perf_counter()
    r = fn(*args, **kwargs)
    dt = (time.perf_counter() - t) * 1000
    r.raise_for_status()
    return r, dt


def run_combo(srv: C.ServerThread, http: Any, size: int, pop: int, seed: int, warmup: int,
              repeats: int, between: int) -> dict[str, Any]:
    body = {"name": "bench-branching", "adapter": "fixture", "policy": "random",
            "height": size, "width": size, "population": pop, "seed": seed,
            "tick_rate_hz": None, "initialize": True}
    r = http.post("/worlds", json=body)
    r.raise_for_status()
    wid = r.json()["world_id"]
    http.post(f"/worlds/{wid}/step", json={"ticks": warmup}).raise_for_status()
    reps = []
    checks: dict[str, Any] = {}
    for i in range(repeats):
        if i:
            http.post(f"/worlds/{wid}/step", json={"ticks": between}).raise_for_status()
        before = http.get(f"/worlds/{wid}/snapshot").content
        ck, t_ck = timed(http.post, f"/worlds/{wid}/checkpoints",
                         json={"label": f"bench-{i}"})
        man = ck.json()
        ck_id = man["checkpoint_id"]
        disk = C.dir_bytes(srv.data_dir / "checkpoints" / ck_id)
        if i == 0:
            http.post(f"/worlds/{wid}/step", json={"ticks": between}).raise_for_status()
        rs, t_rs = timed(http.post, f"/worlds/{wid}/restore", json={"checkpoint_id": ck_id})
        fk, t_fk = timed(http.post, f"/worlds/{wid}/fork",
                         json={"checkpoint_id": ck_id, "name": f"fork-{i}"})
        child = fk.json()["world_id"]
        if i == 0:
            ref = render_arrays(before)
            checks = {
                "restore_matches_checkpoint_keyframe": same(
                    ref, render_arrays(http.get(f"/worlds/{wid}/snapshot").content)),
                "fork_matches_checkpoint_keyframe": same(
                    ref, render_arrays(http.get(f"/worlds/{child}/snapshot").content)),
                "restore_tick": rs.json()["tick"], "fork_tick": fk.json()["tick"],
                "checkpoint_tick": man["tick"],
            }
        _, t_del = timed(http.delete, f"/worlds/{child}")
        reps.append({"repeat": i, "tick": man["tick"], "checkpoint_ms": t_ck,
                     "restore_ms": t_rs, "fork_ms": t_fk, "delete_fork_ms": t_del,
                     "size_bytes_manifest": man["size_bytes"], "size_bytes_on_disk": disk,
                     "files": sorted(man["manifest"].get("files", {}))})
    info = http.get(f"/worlds/{wid}").json()
    http.delete(f"/worlds/{wid}").raise_for_status()
    med = {k: statistics.median(r[k] for r in reps)
           for k in ("checkpoint_ms", "restore_ms", "fork_ms", "size_bytes_on_disk",
                     "size_bytes_manifest", "delete_fork_ms")}
    return {"map": size, "population_config": pop, "population_end": info["population"],
            "repeats": reps, "median": med,
            "min": {k: min(r[k] for r in reps) for k in ("checkpoint_ms", "restore_ms",
                                                           "fork_ms")},
            "max": {k: max(r[k] for r in reps) for k in ("checkpoint_ms", "restore_ms",
                                                           "fork_ms")},
            "sanity": checks}


def main() -> None:
    import httpx

    args = C.parser("bench_branching", __doc__).parse_args()
    started = time.time()
    maps = [64, 128, 256]
    pops = [64, 256, 1024]
    warmup = 20 if args.quick else 100
    repeats = 2 if args.quick else 7
    between = 5
    raw = []
    with C.ServerThread() as srv, httpx.Client(base_url=srv.base, timeout=600) as http:
        for size in maps:
            for pop in pops:
                r = run_combo(srv, http, size, pop, args.seed, warmup, repeats, between)
                raw.append(r)
                m = r["median"]
                print(f"map={size} pop={pop} ckpt={m['checkpoint_ms']:.1f}ms "
                      f"size={m['size_bytes_on_disk']} restore={m['restore_ms']:.1f}ms "
                      f"fork={m['fork_ms']:.1f}ms sanity={r['sanity']}", flush=True)
        server_desc = srv.describe()
    summary = [{"map": r["map"], "population_config": r["population_config"],
                "population_end": r["population_end"], "repeats": len(r["repeats"]),
                **{f"{k}_median": v for k, v in r["median"].items()},
                "restore_matches": r["sanity"]["restore_matches_checkpoint_keyframe"],
                "fork_matches": r["sanity"]["fork_matches_checkpoint_keyframe"]} for r in raw]
    config = {"maps": maps, "populations": pops, "warmup_ticks": warmup, "repeats": repeats,
              "ticks_between_repeats": between, "adapter": "fixture", "policy": "random",
              "world_state": "paused", **server_desc}
    notes = [
        "Latencies are client-observed wall times of the HTTP calls (httpx -> uvicorn on "
        "127.0.0.1), median over repeats.",
        "size_bytes_on_disk includes manifest.json; size_bytes_manifest is what the API reports.",
        "Fork time includes creating the child world session and restoring it; the child is "
        "deleted afterwards (delete_fork_ms).",
    ]
    C.write_result(args, "bench_branching", config, raw, summary, started, notes)


if __name__ == "__main__":
    main()
