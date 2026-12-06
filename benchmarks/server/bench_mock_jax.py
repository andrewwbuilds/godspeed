"""Tick throughput of the mock_jax adapter (Engineer 2's JAX mock gridworld) inside the server.

SYNTHETIC data. Measures ticks/s of POST /worlds/{id}/step (worker thread, no WS clients),
JIT warm-up (first init) and the time per checkpoint, for a few map sizes and populations.

    python benchmarks/server/bench_mock_jax.py --out benchmarks/server/results/mock_jax.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import create_app
from server.settings import Settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/server/results/mock_jax.json"))
    args = ap.parse_args()
    ticks = 50 if args.quick else args.ticks
    combos = [("food_collection", "random", 16, 8), ("food_collection", "random", 64, 64),
              ("food_collection", "heuristic", 64, 64), ("reproduction", "random", 64, 64),
              ("food_collection", "random", 128, 256)]
    if args.quick:
        combos = combos[:2]
    rows = []
    with tempfile.TemporaryDirectory() as d, TestClient(create_app(Settings(
            data_dir=Path(d), max_worlds=64))) as c:
        for task, policy, hw, pop in combos:
            body = {"adapter": "mock_jax", "task": task, "policy": policy, "height": hw,
                    "width": hw, "population": pop, "seed": args.seed, "tick_rate_hz": None}
            t0 = time.perf_counter()
            w = c.post("/worlds", json={**body, "initialize": True}).json()
            first_init = time.perf_counter() - t0
            c.post(f"/worlds/{w['world_id']}/step", json={"ticks": 5})
            rates = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                c.post(f"/worlds/{w['world_id']}/step", json={"ticks": ticks})
                rates.append(ticks / (time.perf_counter() - t0))
            t0 = time.perf_counter()
            ck = c.post(f"/worlds/{w['world_id']}/checkpoints").json()
            ck_s = time.perf_counter() - t0
            rows.append({"task": task, "policy": policy, "map": hw, "population": pop,
                         "first_init_s": round(first_init, 3),
                         "ticks_per_s_median": round(statistics.median(rates), 1),
                         "ticks_per_s_all": [round(r, 1) for r in rates],
                         "checkpoint_s": round(ck_s, 4), "checkpoint_bytes": ck["size_bytes"]})
            print(rows[-1], flush=True)
            c.delete(f"/worlds/{w['world_id']}")
    out = {"benchmark": "mock_jax", "data_label": "SYNTHETIC", "seed": args.seed,
           "ticks_per_repeat": ticks, "repeats": args.repeats, "command": " ".join(sys.argv),
           "machine": {"cpu_count": os.cpu_count(), "platform": platform.platform(),
                       "python": platform.python_version()},
           "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
