"""Tick throughput of mock_jax worlds under a baseline vs a FROZEN TRAINED checkpoint policy.

SYNTHETIC data (mock_jax). Same measurement as bench_mock_jax.py — POST
/worlds/{id}/step on a real uvicorn app in-process, no WS clients — so the two result files are
directly comparable. The trained arm is the Exp 1 recurrent PPO checkpoint named in
configs/game/policies.yaml; it is skipped (and recorded as skipped) when the checkpoint is
absent, because checkpoints are gitignored regenerable artifacts.

    python benchmarks/server/bench_policy.py \
        --out benchmarks/server/results/policy_checkpoint.json

The checkpoint is produced by the Experiment 1 command in docs/game/integration.md.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import create_app
from server.settings import Settings

POLICY_NAME = "exp1-food-collection-gru"


def _available(root: Path) -> bool:
    return (root / "d_gru_ppo-food_collection-s1000" / "config").exists()


def run_session(settings: Settings, policy: str, size: int, population: int, ticks: int,
                repeats: int) -> dict:
    """Same world, stepped through WorldSession directly (no HTTP/TestClient), for slot counts
    whose HTTP path does not fit in this machine's memory cap."""
    from server.manager import WorldManager
    from server.models import WorldCreate

    m = WorldManager(settings)
    t0 = time.perf_counter()
    s = m.create_world(WorldCreate(adapter="mock_jax", task="food_collection", policy=policy,
                                  height=size, width=size, population=population, seed=0,
                                  tick_rate_hz=None))
    s.transition("init")
    s.submit("init").result()
    create_s = time.perf_counter() - t0
    s.submit("step", ticks=1).result()
    rates = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        s.submit("step", ticks=ticks).result()
        rates.append(ticks / (time.perf_counter() - t0))
        print(f"  {policy} {size}/{population}: {rates[-1]:.2f} ticks/s, "
              f"peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB",
              flush=True)
    t0 = time.perf_counter()
    ck = s.submit("checkpoint", resume=s.state, label=None).result()
    ck_s = time.perf_counter() - t0
    pinfo = s.policy.info()
    row = {"mode": "session", "policy": policy, "policy_kind": pinfo.kind,
           "pol_version": pinfo.version, "is_baseline": pinfo.is_baseline,
           "map": size, "population": population,
           "create_and_init_s": round(create_s, 3),
           "ticks_per_s_median": round(statistics.median(rates), 3),
           "ticks_per_s_all": [round(x, 3) for x in rates],
           "checkpoint_s": round(ck_s, 4), "checkpoint_bytes": ck["size_bytes"],
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    m.close()
    return row


def run_case(c, policy: str, size: int, population: int, ticks: int, repeats: int) -> dict:
    body = {"adapter": "mock_jax", "task": "food_collection", "policy": policy,
            "height": size, "width": size, "population": population, "seed": 0,
            "tick_rate_hz": None}
    t0 = time.perf_counter()
    r = c.post("/worlds", json={**body, "initialize": True})
    create_s = time.perf_counter() - t0
    if r.status_code != 201:
        return {"policy": policy, "map": size, "population": population,
                "error": r.json().get("error")}
    w = r.json()
    wid = w["world_id"]
    c.post(f"/worlds/{wid}/step", json={"ticks": 5})
    rates = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c.post(f"/worlds/{wid}/step", json={"ticks": ticks})
        rates.append(ticks / (time.perf_counter() - t0))
        print(f"  {policy} {size}/{population}: {rates[-1]:.2f} ticks/s, "
              f"peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB",
              flush=True)
    t0 = time.perf_counter()
    ck = c.post(f"/worlds/{wid}/checkpoints").json()
    ck_s = time.perf_counter() - t0
    info = c.get(f"/worlds/{wid}").json()
    c.delete(f"/worlds/{wid}")
    return {"mode": "http", "policy": policy, "policy_kind": info["policy_info"]["kind"],
            "pol_version": info["policy_info"]["version"],
            "is_baseline": info["policy_info"]["is_baseline"],
            "map": size, "population": population,
            "create_and_init_s": round(create_s, 3),
            "ticks_per_s_median": round(statistics.median(rates), 2),
            "ticks_per_s_all": [round(x, 2) for x in rates],
            "checkpoint_s": round(ck_s, 4), "checkpoint_bytes": ck["size_bytes"],
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            "reported_ticks_per_s": info["stats"]["ticks_per_second"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--ticks-small", type=int, default=60)
    ap.add_argument("--ticks-large", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--case", action="append", default=[],
                    help="size:population (repeatable); default 128:128 and 1024:128, so the "
                         "two populations run in separate processes on this 16 GB CPU box")
    ap.add_argument("--mode", choices=["http", "session"], default="http",
                    help="http = POST /worlds/{id}/step through the FastAPI app (comparable to "
                         "bench_mock_jax.py); session = WorldSession directly, for slot counts "
                         "whose HTTP path exceeds this machine's memory cap")
    ap.add_argument("--only", choices=["random", "trained"], default=None,
                    help="measure one policy per process (memory: a 1024-slot world plus its "
                         "policy is ~6 GB on this box)")
    ap.add_argument("--merge", action="store_true",
                    help="merge these rows into an existing result file")
    ap.add_argument("--root", type=Path,
                    default=Path("benchmarks/learning/results/exp1/checkpoints"))
    ap.add_argument("--out", type=Path,
                    default=Path("benchmarks/server/results/policy_checkpoint.json"))
    args = ap.parse_args()
    trained = _available(args.root)
    rows: list[dict] = []
    cases = [(128, 128), (1024, 128)]
    if args.case:
        cases = [tuple(int(x) for x in c.split(":")) for c in args.case]
    if args.quick:
        cases = cases[:1]
    with tempfile.TemporaryDirectory() as d, TestClient(create_app(Settings(
            data_dir=Path(d), max_worlds=8, policy_checkpoints=args.root))) as c:
        for size, pop in cases:
            ticks = args.ticks_small if pop <= 128 else args.ticks_large
            wanted = ["random", f"checkpoint:{POLICY_NAME}"]
            if args.only == "random":
                wanted = wanted[:1]
            elif args.only == "trained":
                wanted = wanted[1:]
            for policy in wanted:
                if policy.startswith("checkpoint:") and not trained:
                    rows.append({"policy": policy, "map": size, "population": pop, "mode":
                                 args.mode,
                                 "skipped": "checkpoint absent; run experiments.exp1_run first"})
                    continue
                if args.mode == "session":
                    row = run_session(Settings(data_dir=Path(d) / f"w{size}_{pop}",
                                               max_worlds=2, policy_checkpoints=args.root),
                                      policy, size, pop, ticks, args.repeats)
                else:
                    row = run_case(c, policy, size, pop, ticks, args.repeats)
                rows.append(row)
                print(row, flush=True)
    rows_out = rows
    if args.merge and args.out.exists():
        previous = json.loads(args.out.read_text())
        def key(r):
            return (r.get("mode", "http"), r["map"], r["population"], r["policy"])

        rows_out = [r for r in previous.get("rows", []) if key(r) not in {key(n) for n in rows}]
        rows_out += rows
        out = {**previous, "rows": rows_out,
               "commands": [*previous.get("commands", [previous.get("command")]),
                            " ".join(sys.argv)]}
        args.out.write_text(json.dumps(out, indent=1))
        print(f"wrote {args.out}")
        return
    out = {"benchmark": "policy_checkpoint", "data_label": "SYNTHETIC",
           "data_note": ("mock_jax worlds (Engineer 2 mock gridworld). The trained policy is "
                         "an Experiment 1 checkpoint trained on the same SYNTHETIC mock task; "
                         "neither the world nor the numbers are simulation results."),
           "seed": 0, "repeats": args.repeats, "mode": args.mode, "ticks_small": args.ticks_small,
           "ticks_large": args.ticks_large, "command": " ".join(sys.argv),
           "checkpoint_root": str(args.root), "trained_present": trained, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
