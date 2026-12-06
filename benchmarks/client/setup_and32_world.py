#!/usr/bin/env python3
"""Build the AND-32 demonstration timeline on a running server (mock_jax).

Creates a world that stores render snapshots (telemetry.snapshot_every), runs it, schedules two
interventions through the authoritative endpoint, checkpoints, forks two branches with different
fork-time interventions and policy modes, runs them, then prints the ids and measured endpoint
latencies as JSON. SYNTHETIC data: adapters are MOCK, nothing here is a simulation result.

    uvicorn server.app:app --port 8000 &
    python benchmarks/client/setup_and32_world.py --base http://127.0.0.1:8000 --out /tmp/and32.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import httpx


def timed(
    client: httpx.Client, method: str, path: str, body: dict | None = None
) -> tuple[dict, float]:
    t0 = time.perf_counter()
    r = client.request(method, path, json=body)
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    return r.json(), ms


def wait_tick(client: httpx.Client, world_id: int, target: int, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        w = client.get(f"/worlds/{world_id}").json()
        if w["tick"] >= target:
            return w
        time.sleep(0.2)
    raise TimeoutError(f"world {world_id} did not reach tick {target}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="/tmp/and32.json")
    args = ap.parse_args()

    latencies: dict[str, list[float]] = {}
    with httpx.Client(base_url=args.base, timeout=120) as c:
        w, ms = timed(
            c,
            "POST",
            "/worlds",
            {
                "adapter": "mock_jax",
                "task": "food_collection",
                "population": 96,
                "height": 40,
                "width": 40,
                "seed": 3,
                "tick_rate_hz": 10,
                "telemetry": {
                    "movement": "aggregated",
                    "movement_every": 10,
                    "snapshot_every": 10,
                    "flush_rows": 50000,
                },
                "name": "AND-32 demo",
            },
        )
        latencies.setdefault("create", []).append(ms)
        wid = w["world_id"]
        c.post(f"/worlds/{wid}/init").raise_for_status()
        c.post(f"/worlds/{wid}/start").raise_for_status()
        w = wait_tick(c, wid, 120)
        c.post(f"/worlds/{wid}/pause").raise_for_status()
        tick0 = w["tick"]

        caps = c.get(f"/worlds/{wid}/capabilities").json()
        types = [s["intervention_type"] for s in caps["interventions"]]
        assert {"add_resource", "remove_resource", "set_terrain"} <= set(types), types

        # Two interventions through POST /worlds/{id}/interventions: one for the next boundary and
        # one scheduled ahead, both validated by the server against the adapter's own spec.
        iv1, ms1 = timed(
            c,
            "POST",
            f"/worlds/{wid}/interventions",
            {
                "intervention_type": "add_resource",
                "parameters": {"amount": 3},
                "region": [0, 0, 12, 24],
            },
        )
        latencies.setdefault("intervene", []).append(ms1)
        iv2, ms2 = timed(
            c,
            "POST",
            f"/worlds/{wid}/interventions",
            {
                "intervention_type": "set_terrain",
                "parameters": {"terrain": "wall"},
                "region": [18, 0, 20, 40],
                "scheduled_tick": tick0 + 30,
            },
        )
        latencies.setdefault("intervene", []).append(ms2)

        c.post(f"/worlds/{wid}/start").raise_for_status()
        w = wait_tick(c, wid, tick0 + 45)
        c.post(f"/worlds/{wid}/pause").raise_for_status()
        applied = c.get(f"/worlds/{wid}/interventions").json()
        assert all(r["status"] == "applied" for r in applied), applied

        ck, ms = timed(c, "POST", f"/worlds/{wid}/checkpoints", {"label": "pre-fork"})
        latencies.setdefault("checkpoint", []).append(ms)

        fork_a, ms = timed(
            c,
            "POST",
            f"/worlds/{wid}/fork",
            {
                "checkpoint_id": ck["checkpoint_id"],
                "name": "food cut",
                "branch_name": "food cut",
                "policy_mode": "frozen",
                "interventions": [
                    {"intervention_type": "remove_resource", "parameters": {"fraction": 0.8}}
                ],
            },
        )
        latencies.setdefault("fork", []).append(ms)
        fork_b, ms = timed(
            c,
            "POST",
            f"/worlds/{wid}/fork",
            {
                "checkpoint_id": ck["checkpoint_id"],
                "name": "abundance",
                "branch_name": "abundance",
                # mock_jax adapters run fixed baseline policies (supports_learning=false), so the
                # server accepts only frozen inference; the client disables the other option.
                "policy_mode": "frozen",
                "interventions": [
                    {
                        "intervention_type": "add_resource",
                        "parameters": {"amount": 4},
                        "region": [0, 0, 20, 40],
                    }
                ],
            },
        )
        latencies.setdefault("fork", []).append(ms)

        for f in (fork_a, fork_b):
            c.post(f"/worlds/{f['world_id']}/start").raise_for_status()
        wait_tick(c, fork_a["world_id"], ck["tick"] + 40)
        wait_tick(c, fork_b["world_id"], ck["tick"] + 40)
        for f in (fork_a, fork_b):
            c.post(f"/worlds/{f['world_id']}/pause").raise_for_status()

        # Endpoint latencies the UI depends on, measured from here.
        probes = [
            ("branches", "GET", "/branches"),
            ("interventions_list", "GET", f"/worlds/{wid}/interventions"),
            ("checkpoints", "GET", f"/worlds/{wid}/checkpoints"),
            (
                "snapshots_main",
                "GET",
                f"/worlds/{wid}/history/snapshots?branch_id={w['branch_id']}&limit=300",
            ),
            ("events_main", "GET", f"/worlds/{wid}/events?branch_id={w['branch_id']}&limit=10000"),
            ("analytics_branch", "GET", f"/worlds/{wid}/analytics?branch_id={fork_a['branch_id']}"),
            ("genealogy_branch", "GET", f"/worlds/{wid}/genealogy?branch_id={fork_a['branch_id']}"),
        ]
        for name, method, path in probes:
            for _ in range(3):
                _, ms = timed(c, method, path)
                latencies.setdefault(name, []).append(ms)

        out = {
            "world_id": wid,
            "world_branch": w["branch_id"],
            "checkpoint": ck["checkpoint_id"],
            "checkpoint_tick": ck["tick"],
            "forks": [
                {
                    "name": f["name"],
                    "world_id": f["world_id"],
                    "branch_id": f["branch_id"],
                    "policy_mode": f["policy_mode"],
                }
                for f in (fork_a, fork_b)
            ],
            "interventions": [
                {"type": r["intervention_type"], "status": r["status"], "tick": r["applied_tick"]}
                for r in applied
            ],
            "latency_ms": {
                k: {"median": round(statistics.median(v), 2), "n": len(v)}
                for k, v in latencies.items()
            },
            "data_label": "SYNTHETIC (mock_jax), not a simulation result",
        }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
