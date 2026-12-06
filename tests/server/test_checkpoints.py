import hashlib
import json

from server_helpers import make_world


def _events_digest(client, wid, branch_id, tick_from, tick_to):
    rows = client.get(f"/worlds/{wid}/events", params={
        "branch_id": branch_id, "tick_from": tick_from, "tick_to": tick_to,
        "limit": 10_000}).json()["rows"]
    rows = [r for r in rows if r["event_type"] not in (
        "branch_created", "policy_assigned", "checkpoint_created")]
    key = [(r["tick"], r["event_type"], r["agent_id"], r["target_id"], r["location"],
            json.dumps(r["payload"], sort_keys=True)) for r in rows]
    key.sort(key=lambda x: (x[0], x[1], x[2] if x[2] is not None else -1, x[5]))
    return hashlib.sha256(json.dumps(key).encode()).hexdigest(), len(rows)


def _snap(client, wid):
    s = client.get(f"/worlds/{wid}/snapshot").json()
    return s["tick"], json.dumps(s["payload"]["agents"]), s["payload"]["resources"]["b64"]


def test_checkpoint_restore_fork_round_trip_is_deterministic(client):
    w = make_world(client, seed=11)
    wid, root = w["world_id"], w["branch_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 30})
    client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "add_resource", "parameters": {"amount": 0.5},
        "scheduled_tick": 40})
    ck = client.post(f"/worlds/{wid}/checkpoints", json={"label": "t30"}).json()
    assert ck["tick"] == 30 and ck["size_bytes"] > 0
    assert ck["manifest"]["pending_interventions"][0]["requested_tick"] == 40
    assert set(ck["manifest"]["owners"]) == {"simulation", "policy"}
    assert ck["manifest"]["rng"]["simulation"]["bit_generator"] == "PCG64"
    client.post(f"/worlds/{wid}/step", json={"ticks": 30})
    ref_digest, n = _events_digest(client, wid, root, 31, 60)
    ref_snap = _snap(client, wid)
    assert n > 0

    r = client.post(f"/worlds/{wid}/restore", json={"checkpoint_id": ck["checkpoint_id"],
                                                    "branch_name": "replay"})
    assert r.status_code == 200, r.text
    restored = r.json()
    assert restored["tick"] == 30 and restored["branch_id"] != root
    assert restored["parent_checkpoint_id"] == ck["checkpoint_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 30})
    assert _events_digest(client, wid, restored["branch_id"], 31, 60)[0] == ref_digest
    assert _snap(client, wid) == ref_snap

    r = client.post(f"/worlds/{wid}/fork", json={"checkpoint_id": ck["checkpoint_id"],
                                                 "name": "fork-a"})
    assert r.status_code == 201, r.text
    fork = r.json()
    assert fork["world_id"] != wid and fork["tick"] == 30 and fork["state"] == "paused"
    client.post(f"/worlds/{fork['world_id']}/step", json={"ticks": 30})
    assert _events_digest(client, fork["world_id"], fork["branch_id"], 31, 60)[0] == ref_digest
    assert _snap(client, fork["world_id"]) == ref_snap

    anc = client.get(f"/worlds/{fork['world_id']}/events", params={
        "include_ancestry": True, "event_type": "intervention_applied"}).json()
    assert [s["branch_id"] for s in anc["segments"]] == [fork["branch_id"], root]
    assert anc["segments"][1]["max_tick"] == 30


def test_fork_with_interventions_diverges(client):
    w = make_world(client, seed=5)
    wid = w["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 10})
    ck = client.post(f"/worlds/{wid}/checkpoints").json()["checkpoint_id"]
    a = client.post(f"/worlds/{wid}/fork", json={"checkpoint_id": ck, "name": "scarce",
                    "interventions": [{"intervention_type": "remove_resource",
                                       "parameters": {"fraction": 1.0}}]}).json()
    b = client.post(f"/worlds/{wid}/fork", json={"checkpoint_id": ck, "name": "control"}).json()
    for x in (a, b):
        client.post(f"/worlds/{x['world_id']}/step", json={"ticks": 20})
    assert _snap(client, a["world_id"]) != _snap(client, b["world_id"])
    tree = client.get("/branches").json()
    root = next(t for t in tree if t["branch_id"] == w["branch_id"])
    assert set(root["children"]) == {a["branch_id"], b["branch_id"]}


def test_running_checkpoint_resumes_running(client):
    wid = make_world(client, tick_rate_hz=100)["world_id"]
    client.post(f"/worlds/{wid}/start")
    ck = client.post(f"/worlds/{wid}/checkpoints").json()
    assert client.get(f"/worlds/{wid}").json()["state"] == "running"
    assert client.get(f"/checkpoints/{ck['checkpoint_id']}").json()["tick"] == ck["tick"]
    client.post(f"/worlds/{wid}/pause")
    assert len(client.get(f"/worlds/{wid}/checkpoints").json()) == 1


def test_branch_deletion_safeguards(client):
    w = make_world(client)
    wid = w["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 5})
    ck = client.post(f"/worlds/{wid}/checkpoints").json()["checkpoint_id"]
    client.post(f"/worlds/{wid}/restore", json={"checkpoint_id": ck})
    child = client.get(f"/worlds/{wid}").json()["branch_id"]
    root = w["branch_id"]
    r = client.delete(f"/branches/{root}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "branch_has_children"
    assert r.json()["error"]["details"]["children"] == [child]
    r = client.delete(f"/branches/{child}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "branch_live"
    r = client.delete(f"/branches/{root}", params={"force": True})
    assert r.status_code == 200 and r.json()["orphaned_children"] == [child]
    assert client.get(f"/branches/{root}").status_code == 404
    assert client.get(f"/checkpoints/{ck}").status_code == 404
    assert client.get(f"/branches/{child}").json()["parent_deleted"] is True


def test_corrupt_checkpoint_is_rejected(client, settings):
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 3})
    ck = client.post(f"/worlds/{wid}/checkpoints").json()["checkpoint_id"]
    target = settings.data_dir / "checkpoints" / ck / "simulation" / "state.npz"
    target.write_bytes(target.read_bytes()[:-10] + b"0123456789")
    r = client.post(f"/worlds/{wid}/restore", json={"checkpoint_id": ck})
    assert r.status_code == 422 and r.json()["error"]["code"] == "checkpoint_corrupt"
    assert client.get(f"/worlds/{wid}").json()["state"] == "paused"


def test_restore_after_server_restart(settings):
    from fastapi.testclient import TestClient

    from server.app import create_app

    with TestClient(create_app(settings)) as c:
        w = make_world(c, seed=3)
        c.post(f"/worlds/{w['world_id']}/step", json={"ticks": 12})
        ck = c.post(f"/worlds/{w['world_id']}/checkpoints").json()["checkpoint_id"]
        c.post(f"/worlds/{w['world_id']}/step", json={"ticks": 8})
        ref = _snap(c, w["world_id"])
    with TestClient(create_app(settings)) as c:
        assert c.get("/worlds").json() == []
        assert c.get(f"/checkpoints/{ck}").status_code == 200
        wid = c.post("/worlds", json={"seed": 999}).json()["world_id"]
        assert wid > w["world_id"]
        r = c.post(f"/worlds/{wid}/restore", json={"checkpoint_id": ck})
        assert r.status_code == 200 and r.json()["seed"] == 3
        c.post(f"/worlds/{wid}/step", json={"ticks": 8})
        assert _snap(c, wid) == ref
