import collections

import pytest
from server_helpers import StreamMirror, make_world

pytest.importorskip("mocks")

MOCK = {"adapter": "mock_jax", "height": 16, "width": 16, "population": 8}


def _snap(client, wid):
    p = client.get(f"/worlds/{wid}/snapshot").json()["payload"]
    return p["agents"], p["resources"]["b64"], p["terrain"]["b64"]


@pytest.mark.parametrize("policy", ["random", "heuristic"])
def test_mock_jax_world_runs_with_labeled_baselines(client, policy):
    w = make_world(client, policy=policy, task="reproduction", **MOCK)
    assert w["mock"] is True and w["data_label"] == "SYNTHETIC" and w["population"] == 8
    wid = w["world_id"]
    cfg = client.get(f"/worlds/{wid}/config").json()
    assert cfg["policy"]["is_baseline"] is True
    assert cfg["policy"]["policy_id"] == f"agents.baselines.{policy}_policy"
    assert cfg["capabilities"]["adapter"] == "mock_jax"
    r = client.post(f"/worlds/{wid}/step", json={"ticks": 60})
    assert r.status_code == 200 and r.json()["tick"] == 60
    rows = client.get(f"/worlds/{wid}/events", params={"limit": 10_000}).json()["rows"]
    kinds = collections.Counter(x["event_type"] for x in rows)
    assert kinds["consume"] > 0
    assert all(x["data_label"] == "SYNTHETIC" and x["mock"] for x in rows)
    births = client.get(f"/worlds/{wid}/history/births").json()
    assert births["total"] >= 8


def test_mock_jax_same_seed_and_fork_are_deterministic(client):
    a = make_world(client, seed=3, task="food_collection", **MOCK)["world_id"]
    b = make_world(client, seed=3, task="food_collection", **MOCK)["world_id"]
    for w in (a, b):
        client.post(f"/worlds/{w}/step", json={"ticks": 20})
    assert _snap(client, a) == _snap(client, b)
    ck = client.post(f"/worlds/{a}/checkpoints").json()
    assert ck["manifest"]["owners"]["simulation"]["rng"]["seed"] == 3
    client.post(f"/worlds/{a}/step", json={"ticks": 15})
    fork = client.post(f"/worlds/{a}/fork", json={"checkpoint_id": ck["checkpoint_id"]}).json()
    assert fork["tick"] == 20
    client.post(f"/worlds/{fork['world_id']}/step", json={"ticks": 15})
    assert _snap(client, fork["world_id"]) == _snap(client, a)


def test_mock_jax_interventions_and_stream(client):
    wid = make_world(client, seed=1, task="food_collection", **MOCK)["world_id"]
    caps = client.get(f"/worlds/{wid}/capabilities").json()
    assert {i["intervention_type"] for i in caps["interventions"]} == {
        "set_terrain", "add_resource", "remove_resource"}
    r = client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "set_regrowth_rate", "parameters": {"multiplier": 2}})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_intervention"
    with client.websocket_connect(f"/worlds/{wid}/stream") as ws:
        mirror = StreamMirror()
        mirror.apply(ws.receive_json())
        client.post(f"/worlds/{wid}/interventions", json={
            "intervention_type": "set_terrain", "region": [0, 0, 3, 3],
            "parameters": {"terrain": "wall"}})
        client.post(f"/worlds/{wid}/step", json={"ticks": 3})
        while mirror.tick != 3 or mirror.kinds[-1] != "delta":
            mirror.apply(ws.receive_json())
    snap = client.get(f"/worlds/{wid}/snapshot").json()
    assert mirror.equals_snapshot(snap)
    assert (mirror.terrain[:3, :3] == 1).all()


def test_mock_jax_rejects_unexposed_task(client):
    r = client.post("/worlds", json={"adapter": "mock_jax", "task": "cue_memory"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_world_config"
    r = client.post("/worlds", json={"task": "food_collection"})
    assert r.status_code == 422
