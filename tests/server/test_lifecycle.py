from server_helpers import make_world, wait_until


def test_create_init_start_pause_step(client):
    r = client.post("/worlds", json={"seed": 1, "tick_rate_hz": None})
    assert r.status_code == 201
    w = r.json()
    assert w["state"] == "created" and w["tick"] == 0
    assert w["mock"] is True and w["data_label"] == "SYNTHETIC"
    wid = w["world_id"]
    r = client.post(f"/worlds/{wid}/init")
    assert r.json()["state"] == "paused" and r.json()["population"] == 64
    r = client.post(f"/worlds/{wid}/step", json={"ticks": 5})
    assert r.json()["state"] == "paused" and r.json()["tick"] == 5
    assert client.post(f"/worlds/{wid}/start").json()["state"] == "running"
    wait_until(lambda: client.get(f"/worlds/{wid}").json()["tick"] > 20)
    assert client.post(f"/worlds/{wid}/pause").json()["state"] == "paused"
    t = client.get(f"/worlds/{wid}").json()["tick"]
    assert client.get(f"/worlds/{wid}").json()["tick"] == t
    assert [x["world_id"] for x in client.get("/worlds").json()] == [wid]


def test_init_without_wait_returns_202(client):
    wid = client.post("/worlds", json={"seed": 1}).json()["world_id"]
    r = client.post(f"/worlds/{wid}/init", params={"wait": "false"})
    assert r.status_code == 202
    assert r.json()["state"] in ("initializing", "paused")
    wait_until(lambda: client.get(f"/worlds/{wid}").json()["state"] == "paused")


def test_invalid_transitions_are_409(client):
    wid = client.post("/worlds", json={"seed": 1}).json()["world_id"]
    for action in ("start", "pause", "step"):
        r = client.post(f"/worlds/{wid}/{action}")
        assert r.status_code == 409, action
        err = r.json()["error"]
        assert err["code"] == "invalid_state_transition"
        assert err["details"]["state"] == "created"
    assert client.post(f"/worlds/{wid}/checkpoints").status_code == 409
    client.post(f"/worlds/{wid}/init")
    assert client.post(f"/worlds/{wid}/init").status_code == 409
    assert client.post(f"/worlds/{wid}/pause").status_code == 409
    client.post(f"/worlds/{wid}/start")
    assert client.post(f"/worlds/{wid}/step").status_code == 409
    assert client.post(f"/worlds/{wid}/start").status_code == 409
    r = client.post(f"/worlds/{wid}/restore", json={"checkpoint_id": "ck-nope"})
    assert r.status_code == 404


def test_tick_rate_is_respected_and_changeable(client):
    w = make_world(client, tick_rate_hz=20)
    wid = w["world_id"]
    client.post(f"/worlds/{wid}/start")
    import time

    time.sleep(1.0)
    t1 = client.get(f"/worlds/{wid}").json()["tick"]
    assert 10 <= t1 <= 30
    r = client.post(f"/worlds/{wid}/speed", json={"tick_rate_hz": None})
    assert r.json()["tick_rate_hz"] is None
    wait_until(lambda: client.get(f"/worlds/{wid}").json()["tick"] > t1 + 200)


def test_not_found_errors(client):
    assert client.get("/worlds/999").json()["error"]["code"] == "world_not_found"
    assert client.get("/worlds/999").status_code == 404
    assert client.get("/branches/br-x").status_code == 404
    assert client.get("/checkpoints/ck-x").status_code == 404
    assert client.get("/experiments/exp-x").status_code == 404
    w = make_world(client)
    r = client.get(f"/worlds/{w['world_id']}/agents/123456")
    assert r.status_code == 404 and r.json()["error"]["code"] == "agent_not_found"


def test_delete_world(client):
    w = make_world(client)
    client.post(f"/worlds/{w['world_id']}/start")
    assert client.delete(f"/worlds/{w['world_id']}").status_code == 200
    assert client.get(f"/worlds/{w['world_id']}").status_code == 404


def test_world_limit(client, settings):
    for _ in range(settings.max_worlds):
        client.post("/worlds", json={})
    r = client.post("/worlds", json={})
    assert r.status_code == 409 and r.json()["error"]["code"] == "too_many_worlds"


def test_agent_inspection_and_config(client):
    w = make_world(client)
    wid = w["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 3})
    a = client.get(f"/worlds/{wid}/agents/0").json()
    assert a["agent"]["agent_id"] == 0 and a["mock"] is True and a["tick"] == 3
    assert "params" not in a["agent"]
    cfg = client.get(f"/worlds/{wid}/config").json()
    assert cfg["policy"]["is_baseline"] is True
    assert cfg["capabilities"]["adapter"] == "fixture"
    assert {i["intervention_type"] for i in cfg["capabilities"]["interventions"]} == {
        "set_terrain", "add_resource", "remove_resource", "set_regrowth_rate"}


def test_adapter_failure_moves_world_to_error_and_restore_recovers(client):
    w = make_world(client)
    wid = w["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 2})
    ck = client.post(f"/worlds/{wid}/checkpoints").json()["checkpoint_id"]
    session = client.app.state.manager.get(wid)

    def boom(_obs):
        raise RuntimeError("policy exploded")

    session.policy.act = boom
    r = client.post(f"/worlds/{wid}/step", json={"ticks": 1})
    assert r.status_code == 500 and r.json()["error"]["code"] == "world_error"
    info = client.get(f"/worlds/{wid}").json()
    assert info["state"] == "error" and "policy exploded" in info["error"]
    assert client.post(f"/worlds/{wid}/start").status_code == 409
    r = client.post(f"/worlds/{wid}/restore", json={"checkpoint_id": ck})
    assert r.status_code == 200 and r.json()["state"] == "paused" and r.json()["error"] is None
    assert client.post(f"/worlds/{wid}/step", json={"ticks": 1}).json()["tick"] == 3
