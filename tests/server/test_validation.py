import pytest
from server_helpers import make_world


@pytest.mark.parametrize("body", [
    {"height": 4},
    {"population": 0},
    {"seed": -1},
    {"tick_rate_hz": 0},
    {"policy": "rm -rf"},
    {"adapter": "unity"},
    {"unknown_field": 1},
    {"telemetry": {"movement": "sometimes"}},
    {"height": "big"},
])
def test_world_create_validation(client, body):
    r = client.post("/worlds", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_malformed_json(client):
    r = client.post("/worlds", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    r = client.post("/worlds", content=b"[1,2]", headers={"content-type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize("adapter", ["engine1", "mock_jax"])
def test_unavailable_adapters(client, adapter):
    r = client.post("/worlds", json={"adapter": adapter})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "adapter_unavailable"


def test_trained_policy_unavailable_and_learning_mode(client):
    r = client.post("/worlds", json={"policy": "checkpoint:runs/abc"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "adapter_unavailable"
    r = client.post("/worlds", json={"policy_mode": "continued_learning"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "policy_mode_unsupported"


def test_step_and_speed_validation(client):
    wid = make_world(client)["world_id"]
    assert client.post(f"/worlds/{wid}/step", json={"ticks": 0}).status_code == 422
    assert client.post(f"/worlds/{wid}/step", json={"ticks": "x"}).status_code == 422
    assert client.post(f"/worlds/{wid}/speed", json={"tick_rate_hz": -1}).status_code == 422
    assert client.post(f"/worlds/{wid}/speed", json={}).status_code == 422
    assert client.get("/worlds/notanint").status_code == 422


@pytest.mark.parametrize("body,code", [
    ({"intervention_type": "summon_dragon"}, "unsupported_intervention"),
    ({"intervention_type": "set_terrain", "parameters": {"terrain": "rock"}}, "invalid_region"),
    ({"intervention_type": "add_resource", "parameters": {"amount": 99}}, "invalid_parameters"),
    ({"intervention_type": "add_resource", "parameters": {}}, "invalid_parameters"),
    ({"intervention_type": "add_resource", "parameters": {"amount": True}}, "invalid_parameters"),
    ({"intervention_type": "add_resource", "parameters": {"amount": 1, "x": 2}},
     "invalid_parameters"),
    ({"intervention_type": "set_terrain", "region": [0, 0, 999, 4],
      "parameters": {"terrain": "rock"}}, "invalid_region"),
    ({"intervention_type": "set_terrain", "region": [4, 4, 4, 8],
      "parameters": {"terrain": "rock"}}, "invalid_region"),
    ({"intervention_type": "set_terrain", "region": [0, 0, 4, 4],
      "parameters": {"terrain": "lava"}}, "invalid_parameters"),
])
def test_intervention_validation(client, body, code):
    wid = make_world(client)["world_id"]
    r = client.post(f"/worlds/{wid}/interventions", json=body)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == code


def test_intervention_in_past_and_state(client):
    wid = client.post("/worlds", json={"seed": 1}).json()["world_id"]
    r = client.post(f"/worlds/{wid}/interventions",
                    json={"intervention_type": "add_resource", "parameters": {"amount": 1}})
    assert r.status_code == 409
    client.post(f"/worlds/{wid}/init")
    client.post(f"/worlds/{wid}/step", json={"ticks": 10})
    r = client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "add_resource", "parameters": {"amount": 1}, "scheduled_tick": 3})
    assert r.status_code == 422 and r.json()["error"]["code"] == "scheduled_tick_in_past"
    r = client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "add_resource", "parameters": {"amount": 1}, "region": [0, 0, 1]})
    assert r.status_code == 422


def test_adapters_endpoint_lists_capabilities(client):
    r = client.get("/adapters").json()
    assert r["adapters"]["fixture"]["available"] is True
    assert r["adapters"]["engine1"]["available"] is False
    assert r["capabilities"]["fixture"]["mock"] is True
