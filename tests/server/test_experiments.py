from server_helpers import make_world


def test_experiment_creates_world_per_arm_and_seed(client):
    r = client.post("/experiments", json={
        "name": "food-scarcity", "seeds": [1, 2],
        "base": {"height": 32, "width": 32, "population": 32, "tick_rate_hz": None},
        "arms": [
            {"name": "control"},
            {"name": "scarce", "interventions": [
                {"intervention_type": "remove_resource", "parameters": {"fraction": 0.9}}]},
        ],
        "initialize": True,
    })
    assert r.status_code == 201, r.text
    exp = r.json()
    assert exp["mock"] is True and exp["data_label"] == "SYNTHETIC"
    assert "world" in exp["unit_of_analysis"]
    ids = [w for arm in exp["arms"] for w in arm["world_ids"]]
    assert len(ids) == 4
    for arm in exp["arms"]:
        for wid in arm["world_ids"]:
            w = client.get(f"/worlds/{wid}").json()
            assert w["experiment_id"] == exp["experiment_id"] and w["state"] == "paused"
            assert w["stats"]["pending_interventions"] == (1 if arm["name"] == "scarce" else 0)
    assert client.get(f"/experiments/{exp['experiment_id']}").json()["name"] == "food-scarcity"
    assert len(client.get("/experiments").json()) == 1


def test_experiment_validation(client, settings):
    r = client.post("/experiments", json={"name": "x", "seeds": [1], "arms": [
        {"name": "a", "overrides": {"seed": 3}}]})
    assert r.status_code == 422
    r = client.post("/experiments", json={"name": "x", "seeds": [1], "arms": [
        {"name": "a", "interventions": [{"intervention_type": "meteor"}]}]})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unsupported_intervention"
    assert client.get("/worlds").json() == []
    r = client.post("/experiments", json={"name": "x", "seeds": list(range(20)), "arms": [
        {"name": "a"}]})
    assert r.status_code == 409


def test_analytics_endpoints_report_unavailable(client):
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 3})
    for kind in ("analytics", "genealogy", "communications", "communities", "technologies"):
        r = client.get(f"/worlds/{wid}/{kind}")
        assert r.status_code == 200
        body = r.json()
        assert body["kind"] == kind and body["status"] in ("unavailable", "ok", "error")
        assert body["mock"] is True and body["data_label"] == "SYNTHETIC"
        if body["status"] == "unavailable":
            assert body["result"] is None or body["result"].get("status") == "unavailable"


def test_analytics_delegation(client, monkeypatch):
    import sys
    import types

    seen = {}

    def analyze(kind, source):
        seen[kind] = source
        return {"status": "ok", "evidence_level": "observed event", "n": 1}

    mod = types.ModuleType("emergence.api")
    mod.analyze = analyze
    monkeypatch.setitem(sys.modules, "emergence.api", mod)
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 3})
    body = client.get(f"/worlds/{wid}/genealogy").json()
    assert body["status"] == "ok" and body["result"]["n"] == 1
    src = seen["genealogy"]
    assert src["world_id"] == wid and src["data_label"] == "SYNTHETIC"
    assert src["tables"]["births"] and src["tables"]["events"]
