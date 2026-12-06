from server_helpers import make_world

from server.streaming import unpack


def _food(client, wid):
    snap = client.get(f"/worlds/{wid}/snapshot").json()
    return unpack(snap["payload"]["resources"])[0].astype(int)


def test_scheduled_tick_applies_exactly_at_boundary(client):
    wid = make_world(client)["world_id"]
    r = client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "remove_resource", "parameters": {"fraction": 1.0},
        "scheduled_tick": 10})
    assert r.status_code == 202 and r.json()["status"] == "pending"
    iid = r.json()["intervention_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 9})
    rec = client.get(f"/worlds/{wid}/interventions").json()
    assert rec[0]["status"] == "pending"
    client.post(f"/worlds/{wid}/step", json={"ticks": 2})
    rec = {x["intervention_id"]: x for x in client.get(f"/worlds/{wid}/interventions").json()}
    assert rec[iid]["status"] == "applied" and rec[iid]["applied_tick"] == 10
    rows = client.get(f"/worlds/{wid}/history/interventions").json()["rows"]
    assert len(rows) == 1 and rows[0]["scheduled_tick"] == 10
    assert rows[0]["intervention_id"] == iid and rows[0]["data_label"] == "SYNTHETIC"
    ev = client.get(f"/worlds/{wid}/events",
                    params={"event_type": "intervention_applied"}).json()["rows"]
    assert len(ev) == 1 and ev[0]["tick"] == 10
    assert ev[0]["payload"]["intervention_id"] == iid


def test_default_is_next_boundary_and_changes_state(client):
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 2})
    before = _food(client, wid)[:8, :8].sum()
    client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "add_resource", "region": [0, 0, 8, 8],
        "parameters": {"amount": 2.0}})
    client.post(f"/worlds/{wid}/step", json={"ticks": 1})
    rec = client.get(f"/worlds/{wid}/interventions").json()[0]
    assert rec["applied_tick"] == 2
    assert _food(client, wid)[:8, :8].sum() > before


def test_multiple_interventions_apply_in_order(client):
    wid = make_world(client)["world_id"]
    for terrain in ("rock", "grass"):
        client.post(f"/worlds/{wid}/interventions", json={
            "intervention_type": "set_terrain", "region": [0, 0, 4, 4],
            "parameters": {"terrain": terrain}, "scheduled_tick": 5})
    client.post(f"/worlds/{wid}/step", json={"ticks": 6})
    snap = client.get(f"/worlds/{wid}/snapshot").json()
    assert (unpack(snap["payload"]["terrain"])[:4, :4] == 2).all()
    branch = client.get(f"/branches/{snap['branch_id']}").json()
    assert [i["parameters"]["terrain"] for i in branch["interventions"]] == ["rock", "grass"]


def test_intervention_while_running(client):
    wid = make_world(client, tick_rate_hz=200)["world_id"]
    client.post(f"/worlds/{wid}/start")
    r = client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "set_regrowth_rate", "parameters": {"multiplier": 0.0}})
    assert r.status_code == 202
    from server_helpers import wait_until

    wait_until(lambda: client.get(f"/worlds/{wid}/interventions").json()[0]["status"]
               == "applied")
    client.post(f"/worlds/{wid}/pause")
