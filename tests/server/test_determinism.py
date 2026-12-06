import concurrent.futures

from server_helpers import make_world, wait_until


def _state(client, wid):
    s = client.get(f"/worlds/{wid}/snapshot").json()
    return s["payload"]["agents"]["ids"]["b64"], s["payload"]["agents"]["pos"]["b64"], \
        s["payload"]["resources"]["b64"]


def test_same_seed_same_world(client):
    a = make_world(client, seed=42, policy="heuristic")["world_id"]
    b = make_world(client, seed=42, policy="heuristic")["world_id"]
    c = make_world(client, seed=43, policy="heuristic")["world_id"]
    for w in (a, b, c):
        client.post(f"/worlds/{w}/step", json={"ticks": 50})
    assert _state(client, a) == _state(client, b)
    assert _state(client, a) != _state(client, c)
    ea = client.get(f"/worlds/{a}/events", params={"limit": 10_000}).json()
    eb = client.get(f"/worlds/{b}/events", params={"limit": 10_000}).json()
    strip = [(r["tick"], r["event_type"], r["agent_id"], r["payload"]) for r in ea["rows"]
             if r["event_type"] != "branch_created"]
    assert strip == [(r["tick"], r["event_type"], r["agent_id"], r["payload"])
                     for r in eb["rows"] if r["event_type"] != "branch_created"]


def test_tick_rate_does_not_change_trajectory(client):
    a = make_world(client, seed=9, tick_rate_hz=None)["world_id"]
    b = make_world(client, seed=9, tick_rate_hz=500)["world_id"]
    client.post(f"/worlds/{b}/start")
    wait_until(lambda: client.get(f"/worlds/{b}").json()["tick"] >= 20)
    client.post(f"/worlds/{b}/pause")
    t = client.get(f"/worlds/{b}").json()["tick"]
    client.post(f"/worlds/{b}/step", json={"ticks": 10})
    client.post(f"/worlds/{a}/step", json={"ticks": t + 10})
    assert _state(client, a) == _state(client, b)


def test_concurrent_sessions_progress_independently(client):
    ids = [make_world(client, seed=i)["world_id"] for i in range(6)]
    for w in ids[:3]:
        client.post(f"/worlds/{w}/start")

    def step(w):
        return client.post(f"/worlds/{w}/step", json={"ticks": 100}).json()["tick"]

    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        ticks = list(ex.map(step, ids[3:]))
    assert ticks == [100, 100, 100]
    wait_until(lambda: all(client.get(f"/worlds/{w}").json()["tick"] > 100 for w in ids[:3]))
    for w in ids[:3]:
        client.post(f"/worlds/{w}/pause")
    assert len({_state(client, w) for w in ids}) == 6
