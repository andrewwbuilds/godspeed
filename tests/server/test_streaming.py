import time

import numpy as np
from server_helpers import StreamMirror, make_world

from server.adapters.base import BirthBatch, EventBatch
from server.adapters.fixture import FixtureParams, FixtureRandomPolicy, FixtureSimulation
from server.streaming import StreamHub


def _recv_until_tick(ws, mirror, tick):
    while mirror.tick is None or mirror.tick < tick or mirror.kinds[-1] == "delta":
        msg = ws.receive_json()
        assert {"schema_version", "world_id", "branch_id", "seq", "tick", "server_time", "kind",
                "mock", "data_label", "payload"} <= set(msg)
        assert msg["mock"] is True and msg["data_label"] == "SYNTHETIC"
        mirror.apply(msg)
        if msg["kind"] == "events" and msg["tick"] >= tick:
            break


def test_keyframe_then_deltas_reconstruct_state(client):
    wid = make_world(client)["world_id"]
    with client.websocket_connect(f"/worlds/{wid}/stream") as ws:
        mirror = StreamMirror()
        first = ws.receive_json()
        assert first["kind"] == "snapshot"
        mirror.apply(first)
        client.post(f"/worlds/{wid}/step", json={"ticks": 25})
        client.post(f"/worlds/{wid}/interventions", json={
            "intervention_type": "set_terrain", "region": [0, 0, 6, 6],
            "parameters": {"terrain": "rock"}})
        client.post(f"/worlds/{wid}/step", json={"ticks": 5})
        _recv_until_tick(ws, mirror, 30)
    snap = client.get(f"/worlds/{wid}/snapshot").json()
    assert snap["tick"] == 30
    assert mirror.equals_snapshot(snap)
    assert (mirror.terrain[:6, :6] == 4).all()
    assert "delta" in mirror.kinds and "events" in mirror.kinds


def test_reconnect_replays_from_ring(client):
    wid = make_world(client)["world_id"]
    mirror = StreamMirror()
    with client.websocket_connect(f"/worlds/{wid}/stream") as ws:
        mirror.apply(ws.receive_json())
        client.post(f"/worlds/{wid}/step", json={"ticks": 3})
        _recv_until_tick(ws, mirror, 3)
    last = mirror.seq
    client.post(f"/worlds/{wid}/step", json={"ticks": 10})
    with client.websocket_connect(f"/worlds/{wid}/stream?last_seq={last}") as ws:
        msg = ws.receive_json()
        assert msg["seq"] == last + 1 and msg["kind"] != "snapshot"
        mirror.apply(msg)
        _recv_until_tick(ws, mirror, 13)
    assert mirror.equals_snapshot(client.get(f"/worlds/{wid}/snapshot").json())


def test_reconnect_with_stale_seq_gets_keyframe(client, settings):
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": settings.stream_ring})
    with client.websocket_connect(f"/worlds/{wid}/stream?last_seq=1") as ws:
        msg = ws.receive_json()
        assert msg["kind"] == "snapshot"
        assert msg["tick"] == settings.stream_ring


def test_resync_request_sends_keyframe(client):
    wid = make_world(client)["world_id"]
    with client.websocket_connect(f"/worlds/{wid}/stream") as ws:
        assert ws.receive_json()["kind"] == "snapshot"
        ws.send_json({"type": "resync"})
        assert ws.receive_json()["kind"] == "snapshot"
        ws.send_text("garbage")
        ws.send_json({"type": "resync"})
        assert ws.receive_json()["kind"] == "snapshot"


def test_unknown_world_stream_closes(client):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/worlds/999/stream") as ws:
            ws.receive_json()
    assert e.value.code == 4404


def _hub_world(hw=64, pop=64):
    sim = FixtureSimulation(FixtureParams(height=hw, width=hw, population=pop))
    sim.reset(1)
    pol = FixtureRandomPolicy("r")
    pol.reset(1)
    hub = StreamHub(1, ring_size=64, client_queue=8)
    hub.publish_keyframe(sim.render_state())
    return sim, pol, hub


def test_slow_client_never_blocks_publisher_and_is_bounded():
    sim, pol, hub = _hub_world()
    slow, _ = hub.subscribe(None, None)
    fast, _ = hub.subscribe(None, None)
    mirror = StreamMirror()
    import orjson

    for _, data in fast.drain():
        mirror.apply(orjson.loads(data))
    t0 = time.perf_counter()
    for _ in range(300):
        r = sim.step(pol.act(sim.observe()))
        hub.publish_tick(sim.render_state(), r.events, r.births)
        assert len(slow.items) <= slow.maxsize
        for _, data in fast.drain():
            mirror.apply(orjson.loads(data))
    elapsed = time.perf_counter() - t0
    assert elapsed < 10
    assert slow.dropped > 0 and slow.keyframes >= 2
    slow_mirror = StreamMirror()
    for _, data in slow.drain():
        slow_mirror.apply(orjson.loads(data))
    _, kf = hub.keyframe()
    snap = orjson.loads(kf)
    assert slow_mirror.equals_snapshot(snap)
    assert mirror.equals_snapshot(snap)


def test_running_world_with_stalled_ws_client_keeps_ticking(client):
    wid = make_world(client)["world_id"]
    with client.websocket_connect(f"/worlds/{wid}/stream"):
        client.post(f"/worlds/{wid}/start")
        time.sleep(1.5)
        info = client.get(f"/worlds/{wid}").json()
        client.post(f"/worlds/{wid}/pause")
    assert info["tick"] > 50
    assert info["stats"]["stream_clients"] == 1


def test_events_payload_columns():
    sim, pol, hub = _hub_world()
    q, _ = hub.subscribe(None, None, maxsize=10_000)
    q.drain()
    ev = EventBatch.build(1, "emit", agent_id=np.array([1, 2]), payload={"symbol": 3})
    hub.publish_tick(sim.render_state(), ev, BirthBatch.empty())
    import orjson

    msgs = [orjson.loads(d) for _, d in q.drain()]
    kinds = [m["kind"] for m in msgs]
    assert kinds == ["delta", "events"]
    cols = msgs[1]["payload"]["events"]
    assert cols["agent_id"] == [1, 2] and cols["target_id"] == [None, None]
    assert cols["row"] == [None, None]


def test_backpressure_counters_are_cumulative_and_keyframe_encoded_once_per_tick():
    sim, pol, hub = _hub_world()
    slow, _ = hub.subscribe(None, None)
    slow.drain()
    hub.configure("br-x", True, "SYNTHETIC")
    for _ in range(40):
        r = sim.step(pol.act(sim.observe()))
        hub.publish_tick(sim.render_state(), r.events, r.births)
    stats = hub.stats()
    assert stats["dropped_messages"] > 0 and stats["keyframes_sent"] >= 2
    hub.unsubscribe(slow)
    assert hub.stats()["dropped_messages"] == stats["dropped_messages"]
    assert hub.stats()["keyframes_sent"] == stats["keyframes_sent"]
    hub.configure("br-y", True, "SYNTHETIC")
    hub.subscribe(None, None)
    assert hub.stats()["keyframes_sent"] == stats["keyframes_sent"] + 1
    assert hub.stats()["dropped_messages"] == stats["dropped_messages"]
    # one keyframe payload encode per tick regardless of how many clients overflow
    sim2, pol2, hub2 = _hub_world()
    clients = [hub2.subscribe(None, None)[0] for _ in range(5)]
    for c in clients:
        c.drain()
    hub2.messages = 0
    hub2.encode_seconds = 0.0
    import orjson

    ticks = 20
    for _ in range(ticks):
        r = sim2.step(pol2.act(sim2.observe()))
        hub2.publish_tick(sim2.render_state(), r.events, r.births)
    assert hub2.messages == 2 * ticks
    for c in clients:
        assert c.keyframes >= 1
        for _, data in c.drain():
            env = orjson.loads(data)
            assert env["kind"] in ("snapshot", "delta", "events")
    assert all(c.dropped > 0 for c in clients)
