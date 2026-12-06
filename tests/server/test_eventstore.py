import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from server_helpers import make_world

from contracts import schemas as cs
from server.adapters.base import RenderState
from server.eventstore import TABLES
from server.telemetry import MovementTelemetry


def _files(settings, table):
    return sorted((settings.data_dir / "events").rglob(f"{table}/part-*.parquet"))


def test_files_follow_contract_schemas_and_metadata(client, settings):
    w = make_world(client, telemetry={"snapshot_every": 10, "movement": "sampled",
                                      "movement_every": 5, "flush_rows": 100})
    wid = w["world_id"]
    client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "add_resource", "parameters": {"amount": 1.0}})
    client.post(f"/worlds/{wid}/step", json={"ticks": 30})
    client.get(f"/worlds/{wid}/events", params={"limit": 1})
    for table, kind in TABLES.items():
        files = _files(settings, table)
        assert files, table
        for f in files:
            assert f"world={wid}" in str(f) and f"branch={w['branch_id']}" in str(f)
            t = cs.read_table(kind, str(f))
            assert set(t.column("data_label").to_pylist()) == {"SYNTHETIC"}
            assert set(t.column("mock").to_pylist()) == {True}
            meta = pq.read_metadata(f).metadata
            for key in (b"seed", b"config_hash", b"sim_version", b"policy_version",
                        b"checkpoint_ref", b"branch_id", b"world_id", b"experiment_id"):
                assert key in meta, key
            assert meta[b"contract"] == kind.encode()
    snaps = client.get(f"/worlds/{wid}/history/snapshots").json()
    assert [r["tick"] for r in snaps["rows"]] == [10, 20, 30]
    samples = client.get(f"/worlds/{wid}/events", params={"event_type": "position_sample"}
                         ).json()
    assert {r["tick"] for r in samples["rows"]} == {5, 10, 15, 20, 25, 30}
    births = client.get(f"/worlds/{wid}/history/births", params={"tick_to": 0}).json()
    assert births["total"] == 64


def test_event_query_filters(client):
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/step", json={"ticks": 40})
    page = client.get(f"/worlds/{wid}/events", params={
        "event_type": "consume", "tick_from": 10, "tick_to": 20, "limit": 5}).json()
    assert page["total"] > 5 and len(page["rows"]) == 5
    assert all(r["event_type"] == "consume" and 10 <= r["tick"] <= 20 for r in page["rows"])
    page2 = client.get(f"/worlds/{wid}/events", params={
        "event_type": "consume", "tick_from": 10, "tick_to": 20, "limit": 5, "offset": 5}).json()
    assert page2["rows"] != page["rows"]
    agent = client.get(f"/worlds/{wid}/events", params={"agent_id": 3}).json()
    assert agent["total"] > 0 and all(r["agent_id"] == 3 for r in agent["rows"])
    assert client.get(f"/worlds/{wid}/events", params={"limit": 0}).status_code == 422
    assert client.get(f"/worlds/{wid}/events",
                      params={"branch_id": "br-missing"}).status_code == 404


@pytest.mark.parametrize("fmt", ["csv", "parquet", "json"])
@pytest.mark.parametrize("table", ["events", "births", "interventions"])
def test_export_formats(client, tmp_path, fmt, table):
    wid = make_world(client)["world_id"]
    client.post(f"/worlds/{wid}/interventions", json={
        "intervention_type": "add_resource", "parameters": {"amount": 1.0}})
    client.post(f"/worlds/{wid}/step", json={"ticks": 10})
    r = client.get(f"/worlds/{wid}/export", params={"table": table, "format": fmt})
    assert r.status_code == 200, r.text
    assert "SYNTHETIC" in r.headers["content-disposition"]
    out = tmp_path / f"x.{fmt}"
    out.write_bytes(r.content)
    if fmt == "parquet":
        assert pq.read_table(out).num_rows > 0
    elif fmt == "json":
        rows = json.loads(out.read_text())
        assert rows and rows[0]["data_label"] == "SYNTHETIC"
    else:
        lines = out.read_text().splitlines()
        assert len(lines) > 1 and "data_label" in lines[0]


def test_export_missing_table_data(client):
    wid = make_world(client)["world_id"]
    r = client.get(f"/worlds/{wid}/export", params={"table": "snapshots"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "no_data"
    assert client.get(f"/worlds/{wid}/export", params={"table": "secrets"}).status_code == 422


def _rs(tick, ids, pos):
    return RenderState(tick=tick, terrain=np.zeros((4, 4), np.uint8),
                       resources=np.zeros((1, 4, 4), np.uint8), agent_ids=np.array(ids, np.int64),
                       agent_pos=np.array(pos, np.float32), agent_visual=np.zeros((len(ids), 1),
                                                                                    np.float32),
                       objects=np.zeros((0, 0), np.float32))


def test_movement_telemetry_modes():
    frames = [_rs(0, [1, 2], [[0, 0], [3, 3]]), _rs(1, [1, 2], [[0, 1], [3, 3]]),
              _rs(2, [1, 3], [[1, 1], [2, 2]]), _rs(3, [1, 3], [[1, 2], [2, 3]]),
              _rs(4, [1, 3], [[1, 2], [2, 3]])]
    full = MovementTelemetry("full", 1)
    full.prime(frames[0])
    out = [full.observe(f) for f in frames[1:]]
    assert [list(o.agent_id) for o in out] == [[1], [1], [1, 3], []]
    agg = MovementTelemetry("aggregated", 2)
    agg.prime(frames[0])
    out = [agg.observe(f) for f in frames[1:]]
    assert len(out[0]) == 0
    s2 = {int(a): json.loads(p) for a, p in zip(out[1].agent_id, out[1].payload, strict=True)}
    assert s2[1]["path_length"] == 2 and s2[1]["net_drow"] == 1 and s2[1]["net_dcol"] == 1
    assert s2[2]["ticks"] == 1 and s2[3]["ticks"] == 1
    s4 = {int(a): json.loads(p) for a, p in zip(out[3].agent_id, out[3].payload, strict=True)}
    assert s4[1]["path_length"] == 1 and s4[3]["path_length"] == 1 and 2 not in s4
    samp = MovementTelemetry("sampled", 2)
    samp.prime(frames[0])
    assert [len(samp.observe(f)) for f in frames[1:]] == [0, 2, 0, 2]
    off = MovementTelemetry("off", 1)
    assert len(off.observe(frames[1])) == 0
