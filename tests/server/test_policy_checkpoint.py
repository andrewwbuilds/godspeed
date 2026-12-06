"""A world driven by a frozen trained-policy checkpoint: start, stream, step, restore.

The tiny checkpoint is written here through Engineer 2's public learning API
(``initialize_policy`` + ``save_training_state``), so the test exercises the real Orbax layout
and the real restore/act path without a training run. When the Experiment 1 checkpoint named in
configs/game/policies.yaml is present locally, the last test also drives it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from server_helpers import StreamMirror, make_world

from server.app import create_app
from server.settings import Settings

EXP1 = Path("benchmarks/learning/results/exp1/checkpoints/d_gru_ppo-food_collection-s1000")


def _write_checkpoint(directory: Path, slots: int = 8) -> None:
    jax = pytest.importorskip("jax")
    from agents.config import SMALL
    from learning.api import initialize_policy, save_training_state
    from learning.config import PPOConfig, TrainConfig

    cfg = TrainConfig(
        agent=SMALL,
        ppo=PPOConfig(num_worlds=1, num_slots=slots, rollout_len=32, seq_len=16,
                      total_updates=1),
    )
    state = initialize_policy(cfg, jax.random.PRNGKey(0))
    save_training_state(state, str(directory))


@pytest.fixture
def ckpt_settings(tmp_path):
    _write_checkpoint(tmp_path / "ckpts" / "unit-run")
    reg = tmp_path / "policies.yaml"
    reg.write_text("schema: policy-registry/1\ncheckpoints:\n  unit:\n    path: unit-run\n"
                   "    description: unit test\n")
    return Settings(data_dir=tmp_path / "data", max_worlds=8, stream_ring=64, client_queue=16,
                    policy_config=reg, policy_checkpoints=tmp_path / "ckpts")


@pytest.fixture
def trained_client(ckpt_settings):
    with TestClient(create_app(ckpt_settings)) as c:
        yield c


def test_capabilities_report_trained_policy(trained_client):
    w = make_world(trained_client, adapter="mock_jax", policy="checkpoint:unit",
                   height=16, width=16, population=8)
    assert w["policy_info"]["kind"] == "trained"
    assert w["policy_info"]["is_baseline"] is False
    assert w["policy_info"]["checkpoint_ref"] == "checkpoint:unit"
    caps = trained_client.get(f"/worlds/{w['world_id']}/capabilities").json()
    assert caps["policy"]["kind"] == "trained"
    assert caps["policy"]["metadata"]["sharing"] == "shared"
    assert caps["policy"]["metadata"]["trained_slots"] == 8
    assert caps["data_label"] == "SYNTHETIC"
    status = trained_client.get("/adapters").json()["adapters"]["trained_policy"]
    assert status["available"] is True
    assert status["checkpoints"]["unit"]["present"] is True


def test_checkpoint_world_starts_streams_and_steps(trained_client):
    w = make_world(trained_client, adapter="mock_jax", policy="checkpoint:unit",
                   height=16, width=16, population=8, seed=4)
    wid = w["world_id"]
    with trained_client.websocket_connect(f"/worlds/{wid}/stream") as ws:
        mirror = StreamMirror()
        mirror.apply(ws.receive_json())
        trained_client.post(f"/worlds/{wid}/step", json={"ticks": 5})
        while mirror.tick != 5 or mirror.kinds[-1] != "delta":
            msg = ws.receive_json()
            assert msg["mock"] is True and msg["data_label"] == "SYNTHETIC"
            mirror.apply(msg)
    snap = trained_client.get(f"/worlds/{wid}/snapshot").json()
    assert mirror.equals_snapshot(snap)
    info = trained_client.get(f"/worlds/{wid}").json()
    assert info["tick"] == 5 and info["policy_info"]["kind"] == "trained"
    assert info["stats"]["ticks_total"] == 5


def test_trained_policy_world_is_deterministic_and_forkable(trained_client):
    a = make_world(trained_client, adapter="mock_jax", policy="checkpoint:unit",
                   height=16, width=16, population=8, seed=11)["world_id"]
    b = make_world(trained_client, adapter="mock_jax", policy="checkpoint:unit",
                   height=16, width=16, population=8, seed=11)["world_id"]
    for wid in (a, b):
        trained_client.post(f"/worlds/{wid}/step", json={"ticks": 12})

    def snap(wid):
        p = trained_client.get(f"/worlds/{wid}/snapshot").json()["payload"]
        return p["agents"], p["resources"]["b64"]

    assert snap(a) == snap(b)
    ck = trained_client.post(f"/worlds/{a}/checkpoints").json()
    assert "memory.npz" in ck["manifest"]["owners"]["policy"]["files"]
    trained_client.post(f"/worlds/{a}/step", json={"ticks": 8})
    fork = trained_client.post(f"/worlds/{a}/fork",
                               json={"checkpoint_id": ck["checkpoint_id"]}).json()
    trained_client.post(f"/worlds/{fork['world_id']}/step", json={"ticks": 8})
    assert snap(fork["world_id"]) == snap(a)


def test_unknown_checkpoint_is_rejected_clearly(trained_client):
    r = trained_client.post("/worlds", json={"adapter": "mock_jax", "policy": "checkpoint:nope",
                                             "height": 16, "width": 16, "population": 8})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "adapter_unavailable"
    assert "not found" in r.json()["error"]["message"]
    r = trained_client.post("/worlds", json={"adapter": "mock_jax",
                                             "policy": "checkpoint:../outside",
                                             "height": 16, "width": 16, "population": 8})
    assert r.status_code == 422


def test_continued_learning_is_refused(trained_client):
    r = trained_client.post("/worlds", json={"adapter": "mock_jax", "policy": "checkpoint:unit",
                                             "policy_mode": "continued_learning",
                                             "height": 16, "width": 16, "population": 8})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "policy_mode_unsupported"


@pytest.mark.skipif(not (EXP1 / "config").exists(),
                    reason="Exp 1 checkpoint absent (gitignored; docs/game/integration.md)")
def test_exp1_registry_checkpoint_drives_a_world():
    with TestClient(create_app(Settings(data_dir=Path("/tmp/godspeed-exp1-test-data"),
                                        max_worlds=4))) as c:
        w = make_world(c, adapter="mock_jax", policy="checkpoint:exp1-food-collection-gru",
                       height=16, width=16, population=8, seed=2)
        assert w["policy_info"]["kind"] == "trained"
        assert w["policy_info"]["metadata"]["recurrent"] is True
        c.post(f"/worlds/{w['world_id']}/step", json={"ticks": 10})
        rows = c.get(f"/worlds/{w['world_id']}/events", params={"limit": 5000}).json()["rows"]
        assert rows, "a trained policy world must produce events"


def test_learning_api_runs_in_the_world_worker_thread(ckpt_settings, monkeypatch):
    """The policy's learning-API call must never run on the asyncio event loop."""
    import threading

    from server.adapters import policy_checkpoint
    from server.settings import Settings as S

    seen: list[str] = []
    original = policy_checkpoint.PolicyCheckpoint.act

    def recording(self, observation):
        seen.append(threading.current_thread().name)
        return original(self, observation)

    monkeypatch.setattr(policy_checkpoint.PolicyCheckpoint, "act", recording)
    with TestClient(create_app(S(data_dir=ckpt_settings.data_dir, max_worlds=2,
                                 stream_ring=8, client_queue=4,
                                 policy_config=ckpt_settings.policy_config,
                                 policy_checkpoints=ckpt_settings.policy_checkpoints))) as c:
        w = make_world(c, adapter="mock_jax", policy="checkpoint:unit", height=16, width=16,
                       population=8)
        c.post(f"/worlds/{w['world_id']}/step", json={"ticks": 3})
    assert seen and all(name.startswith("world-") for name in seen), seen
