import jax
import jax.numpy as jnp
import numpy as np
import pytest

import contracts as c
from contracts import schemas


def test_default_sizes_match_contract_v0():
    cfg = c.DEFAULT_CONFIG
    assert cfg.num_targets == 8 + 16 + 1
    assert c.NO_TARGET == cfg.no_target == 24
    assert c.NO_MESSAGE == c.SILENT == 16
    assert cfg.num_emitted_symbols == 17
    assert cfg.head_sizes() == {
        "action_type": 12,
        "target_id": 25,
        "direction": 9,
        "parameter": 4,
        "emitted_symbol": 17,
    }
    spec = c.observation_spec()
    assert spec.spatial_grid.shape == (11, 11, 8)
    assert spec.received_signals.dtype == jnp.int32
    assert spec.action_mask.target_id.shape == (12, 25)


def test_zeros_observation_is_valid_for_any_batch():
    for batch in [(), (3,), (2, 5)]:
        assert c.check_observation(c.zeros_observation(batch)) == batch
        assert c.check_action(c.noop_action(batch), mask=c.sentinel_action_mask(batch)) == batch
        assert c.check_step_info(c.empty_step_info(batch)) == batch


def test_non_default_config():
    cfg = c.ContractConfig(grid_size=7, max_nearby_agents=4, max_nearby_objects=6)
    obs = c.zeros_observation((2,), cfg)
    assert obs.spatial_grid.shape == (2, 7, 7, 8)
    assert cfg.no_target == 10
    c.check_observation(obs, cfg)
    with pytest.raises(c.ContractError):
        c.check_observation(obs)
    with pytest.raises(ValueError):
        c.ContractConfig(grid_size=10)


def test_check_observation_rejects_bad_dtype_shape_and_values():
    obs = c.zeros_observation((2,))
    with pytest.raises(c.ContractError, match="dtype"):
        c.check_observation(obs.replace(received_signals=obs.received_signals.astype(jnp.float32)))
    with pytest.raises(c.ContractError, match="shape"):
        c.check_observation(obs.replace(spatial_grid=jnp.zeros((2, 9, 9, 8))))
    with pytest.raises(c.ContractError, match="batch shape"):
        c.check_observation(obs.replace(inventory=jnp.zeros((3, 8))))
    with pytest.raises(c.ContractError, match="received_signals"):
        c.check_observation(obs.replace(received_signals=jnp.full((2, 8), 17, jnp.int32)))
    with pytest.raises(c.ContractError, match="masked-out"):
        c.check_observation(obs.replace(nearby_agents=jnp.ones((2, 8, 16))))
    bad_mask = obs.action_mask.replace(direction=jnp.zeros((2, c.NUM_ACTION_TYPES, 9), bool))
    with pytest.raises(c.ContractError, match="no valid entry"):
        c.check_observation(obs.replace(action_mask=bad_mask))


def test_action_is_valid_uses_conditional_rows():
    mask = c.sentinel_action_mask((3,))
    mask = mask.replace(
        action_type=mask.action_type.at[:, c.ActionType.MOVE].set(True),
        direction=mask.direction.at[:, c.ActionType.MOVE, :]
        .set(False)
        .at[:, c.ActionType.MOVE, c.Direction.E]
        .set(True),
    )
    a = c.noop_action((3,))
    a = a.replace(
        action_type=jnp.array([0, 1, 1], jnp.int32),
        direction=jnp.array([8, 2, 8], jnp.int32),
    )
    valid = np.asarray(jax.jit(c.action_is_valid)(a, mask))
    assert valid.tolist() == [True, True, False]
    with pytest.raises(c.ContractError, match="invalid under mask"):
        c.check_action(a, mask=mask)
    with pytest.raises(c.ContractError, match="outside"):
        c.check_action(a.replace(emitted_symbol=jnp.full((3,), 17, jnp.int32)))


def test_contract_pytrees_jit_and_vmap():
    obs = c.zeros_observation((4,))

    @jax.jit
    def f(o):
        return jax.vmap(lambda x: x.spatial_grid.sum() + x.action_mask.action_type.sum())(o)

    assert f(obs).shape == (4,)


def test_step_info_invariants():
    info = c.empty_step_info((2,))
    with pytest.raises(c.ContractError, match="born implies alive"):
        c.check_step_info(info.replace(born=jnp.array([True, False])))
    with pytest.raises(c.ContractError, match="agent_id"):
        c.check_step_info(info.replace(alive=jnp.array([True, False])))


@pytest.mark.parametrize("kind", list(schemas.SCHEMAS))
def test_parquet_schemas_roundtrip(tmp_path, kind):
    rows = {
        "SimulationEvent": dict(
            world_id=0,
            tick=5,
            event_type="death",
            agent_id=3,
            target_id=None,
            location=[1.0, 2.0],
            payload=schemas.encode_payload({"cause": "starvation", "energy": 0.0}),
        ),
        "BirthEvent": dict(
            world_id=1,
            tick=7,
            parent_id=None,
            offspring_id=9,
            parent_genome_id=None,
            offspring_slot=2,
        ),
        "WorldSnapshot": dict(
            world_id=0,
            tick=0,
            terrain=[[0, 1], [1, 0]],
            resources=[[[0.5], [0.0]], [[0.0], [1.0]]],
            agent_ids=[0, 1],
            agent_positions=[[0.0, 0.0], [1.0, 1.0]],
            agent_visual_states=[[0.9], [0.4]],
            object_states=[],
            population=2,
        ),
        "WorldIntervention": dict(
            world_id=0,
            scheduled_tick=100,
            intervention_type="drought",
            region=[0, 0, 4, 4],
            parameters=schemas.encode_payload({"severity": 0.5}),
        ),
        "TrainingMetric": dict(
            run_id="r",
            seed=0,
            world_id=None,
            update_step=1,
            env_steps=256,
            wall_time_s=1.5,
            metric="episode_return",
            value=0.25,
            data_label="SYNTHETIC",
        ),
    }[kind]
    table = schemas.to_table(kind, [rows])
    path = str(tmp_path / f"{kind}.parquet")
    schemas.write_table(kind, table, path, metadata={"note": "test"})
    back = schemas.read_table(kind, path)
    assert back.to_pylist()[0]["schema_version"] == c.SCHEMA_VERSION
    assert back.schema.metadata[b"schema_version"] == c.SCHEMA_VERSION.encode()
    assert back.schema.metadata[b"note"] == b"test"


def test_payload_must_be_flat():
    with pytest.raises(ValueError, match="flat"):
        schemas.encode_payload({"a": {"b": 1}})
    assert schemas.decode_payload(schemas.encode_payload({"a": 1})) == {"a": 1}


def test_validate_table_rejects_wrong_type():
    import pyarrow as pa

    t = pa.table({"schema_version": ["0.1.0"], "world_id": pa.array([0], pa.int64())})
    with pytest.raises(ValueError):
        schemas.validate_table("BirthEvent", t)
