"""CONTRACT_V0 adapter: the engine must satisfy Engineer 2's contract validators.

Skipped when the shared ``contracts`` package (schema 0.1.0) is not importable.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

C = pytest.importorskip("contracts")
if not hasattr(C, "ContractConfig"):
    pytest.skip("CONTRACT_V0 contracts package not available", allow_module_level=True)

from simulation import contract_v0 as v0  # noqa: E402
from simulation import env, scenarios  # noqa: E402
from simulation import spec as S  # noqa: E402

CFG = v0.world_config(height=32, width=32, max_agents=24, initial_agents=12, max_objects=32,
                      initial_object_fraction=0.3, hazard_spawn_prob=0.02)
CCFG = v0.contract_config(CFG)


def sample(mask, key):
    """Sample a valid V0 action from the conditional masks (as a learner would)."""
    k = jax.random.split(key, 5)
    a = mask.action_type.shape[0]
    rows = jnp.arange(a)
    logit = lambda m: jnp.where(m, 0.0, -1e9)  # noqa: E731
    at = jax.random.categorical(k[0], logit(mask.action_type))
    tg = jax.random.categorical(k[1], logit(mask.target_id[rows, at]))
    dr = jax.random.categorical(k[2], logit(mask.direction[rows, at]))
    pr = jax.random.categorical(k[3], logit(mask.parameter[rows, at]))
    sy = jax.random.categorical(k[4], logit(mask.emitted_symbol))
    return C.AgentAction(*(x.astype(jnp.int32) for x in (at, tg, dr, pr, sy)))


def test_reset_satisfies_contract():
    state, obs, info = v0.reset(CFG, jax.random.PRNGKey(0))
    C.check_observation(obs, CCFG, batch_shape=(CFG.max_agents,))
    C.check_step_info(info)
    assert np.array_equal(np.asarray(info.born), np.asarray(state.agents.alive))
    assert (np.asarray(state.agents.orientation) == 0).all()


def test_rollout_with_masked_random_actions_satisfies_contract():
    state, obs, info = v0.reset(CFG, jax.random.PRNGKey(1))
    key = jax.random.PRNGKey(2)
    for _ in range(25):
        key, ka, ks = jax.random.split(key, 3)
        act = sample(obs.action_mask, ka)
        C.check_action(act, CCFG, mask=obs.action_mask)
        state, obs, info, events, births = v0.step(CFG, state, act, ks)
        C.check_observation(obs, CCFG)
        C.check_step_info(info)
        term, trunc = np.asarray(info.terminated), np.asarray(info.truncated)
        assert not (term & trunc).any()
        assert not (np.asarray(info.born) & term).any()  # no same-tick slot reuse


def test_move_directions_are_absolute():
    cfg = v0.world_config(**{k: v for k, v in scenarios.small_config().to_dict().items()
                             if k not in ("materials", "geometries", "max_nearby_objects",
                                          "max_received_signals", "max_nearby_agents")})
    s = v0.north_up(scenarios.flat_world(cfg, agents=[(5, 5, S.Orientation.WEST)]))
    a = cfg.max_agents
    for vdir, expect in [(C.Direction.N, (4, 5)), (C.Direction.E, (5, 6)),
                         (C.Direction.S, (6, 5)), (C.Direction.W, (5, 4))]:
        act = C.noop_action((a,), v0.contract_config(cfg))
        act = act.replace(action_type=act.action_type.at[0].set(C.ActionType.MOVE),
                          direction=act.direction.at[0].set(vdir))
        s2, _, info, _, _ = v0.step(cfg, s, act, jax.random.PRNGKey(0))
        assert tuple(np.asarray(s2.agents.pos[0])) == expect
    # Diagonals are never valid.
    obs = v0.observation(cfg, s)
    diag = [C.Direction.NE, C.Direction.SE, C.Direction.SW, C.Direction.NW]
    assert not np.asarray(obs.action_mask.direction)[:, :, diag].any()


def test_object_target_pickup_and_manipulate():
    base = scenarios.small_config()
    cfg = v0.world_config(**{k: v for k, v in base.to_dict().items()
                             if k not in ("materials", "geometries", "max_nearby_objects",
                                          "max_received_signals", "max_nearby_agents")})
    ccfg = v0.contract_config(cfg)
    s = v0.north_up(scenarios.flat_world(
        cfg, agents=[(5, 5, 0)], objects=[(5, 6, S.MaterialId.WOOD, S.Geometry.BLOCK)]))
    obs = v0.observation(cfg, s)
    ka = cfg.max_nearby_agents
    assert bool(obs.nearby_objects_mask[0, 0])
    assert bool(obs.action_mask.target_id[0, C.ActionType.PICKUP, ka])
    a = cfg.max_agents
    act = C.noop_action((a,), ccfg)
    # Reshape the object into a wedge (MANIPULATE parameter 4 + WEDGE).
    act2 = act.replace(action_type=act.action_type.at[0].set(C.ActionType.MANIPULATE),
                       target_id=act.target_id.at[0].set(ka),
                       parameter=act.parameter.at[0].set(4 + S.Geometry.WEDGE))
    s2, *_ = v0.step(cfg, s, act2, jax.random.PRNGKey(0))
    assert int(s2.objects.geometry[0]) == S.Geometry.WEDGE
    # Pick it up by target.
    act3 = act.replace(action_type=act.action_type.at[0].set(C.ActionType.PICKUP),
                       target_id=act.target_id.at[0].set(ka))
    s3, _, info, _, _ = v0.step(cfg, s2, act3, jax.random.PRNGKey(0))
    assert int(s3.agents.held_object[0]) == 0


def test_food_consumed_and_energy_delta():
    base = scenarios.small_config()
    cfg = v0.world_config(**{k: v for k, v in base.to_dict().items()
                             if k not in ("materials", "geometries", "max_nearby_objects",
                                          "max_received_signals", "max_nearby_agents")})
    s = v0.north_up(scenarios.flat_world(cfg, agents=[(5, 5, 0)], vegetation=3.0))
    a = cfg.max_agents
    act = C.noop_action((a,), v0.contract_config(cfg))
    act = act.replace(action_type=act.action_type.at[0].set(C.ActionType.CONSUME),
                      parameter=act.parameter.at[0].set(2))
    _, _, info, _, _ = v0.step(cfg, s, act, jax.random.PRNGKey(0))
    assert float(info.food_consumed[0]) == pytest.approx(cfg.bite_size)
    assert float(info.energy_delta[0]) > 0


def test_batched_and_records():
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    states, obs, info = v0.batch_reset(CFG, keys)
    C.check_observation(obs, CCFG, batch_shape=(2, CFG.max_agents))
    acts = jax.vmap(sample)(obs.action_mask, jax.random.split(jax.random.PRNGKey(3), 2))
    states, obs, info, events, births = v0.batch_step(CFG, states, acts, keys)
    ev0 = jax.tree.map(lambda x: x[0], events)
    recs = v0.events_to_v0_records(ev0)
    for r in recs:
        json.loads(r["payload"])
        assert r["schema_version"] == C.SCHEMA_VERSION
    snap = v0.snapshot_to_v0_record(env.get_snapshot(CFG, jax.tree.map(lambda x: x[0], states)))
    assert snap["population"] == len(snap["agent_ids"])
    try:
        from contracts import schemas
    except Exception:  # pyarrow missing
        return
    if recs:
        schemas.validate_table("SimulationEvent", schemas.to_table("SimulationEvent", recs))


def test_intervention_from_v0():
    st, _, _ = v0.reset(CFG, jax.random.PRNGKey(0))
    iv = v0.intervention_from_v0(CFG, {
        "world_id": 0, "scheduled_tick": 0, "intervention_type": "spawn_hazard",
        "region": [4, 4, 12, 12], "parameters": json.dumps({"intensity": 0.8, "duration": 10})})
    st2 = env.apply_intervention(CFG, st, iv)
    assert bool(st2.hazards.active.any())
    with pytest.raises(ValueError):
        v0.intervention_from_v0(CFG, {"world_id": 0, "scheduled_tick": 0,
                                      "intervention_type": "scale_vegetation",
                                      "parameters": "{}"})
