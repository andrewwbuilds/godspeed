"""Checkpoint round trips, deterministic continuation, batched consistency,
seed reproducibility, interventions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from simulation import spec
from simulation.types import WorldIntervention
from simulation import env, fixtures, scenarios
from simulation.config import WorldConfig
from simulation.events import events_to_records
from simulation.persistence import load_checkpoint, save_checkpoint
from simulation.snapshot import snapshot_to_dict

CFG = WorldConfig(height=32, width=32, max_agents=32, initial_agents=16, max_objects=32,
                  initial_object_fraction=0.25, hazard_spawn_prob=0.05, hazard_duration=10)


def trees_equal(a, b, float_tol=0.0):
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        if float_tol and x.dtype.kind == "f":
            np.testing.assert_allclose(x, y, rtol=float_tol, atol=float_tol)
        else:
            np.testing.assert_array_equal(x, y)


def run(cfg, state, n, seed):
    key = jax.random.PRNGKey(seed)
    for _ in range(n):
        key, kp, ks = jax.random.split(key, 3)
        a = fixtures.random_policy(env.observe(cfg, state), kp)
        state, *_ = env.step(cfg, state, a, ks)
    return state


def test_seed_reproducibility():
    a = run(CFG, env.reset(CFG, jax.random.PRNGKey(1)), 30, 5)
    b = run(CFG, env.reset(CFG, jax.random.PRNGKey(1)), 30, 5)
    trees_equal(a, b)
    c = run(CFG, env.reset(CFG, jax.random.PRNGKey(2)), 30, 5)
    assert not np.array_equal(np.asarray(a.agents.pos), np.asarray(c.agents.pos))


def test_checkpoint_roundtrip_and_continuation(tmp_path):
    s = run(CFG, env.reset(CFG, jax.random.PRNGKey(3)), 20, 0)
    ckpt = env.serialize(CFG, s)
    cfg2, s2 = env.restore(ckpt)
    assert cfg2 == CFG
    trees_equal(s, s2)
    trees_equal(run(CFG, s, 15, 9), run(cfg2, s2, 15, 9))
    path = str(tmp_path / "world.npz")
    save_checkpoint(path, CFG, s)
    cfg3, s3 = load_checkpoint(path)
    trees_equal(s, s3)
    assert cfg3 == CFG


def test_restore_rejects_bad_checkpoints():
    s = env.reset(CFG, jax.random.PRNGKey(0))
    ckpt = env.serialize(CFG, s)
    with pytest.raises(ValueError):
        env.restore({**ckpt, "format": "other"})
    bad = dict(ckpt["arrays"])
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError):
        env.restore({**ckpt, "arrays": bad})


def test_batched_matches_unbatched():
    # vmap may fuse float ops differently: integers (positions, ids, terrain,
    # actions' effects) must match exactly, floats up to float32 rounding.
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    bstate = env.batch_reset(CFG, keys)
    singles = [env.reset(CFG, k) for k in keys]
    trees_equal(bstate, jax.tree.map(lambda *x: jnp.stack(x), *singles), 1e-5)
    step_keys = jax.random.split(jax.random.PRNGKey(1), 3)
    for t in range(5):
        bobs = env.batch_observe(CFG, bstate)
        pol_keys = jax.random.split(jax.random.PRNGKey(100 + t), 3)
        bact = jax.vmap(fixtures.random_policy)(bobs, pol_keys)
        bstate, btr, bev, _ = env.batch_step(CFG, bstate, bact, step_keys)
        for w in range(3):
            act_w = jax.tree.map(lambda x, w=w: x[w], bact)
            singles[w], tr, ev, _ = env.step(CFG, singles[w], act_w, step_keys[w])
    trees_equal(bstate, jax.tree.map(lambda *x: jnp.stack(x), *singles), 1e-5)


def test_intervention_validation_and_scheduling():
    cfg = scenarios.small_config()
    s = scenarios.flat_world(cfg, agents=[(5, 5, 0)], vegetation=4.0)

    def iv(kind, region, params, tick=0):
        return WorldIntervention(
            world_id=jnp.asarray(0), scheduled_tick=jnp.asarray(tick),
            intervention_type=jnp.asarray(kind), region=jnp.asarray(region),
            parameters=jnp.asarray(params + [0.0] * (4 - len(params)), jnp.float32))

    with pytest.raises(ValueError):
        env.apply_intervention(cfg, s, iv(spec.InterventionType.SCALE_VEGETATION,
                                          [0, 0, 99, 4], [0.5]))
    with pytest.raises(ValueError):
        env.apply_intervention(cfg, s, iv(42, [0, 0, 4, 4], [0.5]))
    with pytest.raises(ValueError):
        env.apply_intervention(cfg, s, iv(spec.InterventionType.SCALE_VEGETATION,
                                          [0, 0, 4, 4], [float("nan")]))
    # Immediate.
    s1 = env.apply_intervention(cfg, s, iv(spec.InterventionType.SCALE_VEGETATION,
                                           [0, 0, 4, 4], [0.5]))
    assert float(s1.resources.vegetation[0, 0]) == pytest.approx(2.0)
    assert float(s1.resources.vegetation[10, 10]) == pytest.approx(4.0)
    # Scheduled: fires at the start of tick 2, reported in step 1's events.
    s2 = env.apply_intervention(cfg, s, iv(spec.InterventionType.TEMPERATURE_OFFSET,
                                           [0, 0, 16, 16], [-10.0], tick=2))
    assert float(s2.terrain.temperature_offset[0, 0]) == 0.0
    noop = fixtures.noop_actions(cfg.max_agents)
    s3, _, ev0, _ = env.step(cfg, s2, noop, jax.random.PRNGKey(0))
    assert float(s3.terrain.temperature_offset[0, 0]) == 0.0
    s4, _, ev1, _ = env.step(cfg, s3, noop, jax.random.PRNGKey(0))
    assert float(s4.terrain.temperature_offset[0, 0]) == -10.0
    recs = events_to_records(ev1)
    assert any(r["event_type"] == "INTERVENTION" for r in recs)
    # Hazard intervention.
    s5 = env.apply_intervention(cfg, s, iv(spec.InterventionType.SPAWN_HAZARD,
                                           [4, 4, 8, 8], [1.0, 20.0]))
    assert bool(s5.hazards.active.any())


def test_snapshot_and_event_export_are_json_compatible():
    import json

    s = run(CFG, env.reset(CFG, jax.random.PRNGKey(0)), 3, 0)
    snap = snapshot_to_dict(env.get_snapshot(CFG, s))
    json.dumps(snap)
    assert snap["population"] == len(snap["agents"])
    a = fixtures.random_policy(env.observe(CFG, s), jax.random.PRNGKey(0))
    _, _, ev, _ = env.step(CFG, s, a, jax.random.PRNGKey(1))
    json.dumps(events_to_records(ev))
