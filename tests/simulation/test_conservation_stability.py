"""Resource conservation, long-duration stability and stress configurations."""

import os

import jax
import numpy as np
import pytest

from simulation import spec
from simulation import env, fixtures
from simulation.config import WorldConfig
from tests.simulation.helpers import check_invariants

K, M = spec.ItemKind, spec.MaterialId


def material_totals(state):
    res, ag, ob = state.resources, state.agents, state.objects
    alive = np.asarray(ob.alive)
    mat = np.asarray(ob.material)
    mass = np.asarray(ob.mass)
    out = {}
    for name, kind, m, deposit in [("wood", K.WOOD, M.WOOD, res.wood),
                                   ("stone", K.STONE, M.STONE, res.stone),
                                   ("ore", K.ORE, M.ORE, res.ore)]:
        out[name] = (
            float(np.asarray(deposit, np.float64).sum())
            + float(np.asarray(res.ground[..., kind], np.float64).sum())
            + float(np.asarray(ag.inventory[:, kind], np.float64)[np.asarray(ag.alive)].sum())
            + float(mass[alive & (mat == m)].sum())
        )
    return out


def test_materials_are_conserved_without_regrowth():
    cfg = WorldConfig(height=32, width=32, max_agents=32, initial_agents=24, max_objects=64,
                      initial_object_fraction=0.3, enable_regrowth=False, hazard_spawn_prob=0.02,
                      hazard_duration=20, hazard_object_wear=0.5)
    s = env.reset(cfg, jax.random.PRNGKey(4))
    # Seed inventories so manipulation actions have material to work with.
    s = s._replace(agents=s.agents._replace(
        inventory=s.agents.inventory.at[:, K.WOOD:].set(2.0 * s.agents.alive[:, None])))
    before = material_totals(s)
    run = env.make_rollout(cfg, fixtures.random_policy, 300)
    s2, _ = run(s, jax.random.PRNGKey(0))
    after = material_totals(s2)
    for k in before:
        assert after[k] == pytest.approx(before[k], rel=1e-4, abs=1e-2), k
    check_invariants(cfg, s2)


@pytest.mark.parametrize("size,agents,mode", [
    (32, 16, "homogeneous"), (64, 64, "clustered"), (64, 128, "adversarial"),
    (32, 64, "seasonal"),
])
def test_stress_configurations(size, agents, mode):
    cfg = WorldConfig(height=size, width=size, max_agents=agents,
                      initial_agents=max(agents // 2, 1), max_objects=64,
                      initial_object_fraction=0.2, resource_mode=mode,
                      hazard_spawn_prob=0.01)
    s = env.reset(cfg, jax.random.PRNGKey(size + agents))
    run = env.make_rollout(cfg, fixtures.random_policy, 200)
    s2, (tr, pop) = run(s, jax.random.PRNGKey(1))
    check_invariants(cfg, s2)
    assert not np.asarray(tr.died & tr.born).any()


@pytest.mark.skipif(not os.environ.get("GODSEED_SLOW"), reason="set GODSEED_SLOW=1")
def test_long_duration_ecology_is_stable():
    """5,000 ticks with the heuristic forager baseline: no NaNs, invariants
    hold, and vegetation stays within its bounds. (Population size is whatever
    the dynamics produce; extinction is allowed and reported, not hidden.)"""
    cfg = WorldConfig(height=64, width=64, max_agents=128, initial_agents=32, max_objects=64,
                      hazard_spawn_prob=0.005, year_length=1000)
    s = env.reset(cfg, jax.random.PRNGKey(0))
    run = env.make_rollout(cfg, fixtures.heuristic_policy, 1000)
    key = jax.random.PRNGKey(1)
    for _ in range(5):
        key, k = jax.random.split(key)
        s, (tr, pop) = run(s, k)
        check_invariants(cfg, s)
        veg = np.asarray(s.resources.vegetation)
        assert (veg <= cfg.vegetation_capacity + 1e-4).all()
    assert int(s.tick) == 5000
