"""World generation: determinism, sizes, resource modes."""

import jax
import numpy as np
import pytest

from simulation import spec
from simulation.config import WorldConfig
from simulation.worldgen import generate_terrain


@pytest.mark.parametrize("size", [32, 64])
def test_same_seed_same_world(size):
    cfg = WorldConfig(height=size, width=size, max_agents=16, initial_agents=4)
    a = generate_terrain(cfg, jax.random.PRNGKey(7))
    b = generate_terrain(cfg, jax.random.PRNGKey(7))
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    c = generate_terrain(cfg, jax.random.PRNGKey(8))
    assert not np.array_equal(np.asarray(a[0].elevation), np.asarray(c[0].elevation))


@pytest.mark.parametrize("mode", ["clustered", "homogeneous", "seasonal", "adversarial"])
def test_resource_modes_valid(mode):
    cfg = WorldConfig(height=32, width=32, max_agents=16, initial_agents=4, resource_mode=mode)
    ter, res = generate_terrain(cfg, jax.random.PRNGKey(0))
    t = np.asarray(ter.terrain)
    assert t.shape == (32, 32) and t.min() >= 0 and t.max() < spec.NUM_TERRAIN_TYPES
    fert = np.asarray(ter.fertility)
    assert (fert >= 0).all() and (fert <= 1).all()
    water = (t == spec.TerrainType.DEEP_WATER) | (t == spec.TerrainType.SHALLOW_WATER)
    assert (np.asarray(res.vegetation)[water] == 0).all()
    assert (np.asarray(res.wood)[t != spec.TerrainType.FOREST] == 0).all()
    assert np.asarray(res.vegetation).sum() > 0


def test_homogeneous_is_uniform_on_land():
    cfg = WorldConfig(height=32, width=32, max_agents=16, initial_agents=4,
                      resource_mode="homogeneous")
    ter, _ = generate_terrain(cfg, jax.random.PRNGKey(0))
    t = np.asarray(ter.terrain)
    land = np.isin(t, [spec.TerrainType.SAND, spec.TerrainType.GRASSLAND, spec.TerrainType.FOREST])
    assert np.unique(np.asarray(ter.fertility)[land]).size == 1


def test_large_world_generates():
    cfg = WorldConfig(height=256, width=256)
    ter, _ = generate_terrain(cfg, jax.random.PRNGKey(0))
    assert ter.terrain.shape == (256, 256)
    counts = np.bincount(np.asarray(ter.terrain).ravel(), minlength=spec.NUM_TERRAIN_TYPES)
    assert (counts > 0).sum() >= 5  # heterogeneous geography


def test_config_validation():
    with pytest.raises(ValueError):
        WorldConfig(resource_mode="nope")
    with pytest.raises(ValueError):
        WorldConfig(initial_agents=300, max_agents=256)
    with pytest.raises(ValueError):
        WorldConfig(height=8, width=8)
    cfg = WorldConfig(height=32, width=32)
    assert WorldConfig.from_json(cfg.to_json()) == cfg
