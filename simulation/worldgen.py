"""Deterministic procedural world generation.

Generation is a pure function of ``(config, rng)``: the same seed always yields
the same world on the same backend. Generation is kept separate from the
ecological dynamics in ``ecology.py``: this module only builds the initial
geography and resource stocks.

Pipeline
--------
1. Elevation: fractal value noise (fBm) minus an optional island falloff.
2. Rivers: random high-elevation sources follow steepest descent.
3. Moisture: noise blended with blurred proximity to water.
4. Base temperature: latitude gradient minus an elevation lapse rate.
5. Terrain classification from elevation, moisture and temperature.
6. Fertility, using one of the resource modes: clustered, homogeneous,
   seasonal or adversarial.
7. Initial stocks: vegetation, wood, stone, ore.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from simulation import spec

from .config import WorldConfig
from .state import F32, I32, ORIENT_DELTA, Resources, Terrain

T = spec.TerrainType


def value_noise(rng: jax.Array, shape: tuple[int, int], cells: int) -> jax.Array:
    """Smooth noise in [0, 1]: random lattice upsampled with cubic interpolation."""
    lattice = jax.random.uniform(rng, (cells + 1, cells + 1), F32)
    up = jax.image.resize(lattice, shape, method="cubic")
    return jnp.clip(up, 0.0, 1.0)


def fbm(rng: jax.Array, shape: tuple[int, int], octaves: int, base_cells: int) -> jax.Array:
    """Fractal Brownian motion normalised to [0, 1]."""
    keys = jax.random.split(rng, octaves)
    total = jnp.zeros(shape, F32)
    amp_sum = 0.0
    for o in range(octaves):
        cells = min(base_cells * (2**o), max(shape))
        amp = 0.5**o
        total = total + amp * value_noise(keys[o], shape, cells)
        amp_sum += amp
    total = total / amp_sum
    lo, hi = total.min(), total.max()
    return (total - lo) / jnp.maximum(hi - lo, 1e-6)


def box_blur(x: jax.Array, iterations: int) -> jax.Array:
    """Repeated 3x3 mean filter with edge padding."""

    def body(_, v):
        p = jnp.pad(v, 1, mode="edge")
        acc = sum(
            p[1 + dy : 1 + dy + v.shape[0], 1 + dx : 1 + dx + v.shape[1]]
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        )
        return acc / 9.0

    return jax.lax.fori_loop(0, iterations, body, x)


def carve_rivers(cfg: WorldConfig, rng: jax.Array, elevation: jax.Array) -> jax.Array:
    """Boolean river mask from steepest-descent walks (8-neighbourhood)."""
    h, w = cfg.height, cfg.width
    if cfg.num_rivers == 0:
        return jnp.zeros((h, w), bool)
    k_src, k_jit = jax.random.split(rng)
    weight = jnp.where(elevation > cfg.mountain_level * 0.85, elevation, 0.0).reshape(-1)
    weight = jnp.where(weight.sum() > 0, weight, jnp.ones_like(weight))
    src = jax.random.choice(k_src, h * w, (cfg.num_rivers,), p=weight / weight.sum())
    pos0 = jnp.stack([src // w, src % w], axis=-1).astype(I32)
    # Small deterministic jitter breaks ties on plateaus.
    elev = elevation + 1e-4 * jax.random.uniform(k_jit, (h, w), F32)
    padded = jnp.pad(elev, 1, constant_values=jnp.inf)
    nbr = jnp.array([[dy, dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])

    def step(_, carry):
        pos, active, mask = carry
        mask = mask.at[pos[:, 0], pos[:, 1]].max(active)
        cand = pos[:, None, :] + nbr[None]
        vals = padded[cand[..., 0] + 1, cand[..., 1] + 1]
        best = jnp.argmin(vals, axis=1)
        nxt = cand[jnp.arange(pos.shape[0]), best]
        nxt = jnp.stack([jnp.clip(nxt[:, 0], 0, h - 1), jnp.clip(nxt[:, 1], 0, w - 1)], -1)
        reached_sea = elevation[nxt[:, 0], nxt[:, 1]] < cfg.sea_level
        active = active & ~reached_sea
        return nxt, active, mask

    _, _, mask = jax.lax.fori_loop(
        0,
        cfg.river_length,
        step,
        (pos0, jnp.ones((cfg.num_rivers,), bool), jnp.zeros((h, w), bool)),
    )
    return mask


def latitude(cfg: WorldConfig) -> jax.Array:
    """0 at the equator (middle row), 1 at the poles (top/bottom rows)."""
    rows = jnp.arange(cfg.height, dtype=F32)
    lat = jnp.abs(rows / max(cfg.height - 1, 1) - 0.5) * 2.0
    return jnp.broadcast_to(lat[:, None], (cfg.height, cfg.width))


def temperature_growth_factor(temp: jax.Array) -> jax.Array:
    return jnp.clip(1.0 - jnp.abs(temp - 18.0) / 20.0, 0.0, 1.0)


def generate_terrain(cfg: WorldConfig, rng: jax.Array) -> tuple[Terrain, Resources]:
    h, w = cfg.height, cfg.width
    shape = (h, w)
    keys = jax.random.split(rng, 8)

    # 1. Elevation.
    elev = fbm(keys[0], shape, cfg.noise_octaves, cfg.noise_base_cells)
    yy, xx = jnp.meshgrid(jnp.linspace(-1, 1, h), jnp.linspace(-1, 1, w), indexing="ij")
    radial = jnp.sqrt(yy**2 + xx**2) / jnp.sqrt(2.0)
    elev = elev - cfg.island_falloff * radial**2
    elev = (elev - elev.min()) / jnp.maximum(elev.max() - elev.min(), 1e-6)

    # 2. Rivers.
    rivers = carve_rivers(cfg, keys[1], elev)

    # 3. Moisture.
    water = (elev < cfg.sea_level) | rivers
    proximity = box_blur(water.astype(F32), 6)
    moisture = 0.5 * fbm(keys[2], shape, 4, cfg.noise_base_cells) + 0.5 * jnp.clip(
        proximity * 3.0, 0.0, 1.0
    )

    # 4. Temperature.
    lat = latitude(cfg)
    base_temp = (
        cfg.equator_temperature
        - (cfg.equator_temperature - cfg.pole_temperature) * lat
        - cfg.lapse_rate * jnp.maximum(elev - cfg.sea_level, 0.0)
    )

    # 5. Terrain classes.
    terrain = jnp.full(shape, T.GRASSLAND, I32)
    terrain = jnp.where(moisture > 0.45, T.FOREST, terrain)
    sandy = (elev < cfg.sea_level + 0.03) | ((moisture < 0.3) & (base_temp > 22.0))
    terrain = jnp.where(sandy, T.SAND, terrain)
    terrain = jnp.where(elev >= cfg.mountain_level, T.MOUNTAIN, terrain)
    snowy = (elev >= cfg.snow_level) | ((elev >= cfg.mountain_level) & (base_temp < 0.0))
    terrain = jnp.where(snowy, T.SNOW, terrain)
    terrain = jnp.where(rivers & (elev >= cfg.sea_level), T.SHALLOW_WATER, terrain)
    terrain = jnp.where(elev < cfg.sea_level, T.SHALLOW_WATER, terrain)
    terrain = jnp.where(elev < cfg.sea_level - 0.05, T.DEEP_WATER, terrain)

    # 6. Fertility by resource mode.
    land = (terrain == T.GRASSLAND) | (terrain == T.FOREST) | (terrain == T.SAND)
    terrain_factor = jnp.select(
        [terrain == T.FOREST, terrain == T.GRASSLAND, terrain == T.SAND, terrain == T.MOUNTAIN],
        [1.0, 0.9, 0.15, 0.1],
        0.0,
    )
    natural = moisture * temperature_growth_factor(base_temp) * terrain_factor
    natural = natural / jnp.maximum(natural.max(), 1e-6)
    patches = fbm(keys[3], shape, 3, cfg.noise_base_cells * 2)
    phase = jnp.where(lat_rows_south(cfg), jnp.pi, 0.0).astype(F32)
    if cfg.resource_mode == "clustered":
        fertility = natural * (0.3 + 1.4 * jnp.clip((patches - 0.3) * 2.0, 0.0, 1.0))
    elif cfg.resource_mode == "homogeneous":
        fertility = jnp.where(land, 0.6, 0.0)
    elif cfg.resource_mode == "seasonal":
        fertility = natural
        cols = jnp.arange(w, dtype=F32)[None, :] / w
        phase = jnp.broadcast_to(2.0 * jnp.pi * cols, shape).astype(F32)
    else:  # adversarial: rich only in harsh (cold / high / far) regions
        harsh = jnp.clip(lat**2 + jnp.maximum(elev - cfg.sea_level, 0.0), 0.0, 1.0)
        fertility = jnp.where(land | (terrain == T.MOUNTAIN), harsh, 0.0) * (0.5 + patches)
    fertility = jnp.clip(fertility, 0.0, 1.0).astype(F32)

    # 7. Stocks.
    vegetation = jnp.where(land, fertility * cfg.vegetation_capacity, 0.0)
    wood = jnp.where(terrain == T.FOREST, cfg.wood_capacity * (0.5 + 0.5 * fertility), 0.0)
    rocky = (terrain == T.MOUNTAIN) | (terrain == T.SNOW)
    stone_noise = fbm(keys[4], shape, 3, cfg.noise_base_cells * 2)
    stone = jnp.where(rocky, cfg.stone_deposit * (0.5 + stone_noise), 0.0)
    ore_noise = fbm(keys[5], shape, 3, cfg.noise_base_cells * 3)
    ore_mask = (ore_noise > 0.65) & (elev > cfg.sea_level + 0.1)
    ore = jnp.where(ore_mask, cfg.ore_deposit * (ore_noise - 0.65) / 0.35, 0.0)

    terrain_state = Terrain(
        terrain=terrain,
        elevation=elev.astype(F32),
        base_temperature=base_temp.astype(F32),
        moisture=moisture.astype(F32),
        fertility=fertility,
        temperature_offset=jnp.zeros(shape, F32),
        growth_phase=phase,
    )
    resources = Resources(
        vegetation=vegetation.astype(F32),
        wood=wood.astype(F32),
        stone=stone.astype(F32),
        ore=ore.astype(F32),
        ground=jnp.zeros((h, w, spec.NUM_ITEM_KINDS), F32),
        marks=jnp.zeros(shape, I32),
    )
    return terrain_state, resources


def lat_rows_south(cfg: WorldConfig) -> jax.Array:
    rows = jnp.arange(cfg.height)[:, None] >= cfg.height // 2
    return jnp.broadcast_to(rows, (cfg.height, cfg.width))


def is_water(terrain: jax.Array) -> jax.Array:
    return (terrain == T.DEEP_WATER) | (terrain == T.SHALLOW_WATER)


def sample_free_tiles(
    rng: jax.Array, allowed: jax.Array, n: int
) -> tuple[jax.Array, jax.Array]:
    """Sample ``n`` distinct tiles where ``allowed`` is True.

    Returns (positions int32[n, 2], valid bool[n]). If fewer than ``n`` tiles are
    allowed the surplus rows are marked invalid.
    """
    h, w = allowed.shape
    flat = allowed.reshape(-1)
    # Gumbel top-k on allowed tiles gives a uniform sample without replacement.
    g = jax.random.gumbel(rng, flat.shape, F32)
    score = jnp.where(flat, g, -jnp.inf)
    _, idx = jax.lax.top_k(score, n)
    valid = flat[idx]
    pos = jnp.stack([idx // w, idx % w], axis=-1).astype(I32)
    return pos, valid


__all__ = [
    "ORIENT_DELTA",
    "fbm",
    "generate_terrain",
    "is_water",
    "sample_free_tiles",
    "temperature_growth_factor",
    "value_noise",
]
