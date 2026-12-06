"""Environmental dynamics: climate, day/night, seasons, regrowth, hazards and
scheduled interventions.

Every rule here is an explicit closed-form update so it can be unit tested:

* light(t)        = 0.5 + 0.5 * sin(2*pi*t / day_length)
* season(t, tile) = sin(2*pi*t / year_length + phase(tile))
* temperature     = base + offset + seasonal_amplitude * season_hemisphere
                    * (0.5 + latitude) + diurnal_amplitude * (2*light - 1)
* vegetation      += r * f * g * v * (1 - v / (cap * f)) + seed * f * g
  where f is fertility, g = max(0, 1 + A * season) * thermal_growth(temp)
* wood (forest)   += r_w * (cap_w - wood)
* hazards: Bernoulli(hazard_spawn_prob) spawn per tick into a free slot;
  circular region, linear lifetime.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from simulation import spec

from .config import WorldConfig
from .state import F32, I32, HazardState, WorldState
from .worldgen import is_water, latitude, temperature_growth_factor

T = spec.TerrainType
IT = spec.InterventionType


def light_level(cfg: WorldConfig, tick: jax.Array) -> jax.Array:
    t = tick.astype(F32)
    return 0.5 + 0.5 * jnp.sin(2.0 * jnp.pi * t / cfg.day_length)


def visibility_radius(cfg: WorldConfig, tick: jax.Array) -> jax.Array:
    """Integer perception radius: full in daylight, ``night_view_radius`` at night."""
    light = light_level(cfg, tick)
    span = cfg.view_radius - cfg.night_view_radius
    return (cfg.night_view_radius + jnp.floor(span * jnp.clip(light * 2.0, 0.0, 1.0))).astype(I32)


def season_wave(cfg: WorldConfig, tick: jax.Array, phase: jax.Array) -> jax.Array:
    t = tick.astype(F32)
    return jnp.sin(2.0 * jnp.pi * t / cfg.year_length + phase)


def ambient_temperature(cfg: WorldConfig, state: WorldState) -> jax.Array:
    """Air temperature per tile at the current tick (degrees)."""
    ter = state.terrain
    lat = latitude(cfg)
    south = jnp.arange(cfg.height)[:, None] >= cfg.height // 2
    hemi_phase = jnp.where(south, jnp.pi, 0.0)
    seasonal = cfg.seasonal_amplitude * season_wave(cfg, state.tick, hemi_phase) * (0.5 + lat)
    diurnal = cfg.diurnal_amplitude * (2.0 * light_level(cfg, state.tick) - 1.0)
    return (ter.base_temperature + ter.temperature_offset + seasonal + diurnal).astype(F32)


def growth_multiplier(cfg: WorldConfig, state: WorldState, temp: jax.Array) -> jax.Array:
    season = season_wave(cfg, state.tick, state.terrain.growth_phase)
    g = jnp.maximum(0.0, 1.0 + cfg.seasonal_growth_amplitude * season)
    return g * temperature_growth_factor(temp)


def hazard_field(cfg: WorldConfig, hazards: HazardState) -> jax.Array:
    """Max active hazard intensity per tile, float32[H, W]."""
    rows = jnp.arange(cfg.height)[:, None]
    cols = jnp.arange(cfg.width)[None, :]
    field = jnp.zeros((cfg.height, cfg.width), F32)
    for z in range(cfg.max_hazards):
        d = jnp.maximum(jnp.abs(rows - hazards.center[z, 0]), jnp.abs(cols - hazards.center[z, 1]))
        inside = (d <= hazards.radius[z]) & hazards.active[z]
        field = jnp.maximum(field, jnp.where(inside, hazards.intensity[z], 0.0))
    return field


def _insert_hazard(
    hazards: HazardState, center: jax.Array, radius: jax.Array, duration: jax.Array,
    intensity: jax.Array, enable: jax.Array,
) -> HazardState:
    """Place a hazard in the first free slot (or replace the one ending soonest)."""
    free = ~hazards.active
    slot = jnp.where(free.any(), jnp.argmax(free), jnp.argmin(hazards.remaining))
    def put(arr, val):
        return arr.at[slot].set(jnp.where(enable, val, arr[slot]))
    return HazardState(
        active=put(hazards.active, True),
        center=hazards.center.at[slot].set(jnp.where(enable, center, hazards.center[slot])),
        radius=put(hazards.radius, radius.astype(I32)),
        remaining=put(hazards.remaining, duration.astype(I32)),
        intensity=put(hazards.intensity, intensity.astype(F32)),
    )


def update_hazards(cfg: WorldConfig, hazards: HazardState, rng: jax.Array) -> HazardState:
    remaining = jnp.where(hazards.active, hazards.remaining - 1, 0)
    hazards = hazards._replace(remaining=remaining, active=hazards.active & (remaining > 0))
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    spawn = jax.random.bernoulli(k1, cfg.hazard_spawn_prob)
    center = jnp.stack(
        [jax.random.randint(k2, (), 0, cfg.height), jax.random.randint(k3, (), 0, cfg.width)]
    ).astype(I32)
    radius = jax.random.randint(k4, (), 2, max(cfg.hazard_max_radius, 2) + 1)
    intensity = 0.5 + 0.5 * jax.random.uniform(k4, (), F32)
    can_spawn = spawn & (~hazards.active).any()
    return _insert_hazard(
        hazards, center, radius, jnp.asarray(cfg.hazard_duration), intensity, can_spawn
    )


def regrow(cfg: WorldConfig, state: WorldState, temp: jax.Array) -> WorldState:
    if not cfg.enable_regrowth:
        return state
    ter, res = state.terrain, state.resources
    f = ter.fertility
    g = growth_multiplier(cfg, state, temp)
    cap = cfg.vegetation_capacity * f
    v = res.vegetation
    logistic = cfg.vegetation_growth_rate * f * g * v * (1.0 - v / jnp.maximum(cap, 1e-6))
    dv = jnp.where(cap > 0, logistic + cfg.vegetation_seed_rate * f * g, 0.0)
    veg = jnp.clip(v + dv, 0.0, jnp.maximum(cap, v))  # never grows above capacity
    veg = jnp.where(is_water(ter.terrain), 0.0, veg)
    forest = ter.terrain == T.FOREST
    wood = jnp.where(
        forest, res.wood + cfg.wood_growth_rate * jnp.maximum(cfg.wood_capacity - res.wood, 0.0),
        res.wood,
    )
    return state._replace(resources=res._replace(vegetation=veg, wood=wood))


def region_mask(cfg: WorldConfig, region: jax.Array) -> jax.Array:
    rows = jnp.arange(cfg.height)[:, None]
    cols = jnp.arange(cfg.width)[None, :]
    return (rows >= region[0]) & (rows < region[2]) & (cols >= region[1]) & (cols < region[3])


def apply_scheduled_interventions(
    cfg: WorldConfig, state: WorldState
) -> tuple[WorldState, jax.Array]:
    """Apply every pending intervention with ``scheduled_tick <= tick``.

    Returns the new state and bool[P] marking which entries fired.
    """
    pend = state.interventions
    fire = pend.valid & (pend.scheduled_tick <= state.tick)

    def body(p, st):
        ter, res = st.terrain, st.resources
        on = fire[p]
        kind = pend.intervention_type[p]
        reg = pend.region[p]
        par = pend.parameters[p]
        m = region_mask(cfg, reg) & on

        veg = jnp.where(m & (kind == IT.SCALE_VEGETATION),
                        jnp.clip(res.vegetation * jnp.maximum(par[0], 0.0), 0.0,
                                 cfg.vegetation_capacity),
                        res.vegetation)
        toff = jnp.where(m & (kind == IT.TEMPERATURE_OFFSET),
                         ter.temperature_offset + par[0], ter.temperature_offset)
        fert = jnp.where(m & (kind == IT.SCALE_FERTILITY),
                         jnp.clip(ter.fertility * jnp.maximum(par[0], 0.0), 0.0, 1.0),
                         ter.fertility)
        new_t = jnp.clip(par[0].astype(I32), 0, spec.NUM_TERRAIN_TYPES - 1)
        set_t = m & (kind == IT.SET_TERRAIN)
        terrain = jnp.where(set_t, new_t, ter.terrain)
        veg = jnp.where(set_t & is_water(terrain), 0.0, veg)
        wood = jnp.where(set_t & (terrain != T.FOREST), 0.0, res.wood)

        center = jnp.stack([(reg[0] + reg[2]) // 2, (reg[1] + reg[3]) // 2]).astype(I32)
        radius = jnp.maximum(jnp.maximum(reg[2] - reg[0], reg[3] - reg[1]) // 2, 1)
        hazards = _insert_hazard(
            st.hazards, center, radius, jnp.maximum(par[1], 1.0), jnp.clip(par[0], 0.0, 1.0),
            on & (kind == IT.SPAWN_HAZARD),
        )
        return st._replace(
            terrain=ter._replace(terrain=terrain, temperature_offset=toff, fertility=fert),
            resources=res._replace(vegetation=veg, wood=wood),
            hazards=hazards,
        )

    state = jax.lax.fori_loop(0, cfg.max_pending_interventions, body, state)
    state = state._replace(interventions=pend._replace(valid=pend.valid & ~fire))
    return state, fire
