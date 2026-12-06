"""Agent physiology: metabolism, hydration, thermoregulation, health, ageing.

All rules are explicit, per-tick and vectorised over agent slots:

* metabolic cost   = base_metabolism * mass^0.75 / metabolic_efficiency
                     (x rest_metabolism_factor while resting)
* thermoregulation = 0.01 * |body_temp - comfort|  (energy)
* dehydration      = base_dehydration * (1 + heat_dehydration * max(0, T - comfort))
* body temperature += rate * (1 - insulation_eff) * (ambient - body)
                      + metabolic_heat * clip(comfort - body, -1, 1)
  with insulation_eff = insulation + shelter * (1 - insulation), capped at 0.95.
* health -= starvation / dehydration / exposure / hazard damage
  health += recovery when energy and hydration are above recovery_threshold.
* death when health <= 0 or age >= lifespan (= base_lifespan * lifespan_scale).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from simulation import spec

from .config import Trait, WorldConfig
from .state import F32, I32, AgentState, WorldState


def carry_capacity(cfg: WorldConfig, traits: jax.Array) -> jax.Array:
    return cfg.carry_capacity * traits[..., Trait.STRENGTH]


def carried_mass(state: WorldState) -> jax.Array:
    ag, ob = state.agents, state.objects
    held = ag.held_object
    held_mass = jnp.where(held >= 0, ob.mass[jnp.maximum(held, 0)], 0.0)
    return ag.inventory.sum(-1) + held_mass


def lifespan(cfg: WorldConfig, traits: jax.Array) -> jax.Array:
    return (cfg.base_lifespan * traits[..., Trait.LIFESPAN_SCALE]).astype(I32)


def reproduction_ready(cfg: WorldConfig, ag: AgentState) -> jax.Array:
    return (
        ag.alive
        & (ag.energy >= cfg.reproduction_energy_threshold)
        & (ag.age >= cfg.maturity_age)
        & (ag.cooldown <= 0)
    )


def metabolic_rate(cfg: WorldConfig, traits: jax.Array) -> jax.Array:
    mass = traits[..., Trait.BODY_MASS]
    eff = traits[..., Trait.METABOLIC_EFFICIENCY]
    return cfg.base_metabolism * mass**0.75 / eff


def clamp_traits(cfg: WorldConfig, traits: jax.Array) -> jax.Array:
    lo = jnp.asarray(cfg.trait_min, F32)
    hi = jnp.asarray(cfg.trait_max, F32)
    return jnp.clip(traits, lo, hi)


def update_biology(
    cfg: WorldConfig,
    ag: AgentState,
    action_cost: jax.Array,
    resting: jax.Array,
    ambient: jax.Array,
    shelter: jax.Array,
    hazard: jax.Array,
) -> tuple[AgentState, jax.Array, jax.Array]:
    """Advance physiology one tick.

    Returns (agents, died bool[A], cause int32[A]). Dead slots are untouched.
    """
    alive = ag.alive
    ins = ag.traits[:, Trait.INSULATION]
    ins_eff = jnp.minimum(ins + shelter * (1.0 - ins), 0.95)

    body = ag.body_temp
    body = body + cfg.body_temperature_rate * (1.0 - ins_eff) * (ambient - body)
    body = body + cfg.metabolic_heat * jnp.clip(cfg.comfort_temperature - body, -1.0, 1.0)
    deviation = jnp.abs(body - cfg.comfort_temperature)

    metab = metabolic_rate(cfg, ag.traits) * jnp.where(resting, cfg.rest_metabolism_factor, 1.0)
    thermo = 0.01 * deviation
    energy = jnp.clip(ag.energy - metab - thermo - action_cost, 0.0, cfg.max_energy)

    heat = jnp.maximum(ambient - cfg.comfort_temperature, 0.0)
    dehyd = cfg.base_dehydration * (1.0 + cfg.heat_dehydration * heat)
    hydration = jnp.clip(ag.hydration - dehyd, 0.0, cfg.max_hydration)

    starving = energy <= 0.0
    parched = hydration <= 0.0
    excess = jnp.maximum(deviation - cfg.thermal_tolerance * (0.5 + ins), 0.0)
    exposure = cfg.exposure_damage * excess + cfg.hazard_damage * hazard * (1.0 - shelter)
    damage = (
        jnp.where(starving, cfg.starvation_damage, 0.0)
        + jnp.where(parched, cfg.dehydration_damage, 0.0)
        + exposure
    )
    healthy = (energy > cfg.recovery_threshold * cfg.max_energy) & (
        hydration > cfg.recovery_threshold * cfg.max_hydration
    )
    recovery = jnp.where(
        healthy, cfg.recovery_rate + jnp.where(resting, cfg.rest_recovery_bonus, 0.0), 0.0
    )
    health = jnp.clip(ag.health - damage + recovery, 0.0, cfg.max_health)

    age = ag.age + 1
    old = age >= lifespan(cfg, ag.traits)
    died = alive & ((health <= 0.0) | old)
    cause = jnp.select(
        [old, starving, parched, exposure > 0],
        [spec.DeathCause.SENESCENCE, spec.DeathCause.STARVATION, spec.DeathCause.DEHYDRATION,
         spec.DeathCause.EXPOSURE],
        spec.DeathCause.OTHER,
    ).astype(I32)
    cause = jnp.where(died, cause, spec.DeathCause.NONE)

    def keep(new, old_):
        return jnp.where(alive, new, old_)

    ag = ag._replace(
        body_temp=keep(body, ag.body_temp).astype(F32),
        energy=keep(energy, ag.energy).astype(F32),
        hydration=keep(hydration, ag.hydration).astype(F32),
        health=keep(health, ag.health).astype(F32),
        age=keep(age, ag.age),
        cooldown=keep(jnp.maximum(ag.cooldown - 1, 0), ag.cooldown),
    )
    return ag, died, cause
