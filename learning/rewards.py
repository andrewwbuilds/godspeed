"""Learning-side reward functions computed from the simulation's primitive quantities.

The simulation emits no reward (contracts.StepInfo). Each function maps, per slot and
per transition t -> t+1 of the agent that acted at t:

* ``valid``         bool: a living agent occupied the slot at t and acted.
* ``info.terminated`` bool: that agent died during the transition.
* ``info.energy_delta`` f32: its energy change over the transition.
* ``prev_energy``   f32: its energy at t (StepInfo.energy of the previous tick).

``info.energy`` is deliberately *not* used for the acting agent: when a slot is reused
it describes the newborn occupant, so the acting agent's energy at t+1 is
``prev_energy + energy_delta``. Rewards are zero for invalid slots.

See docs/learning/reward_design.md for assumptions and the reward-hacking audit plan.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from contracts import StepInfo
from learning.config import RewardConfig


def survival_reward(cfg: RewardConfig, valid, terminated, energy_delta, prev_energy, gamma):
    """Primary: survival_utility + bounded energy delta - death_penalty (brief §8)."""
    del prev_energy, gamma
    alive_after = valid & ~terminated
    energy_term = jnp.clip(cfg.energy_scale * energy_delta, -cfg.energy_clip, cfg.energy_clip)
    return cfg.survival_utility * alive_after + energy_term - cfg.death_penalty * terminated


def alive_only_reward(cfg: RewardConfig, valid, terminated, energy_delta, prev_energy, gamma):
    """Alternative A: no energy term; only staying alive and dying are rewarded."""
    del energy_delta, prev_energy, gamma
    return cfg.survival_utility * (valid & ~terminated) - cfg.death_penalty * terminated


def potential_shaped_reward(cfg: RewardConfig, valid, terminated, energy_delta, prev_energy, gamma):
    """Alternative B: alive_only + potential-based shaping with phi(E) = energy_scale * E
    and phi(dead) = 0, i.e. gamma * phi(E_{t+1}) - phi(E_t). By Ng, Harada & Russell (1999)
    this leaves the optimal policy of alive_only unchanged while densifying the signal."""
    base = alive_only_reward(cfg, valid, terminated, energy_delta, prev_energy, gamma)
    phi_t = cfg.energy_scale * prev_energy
    phi_next = jnp.where(terminated, 0.0, cfg.energy_scale * (prev_energy + energy_delta))
    return base + gamma * phi_next - phi_t


def homeostatic_reward(cfg: RewardConfig, valid, terminated, energy_delta, prev_energy, gamma):
    """Alternative C: alive_only + drive reduction (Keramati & Gutkin 2014) with drive
    D(E) = |setpoint - E|. Eating beyond the setpoint is penalized, so energy hoarding
    is not rewarded."""
    base = alive_only_reward(cfg, valid, terminated, energy_delta, prev_energy, gamma)
    drive_t = jnp.abs(cfg.homeostatic_setpoint - prev_energy)
    drive_next = jnp.abs(cfg.homeostatic_setpoint - (prev_energy + energy_delta))
    shaping = jnp.where(terminated, 0.0, cfg.energy_scale * (drive_t - drive_next))
    return base + shaping


REWARD_FNS = {
    "survival": survival_reward,
    "alive_only": alive_only_reward,
    "potential_shaped": potential_shaped_reward,
    "homeostatic": homeostatic_reward,
}


def compute_reward(
    cfg: RewardConfig, info: StepInfo, valid: jax.Array, prev_energy: jax.Array, gamma: float
) -> jax.Array:
    fn = REWARD_FNS[cfg.kind]
    valid = valid.astype(bool)
    terminated = info.terminated.astype(bool) & valid
    r = fn(cfg, valid, terminated, info.energy_delta, prev_energy, gamma)
    return jnp.where(valid, r, 0.0).astype(jnp.float32)
