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

On top of one of those per-agent rewards, ``RewardConfig.structure`` adds a declared
*inductive bias* (Experiment 2b, docs/learning/communication.md §8):

* ``independent`` — nothing added. Each agent's reward reads only its own transition.
* ``team`` — **TEAM REWARD (INDUCTIVE BIAS)**: adds ``team_weight`` times the mean survival
  utility of the world's living agents, so one agent's death costs every living agent.
* ``kin`` — **KIN REWARD (INDUCTIVE BIAS)**: the same mean restricted to the agent's living
  blood relatives (shared lineage root, self excluded), read from the mock's ``parent_id``
  through :mod:`learning.genealogy`.

Survival utility here is the alive/death term of ``survival_reward`` (``survival_utility`` for a
living agent, ``-death_penalty`` for one that died over the transition); the energy term stays
purely individual. Neither bias can pay for speaking: no term reads what an agent emits, and a
message only ever costs energy.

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


def survival_utility(cfg: RewardConfig, alive_after, terminated):
    """The alive/death term alone: the quantity a team or kin bias averages over a group."""
    return cfg.survival_utility * alive_after - cfg.death_penalty * terminated


def _group_mean(util, valid, kin):
    """Mean utility of the agent's group.

    ``kin is None`` (team): one value per world (every agent living at t, self included).
    Otherwise (kin): one value per slot (the agents living at t that share this slot's lineage
    root, self excluded). ``compute_reward`` broadcasts the team value over slots.
    """
    w = valid.astype(jnp.float32)
    if kin is None:
        total = jnp.sum(util * w, axis=-1)
        n = jnp.sum(w, axis=-1)
        return total / jnp.maximum(n, 1.0)
    same = kin[..., :, None] == kin[..., None, :]
    eye = jnp.eye(kin.shape[-1], dtype=bool)
    related = (same & ~eye) & valid[..., None, :]
    total = jnp.sum(jnp.where(related, util[..., None, :], 0.0), axis=-1)
    n = jnp.sum(related, axis=-1).astype(jnp.float32)
    return total / jnp.maximum(n, 1.0)


def compute_reward(
    cfg: RewardConfig,
    info: StepInfo,
    valid: jax.Array,
    prev_energy: jax.Array,
    gamma: float,
    kin: jax.Array | None = None,
) -> jax.Array:
    """Per-slot reward. ``kin``: lineage root per slot (``structure == "kin"`` only)."""
    fn = REWARD_FNS[cfg.kind]
    valid = valid.astype(bool)
    terminated = info.terminated.astype(bool) & valid
    r = fn(cfg, valid, terminated, info.energy_delta, prev_energy, gamma)
    if cfg.structure != "independent":
        if cfg.structure == "kin" and kin is None:
            raise ValueError("reward structure 'kin' needs the lineage roots (kin=...)")
        util = survival_utility(cfg, valid & ~terminated, terminated)
        if cfg.structure == "team":
            group = _group_mean(util, valid, None)[..., None]
        else:
            group = _group_mean(util, valid, kin[..., : valid.shape[-1]])
        r = r + (cfg.team_weight if cfg.structure == "team" else cfg.kin_weight) * group
    return jnp.where(valid, r, 0.0).astype(jnp.float32)
