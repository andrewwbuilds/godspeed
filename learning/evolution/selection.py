"""Trait-mediated selection loop on the mock M6 (reproduction) world.

Purpose: measure whether heritable traits under real births and deaths respond to a known
fitness gradient (plan criterion 4.3), whether an evolution-only population persists without
any gradients (4.4), and what each inheritance regime does to the trait and behaviour
distributions (4.5).

What the mock provides and what this module adds
------------------------------------------------
The mock env (``mocks/``) supplies the physics: movement, food competition, observation
channels and action masks. Its own energy ledger, death rule and reproduction rule are *not*
used here, because a trait has to modulate them. The world is therefore built with the mock's
``food_energy=0`` and ``energy_decay=0`` and here, learning-side, we keep one energy ledger per
slot that traits act on:

    e' = clip(e - energy_decay + food_energy * trait_effect * food_consumed, 0, max_energy)

with ``trait_effect`` read from the agent's genome (the ``metabolic_efficiency`` trait by
default). An agent dies when e' <= 0; a living agent with e' >= ``reproduce_threshold`` pays
``reproduce_cost`` and puts an offspring with ``offspring_energy`` into the lowest-index slot that
was empty at the start of the tick, exactly as the mock's M6 rule documents. Genomes, identities,
lineages and families come from ``learning.evolution.population.reproduce``.

Control arm (``traits_active=False``, plan criterion 4.3): the same worlds, seeds, policy and
mutation, but every agent's trait effect is 1.0, so survival and reproduction are independent of
the heritable traits and only drift and mutation act on them. Any trait shift shared by both arms
is drift; only a difference between the arms is selection.

Policy: ``bias`` params, eight logits over ``action_type`` (random init, masked); the other
action heads take a uniformly random valid entry, as in ``agents/baselines/random_policy``. This
is a small behaviour that evolution can act on without a neural controller. Optionally
(``adapt_period > 0``) each agent runs a (1+1) hill-climb on its own bias during its lifetime,
accepting a perturbation when its energy improved: a gradient-free lifetime learner, so the
inheritance regimes have something to transmit or not transmit.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from learning.evolution.families import INDEPENDENT
from learning.evolution.genome import get_trait
from learning.evolution.inheritance import InheritanceConfig
from learning.evolution.population import (
    BirthRequests,
    Population,
    PopulationConfig,
    kill,
    reproduce,
)
from learning.evolution.traits import DEFAULT_TRAIT_TABLE, TraitTable
from mocks.gridworld import EnvState, MockGridWorld

NUM_ACTION_TYPES = 8


def _first_valid(mask: jax.Array) -> jax.Array:
    return jnp.argmax(mask, axis=-1).astype(jnp.int32)


def _last_valid(mask: jax.Array) -> jax.Array:
    n = mask.shape[-1]
    return (n - 1 - jnp.argmax(mask[..., ::-1], axis=-1)).astype(jnp.int32)


def bias_init(rng: jax.Array, size: int = NUM_ACTION_TYPES) -> dict:
    """Random-init behaviour bias (the evolvable policy component)."""
    return {"bias": jax.random.normal(rng, (size,), jnp.float32) * 0.1}


def bias_policy(params: dict, obs, key: jax.Array):
    """Sample an action; ``action_type`` from the agent's bias, other heads uniform-valid."""
    from contracts.types import AgentAction

    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    m = obs.action_mask
    at = jax.random.categorical(k1, jnp.where(m.action_type, params["bias"], -jnp.inf)).astype(
        jnp.int32
    )
    direction = jax.random.categorical(k2, jnp.where(m.direction[at], 0.0, -jnp.inf)).astype(
        jnp.int32
    )
    return AgentAction(
        action_type=at,
        target_id=_last_valid(m.target_id[at]),
        direction=direction,
        parameter=_first_valid(m.parameter[at]),
        emitted_symbol=_last_valid(m.emitted_symbol),
    )


@dataclasses.dataclass(frozen=True)
class SelectionConfig:
    """Learning-side energy, death and birth rules layered on the mock physics."""

    num_slots: int = 16
    initial_agents: int = 8
    max_energy: float = 1.0
    initial_energy: float = 0.6
    offspring_energy: float = 0.35
    energy_decay: float = 0.008
    food_energy: float = 0.25
    reproduce_threshold: float = 0.8
    reproduce_cost: float = 0.4
    trait_name: str = "metabolic_efficiency"
    traits_active: bool = True
    adapt_period: int = 0
    adapt_sigma: float = 0.1
    max_lineages: int = 64
    lineage_capacity: int = 4096


@struct.dataclass
class Totals:
    births: jax.Array
    deaths: jax.Array
    food: jax.Array
    alive: jax.Array
    trait_sum: jax.Array
    trait_sq_sum: jax.Array
    lifetime_sum: jax.Array
    lifetime_n: jax.Array
    # Per-birth parameter distances: newborn initial params vs the parent's birth params and vs the
    # parent's current (learned) params. They identify the inheritance regime quantitatively.
    birth_to_parent_birth_distance: jax.Array
    birth_to_parent_learned_distance: jax.Array

    @classmethod
    def zero(cls) -> Totals:
        return cls(**{f: jnp.zeros((), jnp.float32) for f in cls.__dataclass_fields__})

    def __add__(self, other: Totals) -> Totals:
        return jax.tree_util.tree_map(lambda a, b: a + b, self, other)


@struct.dataclass
class WorldState:
    env: EnvState
    obs: Any
    pop: Population
    energy: jax.Array
    anchor_params: Any
    anchor_energy: jax.Array
    tick: jax.Array
    totals: Totals
    orphans: jax.Array


def build_env(
    num_slots: int,
    initial_agents: int,
    height: int = 16,
    width: int = 16,
    food: int = 24,
    spawn_attempts: int = 1,
    spawn_prob: float = 0.2,
):
    """Mock physics with its energy/birth mechanics disabled (this module owns those)."""
    from mocks import make_env

    return make_env(
        "reproduction",
        num_slots=num_slots,
        initial_agents=initial_agents,
        height=height,
        width=width,
        max_steps=1 << 30,
        initial_energy=1.0,
        max_energy=1.0,
        energy_decay=0.0,
        # The mock's own energy ledger is inert here (this module owns death and reproduction);
        # it stays nonzero only so the observation channel energy_delta/food_energy is finite.
        food_energy=1e-6,
        reproduce_threshold=2.0,
        reproduce_cost=0.0,
        initial_food=food,
        max_food=food,
        food_spawn_attempts=spawn_attempts,
        food_spawn_prob=spawn_prob,
    )


def population_config(cfg: SelectionConfig, world_id: int = 0) -> PopulationConfig:
    return PopulationConfig(
        num_slots=cfg.num_slots,
        max_lineages=cfg.max_lineages,
        max_families=cfg.num_slots,
        family_mode=INDEPENDENT,
        lineage_capacity=cfg.lineage_capacity,
        world_id=world_id,
    )


def initial_world(
    rng: jax.Array,
    env: MockGridWorld,
    cfg: SelectionConfig,
    pop_cfg: PopulationConfig,
    init_fn,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
) -> WorldState:
    k_env, k_pop = jax.random.split(rng)
    env_state, obs, _ = env.reset(k_env)
    pop = init_population_founders(k_pop, pop_cfg, env_state, cfg, init_fn, table)
    energy = jnp.where(pop.alive, cfg.initial_energy, 0.0)
    totals = Totals.zero().replace(
        trait_sum=jnp.sum(jnp.where(pop.alive, get_trait(pop.genomes, cfg.trait_name, table), 0.0)),
        trait_sq_sum=jnp.sum(
            jnp.where(pop.alive, get_trait(pop.genomes, cfg.trait_name, table) ** 2, 0.0)
        ),
        alive=pop.alive.sum().astype(jnp.float32),
    )
    return WorldState(
        env=env_state,
        obs=obs,
        pop=pop,
        energy=energy,
        anchor_params=pop.policy_params,
        anchor_energy=energy,
        tick=jnp.asarray(0, jnp.int32),
        totals=totals,
        orphans=jnp.asarray(0, jnp.int32),
    )


def init_population_founders(rng, pop_cfg, env_state, cfg, init_fn, table):
    from learning.evolution.population import init_population

    pop = init_population(
        rng,
        pop_cfg,
        init_fn,
        jnp.zeros((NUM_ACTION_TYPES,)),
        num_founders=cfg.initial_agents,
        table=table,
    )
    pop = pop.replace(
        agent_id=env_state.agent_id,
        counters=pop.counters.replace(next_agent_id=env_state.next_agent_id),
    )
    return pop


def _params_batch(tree, idx):
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def step_world(
    ws: WorldState,
    key: jax.Array,
    env: MockGridWorld,
    cfg: SelectionConfig,
    pop_cfg: PopulationConfig,
    inh_cfg: InheritanceConfig,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
) -> tuple[WorldState, Totals]:
    a = cfg.num_slots
    k_act, k_env, k_birth, k_adapt = jax.random.split(key, 4)
    pop, e_prev = ws.pop, ws.energy

    keys = jax.random.split(k_act, a)
    action = jax.vmap(bias_policy)(pop.policy_params, ws.obs, keys)
    env2, obs2, info = env.step(ws.env, action, k_env)
    tick = ws.tick + 1

    if cfg.traits_active:
        eff = get_trait(pop.genomes, cfg.trait_name, table)
    else:
        eff = jnp.ones((a,), jnp.float32)
    gain = info.food_consumed * cfg.food_energy * eff
    e1 = jnp.clip(e_prev - cfg.energy_decay + gain, 0.0, cfg.max_energy)

    alive_prev = pop.alive
    died = alive_prev & (e1 <= 0.0)
    e1 = jnp.where(died, 0.0, e1)

    pop_k, _ = kill(pop, died, tick)

    free = ~alive_prev
    eligible = alive_prev & ~died & (e1 >= cfg.reproduce_threshold)
    free_rank = jnp.where(free, jnp.cumsum(free.astype(jnp.int32)) - 1, a)
    elig_rank = jnp.where(eligible, jnp.cumsum(eligible.astype(jnp.int32)) - 1, a)
    capacity = jnp.minimum(free.sum(), eligible.sum())
    slot_for_rank = jnp.full((a,), -1, jnp.int32).at[free_rank].set(jnp.arange(a), mode="drop")
    child_slot = jnp.where(eligible, slot_for_rank[jnp.clip(elig_rank, 0, a - 1)], -1)
    valid = eligible & (elig_rank < capacity) & (child_slot >= 0)
    requests = BirthRequests(
        parent_slot=jnp.arange(a, dtype=jnp.int32),
        offspring_slot=jnp.where(valid, child_slot, 0),
        valid=valid,
    )
    pop_b, off = reproduce(pop_k, requests, tick, inh_cfg, pop_cfg, k_birth)

    born_at = (
        jnp.full((a,), -1, jnp.int32)
        .at[jnp.where(valid, child_slot, a)]
        .set(jnp.where(valid, jnp.arange(a), -1), mode="drop")
    )
    born_mask = born_at >= 0
    born_parent_agent = (
        jnp.zeros((a,), jnp.int32)
        .at[jnp.where(valid, child_slot, a)]
        .set(jnp.where(valid, pop.agent_id, -1), mode="drop")
    )
    born_pos = (
        jnp.zeros((a, 2), jnp.int32).at[jnp.where(valid, child_slot, a)].set(env2.pos, mode="drop")
    )
    pay = jnp.where(valid, cfg.reproduce_cost, 0.0)
    e2 = jnp.where(born_mask, cfg.offspring_energy, e1 - pay)
    alive_new = (alive_prev & ~died) | born_mask

    pop_n = pop_b.replace(agent_id=jnp.where(alive_new, pop_b.agent_id, -1))
    env3 = env2.replace(
        alive=alive_new,
        agent_id=pop_n.agent_id,
        energy=jnp.where(alive_new, cfg.max_energy, 0.0),
        pos=jnp.where(born_mask[:, None], born_pos, env2.pos),
        age=jnp.where(born_mask, 0, env2.age),
        inventory=jnp.where(born_mask, 0, env2.inventory),
        parent_id=jnp.where(born_mask, born_parent_agent, env2.parent_id),
        next_agent_id=pop_n.counters.next_agent_id,
    )
    env3, obs3 = env.refresh(env3)

    params, anchor, anchor_energy = pop_n.policy_params, ws.anchor_params, ws.anchor_energy
    if cfg.adapt_period > 0:
        check = (tick % cfg.adapt_period) == 0
        improved = e2 > anchor_energy
        keep = check & improved
        revert = check & ~improved
        params = jax.tree_util.tree_map(
            lambda cur, anc: jnp.where(keep[:, None], cur, jnp.where(revert[:, None], anc, cur)),
            params,
            anchor,
        )
        anchor = params
        anchor_energy = jnp.where(check, e2, anchor_energy)
        noise = jax.random.normal(k_adapt, params["bias"].shape) * cfg.adapt_sigma
        params = {"bias": params["bias"] + jnp.where(check, noise, 0.0)}
        pop_n = pop_n.replace(policy_params=params)

    child_bias = off.params["bias"].reshape((a, -1))
    parent_birth_bias = pop.genomes.neural["bias"].reshape((a, -1))
    parent_learned_bias = pop.policy_params["bias"].reshape((a, -1))
    d_birth = jnp.mean(jnp.abs(child_bias - parent_birth_bias), axis=-1)
    d_learned = jnp.mean(jnp.abs(child_bias - parent_learned_bias), axis=-1)
    trait = get_trait(pop_n.genomes, cfg.trait_name, table)
    newly_dead = alive_prev & died
    lifetime = info.age
    totals = Totals(
        births=valid.sum().astype(jnp.float32),
        deaths=newly_dead.sum().astype(jnp.float32),
        food=info.food_consumed.sum(),
        alive=alive_new.sum().astype(jnp.float32),
        trait_sum=jnp.sum(jnp.where(alive_new, trait, 0.0)),
        trait_sq_sum=jnp.sum(jnp.where(alive_new, trait**2, 0.0)),
        lifetime_sum=jnp.sum(jnp.where(newly_dead, lifetime, 0.0)),
        lifetime_n=newly_dead.sum().astype(jnp.float32),
        birth_to_parent_birth_distance=jnp.sum(jnp.where(valid, d_birth, 0.0)),
        birth_to_parent_learned_distance=jnp.sum(jnp.where(valid, d_learned, 0.0)),
    )
    ws = WorldState(
        env=env3,
        obs=obs3,
        pop=pop_n,
        energy=e2,
        anchor_params=anchor,
        anchor_energy=anchor_energy,
        tick=tick,
        totals=totals,
        orphans=ws.orphans,
    )
    return ws, totals


def run_worlds(
    num_worlds: int,
    ticks: int,
    seed: int,
    env: MockGridWorld,
    cfg: SelectionConfig,
    pop_cfg: PopulationConfig,
    inh_cfg: InheritanceConfig,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
    record_every: int = 100,
    world_seeds: tuple[int, ...] | None = None,
):
    """Run ``num_worlds`` independent worlds for ``ticks`` ticks; return final state and traces.

    ``record_every`` ticks are aggregated into one trace row per world. ``world_seeds`` gives each
    world its own seed (one independent run per world); otherwise all worlds derive from ``seed``.
    """
    init_fn = inh_cfg.init_fn
    if world_seeds is not None:
        if len(world_seeds) != num_worlds:
            raise ValueError("world_seeds must have num_worlds entries")
        k_init = jnp.stack([jax.random.PRNGKey(int(s)) for s in world_seeds])
        k_run = jnp.stack([jax.random.PRNGKey(int(s) + 7919) for s in world_seeds])
    else:
        keys = jax.random.split(jax.random.PRNGKey(seed), 2 * num_worlds)
        k_init, k_run = keys[:num_worlds], keys[num_worlds:]

    ws = jax.vmap(lambda k: initial_world(k, env, cfg, pop_cfg, init_fn, table))(k_init)

    def batched_step(w, k):
        return jax.vmap(lambda a, b: step_world(a, b, env, cfg, pop_cfg, inh_cfg, table))(w, k)

    chunks = max(1, ticks // record_every)
    total = chunks * record_every
    ticks_keys = jnp.swapaxes(jax.vmap(lambda k: jax.random.split(k, total))(k_run), 0, 1)
    chunk_keys = ticks_keys.reshape(chunks, record_every, num_worlds, 2)

    def chunk(w, kc):
        w, tots = jax.lax.scan(batched_step, w, kc)
        return w, jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), tots)

    ws, agg = jax.lax.scan(chunk, ws, chunk_keys)
    traces = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), agg)
    return ws, traces


def final_report(ws: WorldState, cfg: SelectionConfig, table: TraitTable = DEFAULT_TRAIT_TABLE):
    """Per-world final population summary (leading axis is the world)."""
    trait = get_trait(ws.pop.genomes, cfg.trait_name, table)
    alive = ws.pop.alive
    n = jnp.maximum(alive.sum(axis=-1), 1)
    s1 = jnp.sum(jnp.where(alive, trait, 0.0), axis=-1)
    s2 = jnp.sum(jnp.where(alive, trait**2, 0.0), axis=-1)
    return {
        "alive": alive.astype(jnp.int32),
        "trait_mean": s1 / n,
        "trait_sd": jnp.sqrt(jnp.maximum(s2 / n - (s1 / n) ** 2, 0.0)),
        "generations_max": jnp.max(jnp.where(alive, ws.pop.generation, -1), axis=-1),
        "lineages_alive": jnp.sum(ws.pop.tracker.alive_count > 0, axis=-1),
        "lineage_records": ws.pop.lineage.size,
        "lineage_dropped": ws.pop.lineage.dropped,
    }


def rollout_metrics(ws: WorldState, traces: Totals, ticks: int) -> dict:
    """Per-world summary from accumulated chunk totals (leaves [world, chunk])."""
    tot = {f: jnp.sum(getattr(traces, f), axis=1) for f in Totals.__dataclass_fields__}
    slots = ws.energy.shape[-1]
    per_step = float(ticks)
    mean_trait = jnp.where(
        tot["alive"] > 0, tot["trait_sum"] / jnp.maximum(tot["alive"], 1.0), jnp.nan
    )
    return {
        "births": tot["births"],
        "deaths": tot["deaths"],
        "food_per_slot": tot["food"] / (per_step * slots),
        "alive_frac": tot["alive"] / (per_step * slots),
        "trait_mean_timeavg": mean_trait,
        "trait_var_timeavg": jnp.where(
            tot["alive"] > 0,
            tot["trait_sq_sum"] / jnp.maximum(tot["alive"], 1.0) - mean_trait**2,
            jnp.nan,
        ),
        "mean_lifetime": jnp.where(
            tot["lifetime_n"] > 0,
            tot["lifetime_sum"] / jnp.maximum(tot["lifetime_n"], 1.0),
            jnp.nan,
        ),
        "birth_to_parent_birth_distance": jnp.where(
            tot["births"] > 0,
            tot["birth_to_parent_birth_distance"] / jnp.maximum(tot["births"], 1.0),
            jnp.nan,
        ),
        "birth_to_parent_learned_distance": jnp.where(
            tot["births"] > 0,
            tot["birth_to_parent_learned_distance"] / jnp.maximum(tot["births"], 1.0),
            jnp.nan,
        ),
    }
