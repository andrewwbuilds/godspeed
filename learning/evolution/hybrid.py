"""Hybrid RL + evolution: within-lifetime recurrent PPO, between-generation genetic inheritance.

One generation is ``rollout_len`` ticks. Inside a generation every living agent acts with its own
policy parameters (independent sharing: policy index = slot) and, at the end of the generation, each
policy takes one PPO update on its own trajectory -- the learned half. Between generations the
trait-mediated birth/death rules run (the same energy ledger and M6-style rule as
``learning.evolution.selection``): an agent that died leaves its slot, and an agent whose energy
reached the reproduction threshold puts an offspring into a free slot. What the offspring's policy
starts from is the inheritance regime:

* darwinian: the parent's *birth* parameters (its genome's neural component), mutated;
* lamarckian: the parent's *current learned* parameters (after its last PPO update), mutated;
* cultural_control: an independent fresh random initialisation -- the newborn shares no weights
  with its parent, so any behaviour it later shares must arrive through the environment.

Traits are inherited and mutated in every regime and act on the energy ledger, so survival and
reproduction depend on them. Deaths free slots; births fill the lowest-index slots that were empty
when the generation started.

One world per run: the engine's layout shares ``params[policy_index]`` across worlds, so a
multi-world hybrid would let one world's births overwrite another's weights.
``HybridConfig.validate`` enforces ``num_worlds == 1`` and independent policies, and refuses
cultural control with anything but per-agent weights (a shared or per-lineage policy would hand the
newborn a jointly trained parameter set: that is weight sharing, not cultural transmission).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jax.flatten_util import ravel_pytree

from learning.api import initialize_policy, update
from learning.config import TrainConfig
from learning.evolution.families import INDEPENDENT
from learning.evolution.genome import get_trait
from learning.evolution.inheritance import InheritanceConfig
from learning.evolution.population import (
    BirthRequests,
    Population,
    PopulationConfig,
    init_population,
    kill,
    reproduce,
)
from learning.evolution.selection import SelectionConfig
from learning.evolution.traits import DEFAULT_TRAIT_TABLE, TraitTable
from learning.policy import apply_policies
from learning.ppo import make_optimizer
from learning.rewards import compute_reward
from learning.types import Trajectory
from mocks.gridworld import MockGridWorld


@dataclasses.dataclass(frozen=True)
class HybridConfig:
    selection: SelectionConfig
    train: TrainConfig
    population: PopulationConfig
    inheritance: InheritanceConfig

    def validate(self) -> None:
        ppo = self.train.ppo
        if ppo.sharing != INDEPENDENT:
            raise ValueError("the hybrid needs independent per-slot policies")
        if ppo.num_policies != ppo.num_slots:
            raise ValueError("independent sharing needs num_policies == num_slots")
        if ppo.num_worlds != 1:
            raise ValueError(
                "the hybrid runs one world per run (slot params are shared across worlds)"
            )
        if ppo.num_slots != self.population.num_slots:
            raise ValueError("training and population slot counts differ")
        if self.population.family_mode != INDEPENDENT:
            raise ValueError("the hybrid needs population family mode 'independent'")
        if ppo.rollout_len % ppo.seq_len:
            raise ValueError("rollout_len must be a multiple of seq_len")
        self.inheritance.validate()

    @property
    def slots(self) -> int:
        return self.train.ppo.num_slots


@struct.dataclass
class HybridState:
    """Population and energy are per slot ``[A]``; env, obs and training are ``[1, A]``."""

    env: Any
    obs: Any
    training: Any  # learning.types.TrainingState
    pop: Population
    energy: jax.Array  # [A]
    tick: jax.Array
    alive_at_start: jax.Array  # [A], slots occupied when the generation began


def _policy_ids(cfg: HybridConfig) -> jax.Array:
    return jnp.arange(cfg.slots, dtype=jnp.int32)[None, :]


def refresh_batched(env: MockGridWorld, state):
    """The mock's ``refresh`` is single-world; batch it over the world axis."""
    return jax.vmap(env.refresh)(state)


def init_hybrid(
    rng: jax.Array,
    cfg: HybridConfig,
    env: MockGridWorld,
    tick: int = 0,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
) -> HybridState:
    cfg.validate()
    k_env, k_pol, k_pop = jax.random.split(rng, 3)
    env_state, obs, _ = env.reset_batch(k_env, 1)
    training = initialize_policy(cfg.train, k_pol)
    template = jax.tree.map(lambda x: x[0], training.params)
    pop = init_population(
        k_pop,
        cfg.population,
        lambda _k: template,
        jnp.zeros((1,)),
        table,
        num_founders=cfg.selection.initial_agents,
        tick=tick,
    )
    pop = pop.replace(
        policy_params=training.params,
        agent_id=env_state.agent_id[0],
        counters=pop.counters.replace(next_agent_id=env_state.next_agent_id[0]),
        genomes=pop.genomes.replace(neural=training.params),
    )
    training = training.replace(agent_id=env_state.agent_id, policy_id=_policy_ids(cfg))
    energy = jnp.where(pop.alive, cfg.selection.initial_energy, 0.0)
    return HybridState(
        env=env_state,
        obs=obs,
        training=training,
        pop=pop,
        energy=energy,
        tick=jnp.asarray(tick, jnp.int32),
        alive_at_start=pop.alive,
    )


def _trait_effect(pop: Population, cfg: HybridConfig, table: TraitTable) -> jax.Array:
    if cfg.selection.traits_active:
        return get_trait(pop.genomes, cfg.selection.trait_name, table)
    return jnp.ones(pop.alive.shape, jnp.float32)


def births(state: HybridState, cfg: HybridConfig, env: MockGridWorld, key: jax.Array):
    """Materialise the generation's births from the state's energy ledger."""
    a = cfg.slots
    sel = cfg.selection
    pop, trained, energy = state.pop, state.training, state.energy
    eligible = pop.alive & (energy >= sel.reproduce_threshold)
    free = ~state.alive_at_start
    free_rank = jnp.where(free, jnp.cumsum(free.astype(jnp.int32)) - 1, a)
    elig_rank = jnp.where(eligible, jnp.cumsum(eligible.astype(jnp.int32)) - 1, a)
    capacity = jnp.minimum(free.sum(), eligible.sum())
    slot_for_rank = (
        jnp.full((a,), -1, jnp.int32).at[free_rank].set(jnp.arange(a, dtype=jnp.int32), mode="drop")
    )
    child_slot = jnp.where(eligible, slot_for_rank[jnp.clip(elig_rank, 0, a - 1)], -1)
    valid = eligible & (elig_rank < capacity) & (child_slot >= 0)
    requests = BirthRequests(
        parent_slot=jnp.arange(a, dtype=jnp.int32),
        offspring_slot=jnp.where(valid, child_slot, 0),
        valid=valid,
    )
    pop_b, off = reproduce(pop, requests, state.tick, cfg.inheritance, cfg.population, key)
    child_flat = jax.vmap(lambda p: ravel_pytree(p)[0])(off.params)
    parent_birth_flat = jax.vmap(lambda p: ravel_pytree(p)[0])(pop.genomes.neural)
    parent_learned_flat = jax.vmap(lambda p: ravel_pytree(p)[0])(pop.policy_params)
    weight = jnp.where(valid, 1.0, 0.0)
    denom = jnp.maximum(weight.sum(), 1.0)
    dist_birth = jnp.sum(jnp.linalg.norm(child_flat - parent_birth_flat, axis=-1) * weight) / denom
    dist_learned = (
        jnp.sum(jnp.linalg.norm(child_flat - parent_learned_flat, axis=-1) * weight) / denom
    )

    idx = jnp.where(valid, child_slot, a)
    params = jax.tree_util.tree_map(
        lambda p, v: p.at[idx].set(v, mode="drop"), trained.params, off.params
    )
    fresh_opt = jax.vmap(make_optimizer(cfg.train.ppo).init)(off.params)
    opt_state = jax.tree_util.tree_map(
        lambda cur, f: cur.at[idx].set(f, mode="drop"), trained.opt_state, fresh_opt
    )
    memory = trained.memory.at[0, idx].set(0.0, mode="drop")
    env_state = state.env
    parent_agent = (
        jnp.full(env_state.agent_id.shape[1], -1, jnp.int32)
        .at[idx]
        .set(jnp.where(valid, pop.agent_id, -1), mode="drop")
    )
    parent_pos = jnp.zeros_like(env_state.pos[0]).at[idx].set(env_state.pos[0], mode="drop")
    born_slot = jnp.zeros((a,), bool).at[idx].set(valid, mode="drop")

    alive_new = pop_b.alive
    energy_new = jnp.where(
        born_slot, sel.offspring_energy, energy - jnp.where(valid, sel.reproduce_cost, 0.0)
    )
    env2 = env_state.replace(
        alive=alive_new[None, :],
        agent_id=jnp.where(alive_new, pop_b.agent_id, -1)[None, :],
        pos=jnp.where(born_slot[:, None], parent_pos, env_state.pos[0])[None, :],
        age=jnp.where(born_slot, 0, env_state.age[0])[None, :],
        inventory=jnp.where(born_slot, 0, env_state.inventory[0])[None, :],
        parent_id=jnp.where(born_slot, parent_agent, env_state.parent_id[0])[None, :],
        next_agent_id=pop_b.counters.next_agent_id[None],
        energy=jnp.where(alive_new, sel.max_energy, 0.0)[None, :],
    )
    env2, obs2 = refresh_batched(env, env2)
    trained = trained.replace(
        params=params,
        opt_state=opt_state,
        memory=memory,
        agent_id=jnp.where(alive_new, pop_b.agent_id, -1)[None, :],
    )
    pop_b = pop_b.replace(policy_params=params, agent_id=jnp.where(alive_new, pop_b.agent_id, -1))
    new_state = HybridState(
        env=env2,
        obs=obs2,
        training=trained,
        pop=pop_b,
        energy=energy_new,
        tick=state.tick,
        alive_at_start=alive_new,
    )
    return new_state, valid.sum().astype(jnp.float32), dist_birth, dist_learned


def run_generation(
    state: HybridState,
    cfg: HybridConfig,
    env: MockGridWorld,
    key: jax.Array,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
):
    """One generation: ``rollout_len`` ticks of acting, one PPO update, then births and deaths."""
    ppo = cfg.train.ppo
    sel = cfg.selection
    tick0 = state.tick

    def tick_step(carry, k):
        env_state, obs, training, pop, energy = carry
        k_act, k_env = jax.random.split(k)
        valid = pop.alive[None, :]
        memory = training.memory
        mem_new, out = apply_policies(
            cfg.train.agent,
            ppo.sharing,
            training.params,
            obs,
            memory,
            jnp.zeros_like(valid),
            training.policy_id,
            k_act,
        )
        nenv, nobs, ninfo = env.step_batch(env_state, out.action, k_env)

        eff = _trait_effect(pop, cfg, table)
        gain = ninfo.food_consumed[0] * sel.food_energy * eff
        e1 = jnp.clip(energy - sel.energy_decay + gain, 0.0, sel.max_energy)
        died = pop.alive & (e1 <= 0.0)
        e1 = jnp.where(died, 0.0, e1)
        delta = jnp.where(died, 0.0, e1 - energy)
        info_reward = ninfo.replace(
            terminated=died[None, :],
            truncated=jnp.zeros((1, cfg.slots), bool),
            energy_delta=delta[None, :],
            alive=valid,
        )
        reward = compute_reward(cfg.train.reward, info_reward, valid, energy[None, :], ppo.gamma)

        pop_k, _ = kill(pop, died, tick0)
        alive_after = pop_k.alive
        nenv = nenv.replace(
            alive=alive_after[None, :],
            agent_id=jnp.where(alive_after, pop_k.agent_id, -1)[None, :],
            energy=jnp.where(alive_after, sel.max_energy, 0.0)[None, :],
        )
        nenv, nobs = refresh_batched(env, nenv)
        memory_next = jnp.where((died | ~alive_after)[None, :, None], 0.0, mem_new)
        tr = dict(
            obs=obs,
            action=out.action,
            log_prob=out.log_prob,
            value=out.value,
            reward=reward,
            valid=valid,
            terminated=died[None, :],
            truncated=jnp.zeros((1, cfg.slots), bool),
            reset=jnp.zeros((1, cfg.slots), bool),
            memory_in=memory,
            bootstrap_value=jnp.zeros_like(reward),
            privileged=jnp.zeros((1, cfg.slots, cfg.train.agent.privileged_dim), jnp.float32),
            policy_id=training.policy_id,
        )
        stats = dict(
            food=jnp.sum(jnp.where(pop.alive, ninfo.food_consumed[0], 0.0)),
            deaths=jnp.sum(died),
            alive=jnp.sum(alive_after),
        )
        ntraining = training.replace(memory=memory_next, agent_id=nenv.agent_id)
        return ((nenv, nobs, ntraining, pop_k, e1), (tr, stats))

    keys = jax.random.split(key, ppo.rollout_len)
    (env_state, obs, training, pop, energy), (tr, stats) = jax.lax.scan(
        tick_step, (state.env, state.obs, state.training, state.pop, state.energy), keys
    )

    _, out_last = apply_policies(
        cfg.train.agent,
        ppo.sharing,
        training.params,
        obs,
        training.memory,
        jnp.zeros((1, cfg.slots), bool),
        training.policy_id,
        jax.random.fold_in(key, 1),
    )
    traj = Trajectory(
        **tr,
        last_value=out_last.value,
        last_valid=pop.alive[None, :],
        last_reset=jnp.zeros((1, cfg.slots), bool),
    )
    k_update, k_birth = jax.random.split(jax.random.fold_in(key, 2))
    trained, ppo_metrics = update(training, traj, k_update)
    tick = state.tick + ppo.rollout_len
    trained = trained.replace(env_steps=trained.env_steps + ppo.rollout_len)
    intermediate = HybridState(
        env=env_state,
        obs=obs,
        training=trained,
        pop=pop.replace(policy_params=trained.params),
        energy=energy,
        tick=tick,
        alive_at_start=state.alive_at_start,
    )
    new_state, n_births, dist_birth, dist_learned = births(intermediate, cfg, env, k_birth)

    trait = get_trait(new_state.pop.genomes, sel.trait_name, table)
    alive = new_state.pop.alive
    alive_sum = jnp.sum(alive).astype(jnp.float32)
    mean = jnp.sum(jnp.where(alive, trait, 0.0)) / jnp.maximum(alive_sum, 1.0)
    metrics = {
        **ppo_metrics,
        "births": n_births,
        "deaths": jnp.sum(stats["deaths"]),
        "food": jnp.sum(stats["food"]),
        "alive": jnp.sum(stats["alive"]),
        "alive_end": alive_sum,
        "trait_mean": mean,
        "trait_var": jnp.sum(jnp.where(alive, trait**2, 0.0)) / jnp.maximum(alive_sum, 1.0)
        - mean**2,
        "policy_divergence": policy_divergence(new_state.training.params, alive),
        "param_drift": param_drift(
            new_state.pop.policy_params, new_state.pop.genomes.neural, alive
        ),
        "birth_to_parent_birth_distance": dist_birth,
        "birth_to_parent_learned_distance": dist_learned,
    }
    return new_state, metrics


def make_train(
    cfg: HybridConfig,
    env: MockGridWorld,
    generations: int,
    table: TraitTable = DEFAULT_TRAIT_TABLE,
):
    """Returns ``train(rng) -> (state, metrics[generations])``, jitted."""
    cfg.validate()

    def train(rng: jax.Array):
        k_init, k_loop = jax.random.split(rng)
        state = init_hybrid(k_init, cfg, env, table=table)
        return jax.lax.scan(
            lambda s, k: run_generation(s, cfg, env, k, table),
            state,
            jax.random.split(k_loop, generations),
        )

    return jax.jit(train)


def param_drift(params: Any, birth: Any, alive: jax.Array) -> jax.Array:
    """Mean L2 distance between each living agent's learned and birth parameters.

    This is the within-lifetime drift that Lamarckian inheritance transmits: comparing it with the
    mutation distance (the L2 norm of the heredity noise applied at birth) says whether weight
    inheritance can carry any information the mutation would not have supplied anyway.
    """
    from jax.flatten_util import ravel_pytree

    flat = jax.vmap(lambda p: ravel_pytree(p)[0])(params)
    base = jax.vmap(lambda p: ravel_pytree(p)[0])(birth)
    alive = alive.reshape(-1)
    d = jnp.sqrt(jnp.sum((flat - base) ** 2, axis=-1))
    return jnp.sum(jnp.where(alive, d, 0.0)) / jnp.maximum(jnp.sum(alive), 1.0)


def policy_divergence(params: Any, alive: jax.Array) -> jax.Array:
    """Mean pairwise L2 distance between living agents' policy parameters."""
    from jax.flatten_util import ravel_pytree

    flat = jax.vmap(lambda p: ravel_pytree(p)[0])(params)
    alive = alive.reshape(-1)
    d2 = jnp.sum((flat[:, None, :] - flat[None, :, :]) ** 2, axis=-1)
    pair = alive[:, None] & alive[None, :] & ~jnp.eye(flat.shape[0], dtype=bool)
    n = jnp.maximum(pair.sum(), 1)
    return jnp.sum(jnp.where(pair, jnp.sqrt(jnp.maximum(d2, 0.0)), 0.0)) / n
