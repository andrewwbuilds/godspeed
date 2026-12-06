"""Evolution-only validation on the mock food-collection task (mocks/, M1).

The production controller is not used here; ``ForagerMLP`` is a minimal evolvable feedforward
policy (random init, no hand-coded behaviour) so the ES/GA plumbing can be checked against an
environment rollout. It reads the egocentric grid and biological state and outputs masked
logits for ``action_type`` and the conditional ``direction`` head. The other heads take their
guaranteed default entry (NO_TARGET, parameter 0, SILENT); they are inert in food_collection.

Fitness of a candidate = food units eaten per agent slot, averaged over ``train_worlds`` worlds
in which all agents act with the candidate's params (the world is the unit). All candidates in a
generation see the same world seeds (common random numbers). Final evaluation runs the protocol
of ``benchmarks/learning/baseline_gap.py``: fresh worlds, 256 ticks, food per slot.
"""

from __future__ import annotations

import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from agents.baselines.evaluate import rollout_metrics, summarize
from contracts.types import AgentAction
from learning.evolution.optimizers import OpenES, TruncationGA, evolve
from mocks import make_env

TASK = "food_collection"


class ForagerMLP(nn.Module):
    hidden: int = 32
    num_action_types: int = 8
    num_directions: int = 9

    @nn.compact
    def __call__(self, spatial, bio):
        x = jnp.concatenate([spatial.reshape(-1), bio])
        h = nn.tanh(nn.Dense(self.hidden)(x))
        return nn.Dense(self.num_action_types)(h), nn.Dense(self.num_directions)(h)


def _last_valid(mask):
    n = mask.shape[-1]
    return (n - 1 - jnp.argmax(mask[..., ::-1], axis=-1)).astype(jnp.int32)


def _first_valid(mask):
    return jnp.argmax(mask, axis=-1).astype(jnp.int32)


def _masked_sample(key, logits, mask):
    return jax.random.categorical(key, jnp.where(mask, logits, -jnp.inf)).astype(jnp.int32)


def make_policy(model: ForagerMLP):
    def act_one(params, obs, key):
        k1, k2 = jax.random.split(key)
        at_logits, dir_logits = model.apply(params, obs.spatial_grid, obs.biological_state)
        m = obs.action_mask
        at = _masked_sample(k1, at_logits, m.action_type)
        direction = _masked_sample(k2, dir_logits, m.direction[at])
        return AgentAction(
            action_type=at,
            target_id=_last_valid(m.target_id[at]),
            direction=direction,
            parameter=_first_valid(m.parameter[at]),
            emitted_symbol=_last_valid(m.emitted_symbol),
        )

    def act_world(params, obs, key):
        num_slots = obs.biological_state.shape[0]
        return jax.vmap(act_one, in_axes=(None, 0, 0))(
            params, obs, jax.random.split(key, num_slots)
        )

    return act_world


def rollout_food(env, act_world, params_per_world, reset_key, step_key, steps):
    """Food eaten per slot in each world [W]; params_per_world has a leading [W] axis."""
    num_worlds = jax.tree_util.tree_leaves(params_per_world)[0].shape[0]
    state, obs, _ = env.reset_batch(reset_key, num_worlds)

    def body(carry, k):
        state, obs = carry
        ka, ks = jax.random.split(k)
        action = jax.vmap(act_world)(params_per_world, obs, jax.random.split(ka, num_worlds))
        state, obs, info = env.step_batch(state, action, ks)
        return (state, obs), info.food_consumed.sum(-1)

    _, food = jax.lax.scan(body, (state, obs), jax.random.split(step_key, steps))
    return food.sum(0) / env.cfg.num_slots


def make_fitness_fn(env, act_world, train_worlds: int, steps: int):
    def fitness_fn(batched_params, rng):
        n = jax.tree_util.tree_leaves(batched_params)[0].shape[0]
        k_reset, k_step = jax.random.split(rng)
        tiled = jax.tree_util.tree_map(
            lambda x: jnp.repeat(x, train_worlds, axis=0), batched_params
        )
        reset_keys = jnp.tile(jax.random.split(k_reset, train_worlds), (n, 1))
        step_keys = jnp.tile(jax.random.split(k_step, train_worlds), (n, 1))
        food = jax.vmap(
            lambda p, kr, ks: rollout_food(
                env, act_world, jax.tree_util.tree_map(lambda x: x[None], p), kr, ks, steps
            )[0]
        )(tiled, reset_keys, step_keys)
        return food.reshape(n, train_worlds).mean(axis=1)

    return fitness_fn


def evaluate_params(env, act_world, params, num_worlds: int, steps: int, seed: int) -> np.ndarray:
    k_reset, k_step = jax.random.split(jax.random.PRNGKey(seed))
    per_world = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (num_worlds,) + x.shape), params
    )
    run = jax.jit(lambda p: rollout_food(env, act_world, p, k_reset, k_step, steps))
    return np.asarray(run(per_world))


def run_mock_food(
    seeds,
    generations: int = 100,
    pop_size: int = 32,
    train_worlds: int = 2,
    train_steps: int = 128,
    eval_worlds: int = 16,
    eval_steps: int = 256,
    methods=("openes", "truncation_ga"),
    hidden: int = 32,
    es_sigma: float = 0.02,
    es_lr: float = 0.01,
    ga_sigma: float = 0.02,
):
    env = make_env(TASK)
    model = ForagerMLP(hidden=hidden)
    act_world = make_policy(model)
    fitness_fn = make_fitness_fn(env, act_world, train_worlds, train_steps)
    rows = []
    for seed in seeds:
        k_init, k_run = jax.random.split(jax.random.PRNGKey(seed))
        _, obs0, _ = env.reset(jax.random.PRNGKey(0))
        params0 = model.init(k_init, obs0.spatial_grid[0], obs0.biological_state[0])
        eval_seed = 1000 + seed
        base = dict(
            task=TASK,
            seed=seed,
            eval_seed=eval_seed,
            eval_worlds=eval_worlds,
            eval_steps=eval_steps,
        )
        init_food = evaluate_params(env, act_world, params0, eval_worlds, eval_steps, eval_seed)
        rows.append(
            dict(base, method="untrained_init", food_per_slot=summarize(init_food), wall_s=0.0)
        )
        rnd = rollout_metrics(env, "random", eval_worlds, eval_steps, eval_seed)["food_per_agent"]
        rows.append(dict(base, method="random_baseline", food_per_slot=summarize(rnd), wall_s=0.0))
        strategies = {
            "openes": OpenES(params0, pop_size=pop_size, sigma=es_sigma, learning_rate=es_lr),
            "truncation_ga": TruncationGA(
                params0, pop_size=pop_size, num_elites=max(2, pop_size // 8), sigma=ga_sigma
            ),
        }
        for name in methods:
            strat = strategies[name]
            t0 = time.time()
            state, hist = evolve(strat, fitness_fn, params0, k_run, generations)
            jax.block_until_ready(state)
            wall = time.time() - t0
            food = evaluate_params(
                env, act_world, strat.params(state), eval_worlds, eval_steps, eval_seed
            )
            rows.append(
                dict(
                    base,
                    method=name,
                    food_per_slot=summarize(food),
                    wall_s=round(wall, 1),
                    generations=generations,
                    pop_size=pop_size,
                    es_sigma=es_sigma,
                    es_lr=es_lr,
                    ga_sigma=ga_sigma,
                    train_worlds=train_worlds,
                    train_steps=train_steps,
                    train_fitness_first10=float(np.mean(hist["mean_fitness"][:10])),
                    train_fitness_last10=float(np.mean(hist["mean_fitness"][-10:])),
                )
            )
    return rows
