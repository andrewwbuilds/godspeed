"""Evolution-only optimisers over an arbitrary params pytree.

Both strategies flatten the pytree once (``ravel_pytree``), search in R^D and
hand candidates back as a batched pytree [N, ...], so a fitness function can
vmap a policy over them. The fitness function is supplied by the caller:
``fitness_fn(batched_params, rng) -> fitness [N]`` (higher is better), e.g. an
environment rollout. Strategies follow ask/tell; ``evolve`` runs a jit'd
``lax.scan`` loop.

* OpenES (Salimans et al. 2017): antithetic Gaussian perturbations, centred
  rank fitness shaping, Adam on the search-distribution mean.
* TruncationGA: truncation selection with elitism and Gaussian mutation (Such
  et al. 2017 style); elites are re-evaluated every generation.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct
from jax.flatten_util import ravel_pytree

FitnessFn = Callable[[Any, jax.Array], jax.Array]


def centered_ranks(x: jax.Array) -> jax.Array:
    ranks = jnp.argsort(jnp.argsort(x)).astype(jnp.float32)
    return ranks / jnp.maximum(x.shape[0] - 1, 1) - 0.5


@struct.dataclass
class OpenESState:
    mean: jax.Array
    opt_state: Any
    generation: jax.Array
    best_fitness: jax.Array
    best_flat: jax.Array


@dataclasses.dataclass(frozen=True)
class OpenES:
    template: Any = dataclasses.field(compare=False, hash=False)
    pop_size: int = 64
    sigma: float = 0.05
    learning_rate: float = 0.03
    weight_decay: float = 0.0

    def __post_init__(self):
        if self.pop_size % 2:
            raise ValueError("OpenES uses antithetic pairs; pop_size must be even")

    @property
    def _unravel(self):
        return ravel_pytree(self.template)[1]

    @property
    def _optimizer(self):
        return optax.adam(self.learning_rate)

    def init(self, params: Any) -> OpenESState:
        flat, _ = ravel_pytree(params)
        return OpenESState(
            mean=flat,
            opt_state=self._optimizer.init(flat),
            generation=jnp.asarray(0, jnp.int32),
            best_fitness=jnp.asarray(-jnp.inf, jnp.float32),
            best_flat=flat,
        )

    def ask(self, state: OpenESState, rng: jax.Array) -> tuple[Any, jax.Array]:
        half = jax.random.normal(rng, (self.pop_size // 2, state.mean.shape[0]), state.mean.dtype)
        noise = jnp.concatenate([half, -half], axis=0)
        flat = state.mean[None, :] + self.sigma * noise
        return jax.vmap(self._unravel)(flat), noise

    def tell(self, state: OpenESState, noise: jax.Array, fitness: jax.Array) -> OpenESState:
        shaped = centered_ranks(fitness)
        grad = -(shaped @ noise) / (self.pop_size * self.sigma) + self.weight_decay * state.mean
        updates, opt_state = self._optimizer.update(grad, state.opt_state, state.mean)
        best_i = jnp.argmax(fitness)
        improved = fitness[best_i] > state.best_fitness
        cand = state.mean + self.sigma * noise[best_i]
        return OpenESState(
            mean=optax.apply_updates(state.mean, updates),
            opt_state=opt_state,
            generation=state.generation + 1,
            best_fitness=jnp.where(improved, fitness[best_i], state.best_fitness),
            best_flat=jnp.where(improved, cand, state.best_flat),
        )

    def params(self, state: OpenESState) -> Any:
        return self._unravel(state.mean)


@struct.dataclass
class GAState:
    elites: jax.Array
    elite_fitness: jax.Array
    generation: jax.Array
    best_fitness: jax.Array
    best_flat: jax.Array


@dataclasses.dataclass(frozen=True)
class TruncationGA:
    template: Any = dataclasses.field(compare=False, hash=False)
    pop_size: int = 64
    num_elites: int = 8
    sigma: float = 0.05

    def __post_init__(self):
        if not 0 < self.num_elites < self.pop_size:
            raise ValueError("need 0 < num_elites < pop_size")

    @property
    def _unravel(self):
        return ravel_pytree(self.template)[1]

    def init(self, params: Any) -> GAState:
        flat, _ = ravel_pytree(params)
        elites = jnp.broadcast_to(flat, (self.num_elites, flat.shape[0]))
        return GAState(
            elites=elites,
            elite_fitness=jnp.full((self.num_elites,), -jnp.inf, jnp.float32),
            generation=jnp.asarray(0, jnp.int32),
            best_fitness=jnp.asarray(-jnp.inf, jnp.float32),
            best_flat=flat,
        )

    def ask(self, state: GAState, rng: jax.Array) -> tuple[Any, jax.Array]:
        k_parent, k_noise = jax.random.split(rng)
        n_child = self.pop_size - self.num_elites
        parents = jax.random.randint(k_parent, (n_child,), 0, self.num_elites)
        children = state.elites[parents] + self.sigma * jax.random.normal(
            k_noise, (n_child, state.elites.shape[1]), state.elites.dtype
        )
        flat = jnp.concatenate([state.elites, children], axis=0)
        return jax.vmap(self._unravel)(flat), flat

    def tell(self, state: GAState, flat: jax.Array, fitness: jax.Array) -> GAState:
        top_f, top_i = jax.lax.top_k(fitness, self.num_elites)
        improved = top_f[0] > state.best_fitness
        return GAState(
            elites=flat[top_i],
            elite_fitness=top_f,
            generation=state.generation + 1,
            best_fitness=jnp.where(improved, top_f[0], state.best_fitness),
            best_flat=jnp.where(improved, flat[top_i[0]], state.best_flat),
        )

    def params(self, state: GAState) -> Any:
        return self._unravel(state.elites[0])


def evolve(strategy, fitness_fn: FitnessFn, params: Any, rng: jax.Array, num_generations: int):
    """Run ask/evaluate/tell for num_generations under one jit'd scan.

    Returns (final strategy state, history dict of per-generation mean/max fitness).
    """

    def step(state, key):
        k_ask, k_eval = jax.random.split(key)
        candidates, aux = strategy.ask(state, k_ask)
        fitness = fitness_fn(candidates, k_eval)
        state = strategy.tell(state, aux, fitness)
        return state, {"mean_fitness": fitness.mean(), "max_fitness": fitness.max()}

    @jax.jit
    def run(state, key):
        return jax.lax.scan(step, state, jax.random.split(key, num_generations))

    return run(strategy.init(params), rng)
