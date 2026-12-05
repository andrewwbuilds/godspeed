"""Trait and neural mutation operators.

Trait mutation is array-configured (``TraitMutationConfig`` is a pytree of
per-trait arrays), so it is jit/vmap friendly and checkpointable. Neural
mutation config is static (hashable) because it holds layer-name rules.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from learning.evolution.traits import (
    CAUCHY,
    CLIP,
    DEFAULT_TRAIT_TABLE,
    GAUSSIAN,
    LOGNORMAL,
    REFLECT,
    TraitTable,
)

DISTRIBUTION_CODES = {GAUSSIAN: 0, LOGNORMAL: 1, CAUCHY: 2}
BOUNDARY_CODES = {REFLECT: 0, CLIP: 1}


@struct.dataclass
class TraitMutationConfig:
    """Per-trait mutation parameters, all shape [T].

    scale: for gaussian/cauchy, the noise scale as a fraction of (high - low);
    for lognormal, the std of the log of the multiplicative factor.
    rate: per-trait probability that the trait mutates at a birth.
    """

    distribution: jax.Array
    scale: jax.Array
    rate: jax.Array
    boundary: jax.Array
    low: jax.Array
    high: jax.Array

    @classmethod
    def from_table(cls, table: TraitTable = DEFAULT_TRAIT_TABLE) -> TraitMutationConfig:
        return cls(
            distribution=jnp.asarray(
                [DISTRIBUTION_CODES[s.distribution] for s in table.specs], jnp.int32
            ),
            scale=jnp.asarray([s.scale for s in table.specs], jnp.float32),
            rate=jnp.asarray([s.rate for s in table.specs], jnp.float32),
            boundary=jnp.asarray([BOUNDARY_CODES[s.boundary] for s in table.specs], jnp.int32),
            low=jnp.asarray(table.low),
            high=jnp.asarray(table.high),
        )

    def validate(self) -> None:
        dist = np.asarray(self.distribution)
        if np.any((dist == DISTRIBUTION_CODES[LOGNORMAL]) & (np.asarray(self.low) <= 0)):
            raise ValueError("log-normal mutation needs low > 0")
        if np.any(np.asarray(self.low) >= np.asarray(self.high)):
            raise ValueError("low must be < high")


def reflect_into(x: jax.Array, low: jax.Array, high: jax.Array) -> jax.Array:
    """Fold x back into [low, high] by repeated mirror reflection at both bounds."""
    width = high - low
    y = jnp.mod(x - low, 2.0 * width)
    return jnp.clip(low + width - jnp.abs(y - width), low, high)


def apply_bounds(x: jax.Array, low: jax.Array, high: jax.Array, boundary: jax.Array) -> jax.Array:
    reflected = reflect_into(x, low, high)
    clipped = jnp.clip(x, low, high)
    return jnp.where(boundary == BOUNDARY_CODES[REFLECT], reflected, clipped)


def mutate_traits(traits: jax.Array, config: TraitMutationConfig, rng: jax.Array) -> jax.Array:
    """Mutate one genome's traits [T]; the result always lies inside [low, high]."""
    k_mask, k_gauss, k_cauchy = jax.random.split(rng, 3)
    width = config.high - config.low
    z = jax.random.normal(k_gauss, traits.shape, jnp.float32)
    c = jnp.clip(jax.random.cauchy(k_cauchy, traits.shape, jnp.float32), -1e4, 1e4)
    gauss = traits + config.scale * width * z
    cauchy = traits + config.scale * width * c
    lognormal = traits * jnp.exp(jnp.clip(config.scale * z, -80.0, 80.0))
    proposal = jnp.select(
        [
            config.distribution == DISTRIBUTION_CODES[GAUSSIAN],
            config.distribution == DISTRIBUTION_CODES[LOGNORMAL],
        ],
        [gauss, lognormal],
        cauchy,
    )
    proposal = apply_bounds(proposal, config.low, config.high, config.boundary)
    mutate = jax.random.uniform(k_mask, traits.shape) < config.rate
    return jnp.clip(jnp.where(mutate, proposal, traits), config.low, config.high)


@dataclasses.dataclass(frozen=True)
class NeuralMutationConfig:
    """Mutation of a params pytree.

    sigma: std of additive Gaussian noise before per-layer scaling.
    rate: per-parameter probability of being perturbed.
    layer_scales: (substring, factor) rules matched in order against the
      '/'-joined leaf path (e.g. "params/Dense_0/kernel"); the first match sets
      that leaf's multiplier on sigma, unmatched leaves use 1.0.
    reseed_prob: probability that the whole neural component is replaced by a
      fresh ``init_fn`` draw instead of being perturbed.
    """

    sigma: float = 0.02
    rate: float = 1.0
    layer_scales: tuple[tuple[str, float], ...] = ()
    reseed_prob: float = 0.0


def leaf_path(path) -> str:
    parts = []
    for k in path:
        for attr in ("key", "name", "idx"):
            if hasattr(k, attr):
                parts.append(str(getattr(k, attr)))
                break
        else:
            parts.append(str(k))
    return "/".join(parts)


def layer_scale_tree(params: Any, layer_scales: tuple[tuple[str, float], ...]) -> Any:
    def scale(path, _):
        name = leaf_path(path)
        for pattern, factor in layer_scales:
            if pattern in name:
                return float(factor)
        return 1.0

    return jax.tree_util.tree_map_with_path(scale, params)


def perturb_params(params: Any, config: NeuralMutationConfig, rng: jax.Array) -> Any:
    leaves, treedef = jax.tree_util.tree_flatten(params)
    scales = jax.tree_util.tree_leaves(layer_scale_tree(params, config.layer_scales))
    keys = jax.random.split(rng, 2 * max(len(leaves), 1))
    out = []
    for i, (leaf, s) in enumerate(zip(leaves, scales, strict=True)):
        noise = jax.random.normal(keys[2 * i], leaf.shape, leaf.dtype) * (config.sigma * s)
        if config.rate < 1.0:
            noise = jnp.where(
                jax.random.uniform(keys[2 * i + 1], leaf.shape) < config.rate, noise, 0.0
            )
        out.append(leaf + noise)
    return jax.tree_util.tree_unflatten(treedef, out)


def mutate_params(
    params: Any,
    config: NeuralMutationConfig,
    rng: jax.Array,
    init_fn: Callable[[jax.Array], Any] | None = None,
) -> tuple[Any, jax.Array, jax.Array]:
    """Return (mutated params, reseeded flag, seed used if reseeded)."""
    k_noise, k_reseed, k_seed = jax.random.split(rng, 3)
    noisy = perturb_params(params, config, k_noise)
    if config.reseed_prob <= 0.0:
        return noisy, jnp.asarray(False), k_seed
    if init_fn is None:
        raise ValueError("reseed_prob > 0 needs an init_fn")
    reseed = jax.random.uniform(k_reseed) < config.reseed_prob
    fresh = init_fn(k_seed)
    out = jax.tree_util.tree_map(lambda f, n: jnp.where(reseed, f, n), fresh, noisy)
    return out, reseed, k_seed
