"""Small stand-in policies (MLP and GRU) for testing genome/inheritance code generically."""

import flax.linen as nn
import jax.numpy as jnp

from learning.evolution import (
    DEFAULT_TRAIT_TABLE,
    InheritanceConfig,
    NeuralMutationConfig,
    TraitMutationConfig,
)

OBS_DIM = 6
HIDDEN = 8
ACTIONS = 3


class StandInMLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.tanh(nn.Dense(16)(x))
        return nn.Dense(ACTIONS)(x)


class StandInGRU(nn.Module):
    @nn.compact
    def __call__(self, carry, x):
        carry, y = nn.GRUCell(features=HIDDEN)(carry, nn.Dense(HIDDEN)(x))
        return carry, nn.Dense(ACTIONS)(y)


def mlp_init(rng):
    return StandInMLP().init(rng, jnp.zeros((OBS_DIM,)))


def gru_init(rng):
    return StandInGRU().init(rng, jnp.zeros((HIDDEN,)), jnp.zeros((OBS_DIM,)))


def gru_carry():
    return jnp.zeros((HIDDEN,))


def make_config(regime="darwinian", init_fn=mlp_init, sigma=0.02, **kw):
    return InheritanceConfig(
        trait_mutation=TraitMutationConfig.from_table(DEFAULT_TRAIT_TABLE),
        regime=regime,
        neural_mutation=kw.pop("neural_mutation", NeuralMutationConfig(sigma=sigma)),
        init_fn=init_fn,
        **kw,
    )
