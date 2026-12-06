"""Random observations shaped like CONTRACT_V0, for unit tests of the network."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from agents.config import NO_MESSAGE, AgentConfig
from contracts import ActionMask, Observation


def random_obs(
    cfg: AgentConfig, key: jax.Array, batch: tuple[int, ...], mask_p: float = 0.5
) -> Observation:
    ks = jax.random.split(key, 12)
    T = cfg.num_action_types

    def bern(k, shape, p):
        return jax.random.bernoulli(k, p, (*batch, *shape))

    tmask = bern(ks[0], (T,), mask_p).at[..., 0].set(True)
    target = bern(ks[1], (T, cfg.num_targets), mask_p).at[..., cfg.no_target].set(True)
    direction = (
        bern(ks[2], (T, cfg.num_directions), mask_p).at[..., cfg.num_directions - 1].set(True)
    )
    param = bern(ks[3], (T, cfg.num_parameters), mask_p).at[..., 0].set(True)
    symbol = (
        bern(ks[4], (cfg.num_symbol_tokens,), mask_p).at[..., cfg.num_symbol_tokens - 1].set(True)
    )
    signals = jax.random.randint(ks[5], (*batch, cfg.max_signals), 0, NO_MESSAGE + 1)
    return Observation(
        spatial_grid=jax.random.uniform(
            ks[6], (*batch, cfg.grid_size, cfg.grid_size, cfg.grid_channels)
        ),
        biological_state=jax.random.uniform(ks[7], (*batch, cfg.bio_dim)),
        inventory=jax.random.uniform(ks[8], (*batch, cfg.inventory_dim)),
        nearby_agents=jax.random.normal(ks[9], (*batch, cfg.max_agents, cfg.agent_features)),
        nearby_agents_mask=bern(ks[10], (cfg.max_agents,), 0.6),
        nearby_objects=jax.random.normal(ks[11], (*batch, cfg.max_objects, cfg.object_features)),
        nearby_objects_mask=bern(ks[10], (cfg.max_objects,), 0.6),
        received_signals=signals.astype(jnp.int32),
        received_signal_features=jax.random.normal(
            ks[5], (*batch, cfg.max_signals, cfg.signal_features)
        ),
        action_mask=ActionMask(
            action_type=tmask,
            target_id=target,
            direction=direction,
            parameter=param,
            emitted_symbol=symbol,
        ),
    )
