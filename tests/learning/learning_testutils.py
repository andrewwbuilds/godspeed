"""Random observations shaped like CONTRACT_V0, for unit tests of the network."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from agents.config import NO_MESSAGE, AgentConfig
from contracts import ActionMask, Observation, StepInfo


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


class FoodEnvFixture:
    """Tiny single-world food gridworld shaped like the contract (temporary test fixture)."""

    def __init__(
        self,
        num_slots=4,
        size=10,
        num_food=6,
        horizon=64,
        decay=0.03,
        gain=0.3,
        cfg: AgentConfig | None = None,
    ):
        self.num_slots, self.size, self.num_food, self.horizon = num_slots, size, num_food, horizon
        self.decay, self.gain = decay, gain
        self.cfg = cfg or AgentConfig()

    def __hash__(self):
        return hash((self.num_slots, self.size, self.num_food, self.horizon, self.decay))

    def _obs(self, s):
        from contracts import DIRECTION_NONE, sentinel_action_mask, zeros_observation

        cfg, A, N = self.cfg, self.num_slots, self.size
        r = cfg.grid_size // 2
        food_map = jnp.zeros((N, N)).at[s["food"][:, 0], s["food"][:, 1]].set(1.0)
        agent_map = jnp.zeros((N, N)).at[s["pos"][:, 0], s["pos"][:, 1]].add(s["alive"] * 1.0)
        pad = lambda m, v: jnp.pad(m, r, constant_values=v)  # noqa: E731
        maps = jnp.stack([pad(food_map, 0.0), pad(agent_map, 0.0), pad(jnp.zeros((N, N)), 1.0)], -1)

        def crop(p):
            return jax.lax.dynamic_slice(maps, (p[0], p[1], 0), (cfg.grid_size, cfg.grid_size, 3))

        grid = jax.vmap(crop)(s["pos"])
        grid = jnp.pad(grid, ((0, 0), (0, 0), (0, 0), (0, cfg.grid_channels - 3)))
        obs = zeros_observation((A,), cfg.contract())
        m = sentinel_action_mask((A,), cfg.contract())
        at = m.action_type.at[:, 1].set(s["alive"]).at[:, 2].set(s["alive"])
        dirm = m.direction.at[:, 1, :DIRECTION_NONE].set(s["alive"][:, None])
        dirm = dirm.at[:, 1, DIRECTION_NONE].set(~s["alive"])
        bio = obs.biological_state.at[:, 0].set(s["energy"])
        return obs.replace(
            spatial_grid=grid * s["alive"][:, None, None, None],
            biological_state=bio,
            action_mask=m.replace(action_type=at, direction=dirm),
        )

    def _info(self, s, born, terminated, truncated, delta, food):
        return StepInfo(
            alive=s["alive"],
            agent_id=jnp.where(s["alive"], jnp.arange(self.num_slots), -1),
            born=born,
            energy=s["energy"],
            age=s["age"],
            terminated=terminated,
            truncated=truncated,
            energy_delta=delta,
            food_consumed=food,
        )

    def reset(self, key):
        k1, k2 = jax.random.split(key)
        A = self.num_slots
        s = dict(
            pos=jax.random.randint(k1, (A, 2), 0, self.size),
            food=jax.random.randint(k2, (self.num_food, 2), 0, self.size),
            energy=jnp.full((A,), 0.5),
            alive=jnp.ones((A,), bool),
            age=jnp.zeros((A,), jnp.int32),
            t=jnp.zeros((), jnp.int32),
        )
        z = jnp.zeros((A,), bool)
        return s, self._obs(s), self._info(s, ~z, z, z, jnp.zeros(A), jnp.zeros(A))

    def step(self, key, s, action):
        from contracts import DIRECTION_DELTAS

        deltas = jnp.array(DIRECTION_DELTAS)
        alive = s["alive"]
        move = (action.action_type == 1) & alive
        pos = jnp.clip(s["pos"] + move[:, None] * deltas[action.direction], 0, self.size - 1)
        eat = (action.action_type == 2) & alive
        on = jnp.all(pos[:, None, :] == s["food"][None, :, :], -1) & eat[:, None]
        first = on & (jnp.cumsum(on, axis=0) == 1)
        eaten_food = jnp.any(first, axis=0)
        got = jnp.any(first, axis=1).astype(jnp.float32)
        new_food = jax.random.randint(key, s["food"].shape, 0, self.size)
        food = jnp.where(eaten_food[:, None], new_food, s["food"])
        energy = jnp.where(alive, jnp.clip(s["energy"] - self.decay + self.gain * got, 0, 1), 0.0)
        died = alive & (energy <= 0)
        t = s["t"] + 1
        trunc = alive & ~died & (t >= self.horizon)
        new_alive = alive & ~died
        delta = jnp.where(alive, energy - s["energy"], 0.0)
        ns = dict(
            pos=pos,
            food=food,
            energy=jnp.where(new_alive, energy, 0.0),
            alive=new_alive,
            age=jnp.where(new_alive, s["age"] + 1, 0),
            t=t,
        )
        z = jnp.zeros_like(alive)
        return ns, self._obs(ns), self._info(ns, z, died, trunc, delta, got)
