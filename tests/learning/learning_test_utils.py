import functools

import jax
import jax.numpy as jnp

import contracts as c


def action(n, **heads):
    a = c.noop_action((n,))
    return a.replace(**{k: jnp.asarray(v, jnp.int32) for k, v in heads.items()})


@functools.cache
def _rollout_fn(env, policy_fn, num_worlds, steps):
    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        state, obs, info = env.reset_batch(k0, num_worlds)

        def body(carry, k):
            state, obs = carry
            ka, ks = jax.random.split(k)
            act = policy_fn(ka, obs)
            state2, obs2, info2, _ = env.step_autoreset_batch(state, act, ks)
            return (state2, obs2), (obs, act, info2)

        _, out = jax.lax.scan(body, (state, obs), jax.random.split(key, steps))
        return info, out

    return run


def rollout(env, policy_fn, key, num_worlds, steps):
    """Batched auto-reset rollout; returns (reset_info, (obs_t, action_t, info_{t+1})) stacked."""
    return _rollout_fn(env, policy_fn, num_worlds, steps)(key)


@functools.cache
def jitted(env):
    """Cached (reset, step, refresh) jitted for a (hashable) env."""
    return jax.jit(env.reset), jax.jit(env.step), jax.jit(env.refresh)
