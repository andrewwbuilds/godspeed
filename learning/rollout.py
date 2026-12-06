"""Vectorized recurrent rollouts over [W worlds, A slots] (PureJaxRL style).

Environment protocol (one world; vmapped over W here):

    env.reset(key) -> (env_state, Observation[A], StepInfo[A])
    env.step(key, env_state, AgentAction[A]) -> (env_state, Observation[A], StepInfo[A])

``step`` must not auto-reset at the time limit: when it reports ``truncated`` the returned
observation is the final observation, the rollout computes V(final obs) for the bootstrap
and then resets that world itself. A world is reset when any slot is truncated or when no
agent is alive (extinction), unless the env defines ``episode_done(env_state, info)``.
If ``born`` co-occurs with ``truncated`` the final observation is not available; the
bootstrap is then 0 and counted in ``truncation_without_final_obs``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from contracts import Observation, StepInfo
from learning.comm import apply_comm_ablation, comm_gate
from learning.config import TrainConfig
from learning.policy import apply_policies
from learning.rewards import compute_reward
from learning.types import TrainingState, Trajectory


class RunnerState(NamedTuple):
    env_state: Any
    obs: Observation
    info: StepInfo


def privileged_features(obs: Observation, alive: jax.Array) -> jax.Array:
    """Centralized-critic input [W, A, B+I+1] (training only, never used for acting):
    the masked mean over the world's living agents of [biological_state, inventory],
    and the fraction of slots alive, broadcast to every slot of the world."""
    x = jnp.concatenate([obs.biological_state, obs.inventory], axis=-1)
    w = alive[..., None].astype(jnp.float32)
    n = jnp.sum(w, axis=-2, keepdims=True)
    mean = jnp.sum(x * w, axis=-2, keepdims=True) / jnp.maximum(n, 1.0)
    frac = n / alive.shape[-1]
    feat = jnp.concatenate([mean, frac], axis=-1)
    return jnp.broadcast_to(feat, (*alive.shape, feat.shape[-1]))


def reset_envs(env, key: jax.Array, num_worlds: int) -> RunnerState:
    s, o, i = jax.vmap(env.reset)(jax.random.split(key, num_worlds))
    return RunnerState(s, o, i)


def _where_world(done, new, old):
    def sel(n, o):
        return jnp.where(done.reshape((-1,) + (1,) * (o.ndim - 1)), n, o)

    return jax.tree.map(sel, new, old)


def _episode_done(env, env_state, info: StepInfo) -> jax.Array:
    if hasattr(env, "episode_done"):
        return jax.vmap(env.episode_done)(env_state, info)
    return jnp.any(info.truncated, axis=-1) | ~jnp.any(info.alive, axis=-1)


def policy_forward(state: TrainingState, obs, info, memory, key, deterministic=False):
    cfg = state.config
    k_comm, k_act = jax.random.split(key)
    obs_in = apply_comm_ablation(obs, cfg.ppo.comm_ablation, k_comm)
    priv = privileged_features(obs, info.alive)
    mem_new, out = apply_policies(
        cfg.agent,
        cfg.ppo.sharing,
        state.params,
        obs_in,
        memory,
        info.born,
        state.policy_id,
        k_act,
        comm_gate=comm_gate(cfg.ppo.comm_ablation),
        privileged=priv if cfg.agent.critic == "centralized" else None,
        deterministic=deterministic,
    )
    return obs_in, priv, mem_new, out


def _value_only(state: TrainingState, obs, info, memory, key):
    _, _, _, out = policy_forward(state, obs, info, memory, key)
    return out.value


def collect_rollout(
    state: TrainingState, runner: RunnerState, env, key: jax.Array, deterministic: bool = False
):
    """Scan ``rollout_len`` ticks. Returns (state, runner, Trajectory, per-tick stats)."""
    cfg: TrainConfig = state.config
    W = cfg.ppo.num_worlds

    def body(carry, k):
        st, rs = carry
        k_pol, k_env, k_boot, k_reset = jax.random.split(k, 4)
        obs, info = rs.obs, rs.info
        valid = info.alive
        obs_in, priv, mem_new, out = policy_forward(st, obs, info, st.memory, k_pol, deterministic)
        env_state, nobs, ninfo = jax.vmap(env.step)(
            jax.random.split(k_env, W), rs.env_state, out.action
        )
        terminated = ninfo.terminated & valid
        truncated = ninfo.truncated & valid & ~terminated
        reward = compute_reward(cfg.reward, ninfo, valid, info.energy, cfg.ppo.gamma)
        can_boot = truncated & ~ninfo.born
        boot = jax.lax.cond(
            jnp.any(can_boot),
            lambda: _value_only(st.replace(memory=mem_new), nobs, ninfo, mem_new, k_boot),
            lambda: jnp.zeros_like(out.value),
        )
        boot = jnp.where(can_boot, boot, 0.0)
        done = _episode_done(env, env_state, ninfo)
        fresh = reset_envs(env, k_reset, W)
        new_rs = _where_world(done, fresh, RunnerState(env_state, nobs, ninfo))
        mem_next = jnp.where((terminated | new_rs.info.born)[..., None], 0.0, mem_new)
        tr = dict(
            obs=obs_in,
            action=out.action,
            log_prob=out.log_prob,
            value=out.value,
            reward=reward,
            valid=valid,
            terminated=terminated,
            truncated=truncated,
            reset=info.born,
            memory_in=st.memory,
            bootstrap_value=boot,
            privileged=priv,
            policy_id=st.policy_id,
        )
        stats = dict(
            alive=jnp.sum(valid, axis=-1),
            deaths=jnp.sum(terminated, axis=-1),
            births=jnp.sum(ninfo.born & ~done[:, None], axis=-1),
            food=jnp.sum(jnp.where(valid, ninfo.food_consumed, 0.0), axis=-1),
            reward=jnp.sum(reward, axis=-1),
            energy=jnp.sum(jnp.where(valid, info.energy, 0.0), axis=-1),
            lifetime_at_death=jnp.sum(jnp.where(terminated, info.age + 1, 0), axis=-1),
            episode_end=done,
            truncation_without_final_obs=jnp.sum(truncated & ninfo.born, axis=-1),
        )
        n_valid = jnp.sum(valid).astype(jnp.int32)
        st = st.replace(
            memory=mem_next,
            agent_id=new_rs.info.agent_id,
            env_steps=st.env_steps + W,
            agent_steps=st.agent_steps + n_valid,
        )
        return (st, new_rs), (tr, stats)

    keys = jax.random.split(key, cfg.ppo.rollout_len)
    (state, runner), (tr, stats) = jax.lax.scan(body, (state, runner), keys)
    k_last = jax.random.fold_in(key, 1)
    last_value = _value_only(state, runner.obs, runner.info, state.memory, k_last)
    traj = Trajectory(
        **tr,
        last_value=last_value,
        last_valid=runner.info.alive,
        last_reset=runner.info.born,
    )
    return state, runner, traj, stats


_policy_forward_jit = jax.jit(policy_forward, static_argnames=("deterministic",))
_value_only_jit = jax.jit(_value_only)


@jax.jit
def _outcome(state: TrainingState, rec: dict, nobs, ninfo, key):
    cfg = state.config
    valid = rec["valid"]
    terminated = ninfo.terminated & valid
    truncated = ninfo.truncated & valid & ~terminated
    reward = compute_reward(cfg.reward, ninfo, valid, rec["prev_energy"], cfg.ppo.gamma)
    can_boot = truncated & ~ninfo.born
    boot = jnp.where(can_boot, _value_only(state, nobs, ninfo, state.memory, key), 0.0)
    memory = jnp.where((terminated | ninfo.born)[..., None], 0.0, state.memory)
    return dict(reward=reward, terminated=terminated, truncated=truncated, bootstrap_value=boot), (
        state.replace(memory=memory, agent_id=ninfo.agent_id)
    )


class RolloutCollector:
    """Host-side accumulation of a recurrent trajectory for externally stepped worlds.

    One jitted call per tick for all worlds and slots. The orchestrator owns world
    resets; it must report ``born`` for agents of a freshly reset world (contract rule).
    """

    def __init__(self, config: TrainConfig):
        self.config = config
        self.records: list[dict] = []
        self._pending: dict | None = None
        self._last: tuple | None = None

    def act(self, state: TrainingState, obs: Observation, info: StepInfo, key: jax.Array):
        obs_in, priv, mem_new, out = _policy_forward_jit(state, obs, info, state.memory, key)
        self._pending = dict(
            obs=obs_in,
            action=out.action,
            log_prob=out.log_prob,
            value=out.value,
            valid=info.alive,
            reset=info.born,
            memory_in=state.memory,
            privileged=priv,
            policy_id=state.policy_id,
            prev_energy=info.energy,
        )
        return out.action, state.replace(memory=mem_new)

    def observe(self, state: TrainingState, next_obs: Observation, next_info: StepInfo, key):
        rec = self._pending
        outcome, new_state = _outcome(state, rec, next_obs, next_info, key)
        rec = {k: v for k, v in rec.items() if k != "prev_energy"}
        self.records.append({**rec, **outcome})
        self._last = (next_obs, next_info)
        self._pending = None
        return new_state

    def full(self) -> bool:
        return len(self.records) >= self.config.ppo.rollout_len

    def finish(self, state: TrainingState, key: jax.Array) -> Trajectory:
        nobs, ninfo = self._last
        last_value = _value_only_jit(state, nobs, ninfo, state.memory, key)
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *self.records)
        self.records = []
        return Trajectory(
            **stacked, last_value=last_value, last_valid=ninfo.alive, last_reset=ninfo.born
        )
