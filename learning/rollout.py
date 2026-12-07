"""Vectorized recurrent rollouts over [W worlds, A slots] (PureJaxRL style).

Environment protocol (the mocks/ API, batched over worlds):

    env.reset_batch(key, W) -> (env_state, Observation[W, A], StepInfo[W, A])
    env.step_autoreset_batch(env_state, AgentAction[W, A], key)
        -> (env_state, obs, info, final_obs)

``step_autoreset_batch`` resets a world that hit its time limit (or went extinct) and returns
the pre-reset ``final_obs``; per the contract, occupant fields of ``info`` then describe the new
world (``born`` true) and transition fields the finished one. The rollout bootstraps
``truncated`` slots from V(final_obs) with the agent's own carried memory, and never uses the
post-reset observation for the previous occupant.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from contracts import SILENT, Observation, StepInfo
from learning.comm import apply_channel, apply_comm_ablation, comm_gate
from learning.config import TrainConfig
from learning.genealogy import advance_roots, empty_roots, kin_of_slots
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
    return RunnerState(*env.reset_batch(key, num_worlds))


def policy_forward(state: TrainingState, obs, info, memory, key, deterministic=False):
    cfg = state.config
    k_comm, k_act = jax.random.split(key)
    obs_in = apply_channel(obs, cfg.ppo.comm_mode, k_comm)
    obs_in = apply_comm_ablation(obs_in, cfg.ppo.comm_ablation, k_comm)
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
        comm_gate=comm_gate(cfg.ppo.comm_ablation, cfg.ppo.comm_mode),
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
    """Scan ``rollout_len`` ticks. Returns (state, runner, Trajectory, per-tick stats [T, W])."""
    cfg: TrainConfig = state.config
    kin_capacity = cfg.reward.kin_capacity if cfg.reward.structure == "kin" else 0

    def body(carry, k):
        st, rs, roots = carry
        k_pol, k_env, k_boot = jax.random.split(k, 3)
        obs, info = rs.obs, rs.info
        valid = info.alive
        obs_in, priv, mem_new, out = policy_forward(st, obs, info, st.memory, k_pol, deterministic)
        env_state, nobs, ninfo, final_obs = env.step_autoreset_batch(
            rs.env_state, out.action, k_env
        )
        terminated = ninfo.terminated & valid
        truncated = ninfo.truncated & valid & ~terminated
        episode_end = env_state.tick < rs.env_state.tick
        kin = None
        if kin_capacity:
            # KIN REWARD (INDUCTIVE BIAS): the mock state's parent_id is the only lineage source.
            parent_id = getattr(env_state, "parent_id", None)
            if parent_id is None:
                raise ValueError("reward structure 'kin' needs an environment exposing parent_id")
            roots = advance_roots(roots, parent_id, ninfo.agent_id, episode_end)
            kin = kin_of_slots(roots, ninfo.agent_id)
        reward = compute_reward(cfg.reward, ninfo, valid, info.energy, cfg.ppo.gamma, kin=kin)
        no_reset = ninfo.replace(born=jnp.zeros_like(ninfo.born), alive=valid & ~terminated)
        boot = jax.lax.cond(
            jnp.any(truncated),
            lambda: _value_only(st, final_obs, no_reset, mem_new, k_boot),
            lambda: jnp.zeros_like(out.value),
        )
        boot = jnp.where(truncated, boot, 0.0)
        mem_next = jnp.where((terminated | ninfo.born)[..., None], 0.0, mem_new)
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
            births=jnp.sum(ninfo.born & ~episode_end[:, None], axis=-1),
            food=jnp.sum(jnp.where(valid, ninfo.food_consumed, 0.0), axis=-1),
            reward=jnp.sum(reward, axis=-1),
            energy=jnp.sum(jnp.where(valid, info.energy, 0.0), axis=-1),
            lifetime_at_death=jnp.sum(jnp.where(terminated, info.age + 1, 0), axis=-1),
            episode_end=episode_end,
            emissions=jnp.sum(
                jnp.where(valid, out.action.emitted_symbol != SILENT, False), axis=-1
            ),
        )
        st = st.replace(
            memory=mem_next,
            agent_id=ninfo.agent_id,
            env_steps=st.env_steps + valid.shape[0],
            agent_steps=st.agent_steps + jnp.sum(valid).astype(jnp.int32),
        )
        return (st, RunnerState(env_state, nobs, ninfo), roots), (tr, stats)

    roots = empty_roots(runner.info.alive.shape[0], kin_capacity) if kin_capacity else None
    keys = jax.random.split(key, cfg.ppo.rollout_len)
    (state, runner, _roots), (tr, stats) = jax.lax.scan(body, (state, runner, roots), keys)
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
def _outcome(state: TrainingState, rec: dict, final_obs, ninfo, key):
    cfg = state.config
    if cfg.reward.structure != "independent":
        raise ValueError(
            "reward structure 'team'/'kin' is only wired into collect_rollout; the host-side "
            "RolloutCollector needs the lineage roots threaded through observe()"
        )
    valid = rec["valid"]
    terminated = ninfo.terminated & valid
    truncated = ninfo.truncated & valid & ~terminated
    reward = compute_reward(cfg.reward, ninfo, valid, rec["prev_energy"], cfg.ppo.gamma)
    no_reset = ninfo.replace(born=jnp.zeros_like(ninfo.born), alive=valid & ~terminated)
    boot = jnp.where(truncated, _value_only(state, final_obs, no_reset, state.memory, key), 0.0)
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

    def observe(
        self,
        state: TrainingState,
        next_obs: Observation,
        next_info: StepInfo,
        key: jax.Array,
        final_obs: Observation | None = None,
    ):
        """``final_obs``: the pre-reset observation when the world was auto-reset this tick
        (bootstrap target for truncated slots); defaults to ``next_obs``."""
        rec = self._pending
        final = next_obs if final_obs is None else final_obs
        outcome, new_state = _outcome(state, rec, final, next_info, key)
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
