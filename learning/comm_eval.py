"""Frozen-policy evaluation episodes that record the communication channel (Experiment 2).

One call runs one evaluation episode (no auto-reset) and returns per-tick arrays plus the
sufficient statistics for one-step causal influence of communication (CIC, Lowe et al. 2019):

* every tick records what each slot *received* (post-intervention), what each slot *emitted*
  and its emitted-symbol distribution, the action taken, and the environment's privileged
  patch centre and role flags (used only to label rows, never fed to a policy);
* with ``do_cic`` the listener's action distribution is recomputed for every incoming message
  value (0..15 and NO_MESSAGE) at up to :data:`CIC_SLOTS` delivered slots, and the marginal
  weighted action/message counts are accumulated per episode and per coarse receiver cell.

CIC itself is computed offline from those counts (``learning.comm_analysis``) so the null and
its calibration live in one place. Evaluation uses sampled actions (the primary protocol of
``docs/analytics/exp1_analysis_plan.md``); the same keys reproduce the same episode exactly.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from agents import distributions as D
from agents.config import NO_MESSAGE
from contracts import NUM_SYMBOLS, SILENT
from learning.comm import apply_channel, comm_gate
from learning.interventions import ChannelIntervention, DelayBuffer, apply_intervention
from learning.policy import apply_policies

CIC_SLOTS = 2
CONTEXTS = 9  # 3 x 3 coarse cells


@dataclasses.dataclass(frozen=True)
class EpisodeProtocol:
    episodes: int = 32
    horizon: int = 128

    def __post_init__(self) -> None:
        if self.episodes < 2:
            raise ValueError("the amended null (N1) needs at least two episodes")


def _type_probs(logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.exp(D.masked_log_softmax(logits, mask))


def _cic_variants(obs, n_variants: int):
    """Observations with the j-th delivered slot replaced by symbol m, for j < CIC_SLOTS."""
    j_of = jnp.repeat(jnp.arange(CIC_SLOTS), NUM_SYMBOLS + 1)
    m_of = jnp.tile(jnp.arange(NUM_SYMBOLS + 1), CIC_SLOTS)
    base = jax.tree.map(lambda x: jnp.broadcast_to(x, (n_variants, *x.shape)), obs)
    slots = jnp.arange(obs.received_signals.shape[0])
    rows = jnp.arange(n_variants)[:, None]
    sig = base.received_signals.at[rows, slots[None, :], j_of[:, None]].set(m_of[:, None])
    return base.replace(received_signals=sig)


def make_episode_fn(env, cfg, horizon: int, intervention: ChannelIntervention,
                    do_cic: bool = False):
    """Build ``run(env_key, policy_key, params, marginal) -> dict`` (jitted)."""
    A = env.cfg.num_slots
    H, W = env.cfg.height, env.cfg.width
    mode = cfg.ppo.comm_mode
    n_variants = CIC_SLOTS * (NUM_SYMBOLS + 1)
    num_types = cfg.agent.num_action_types
    hidden = cfg.agent.hidden_size
    delay = intervention.delay if intervention.kind == "delay" else 0

    @jax.jit
    def run(env_key, policy_key, params, table):
        state, obs, info = env.reset(env_key)
        mem = jnp.zeros((A, hidden), jnp.float32)
        buf = DelayBuffer.zeros(delay, obs)
        counts0 = jnp.zeros((NUM_SYMBOLS + 1, num_types), jnp.float32)
        ctx0 = jnp.zeros((CONTEXTS, NUM_SYMBOLS + 1, num_types), jnp.float32)

        def body(carry, tick):
            state, obs, info, mem, buf, counts, ctx_counts, n_states, ctx_n = carry
            k_chan, k_act, k_env = jax.random.split(jax.random.fold_in(policy_key, tick), 3)
            obs = apply_channel(obs, mode, k_chan)
            if intervention.kind == "substitution":
                sig = obs.received_signals
                mapped = table[jnp.clip(sig, 0, NUM_SYMBOLS)]
                obs_in = obs.replace(
                    received_signals=jnp.where(sig == NO_MESSAGE, NO_MESSAGE, mapped)
                )
            else:
                obs_in, buf = apply_intervention(obs, intervention, k_chan, tick, buf)

            policy_id = jnp.zeros((A,), jnp.int32)
            mem2, out = apply_policies(
                cfg.agent, "shared", params, obs_in, mem, info.born, policy_id, k_act,
                comm_gate=comm_gate(cfg.ppo.comm_ablation, cfg.ppo.comm_mode),
                deterministic=False,
            )
            emit_probs = _type_probs(
                out.head_logits["emitted_symbol"], obs_in.action_mask.emitted_symbol
            )

            if do_cic:
                variants = _cic_variants(obs_in, n_variants)
                vmem = jnp.broadcast_to(mem, (n_variants, *mem.shape))
                vborn = jnp.broadcast_to(info.born, (n_variants, A))
                _, vout = apply_policies(
                    cfg.agent, "shared", params, variants, vmem, vborn,
                    jnp.zeros((n_variants, A), jnp.int32), None,
                    comm_gate=comm_gate(cfg.ppo.comm_ablation, cfg.ppo.comm_mode),
                    deterministic=True,
                )
                probs = _type_probs(vout.head_logits["action_type"], obs.action_mask.action_type)
                probs = probs.reshape(CIC_SLOTS, NUM_SYMBOLS + 1, A, num_types)
                recv = obs_in.received_signals[:, :CIC_SLOTS]
                has = info.alive[:, None] & (recv != NO_MESSAGE)  # [A, J]
                # Unweighted sum of p(a | m_j) over (state, delivered slot) pairs; the message
                # marginal enters at analysis time so the null can swap episodes' marginals.
                w = jnp.swapaxes(has, 0, 1).astype(jnp.float32)  # [J, A]
                contrib = jnp.einsum("ja,jmae->ame", w, probs)
                keep = has.any(-1)
                counts = counts + jnp.where(keep[:, None, None], contrib, 0.0).sum(axis=0)
                n_states = n_states + jnp.sum(has)
                pos = state.pos
                ctx = (pos[:, 0] * 3 // H) * 3 + (pos[:, 1] * 3 // W)
                onehot = jax.nn.one_hot(ctx, CONTEXTS).astype(jnp.float32)
                ctx_counts = ctx_counts + jnp.einsum("ac,ame->cme", onehot, contrib)
                ctx_n = ctx_n + onehot.T @ has.sum(axis=1).astype(jnp.float32)

            action = out.action
            if intervention.kind == "fresh_speaker":
                # MISMATCH TEST (Experiment 2c): the listener keeps its policy, the speaker it
                # hears is untrained — every would-be emission becomes a uniform draw.
                speaking = action.emitted_symbol != SILENT
                draw = jax.random.randint(k_chan, action.emitted_symbol.shape, 0, NUM_SYMBOLS,
                                          dtype=jnp.int32)
                action = action.replace(emitted_symbol=jnp.where(speaking, draw, SILENT))
            next_state, next_obs, next_info = env.step(state, action, k_env)
            dpos = next_state.pos - next_state.patch_center[None, :]
            rec = dict(
                alive=info.alive,
                seer=state.seer,
                pos=state.pos,
                patch=state.patch_center,
                action_type=out.action.action_type,
                direction=out.action.direction,
                emitted=action.emitted_symbol,
                emit_probs=emit_probs,
                received=obs_in.received_signals,
                food=next_info.food_consumed,
                terminated=next_info.terminated,
                energy=next_info.energy,
                dist=jnp.max(jnp.abs(dpos), axis=-1),
            )
            carry = (
                next_state, next_obs, next_info, mem2, buf, counts, ctx_counts, n_states, ctx_n
            )
            return carry, rec

        carry = (
            state, obs, info, mem, buf, counts0, ctx0, jnp.zeros(()), jnp.zeros((CONTEXTS,))
        )
        out, rec = jax.lax.scan(body, carry, jnp.arange(horizon))
        counts, ctx_counts, n_states, ctx_n = out[5], out[6], out[7], out[8]
        rec = dict(rec)
        rec.update(counts=counts, ctx_counts=ctx_counts, n_states=n_states, ctx_n=ctx_n)
        return rec

    return run


def episode_record(rec: dict) -> dict:
    """Materialise a jitted episode result as numpy."""
    return jax.tree.map(np.asarray, rec)


def summarize_episode(rec: dict, episode_index: int) -> dict:
    """One row of the per-episode table: listener performance and channel activity."""
    alive = rec["alive"]
    food = rec["food"]
    seer = rec["seer"][0]  # roles are fixed for the episode
    listener = ~seer
    n_list = max(int(listener.sum()), 1)
    alive_list = alive & listener[None, :]
    food_list = float((food * alive_list).sum() / (n_list * alive.shape[0]))
    lifetime = alive_list.sum(axis=0).astype(float)  # per-slot ticks alive
    emitted = rec["emitted"]
    delivered = rec["received"] != NO_MESSAGE
    return dict(
        episode_index=episode_index,
        food_listener_per_tick=food_list,
        food_all=float((food * alive).sum(axis=1).mean()),
        lifetime_listener_mean=float(lifetime.sum() / n_list),
        listener_deaths=int((rec["terminated"] & listener[None, :]).sum()),
        emissions_total=int((emitted != SILENT).sum()),
        emissions_speaker=int(((emitted != SILENT) & seer[None, :]).sum()),
        emissions_listener=int(((emitted != SILENT) & listener[None, :]).sum()),
        n_listeners=n_list,
        messages_delivered=int(delivered.sum()),
        mean_dist_listener_end=float(
            (rec["dist"][-1] * listener).sum() / max(int(listener.sum()), 1)
        ),
        n_states=float(rec["n_states"]),
    )


__all__ = ["CIC_SLOTS", "CONTEXTS", "EpisodeProtocol", "episode_record", "make_episode_fn",
           "summarize_episode"]
