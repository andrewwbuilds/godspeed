"""Modular recurrent actor-critic (Flax linen).

One forward call processes one tick for a flat batch of agents [N, ...]:

    spatial grid  -> CNN ----------------\
    bio+inventory -> MLP -----------------\
    nearby agents -> masked set encoder ---+-> fusion MLP -> GRU (or Dense) -> core
    nearby objects-> masked set encoder --/                                    |
    signals       -> embeddings+sender MLP, masked pooling (gated) -/           |
                                                                               v
    action_type head -> (sampled type) -> embedding -> direction / parameter heads,
                                                       pointer head over entities (target_id)
    emitted_symbol head ; value head (decentralized, or centralized with privileged input)

All randomness comes from an explicit `key` argument; the module itself is pure.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from agents import distributions as D
from agents.config import CONDITIONAL_HEADS, NO_MESSAGE, AgentConfig
from contracts import AgentAction, Observation

NEG = D.MASKED_LOGIT


class PolicyOutput(NamedTuple):
    action: AgentAction
    log_prob: jax.Array
    entropy: jax.Array
    value: jax.Array
    head_log_probs: dict[str, jax.Array]
    head_entropy: dict[str, jax.Array]
    head_logits: dict[str, jax.Array]


def masked_pool(h: jax.Array, mask: jax.Array) -> jax.Array:
    """Permutation-invariant masked mean + max pooling plus a normalized count."""
    m = mask[..., None].astype(h.dtype)
    count = jnp.sum(m, axis=-2)
    mean = jnp.sum(h * m, axis=-2) / jnp.maximum(count, 1.0)
    mx = jnp.max(jnp.where(mask[..., None], h, NEG), axis=-2)
    mx = jnp.where(count > 0, mx, 0.0)
    return jnp.concatenate([mean, mx, count / mask.shape[-1]], axis=-1)


class MaskedSelfAttention(nn.Module):
    dim: int
    heads: int

    @nn.compact
    def __call__(self, x: jax.Array, mask: jax.Array) -> jax.Array:
        n, k, _ = x.shape
        dh = self.dim // self.heads
        q = nn.Dense(self.dim, name="q")(x).reshape(n, k, self.heads, dh)
        kk = nn.Dense(self.dim, name="k")(x).reshape(n, k, self.heads, dh)
        v = nn.Dense(self.dim, name="v")(x).reshape(n, k, self.heads, dh)
        scores = jnp.einsum("nqhd,nkhd->nhqk", q, kk) / jnp.sqrt(dh).astype(x.dtype)
        scores = jnp.where(mask[:, None, None, :], scores, NEG)
        attn = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum("nhqk,nkhd->nqhd", attn, v).reshape(n, k, self.dim)
        return nn.Dense(self.dim, name="o")(out)


class SetEncoder(nn.Module):
    """Masked permutation-invariant encoder (DeepSets or one self-attention block).

    Returns (pooled [N, dim], per-item embeddings [N, K, dim]); per-item outputs are
    permutation-equivariant and zero on masked items.
    """

    dim: int
    heads: int
    kind: str

    @nn.compact
    def __call__(self, x: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
        mask = mask.astype(bool)
        h = nn.relu(nn.Dense(self.dim, name="embed")(x))
        if self.kind == "attention":
            h = nn.LayerNorm(name="ln1")(
                h + MaskedSelfAttention(self.dim, self.heads, name="attn")(h, mask)
            )
            ff = nn.Dense(self.dim, name="ff2")(nn.relu(nn.Dense(self.dim, name="ff1")(h)))
            h = nn.LayerNorm(name="ln2")(h + ff)
        elif self.kind == "deepsets":
            h = nn.relu(nn.Dense(self.dim, name="phi")(h))
        else:
            raise ValueError(f"unknown entity encoder {self.kind!r}")
        h = h * mask[..., None].astype(h.dtype)
        pooled = nn.relu(nn.Dense(self.dim, name="rho")(masked_pool(h, mask)))
        return pooled, h


class CommEncoder(nn.Module):
    """Learned embeddings over the 17 tokens (16 symbols + NO_MESSAGE) plus permitted
    sender features; NO_MESSAGE entries are masked out of the pooling."""

    embed_dim: int
    dim: int
    num_tokens: int

    @nn.compact
    def __call__(self, symbols: jax.Array, features: jax.Array) -> jax.Array:
        symbols = symbols.astype(jnp.int32)
        mask = symbols != NO_MESSAGE
        e = nn.Embed(self.num_tokens, self.embed_dim, name="symbol_embed")(symbols)
        h = nn.relu(nn.Dense(self.dim, name="msg")(jnp.concatenate([e, features], axis=-1)))
        h = h * mask[..., None].astype(h.dtype)
        return nn.relu(nn.Dense(self.dim, name="pool")(masked_pool(h, mask)))


class SpatialEncoder(nn.Module):
    channels: tuple[int, ...]
    strides: tuple[int, ...]
    dim: int

    @nn.compact
    def __call__(self, grid: jax.Array) -> jax.Array:
        h = grid
        for i, (c, s) in enumerate(zip(self.channels, self.strides, strict=True)):
            h = nn.relu(nn.Conv(c, (3, 3), strides=(s, s), padding="SAME", name=f"conv{i}")(h))
        h = h.reshape(h.shape[0], -1)
        return nn.relu(nn.Dense(self.dim, name="proj")(h))


class ActorCritic(nn.Module):
    cfg: AgentConfig

    @nn.compact
    def __call__(
        self,
        obs: Observation,
        memory: jax.Array,
        reset: jax.Array,
        key: jax.Array | None = None,
        action: AgentAction | None = None,
        comm_gate: jax.Array | float = 1.0,
        privileged: jax.Array | None = None,
        deterministic: bool = False,
    ) -> tuple[jax.Array, PolicyOutput]:
        cfg = self.cfg
        spatial = SpatialEncoder(
            cfg.conv_channels, cfg.conv_strides, cfg.spatial_dim, name="spatial"
        )(obs.spatial_grid.astype(jnp.float32))
        bio_in = jnp.concatenate([obs.biological_state, obs.inventory], axis=-1).astype(jnp.float32)
        bio = nn.relu(nn.Dense(cfg.bio_dim_hidden, name="bio1")(bio_in))
        bio = nn.relu(nn.Dense(cfg.bio_dim_hidden, name="bio2")(bio))
        agents_pooled, agent_items = SetEncoder(
            cfg.entity_dim, cfg.entity_heads, cfg.entity_encoder, name="agents"
        )(obs.nearby_agents.astype(jnp.float32), obs.nearby_agents_mask)
        objects_pooled, object_items = SetEncoder(
            cfg.entity_dim, cfg.entity_heads, cfg.entity_encoder, name="objects"
        )(obs.nearby_objects.astype(jnp.float32), obs.nearby_objects_mask)
        comm = CommEncoder(cfg.comm_embed_dim, cfg.comm_dim, cfg.num_symbol_tokens, name="comm")(
            obs.received_signals, obs.received_signal_features.astype(jnp.float32)
        )
        comm = comm * jnp.asarray(comm_gate, jnp.float32)

        x = jnp.concatenate([spatial, bio, agents_pooled, objects_pooled, comm], axis=-1)
        x = nn.relu(nn.Dense(cfg.fusion_dim, name="fusion")(x))

        if cfg.recurrent:
            memory = jnp.where(reset[:, None], jnp.zeros_like(memory), memory)
            memory, core = nn.GRUCell(cfg.hidden_size, name="gru")(memory, x)
        else:
            core = nn.relu(nn.Dense(cfg.hidden_size, name="core")(x))
            memory = jnp.zeros_like(memory)

        a = nn.relu(nn.Dense(cfg.head_dim, name="actor_torso")(core))
        masks = obs.action_mask
        type_mask = masks.action_type

        def row(name: str, atype: jax.Array) -> jax.Array:
            m = getattr(masks, name)
            return D.select_row(m, atype) if m.ndim == type_mask.ndim + 1 else m

        keys = jax.random.split(key, 5) if key is not None else [None] * 5
        logits: dict[str, jax.Array] = {}
        head_masks: dict[str, jax.Array] = {}
        chosen: dict[str, jax.Array] = {}

        def pick(i: int, name: str, lg: jax.Array, m: jax.Array) -> jax.Array:
            logits[name], head_masks[name] = lg, m
            if action is not None:
                chosen[name] = getattr(action, name).astype(jnp.int32)
            elif deterministic or keys[i] is None:
                chosen[name] = D.mode(lg, m)
            else:
                chosen[name] = D.sample(keys[i], lg, m)
            return chosen[name]

        atype = pick(
            0, "action_type", nn.Dense(cfg.num_action_types, name="action_type")(a), type_mask
        )
        type_emb = nn.Embed(cfg.num_action_types, cfg.action_embed_dim, name="type_embed")(atype)
        c = nn.relu(
            nn.Dense(cfg.head_dim, name="cond_torso")(jnp.concatenate([a, type_emb], axis=-1))
        )

        q = nn.Dense(cfg.entity_dim, name="target_query")(c)
        k_agents = nn.Dense(cfg.entity_dim, name="target_key_agents")(agent_items)
        k_objects = nn.Dense(cfg.entity_dim, name="target_key_objects")(object_items)
        scale = 1.0 / jnp.sqrt(jnp.float32(cfg.entity_dim))
        target_logits = jnp.concatenate(
            [
                jnp.einsum("nd,nkd->nk", q, k_agents) * scale,
                jnp.einsum("nd,nkd->nk", q, k_objects) * scale,
                nn.Dense(1, name="no_target")(c),
            ],
            axis=-1,
        )
        cond_logits = {
            "target_id": target_logits,
            "direction": nn.Dense(cfg.num_directions, name="direction")(c),
            "parameter": nn.Dense(cfg.num_parameters, name="parameter")(c),
        }
        for i, name in enumerate(CONDITIONAL_HEADS, start=1):
            pick(i, name, cond_logits[name], row(name, atype))
        pick(
            4,
            "emitted_symbol",
            nn.Dense(cfg.num_symbol_tokens, name="emitted_symbol")(a),
            masks.emitted_symbol,
        )

        head_lp = {n: D.log_prob(logits[n], head_masks[n], chosen[n]) for n in logits}
        head_ent = {n: D.entropy(logits[n], head_masks[n]) for n in logits}
        log_prob = sum(head_lp.values())
        ent = sum(head_ent.values())

        if cfg.critic == "centralized":
            if privileged is None:
                raise ValueError("centralized critic needs the privileged input")
            p = nn.relu(
                nn.Dense(cfg.head_dim, name="critic_privileged")(privileged.astype(jnp.float32))
            )
            v_in = jnp.concatenate([core, p], axis=-1)
        else:
            v_in = core
        v = nn.relu(nn.Dense(cfg.head_dim, name="critic_torso")(v_in))
        value = nn.Dense(1, name="value")(v)[..., 0]
        return memory, PolicyOutput(
            AgentAction(**chosen), log_prob, ent, value, head_lp, head_ent, logits
        )


def zeros_memory(cfg: AgentConfig, batch_shape: tuple[int, ...]) -> jax.Array:
    return jnp.zeros((*batch_shape, cfg.hidden_size), jnp.float32)


def param_count(params: Any) -> int:
    return int(sum(x.size for x in jax.tree.leaves(params)))
