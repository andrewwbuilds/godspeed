"""Evaluation episodes and the Experiment-1 export tables.

Implements the learning-engine side of docs/analytics/exp1_analysis_plan.md §2(b): one row per
**agent-episode** (never per-episode means), with censoring, birth tick, horizon, the energy
ledger split into gains and spend, and the cost-model inputs (moves, emissions, attacks,
damage received).

An agent-episode is one occupant of one slot for as long as it lives inside one evaluation
episode. A slot reused inside an episode closes the previous occupant's row and opens a new
one (at most ``MAX_SEGMENTS`` per slot per episode; the export raises if that is exceeded
rather than dropping rows).

``damage_received`` is 0 for environments that fold damage into ``energy_delta`` (the mock's
``food_collection``); the analytics ledger then reports the residual as unexplained rather than
closing, which is the behaviour exp1_analysis_plan.md §5 asks for.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from contracts import SCHEMA_VERSION, SILENT

MAX_SEGMENTS = 4
DATA_LABEL = "REAL"

ACCUM_FIELDS = (
    "lifetime_ticks",
    "energy_gained",
    "energy_spent",
    "food_consumed",
    "n_moves",
    "n_emissions",
    "n_attacks",
    "damage_received",
    "offspring",
    "deaths",
)

EVAL_EPISODE_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "eval_distribution": "string",
    "episode_index": "int32",
    "agent_slot": "int32",
    "env_seed": "int64",
    "horizon": "int32",
    "agent_id": "int64",
    "agent_episode_id": "string",
    "birth_tick": "int32",
    "lifetime_ticks": "int32",
    "censored": "bool",
    "start_energy": "float64",
    "end_energy": "float64",
    "energy_gained": "float64",
    "energy_spent": "float64",
    "food_consumed": "float64",
    "deaths": "int8",
    "offspring": "int8",
    "n_moves": "int32",
    "n_emissions": "int32",
    "n_attacks": "int32",
    "damage_received": "float64",
    "greedy_or_sampled": "string",
    "data_label": "string",
}

RUN_MANIFEST_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "seed": "int64",
    "config_hash": "string",
    "git_sha": "string",
    "env_seeds_train": "list<int64>",
    "env_seeds_heldout": "list<int64>",
    "agent_step_budget": "int64",
    "wall_time_s": "float64",
    "hardware": "string",
    "mock_or_real": "string",
    "status": "string",
    "exclusion_reason": "string",
    "data_label": "string",
}


@dataclasses.dataclass(frozen=True)
class EvalProtocol:
    """Frozen-policy evaluation protocol (plan §1): E episodes of one horizon per run."""

    episodes: int = 32
    horizon: int = 256
    mode: Literal["sampled", "greedy"] = "sampled"

    def __post_init__(self) -> None:
        if self.mode not in ("sampled", "greedy"):
            raise ValueError(f"mode must be sampled or greedy, got {self.mode!r}")


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def git_sha(repo: str = ".") -> str:
    try:
        out = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _run_episode_jax(env, policy_fn, key: jax.Array, horizon: int, hidden: int):
    """One evaluation episode (no auto-reset); jax arrays, safe to jit.

    ``policy_fn(key, obs, info, env_state, memory) -> (action, memory)``, batched over one
    world's slots.
    """
    A = env.cfg.num_slots
    seg_axis = jnp.arange(MAX_SEGMENTS)
    fields = (*ACCUM_FIELDS, "start_energy", "end_energy")

    def body(carry, k):
        state, obs, info, mem, acc, seg = carry
        t = seg["tick"]
        trace = seg["trace"]
        k_act, k_env = jax.random.split(k)
        action, mem = policy_fn(k_act, obs, info, state, mem)
        nstate, nobs, ninfo = env.step(state, action, k_env)
        valid = info.alive
        delta = jnp.where(valid, ninfo.energy_delta, 0.0)
        mine = lambda x: jnp.where(valid, x, 0.0)  # noqa: E731
        own = jnp.sum(
            (ninfo.born[None, :] & (nstate.parent_id[None, :] == info.agent_id[:, None])).astype(
                jnp.float32
            ),
            axis=-1,
        )
        live = {
            "lifetime_ticks": acc["lifetime_ticks"] + mine(1.0),
            "energy_gained": acc["energy_gained"] + mine(jnp.maximum(delta, 0.0)),
            "energy_spent": acc["energy_spent"] + mine(jnp.maximum(-delta, 0.0)),
            "food_consumed": acc["food_consumed"] + mine(ninfo.food_consumed),
            "n_moves": acc["n_moves"] + mine((action.action_type == 1).astype(jnp.float32)),
            "n_emissions": acc["n_emissions"]
            + mine((action.emitted_symbol != SILENT).astype(jnp.float32)),
            "n_attacks": acc["n_attacks"] + mine((action.action_type == 6).astype(jnp.float32)),
            "damage_received": acc["damage_received"],
            "offspring": acc["offspring"] + mine(own),
            "deaths": acc["deaths"] + mine(ninfo.terminated.astype(jnp.float32)),
            "start_energy": jnp.where(
                acc["start_energy"] >= 0.0,
                acc["start_energy"],
                jnp.where(valid, info.energy, -1.0),
            ),
            "end_energy": jnp.where(valid, info.energy + delta, acc["end_energy"]),
        }
        # A segment closes when its agent leaves the slot. Truncation is not a close: an agent
        # alive at the horizon is finalized (and censored) after the scan, exactly once.
        done = valid & (ninfo.terminated | ninfo.born | ~ninfo.alive)
        censored = done & ~ninfo.terminated
        hit = done[:, None] & (seg["count"][:, None] == seg_axis[None, :])

        def close(buf, value):
            return jnp.where(hit, value[:, None], buf)

        rows = {k: close(seg["rows"][k], live[k]) for k in fields}
        ids = close(seg["ids"], info.agent_id.astype(jnp.float32)).astype(jnp.int32)
        cens = close(seg["censored"].astype(jnp.float32), censored.astype(jnp.float32)) > 0.5
        birth = close(seg["birth_tick"], seg["seg_birth"])
        seg = {
            "rows": rows,
            "ids": ids,
            "censored": cens,
            "birth_tick": birth,
            "count": seg["count"] + done.astype(jnp.int32),
            "seg_birth": jnp.where(done, t + 1, seg["seg_birth"]),
            "tick": t + 1,
            "trace": {
                "action_type": trace["action_type"]
                .at[t]
                .set(jnp.where(valid, action.action_type, -1)),
                "inventory": trace["inventory"]
                .at[t]
                .set(jnp.where(valid, jnp.sum(obs.inventory, axis=-1), -1.0)),
                "segment": trace["segment"].at[t].set(jnp.where(valid, seg["count"], -1)),
            },
        }
        reset = {k: jnp.where(done, 0.0, live[k]) for k in fields}
        reset["start_energy"] = jnp.where(done, -1.0, live["start_energy"])
        carry = (nstate, nobs, ninfo, mem, reset, seg)
        return carry, None

    k_reset, k_loop = jax.random.split(key)
    state, obs, info = env.reset(k_reset)
    zero_acc = {k: jnp.zeros(A, jnp.float32) for k in fields}
    zero_acc["start_energy"] = jnp.full(A, -1.0, jnp.float32)
    seg0 = {
        "rows": {k: jnp.zeros((A, MAX_SEGMENTS), jnp.float32) for k in fields},
        "ids": jnp.zeros((A, MAX_SEGMENTS), jnp.int32),
        "censored": jnp.zeros((A, MAX_SEGMENTS), bool),
        "birth_tick": jnp.zeros((A, MAX_SEGMENTS), jnp.int32),
        "count": jnp.zeros(A, jnp.int32),
        "seg_birth": jnp.zeros(A, jnp.int32),
        "tick": jnp.zeros((), jnp.int32),
        "trace": {
            "action_type": jnp.full((horizon, A), -1, jnp.int32),
            "inventory": jnp.full((horizon, A), -1.0, jnp.float32),
            "segment": jnp.full((horizon, A), -1, jnp.int32),
        },
    }
    mem = jnp.zeros((A, hidden), jnp.float32)
    (_, _, info_T, _, acc, seg) = jax.lax.scan(
        body, (state, obs, info, mem, zero_acc, seg0), jax.random.split(k_loop, horizon)
    )[0]

    # an occupant still alive when the episode ends is censored at the horizon
    still = info_T.alive
    hit = still[:, None] & (seg["count"][:, None] == seg_axis[None, :])
    rows = {k: jnp.where(hit, acc[k][:, None], seg["rows"][k]) for k in fields}
    ids = jnp.where(hit, info_T.agent_id[:, None], seg["ids"])
    cens = jnp.where(hit, ~info_T.terminated[:, None], seg["censored"])
    birth = jnp.where(hit, seg["seg_birth"][:, None], seg["birth_tick"])
    return {
        "rows": rows,
        "ids": ids,
        "censored": cens,
        "birth_tick": birth,
        "count": seg["count"] + still.astype(jnp.int32),
        "slots": jnp.arange(A),
        "trace": seg["trace"],
    }


def run_episode(env, policy_fn, key: jax.Array, horizon: int, hidden: int) -> dict[str, dict]:
    """One evaluation episode, materialized as numpy."""
    return jax.tree.map(np.asarray, _run_episode_jax(env, policy_fn, key, horizon, hidden))


def agent_episode_rows(
    episode: dict,
    *,
    run_id: str,
    arm: str,
    eval_distribution: str,
    episode_index: int,
    env_seed: int,
    horizon: int,
    mode: str,
) -> list[dict]:
    """Flatten one ``run_episode`` result into eval_episode rows (plan §2b column set)."""
    if int(episode["count"].max()) > MAX_SEGMENTS:
        raise RuntimeError(
            f"slot exceeded {MAX_SEGMENTS} occupants in one episode; raise MAX_SEGMENTS"
        )
    out = []
    for slot in episode["slots"]:
        for s in range(int(episode["count"][slot])):
            row = {k: float(episode["rows"][k][slot, s]) for k in ACCUM_FIELDS}
            row.update(
                schema_version=SCHEMA_VERSION,
                run_id=run_id,
                arm=arm,
                eval_distribution=eval_distribution,
                episode_index=int(episode_index),
                agent_slot=int(slot),
                env_seed=int(env_seed),
                horizon=int(horizon),
                agent_id=int(episode["ids"][slot, s]),
                agent_episode_id=f"{run_id}-e{episode_index:03d}-a{slot:03d}-s{s}",
                birth_tick=int(episode["birth_tick"][slot, s]),
                lifetime_ticks=int(row["lifetime_ticks"]),
                censored=bool(episode["censored"][slot, s]),
                start_energy=float(episode["rows"]["start_energy"][slot, s]),
                end_energy=float(episode["rows"]["end_energy"][slot, s]),
                deaths=int(row["deaths"] > 0),
                offspring=int(row["offspring"]),
                n_moves=int(row["n_moves"]),
                n_emissions=int(row["n_emissions"]),
                n_attacks=int(row["n_attacks"]),
                greedy_or_sampled=mode,
                data_label=DATA_LABEL,
            )
            out.append(row)
    return out


def write_table(rows: list[dict], path: str, schema: dict, partition: dict | None = None) -> str:
    """Write rows to Hive-partitioned Parquet with the schema's columns and metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise ValueError(f"refusing to write an empty table to {path}")
    missing = set(schema) - set(rows[0])
    if missing:
        raise ValueError(f"rows missing columns {sorted(missing)}")
    cols = {k: [r[k] for r in rows] for k in schema}
    table = pa.table(
        {
            k: pa.array(v, type=_arrow_type(t))
            for k, (v, t) in ((k, (cols[k], schema[k])) for k in schema)
        }
    )
    meta = {
        "schema_version": SCHEMA_VERSION,
        "data_label": DATA_LABEL,
        "generator": "learning.eval_export.write_table",
    }
    if partition:
        meta.update({f"partition_{k}": str(v) for k, v in partition.items()})
    table = table.replace_schema_metadata({**meta, **(table.schema.metadata or {})})
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    pq.write_table(table, path)
    return path


def _arrow_type(t: str):
    import pyarrow as pa

    return {
        "string": pa.string(),
        "int8": pa.int8(),
        "int32": pa.int32(),
        "int64": pa.int64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
        "list<int64>": pa.list_(pa.int64()),
        "list<int32>": pa.list_(pa.int32()),
        "list<float64>": pa.list_(pa.float64()),
    }[t]


def partition_path(root: str, arm: str, run_id: str, table: str) -> str:
    """``experiments/exp1/runs/arm=<arm>/run_id=<run_id>/<table>.parquet`` (plan §2)."""
    return os.path.join(root, f"arm={arm}", f"run_id={run_id}", f"{table}.parquet")


def evaluate_run(
    env,
    policy_fn,
    run_id: str,
    arm: str,
    seed: int,
    protocols: dict[str, EvalProtocol],
    hidden: int,
    seeds: dict[str, list[int]],
) -> dict[str, list[dict]]:
    """Evaluate one run under each distribution; returns {distribution: eval_episode rows}."""
    jit_episode = jax.jit(
        lambda k, h: _run_episode_jax(env, policy_fn, k, h, hidden), static_argnums=1
    )
    out: dict[str, list[dict]] = {}
    for dist, proto in protocols.items():
        rows: list[dict] = []
        for ep, env_seed in enumerate(seeds[dist][: proto.episodes]):
            episode = jax.tree.map(
                np.asarray, jit_episode(jax.random.PRNGKey(env_seed), proto.horizon)
            )
            rows += agent_episode_rows(
                episode,
                run_id=run_id,
                arm=arm,
                eval_distribution=dist,
                episode_index=ep,
                env_seed=env_seed,
                horizon=proto.horizon,
                mode=proto.mode,
            )
        out[dist] = rows
    return out


__all__ = [
    "EVAL_EPISODE_SCHEMA",
    "MAX_SEGMENTS",
    "RUN_MANIFEST_SCHEMA",
    "EvalProtocol",
    "agent_episode_rows",
    "config_hash",
    "evaluate_run",
    "git_sha",
    "partition_path",
    "run_episode",
    "write_table",
]
