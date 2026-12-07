"""Experiment 2: emergent communication on M5 non-rival — arms, interventions, analysis.

Trains the six pre-registered channel arms (``learning.arms``) for n independent runs each,
evaluates them on held-out episodes with the frozen policy, applies the causal interventions
to the learned-recurrent arm, and writes every number to Parquet plus a markdown report.

    # train + evaluate arms (each process compiles the arm's trainer once)
    python -m experiments.exp2_comm run --arms learned_recurrent frozen_symbol_head \\
        --runs 10 --updates 400 --interventions
    # aggregate every arm's tables into the analysis
    python -m experiments.exp2_comm analyse

The experimental unit is the run. Evaluation is E = 32 held-out episodes (env seeds 5000+) of
128 ticks with sampled actions; the null for every communication statistic is the amended
episode-level permutation (N1, B = 1000). Emission is never rewarded: no reward term reads the
symbol head and the head gets no entropy bonus (``symbol_entropy_bonus=False``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import jax
import numpy as np

from contracts import NO_MESSAGE
from learning.arms import ARM_NAMES, get_arm, train_config
from learning.comm_analysis import (
    EpisodeStats,
    entropy,
    episode_permutation_mi,
    holm,
    mean_ci95,
    one_sample_t,
    pack,
    permutation_null,
    run_statistics,
    welch_t,
)
from learning.comm_eval import EpisodeProtocol, make_episode_fn, summarize_episode
from learning.config import CELLS, SCAFFOLD_LABEL, STRUCTURE_LABELS, STRUCTURES, RewardConfig
from learning.eval_export import (
    DATA_LABEL,
    RUN_MANIFEST_SCHEMA,
    config_hash,
    git_sha,
    write_table,
)
from learning.interventions import (
    ChannelIntervention,
    measure_substitution_table,
    oracle_direction,
)
from learning.train import make_train
from mocks.gridworld import MockGridWorld
from mocks.tasks import make_config

TASK = "information_sharing"
TRAIN_SEED_BASE = 7000
EVAL_SEED_BASE = 5000
INTERVENTIONS = (
    ChannelIntervention("removal"),
    ChannelIntervention("shuffle"),
    ChannelIntervention("substitution"),
    ChannelIntervention("delay", delay=1),
    ChannelIntervention("delay", delay=2),
    ChannelIntervention("delay", delay=4),
    ChannelIntervention("delay", delay=8),
)
#: Experiment 2c adds the mismatch test: the listener keeps its policy, the speaker it hears is
#: untrained. A candidate protocol that only exists because the listener ignores messages does
#: not degrade under it; a real one does.
INTERVENTIONS_MISMATCH = (*INTERVENTIONS, ChannelIntervention("fresh_speaker"))

STATISTICS = ("listening_mi", "cic", "cic_conditional", "task_mi")

#: Manifest schema with the Experiment-2b reward-structure column (the shared Experiment-1
#: schema in learning.eval_export is left untouched).
MANIFEST_SCHEMA = {
    **RUN_MANIFEST_SCHEMA, "reward_structure": "string", "cell": "string",
    "scaffold_updates": "int32",
}

EVAL_EPISODE_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "reward_structure": "string",
    "cell": "string",
    "intervention": "string",
    "delay": "int32",
    "episode_index": "int32",
    "env_seed": "int64",
    "food_listener_per_tick": "float64",
    "food_all": "float64",
    "lifetime_listener_mean": "float64",
    "listener_deaths": "int32",
    "emissions_total": "int64",
    "emissions_speaker": "int64",
    "emissions_listener": "int64",
    "messages_delivered": "int64",
    "mean_dist_listener_end": "float64",
    "n_states": "float64",
    "data_label": "string",
}

TICK_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "reward_structure": "string",
    "cell": "string",
    "episode_index": "int32",
    "tick": "int32",
    "slot": "int32",
    "alive": "bool",
    "is_speaker": "bool",
    "x": "int32",
    "y": "int32",
    "patch_x": "int32",
    "patch_y": "int32",
    "action_type": "int32",
    "direction": "int32",
    "emitted_symbol": "int32",
    "received_0": "int32",
    "received_1": "int32",
    "n_received": "int32",
    "dist_to_patch": "float64",
    "emit_probs": "list<float64>",
    "data_label": "string",
}

EPISODE_STATS_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "reward_structure": "string",
    "cell": "string",
    "episode_index": "int32",
    "listen_joint": "list<float64>",
    "n_listen": "int64",
    "listen_pm": "list<float64>",
    "task_joint": "list<float64>",
    "task_n": "int64",
    "task_pm": "list<float64>",
    "emitted_counts": "list<float64>",
    "cic_sums": "list<float64>",
    "cic_pairs": "float64",
    "p_m_cic": "list<float64>",
    "ctx_sums": "list<float64>",
    "ctx_pairs": "list<float64>",
    "data_label": "string",
}

COMM_STATS_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "reward_structure": "string",
    "cell": "string",
    "statistic": "string",
    "observed": "float64",
    "null_mean": "float64",
    "null_p95": "float64",
    "null_sd": "float64",
    "p": "float64",
    "b": "int32",
    "informative": "bool",
    "shuffle_subtracted": "float64",
    "ceiling": "float64",
    "data_label": "string",
}

TRAINING_CURVE_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "reward_structure": "string",
    "cell": "string",
    "update_step": "int64",
    "agent_steps": "int64",
    "metric": "string",
    "value": "float64",
    "data_label": "string",
}

SUMMARY_SCHEMA = {
    "schema_version": "string",
    "run_id": "string",
    "arm": "string",
    "reward_structure": "string",
    "cell": "string",
    "seed": "int64",
    "intervention": "string",
    "food_listener_per_tick": "float64",
    "food_ci_low": "float64",
    "food_ci_high": "float64",
    "lifetime_listener_mean": "float64",
    "lifetime_ci_low": "float64",
    "lifetime_ci_high": "float64",
    "emission_rate": "float64",
    "listening_mi": "float64",
    "cic": "float64",
    "cic_conditional": "float64",
    "task_mi": "float64",
    "speaker_entropy": "float64",
    "message_rate": "float64",
    "emit_rate": "float64",
    "routine_symbol_share": "float64",
    "routine_symbol": "int32",
    "n_symbols_used": "int32",
    "emit_entropy": "float64",
    "data_label": "string",
}

CONTRAST_SCHEMA = {
    "schema_version": "string",
    "hypothesis": "string",
    "reward_structure": "string",
    "contrast": "string",
    "diff": "float64",
    "t": "float64",
    "df": "float64",
    "p": "float64",
    "p_holm": "float64",
    "reject": "bool",
    "n_a": "int32",
    "n_b": "int32",
    "data_label": "string",
}


# ------------------------------------------------------------------ environment / eval fns
def make_env_for(arm: str, task: str = TASK) -> MockGridWorld:
    a = get_arm(arm)
    cfg = dataclasses.replace(
        make_config(task),
        comm_enabled=a.comm_mode != "silent",
        oracle_messages=a.oracle_messages,
    )
    return MockGridWorld(cfg)


def policy_key(seed: int, episode: int) -> jax.Array:
    return jax.random.fold_in(jax.random.key(seed + 70000), episode)


def build_eval_fns(env, cfg, protocol: EpisodeProtocol, specs=INTERVENTIONS):
    """Compile the intact recorder/CIC pair and one recorder per intervention, once per arm."""
    fns = {"none": (make_episode_fn(env, cfg, protocol.horizon, ChannelIntervention("none")),
                    make_episode_fn(env, cfg, protocol.horizon, ChannelIntervention("none"),
                                    do_cic=True))}
    for spec in specs:
        fns[spec.kind if spec.kind != "delay" else f"delay{spec.delay}"] = (
            make_episode_fn(env, cfg, protocol.horizon, spec),
            None,
        )
    return fns


def collect_episode_stats(rec: dict, episode: int) -> EpisodeStats:
    """Per-episode sufficient statistics from a recorded episode (numpy arrays)."""
    alive = rec["alive"]
    seer = rec["seer"][0]
    listener = ~seer
    received = rec["received"]
    action = rec["action_type"]
    T, A = alive.shape

    stats = EpisodeStats.empty()
    joint = np.zeros((17, 8))
    for t in range(T - 1):
        for slot in np.flatnonzero(listener & alive[t]):
            delivered = received[t, slot, :2]
            nz = np.flatnonzero(delivered != NO_MESSAGE)
            if nz.size == 0 or not alive[t + 1, slot]:
                continue
            msg = int(delivered[nz[0]])
            joint[msg, int(action[t + 1, slot])] += 1
    stats.listen_joint = joint
    stats.n_listen = int(joint.sum())
    stats.listen_pm = joint.sum(axis=1) / max(joint.sum(), 1)

    task = np.zeros((17, 9))
    latest = np.arange(17, dtype=np.int64)
    emit = rec["emitted"].astype(np.int64)
    patch = rec["patch"]
    for t in range(T):
        living = np.flatnonzero(alive[t])
        if living.size == 0:
            continue
        dirs = oracle_direction(rec["pos"][t, living], patch[t])
        np.add.at(task, (emit[t, living], dirs), 1)
    stats.task_joint = task
    stats.task_n = int(task.sum())
    stats.task_pm = task.sum(axis=1) / max(task.sum(), 1)
    stats.emitted_counts = np.bincount(
        emit[alive].ravel(), minlength=17
    ).astype(np.float64)
    _ = latest

    recv = received[:, :, :2]
    mask = alive[:, :, None] & np.ones((1, 1, 2), bool)
    pm = np.bincount(recv[mask].astype(np.int64), minlength=17).astype(np.float64)
    stats.p_m_cic = pm / max(pm.sum(), 1)
    return stats


def eval_run(env, cfg, params, protocol: EpisodeProtocol, seed: int, spec: ChannelIntervention,
             fns, table: np.ndarray) -> list[dict]:
    rec_fn, cic_fn = fns[spec.kind if spec.kind != "delay" else f"delay{spec.delay}"]
    out = []
    for e in range(protocol.episodes):
        env_key = jax.random.key(EVAL_SEED_BASE + e)
        k = policy_key(seed, e)
        rec = jax.tree.map(np.asarray, rec_fn(env_key, k, params, table))
        entry = {"record": rec, "episode": e}
        if cic_fn is not None:
            raw = cic_fn(env_key, k, params, table)
            entry["cic"] = jax.tree.map(
                np.asarray,
                {k2: raw[k2] for k2 in ("counts", "ctx_counts", "n_states", "ctx_n")},
            )
        out.append(entry)
    return out


def tick_rows(rec: dict, run_id: str, arm: str, episode: int,
              structure: str = "independent", cell: str = "none") -> list[dict]:
    T, A = rec["alive"].shape
    patch = rec["patch"]
    rows = []
    for t in range(T):
        for slot in range(A):
            rows.append(
                dict(
                    schema_version="0.1.0", run_id=run_id, arm=arm, reward_structure=structure,
                    cell=cell, episode_index=episode, tick=t, slot=slot,
                    alive=bool(rec["alive"][t, slot]),
                    is_speaker=bool(rec["seer"][t, slot]),
                    x=int(rec["pos"][t, slot, 0]), y=int(rec["pos"][t, slot, 1]),
                    patch_x=int(patch[t, 0]), patch_y=int(patch[t, 1]),
                    action_type=int(rec["action_type"][t, slot]),
                    direction=int(rec["direction"][t, slot]),
                    emitted_symbol=int(rec["emitted"][t, slot]),
                    received_0=int(rec["received"][t, slot, 0]),
                    received_1=int(rec["received"][t, slot, 1]),
                    n_received=int(np.sum(rec["received"][t, slot] != NO_MESSAGE)),
                    dist_to_patch=float(rec["dist"][t, slot]),
                    emit_probs=[float(x) for x in rec["emit_probs"][t, slot]],
                    data_label=DATA_LABEL,
                )
            )
    return rows


def _label(spec: ChannelIntervention) -> str:
    return spec.kind if spec.kind != "delay" else f"delay{spec.delay}"


def episode_rows(records, run_id, arm, spec, structure: str = "independent",
                 cell: str = "none") -> list[dict]:
    rows = []
    for entry in records:
        s = summarize_episode(entry["record"], entry["episode"])
        rows.append(
            dict(
                schema_version="0.1.0", run_id=run_id, arm=arm, reward_structure=structure,
                cell=cell, intervention=_label(spec),
                delay=int(spec.delay), episode_index=s["episode_index"],
                env_seed=EVAL_SEED_BASE + s["episode_index"],
                food_listener_per_tick=s["food_listener_per_tick"], food_all=s["food_all"],
                lifetime_listener_mean=s["lifetime_listener_mean"],
                listener_deaths=s["listener_deaths"], emissions_total=s["emissions_total"],
                emissions_speaker=s["emissions_speaker"],
                emissions_listener=s["emissions_listener"],
                messages_delivered=s["messages_delivered"],
                mean_dist_listener_end=s["mean_dist_listener_end"], n_states=s["n_states"],
                data_label=DATA_LABEL,
            )
        )
    return rows


def episode_stats_rows(stats: list[EpisodeStats], run_id: str, arm: str,
                       structure: str = "independent", cell: str = "none") -> list[dict]:
    rows = []
    for i, s in enumerate(stats):
        rows.append(
            dict(
                schema_version="0.1.0", run_id=run_id, arm=arm, reward_structure=structure,
                cell=cell, episode_index=i, n_listen=s.n_listen,
                listen_joint=[float(x) for x in s.listen_joint.ravel()],
                listen_pm=[float(x) for x in s.listen_pm],
                task_joint=[float(x) for x in s.task_joint.ravel()], task_n=s.task_n,
                task_pm=[float(x) for x in s.task_pm],
                emitted_counts=[float(x) for x in s.emitted_counts],
                cic_sums=[float(x) for x in s.cic_sums.ravel()], cic_pairs=float(s.cic_pairs),
                p_m_cic=[float(x) for x in s.p_m_cic],
                ctx_sums=[float(x) for x in s.cic_ctx_sums.ravel()],
                ctx_pairs=[float(x) for x in s.cic_ctx_pairs],
                data_label=DATA_LABEL,
            )
        )
    return rows


# ------------------------------------------------------------------ one run
def reward_config(structure: str, env: MockGridWorld) -> RewardConfig:
    """The reward structure of one Experiment-2b arm (declared inductive bias or none)."""
    if structure not in STRUCTURES:
        raise KeyError(f"unknown reward structure {structure!r}; choose {STRUCTURES}")
    capacity = env.cfg.num_slots * (env.cfg.max_steps + 1)
    return RewardConfig(structure=structure, kin_capacity=capacity)


def run_id_for(arm: str, seed: int, structure: str, cell: str = "none") -> str:
    """Experiment-2 run ids stay byte-identical for the no-bias, no-scaffold cell."""
    parts = [arm]
    if structure != "independent":
        parts.append(structure)
    if cell != "none":
        parts.append(cell)
    return "-".join(parts) + f"-s{seed}"


def scaffold_env_for(task: str = TASK) -> MockGridWorld:
    """The scaffold phase's environment: the oracle writes the true direction to listeners."""
    return MockGridWorld(dataclasses.replace(make_config(task), comm_enabled=True,
                                             oracle_messages=True))


def scaffold_config(cfg) -> object:
    """SCAFFOLDING (INDUCTIVE BIAS) phase 1: hear the oracle, say nothing, no symbol gradient."""
    return cfg.replace(ppo=dataclasses.replace(cfg.ppo, comm_mode="receive_only",
                                               freeze_symbol_head=True))


def concat_metrics(*parts):
    """Concatenate per-update metric dicts from consecutive training phases."""
    out = {}
    for part in parts:
        for k, v in part.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate([np.asarray(x) for x in v]) for k, v in out.items()}


def run_one(arm: str, seed: int, updates: int, worlds: int, protocol: EpisodeProtocol,
            out: str, train_fn, fns, interventions: bool, rollout_len: int = 64,
            task: str = TASK, structure: str = "independent", cell: str = "none",
            scaffold_fraction: float = 1.0 / 3.0, specs=INTERVENTIONS) -> dict:
    env = make_env_for(arm, task)
    cfg = train_config(arm, num_worlds=worlds, num_slots=env.cfg.num_slots,
                       rollout_len=rollout_len, seq_len=32, total_updates=updates,
                       num_epochs=1, num_minibatches=2, reward=reward_config(structure, env))
    run_id = run_id_for(arm, seed, structure, cell)
    t0 = time.time()
    scaffold_updates = 0
    if cell == "scaffold":
        scaffold_updates = max(1, int(round(updates * scaffold_fraction)))
        cfg_scaffold = scaffold_config(cfg)
        env_scaffold = scaffold_env_for(task)
        first, _, met1 = make_train(cfg_scaffold, env_scaffold, scaffold_updates)(
            jax.random.key(seed)
        )
        release_train = make_train(cfg, env, updates - scaffold_updates, init_state=first)
        released, _, met2 = release_train(jax.random.fold_in(jax.random.key(seed), 1))
        state, metrics = released, concat_metrics(met1, met2)
    else:
        state, _, metrics = train_fn(jax.random.key(seed))
    jax.block_until_ready(metrics["mean_alive"])
    wall = time.time() - t0
    metrics = jax.tree.map(np.asarray, metrics)

    zeros = np.zeros(17, np.int32)
    intact = eval_run(env, cfg, state.params, protocol, seed, ChannelIntervention("none"),
                      fns, zeros)
    stats = [collect_episode_stats(e["record"], e["episode"]) for e in intact]
    for s, e in zip(stats, intact, strict=True):
        s.cic_sums = e["cic"]["counts"].astype(np.float64)
        s.cic_pairs = float(e["cic"]["n_states"])
        s.cic_ctx_sums = e["cic"]["ctx_counts"].astype(np.float64)
        s.cic_ctx_pairs = e["cic"]["ctx_n"].astype(np.float64)

    inter_rows = []
    if interventions:
        emit = np.concatenate(
            [e["record"]["emitted"][np.asarray(e["record"]["alive"])] for e in intact]
        )
        dirs = np.concatenate(_emitter_directions(intact))
        table = np.asarray(measure_substitution_table(emit, dirs), np.int32)
        for spec in specs:
            recs = eval_run(env, cfg, state.params, protocol, seed, spec, fns, table)
            inter_rows += episode_rows(recs, run_id, arm, spec, structure, cell)

    root = os.path.join(out, "runs", f"arm={arm}", f"run_id={run_id}")
    write_table(episode_rows(intact, run_id, arm, ChannelIntervention("none"), structure, cell),
                os.path.join(root, "eval_episode.parquet"), EVAL_EPISODE_SCHEMA)
    if inter_rows:
        write_table(inter_rows, os.path.join(root, "intervention_episode.parquet"),
                    EVAL_EPISODE_SCHEMA)
    ticks = []
    for e in intact:
        ticks += tick_rows(e["record"], run_id, arm, e["episode"], structure, cell)
    write_table(ticks, os.path.join(root, "comm_ticks.parquet"), TICK_SCHEMA)
    write_table(episode_stats_rows(stats, run_id, arm, structure, cell),
                os.path.join(root, "comm_episode_stats.parquet"), EPISODE_STATS_SCHEMA)

    curve = []
    for step in range(updates):
        for metric in ("loss", "entropy", "entropy_emitted_symbol", "explained_variance",
                       "food_per_tick", "emissions_per_tick", "mean_alive", "deaths"):
            if metric in metrics:
                curve.append(dict(schema_version="0.1.0", run_id=run_id, arm=arm,
                                  reward_structure=structure, cell=cell, update_step=step,
                                  agent_steps=(step + 1) * worlds * env.cfg.num_slots
                                  * rollout_len,
                                  metric=metric, value=float(metrics[metric][step]),
                                  data_label=DATA_LABEL))
    write_table(curve, os.path.join(root, "training_curve.parquet"), TRAINING_CURVE_SCHEMA)
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"task": task, "arm": arm, "seed": seed, "updates": updates,
                   "worlds": worlds, "rollout_len": rollout_len,
                   "episodes": protocol.episodes, "horizon": protocol.horizon,
                   "reward_structure": structure,
                   "reward_structure_label": STRUCTURE_LABELS[structure],
                   "cell": cell,
                   "cell_label": SCAFFOLD_LABEL if cell == "scaffold" else "PLAIN PROTOCOL",
                   "scaffold_updates": scaffold_updates,
                   "config": cfg.to_dict()}, f, indent=1, sort_keys=True)
    write_table([{
        "schema_version": "0.1.0", "run_id": run_id, "arm": arm, "seed": seed,
        "reward_structure": structure, "cell": cell,
        "scaffold_updates": scaffold_updates,
        "config_hash": config_hash(cfg.to_dict()), "git_sha": git_sha(),
        "env_seeds_train": [seed],
        "env_seeds_heldout": [EVAL_SEED_BASE + e for e in range(protocol.episodes)],
        "agent_step_budget": int(updates * worlds * env.cfg.num_slots * rollout_len),
        "wall_time_s": wall, "hardware": "4 vCPU CPU-only", "mock_or_real": "mock",
        "status": "ok", "exclusion_reason": "", "data_label": DATA_LABEL,
    }], os.path.join(root, "run_manifest.parquet"), MANIFEST_SCHEMA)
    return {"run_id": run_id, "reward_structure": structure, "cell": cell,
            "wall": round(wall, 1)}


def _emitter_directions(records) -> list[np.ndarray]:
    out = []
    for e in records:
        rec = e["record"]
        for t in range(rec["alive"].shape[0]):
            living = np.flatnonzero(rec["alive"][t])
            if living.size:
                out.append(oracle_direction(rec["pos"][t, living], rec["patch"][t]))
    return out


# ------------------------------------------------------------------ analysis
def unpack_episode_stats(row: dict) -> EpisodeStats:
    s = EpisodeStats.empty()
    s.listen_joint = np.asarray(row["listen_joint"], np.float64).reshape(17, 8)
    s.n_listen = int(row["n_listen"])
    s.listen_pm = np.asarray(row["listen_pm"], np.float64)
    s.task_joint = np.asarray(row["task_joint"], np.float64).reshape(17, 9)
    s.task_n = int(row["task_n"])
    s.task_pm = np.asarray(row["task_pm"], np.float64)
    s.emitted_counts = np.asarray(row["emitted_counts"], np.float64)
    s.cic_sums = np.asarray(row["cic_sums"], np.float64).reshape(17, 8)
    s.cic_pairs = float(row["cic_pairs"])
    s.p_m_cic = np.asarray(row["p_m_cic"], np.float64)
    s.cic_ctx_sums = np.asarray(row["ctx_sums"], np.float64).reshape(9, 17, 8)
    s.cic_ctx_pairs = np.asarray(row["ctx_pairs"], np.float64)
    return s


def analyse(out: str, b: int = 1000, seed: int = 20261206) -> str:
    import pyarrow.parquet as pq

    root = os.path.join(out, "runs")
    runs = []  # (arm, run_id, [EpisodeStats], eval rows, intervention rows, manifest)
    for arm_dir in sorted(os.listdir(root)):
        if not arm_dir.startswith("arm="):
            continue
        for run_dir in sorted(os.listdir(os.path.join(root, arm_dir))):
            d = os.path.join(root, arm_dir, run_dir)
            stats = [unpack_episode_stats(r) for r in
                     pq.read_table(os.path.join(d, "comm_episode_stats.parquet")).to_pylist()]
            ticks = pq.read_table(os.path.join(d, "comm_ticks.parquet")).to_pylist()
            eval_rows = pq.read_table(os.path.join(d, "eval_episode.parquet")).to_pylist()
            ipath = os.path.join(d, "intervention_episode.parquet")
            inter_rows = pq.read_table(ipath).to_pylist() if os.path.exists(ipath) else []
            manifest = pq.read_table(os.path.join(d, "run_manifest.parquet")).to_pylist()[0]
            runs.append((manifest["arm"], manifest["run_id"], stats, eval_rows, inter_rows,
                         manifest, ticks))

    stat_rows, summaries = [], []
    for arm, run_id, stats, eval_rows, inter_rows, manifest, ticks in runs:
        structure = manifest.get("reward_structure") or "independent"
        cell = manifest.get("cell") or "none"
        packed = pack(stats)
        observed = run_statistics(stats)
        series = series_from_ticks(ticks)
        alive_rows = [r for r in ticks if r["alive"]]
        n_alive = max(len(alive_rows), 1)
        msg_rate = sum(1 for r in alive_rows
                       if r["received_0"] != NO_MESSAGE or r["received_1"] != NO_MESSAGE)
        emit_rate = sum(1 for r in alive_rows if r["emitted_symbol"] != NO_MESSAGE)
        emitted = [r["emitted_symbol"] for r in alive_rows if r["emitted_symbol"] != NO_MESSAGE]
        if emitted:
            counts = np.bincount(np.asarray(emitted, np.int64), minlength=17)
            routine_share = float(counts.max() / counts.sum())
            routine_symbol = int(counts.argmax())
            n_symbols = int(np.count_nonzero(counts))
            p_m = counts / counts.sum()
            emit_entropy = float(entropy(p_m))
        else:
            routine_share, routine_symbol, n_symbols, emit_entropy = (
                float("nan"), -1, 0, float("nan"))
        inform = {}
        for statistic in STATISTICS:
            if statistic in ("listening_mi", "task_mi"):
                sm, sx, valid, r_x = series[statistic]
                res = episode_permutation_mi(sm, sx, valid, b=b, seed=seed, r_x=r_x)
            else:
                res = permutation_null(packed, statistic, b=b, seed=seed)
            ceiling = {
                "cic": observed["cic_ceiling"],
                "cic_conditional": observed["cic_ceiling"],
                "task_mi": observed["speaker_entropy_ceiling"],
            }.get(statistic, float("nan"))
            inform[statistic] = res["informative"]
            stat_rows.append(dict(schema_version="0.1.0", run_id=run_id, arm=arm,
                                  reward_structure=structure, cell=cell,
                                  statistic=statistic, ceiling=float(ceiling),
                                  data_label=DATA_LABEL, **res))
        for label in ["none"] + sorted({r["intervention"] for r in inter_rows}):
            rows = eval_rows if label == "none" else [
                r for r in inter_rows if r["intervention"] == label
            ]
            if not rows:
                continue
            food = np.array([r["food_listener_per_tick"] for r in rows])
            life = np.array([r["lifetime_listener_mean"] for r in rows])
            m, lo, hi = mean_ci95(food)
            lm, llo, lhi = mean_ci95(life)
            intact = label == "none"
            summaries.append(dict(
                schema_version="0.1.0", run_id=run_id, arm=arm, reward_structure=structure,
                cell=cell, seed=manifest["seed"], intervention=label,
                food_listener_per_tick=m, food_ci_low=lo, food_ci_high=hi,
                lifetime_listener_mean=lm, lifetime_ci_low=llo, lifetime_ci_high=lhi,
                emission_rate=float(np.mean([r["emissions_total"] for r in rows])),
                listening_mi=observed["listening_mi"] if intact else float("nan"),
                cic=observed["cic"] if intact else float("nan"),
                cic_conditional=observed["cic_conditional"] if intact else float("nan"),
                task_mi=float(mi_from_task(stats)) if intact else float("nan"),
                speaker_entropy=observed["speaker_entropy"] if intact else float("nan"),
                message_rate=msg_rate / n_alive if intact else float("nan"),
                emit_rate=emit_rate / n_alive if intact else float("nan"),
                routine_symbol_share=routine_share if intact else float("nan"),
                routine_symbol=routine_symbol if intact else -1,
                n_symbols_used=n_symbols if intact else 0,
                emit_entropy=emit_entropy if intact else float("nan"),
                data_label=DATA_LABEL,
            ))
        _ = inform

    write_table(stat_rows, os.path.join(out, "comm_stats.parquet"), COMM_STATS_SCHEMA)
    write_table(summaries, os.path.join(out, "summary.parquet"), SUMMARY_SCHEMA)
    return write_report(out, summaries, stat_rows)


def series_from_ticks(rows: list[dict]) -> dict:
    """Rebuild per-episode tick series for the N1 null from the exported tick table."""
    episodes = sorted({r["episode_index"] for r in rows})
    by_ep = {e: [r for r in rows if r["episode_index"] == e] for e in episodes}
    horizon = max(r["tick"] for r in rows) + 1
    slots = sorted({r["slot"] for r in rows})
    listeners = sorted({r["slot"] for r in by_ep[episodes[0]] if not r["is_speaker"]})

    def grid(getter, ep, sl, dtype=float):
        arr = np.zeros((horizon, len(sl)), dtype)
        for r in by_ep[ep]:
            if r["slot"] in sl:
                arr[r["tick"], sl.index(r["slot"])] = getter(r)
        return arr

    msg, act, live, emit, dirs = [], [], [], [], []
    for ep in episodes:
        g_msg = grid(lambda r: r["received_0"] if r["received_0"] != NO_MESSAGE else
                     (r["received_1"] if r["received_1"] != NO_MESSAGE else NO_MESSAGE),
                     ep, listeners, np.int64)
        g_act = grid(lambda r: r["action_type"], ep, listeners, np.int64)
        g_live = grid(lambda r: 1.0 if r["alive"] else 0.0, ep, listeners) > 0.5
        g_emit = grid(lambda r: r["emitted_symbol"], ep, slots, np.int64)
        g_dir = grid(
            lambda r: int(oracle_direction(np.array([r["x"], r["y"]]),
                                           np.array([r["patch_x"], r["patch_y"]]))),
            ep, slots, np.int64,
        )
        g_slots_live = grid(lambda r: 1.0 if r["alive"] else 0.0, ep, slots) > 0.5
        msg.append(g_msg)
        act.append(np.roll(g_act, -1, axis=0))
        live.append(g_live & np.roll(g_live, -1, axis=0) & (g_msg != NO_MESSAGE))
        emit.append(g_emit)
        dirs.append(g_dir)
        _ = g_slots_live
    return {
        "listening_mi": (
            np.stack([m.ravel() for m in msg]),
            np.stack([a.ravel() for a in act]),
            np.stack([v.ravel() for v in live]),
            8,
        ),
        "task_mi": (
            np.stack([e.ravel() for e in emit]),
            np.stack([d.ravel() for d in dirs]),
            np.stack([np.ones(e.size, bool) for e in emit]),
            9,
        ),
    }


def mi_from_task(stats: list[EpisodeStats]) -> float:
    from learning.comm_analysis import mi_from_joint

    joint = sum((s.task_joint for s in stats), np.zeros((17, 9)))
    return mi_from_joint(joint)


def _food(summaries, structure, cell, arm, intervention="none"):
    return np.array([r["food_listener_per_tick"] for r in summaries
                     if r["reward_structure"] == structure and r["cell"] == cell
                     and r["arm"] == arm and r["intervention"] == intervention])


def _stat(stat_rows, structure, cell, arm, statistic):
    return np.array([r["shuffle_subtracted"] for r in stat_rows
                     if r["reward_structure"] == structure and r["cell"] == cell
                     and r["arm"] == arm and r["statistic"] == statistic])


def _cells_present(summaries) -> list[tuple[str, str]]:
    seen = {(r["reward_structure"], r["cell"]) for r in summaries}
    return [(st, c) for st in STRUCTURES for c in CELLS if (st, c) in seen]


def contrasts(summaries, stat_rows) -> list[dict]:
    """The same four pre-registered contrasts inside each reward structure.

    One Holm family over every structure x contrast test, so the three structures share a single
    correction. (H2.5 cross-play is not attempted at CPU scale.)
    """
    iv, i_arm = "learned_recurrent", "no_comm"
    frozen = "frozen_symbol_head"
    tests: dict[str, tuple[str, str, str, dict, int, int]] = {}
    for structure, cell in _cells_present(summaries):
        tag = f"[{structure}/{cell}]"
        name = f"{structure}/{cell}"
        food_iv = _food(summaries, structure, cell, iv)
        food_no = _food(summaries, structure, cell, i_arm)
        removal = _food(summaries, structure, cell, iv, "removal")
        if food_iv.size and food_no.size:
            tests[f"H2.1{tag}"] = (structure, cell, f"{name}: food {iv} vs {i_arm}",
                                   welch_t(food_iv, food_no), food_iv.size, food_no.size)
        if removal.size:
            tests[f"H2.2{tag}"] = (
                structure, cell,
                f"{name}: food {iv} intact minus removal (one-sample t)",
                one_sample_t(food_iv - removal), food_iv.size, removal.size)
        cic_iv = _stat(stat_rows, structure, cell, iv, "cic")
        cic_fr = _stat(stat_rows, structure, cell, frozen, "cic")
        if cic_iv.size and cic_fr.size:
            tests[f"H2.3{tag}"] = (structure, cell,
                                   f"{name}: CIC (shuffle-subtracted) learned vs frozen head",
                                   welch_t(cic_iv, cic_fr), cic_iv.size, cic_fr.size)
        task_iv = _stat(stat_rows, structure, cell, iv, "task_mi")
        task_fr = _stat(stat_rows, structure, cell, frozen, "task_mi")
        if task_iv.size and task_fr.size:
            tests[f"H2.4{tag}"] = (structure, cell,
                                   f"{name}: I(m; x_private) (shuffle-subtracted) learned vs "
                                   "frozen head",
                                   welch_t(task_iv, task_fr), task_iv.size, task_fr.size)
    # H2.6: the scaffold cell against the plain protocol, when both were run.
    for structure in {st for st, _ in _cells_present(summaries)}:
        cells = {c for st, c in _cells_present(summaries) if st == structure}
        if {"none", "scaffold"} <= cells:
            plain = _food(summaries, structure, "none", iv)
            scaffold = _food(summaries, structure, "scaffold", iv)
            tests[f"H2.6[{structure}/scaffold]"] = (
                structure, "scaffold",
                f"{structure}: food {iv} scaffold vs plain protocol",
                welch_t(scaffold, plain), scaffold.size, plain.size)
    adj = holm({k: v[3]["p"] for k, v in tests.items()})
    rows = []
    for k, (structure, cell, text, res, na, nb) in tests.items():
        rows.append(dict(schema_version="0.1.0", hypothesis=k, reward_structure=structure,
                         cell=cell, contrast=text, diff=res["diff"], t=res["t"], df=res["df"],
                         p=res["p"], p_holm=adj[k]["p_holm"], reject=bool(adj[k]["reject"]),
                         n_a=int(na), n_b=int(nb), data_label=DATA_LABEL))
    return rows


def _mean_ci(values):
    return mean_ci95(np.asarray(values, np.float64))


def _arm_means(rs, stat_rows, structure: str, cell: str, arm: str) -> dict:
    """Per-run values averaged over the arm's runs — the experimental unit, never one run.

    Emitter rate, delivery rate, H(m), routine-symbol share, CIC and I(m;x_priv) are all per-run
    quantities: reporting one run's value in a table of arm means published a single seed as if it
    were the arm (the AND-34 correction).
    """

    def mean_of(rows, key):
        vals = np.asarray([r[key] for r in rows], np.float64) if rows else np.array([])
        if vals.size == 0 or np.all(np.isnan(vals)):
            return float("nan")
        return float(np.nanmean(vals))  # a run that never emitted has no H(m) to average

    def stat_mean(name):
        rows = [r for r in stat_rows if r["reward_structure"] == structure
                and r["cell"] == cell and r["arm"] == arm and r["statistic"] == name]
        return mean_of(rows, "observed")

    return {
        "emit_rate": mean_of(rs, "emit_rate"),
        "message_rate": mean_of(rs, "message_rate"),
        "emit_entropy": mean_of(rs, "emit_entropy"),
        "routine_symbol_share": mean_of(rs, "routine_symbol_share"),
        "cic": stat_mean("cic"),
        "task_mi": stat_mean("task_mi"),
    }


def _cell_section(lines: list[str], structure: str, cell: str, summaries, stat_rows) -> None:
    label = STRUCTURE_LABELS[structure]
    if cell != "none":
        label = f"{label} + {SCAFFOLD_LABEL}"
    lines += [f"## {structure}/{cell} — {label}", ""]
    rs_all = [r for r in summaries if r["reward_structure"] == structure
              and r["cell"] == cell and r["intervention"] == "none"]
    if not rs_all:
        lines += ["(no runs)", ""]
        return
    arms = [a for a in ARM_NAMES if any(r["arm"] == a for r in rs_all)]
    lines += ["| arm | runs | food/listener/tick [95% CI] | lifetime [95% CI] | "
              "CIC nats [ceiling] | CIC p<0.05 | I(m;x_priv) | H(m) | routine symbol share "
              "| emit rate | delivery rate | CIC-flag runs |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        rs = [r for r in rs_all if r["arm"] == arm]
        if not rs:
            continue
        m, lo, hi = _mean_ci([r["food_listener_per_tick"] for r in rs])
        lm, llo, lhi = _mean_ci([r["lifetime_listener_mean"] for r in rs])
        st = {r["statistic"]: r for r in stat_rows
              if r["reward_structure"] == structure and r["cell"] == cell
              and r["arm"] == arm}
        cic = st.get("cic", {})
        cic_hits = [r for r in stat_rows
                    if r["reward_structure"] == structure and r["cell"] == cell
                    and r["arm"] == arm and r["statistic"] == "cic" and r["p"] < 0.05]
        cic_flags = [r for r in stat_rows
                     if r["reward_structure"] == structure and r["cell"] == cell
                     and r["arm"] == arm and r["statistic"] == "cic" and r["informative"]]
        means = _arm_means(rs, stat_rows, structure, cell, arm)
        routine, entropy_mean = means["routine_symbol_share"], means["emit_entropy"]
        h_text = (f"{entropy_mean:.2f} / {routine:.2f}"
                  if np.isfinite(entropy_mean) else "0 / n/a")
        emit_mean, delivery_mean = means["emit_rate"], means["message_rate"]
        cic_obs, task_obs = means["cic"], means["task_mi"]
        lines.append(
            f"| {arm} | {len(rs)} | {m:.4f} [{lo:.4f}, {hi:.4f}] | {lm:.1f} [{llo:.1f}, {lhi:.1f}] "
            f"| {cic_obs:.3g} "
            f"[{cic.get('ceiling', float('nan')):.3g}] "
            f"| {len(cic_hits)}/{len(rs)} | {task_obs:.3g} "
            f"| {h_text} | {emit_mean:.4f} | {delivery_mean:.4f} "
            f"| {len(cic_flags)}/{len(rs)} |"
        )
    lines += ["",
              "Every column is the mean over the cell's runs (the experimental unit). food, "
              "lifetime, CIC, I(m;x_priv), H(m), routine share, emit rate and delivery rate are "
              "per-run values averaged over runs; H(m) is the per-run pooled entropy of emitted "
              "symbols in nats and routine share the share of emissions carried by the single "
              "most frequent symbol (§A3.6: CIC = H(m) for a fixed map, so both are reported "
              "beside it).", ""]

    iv_rows = [(lbl, [r for r in summaries if r["reward_structure"] == structure
                      and r["cell"] == cell and r["arm"] == "learned_recurrent"
                      and r["intervention"] == lbl])
               for lbl in ["none"] + sorted({r["intervention"] for r in summaries
                                            if r["cell"] == cell
                                            and r["arm"] == "learned_recurrent"})]
    iv_rows = [(lbl, rs) for lbl, rs in iv_rows if rs]
    if iv_rows:
        lines += ["### Interventions on the learned-recurrent arm", "",
                  "| intervention | runs | food/listener/tick [95% CI] | lifetime [95% CI] |",
                  "|---|---|---|---|"]
        for lbl, rs in iv_rows:
            m, lo, hi = _mean_ci([r["food_listener_per_tick"] for r in rs])
            lm, llo, lhi = _mean_ci([r["lifetime_listener_mean"] for r in rs])
            lines.append(f"| {lbl} | {len(rs)} | {m:.4f} [{lo:.4f}, {hi:.4f}] "
                         f"| {lm:.1f} [{llo:.1f}, {lhi:.1f}] |")
        lines.append("")


def write_report(out: str, summaries: list[dict], stat_rows: list[dict]) -> str:
    lines = ["# Experiment 2 — measured results",
             "",
             "Generated by `python -m experiments.exp2_comm analyse`. Every value is measured on "
             "the mock M5 non-rival task (not the production simulation); see "
             "`docs/learning/communication.md` for the design and `README.md` for the schemas.",
             ""]
    cells = _cells_present(summaries)
    if len({st for st, _ in cells}) > 1 or any(st != "independent" for st, _ in cells):
        lines += ["Reward structures: `independent` carries no inductive bias; `team` and `kin` "
                  "are declared inductive biases (TEAM REWARD / KIN REWARD) and are never pooled "
                  "with it.", ""]
    if any(c != "none" for _, c in cells):
        lines += [f"A `scaffold` cell is {SCAFFOLD_LABEL}: the oracle writes the true direction "
                  "into the listener while the speaker is held silent, then the symbol head is "
                  "released and the pair co-adapts. It is never pooled with the plain protocol.",
                  ""]
    for structure, cell in cells:
        _cell_section(lines, structure, cell, summaries, stat_rows)

    crows = contrasts(summaries, stat_rows)
    lines += ["## Pre-registered contrasts (one Holm family over all structures)", "",
              "| hypothesis | contrast | diff | Welch p | Holm p | reject |",
              "|---|---|---|---|---|---|"]
    for r in crows:
        lines.append(f"| {r['hypothesis']} | {r['contrast']} | {r['diff']:+.4f} "
                     f"| {r['p']:.4f} | {r['p_holm']:.4f} | {r['reject']} |")
    lines += ["",
              "H2.5 (protocol diversity / cross-play) was not attempted at CPU scale. No symbol is "
              "called language; a candidate protocol is claimed only where an intervention shows "
              "causal utility.", ""]
    text = "\n".join(lines)
    with open(os.path.join(out, "analysis.md"), "w") as f:
        f.write(text)
    if crows:
        write_table(crows, os.path.join(out, "contrasts.parquet"), CONTRAST_SCHEMA)
    return os.path.join(out, "analysis.md")


def compact(out: str) -> int:
    """Rewrite every table with zstd and 32-bit probability columns (same values, smaller)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 0
    for root, _dirs, files in os.walk(out):
        for name in files:
            if not name.endswith(".parquet"):
                continue
            path = os.path.join(root, name)
            table = pq.read_table(path)
            cols = {}
            for field in table.schema:
                col = table[field.name]
                if field.name == "emit_probs":
                    spoken = table["emitted_symbol"].to_pylist()
                    vals = [
                        [float(x) for x in row] if sym != 16 else None
                        for row, sym in zip(col.to_pylist(), spoken, strict=True)
                    ]
                    cols[field.name] = pa.array(vals, pa.list_(pa.float32()))
                else:
                    cols[field.name] = col
            meta = table.schema.metadata
            new = pa.table(cols, metadata=meta)
            pq.write_table(new, path, compression="zstd", compression_level=9)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--arms", nargs="+", default=list(ARM_NAMES), choices=ARM_NAMES)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--rollout-len", type=int, default=64)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--interventions", action="store_true")
    p.add_argument("--task", default=TASK)
    p.add_argument("--reward-structures", nargs="+", default=["independent"],
                   choices=list(STRUCTURES))
    p.add_argument("--cells", nargs="+", default=["none"], choices=list(CELLS))
    p.add_argument("--scaffold-fraction", type=float, default=1.0 / 3.0)
    p.add_argument("--mismatch-test", action="store_true")
    p.add_argument("--out", default="benchmarks/learning/results/exp2")
    c = sub.add_parser("compact")
    c.add_argument("--out", default="benchmarks/learning/results/exp2")
    a = sub.add_parser("analyse")
    a.add_argument("--out", default="benchmarks/learning/results/exp2")
    a.add_argument("--b", type=int, default=1000)
    args = ap.parse_args()
    if args.cmd == "analyse":
        print(analyse(args.out, b=args.b))
        return
    if args.cmd == "compact":
        print(compact(args.out))
        return

    protocol = EpisodeProtocol(episodes=args.episodes, horizon=args.horizon)
    os.makedirs(args.out, exist_ok=True)
    specs = INTERVENTIONS_MISMATCH if args.mismatch_test else INTERVENTIONS
    for structure in args.reward_structures:
        for cell in args.cells:
            for arm in args.arms:
                env = make_env_for(arm, args.task)
                cfg = train_config(arm, num_worlds=args.worlds, num_slots=env.cfg.num_slots,
                                   rollout_len=args.rollout_len, seq_len=32,
                                   total_updates=args.updates, num_epochs=1, num_minibatches=2,
                                   reward=reward_config(structure, env))
                train_fn = make_train(cfg, env, num_updates=args.updates)
                fns = build_eval_fns(env, cfg, protocol, specs)
                for r in range(args.runs):
                    seed = TRAIN_SEED_BASE + 100 * ARM_NAMES.index(arm) + r
                    run_id = run_id_for(arm, seed, structure, cell)
                    done = os.path.join(args.out, "runs", f"arm={arm}", f"run_id={run_id}",
                                        "run_manifest.parquet")
                    if os.path.exists(done):
                        print(json.dumps({"run_id": run_id, "skipped": True}), flush=True)
                        continue
                    info = run_one(arm, seed, args.updates, args.worlds, protocol, args.out,
                                   train_fn, fns, interventions=bool(args.interventions),
                                   rollout_len=args.rollout_len, task=args.task,
                                   structure=structure, cell=cell,
                                   scaffold_fraction=args.scaffold_fraction, specs=specs)
                    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
