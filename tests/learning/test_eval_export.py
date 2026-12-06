"""The Experiment-1 export tables (docs/analytics/exp1_analysis_plan.md §2b)."""

import jax
import numpy as np
import pyarrow.parquet as pq
from test_ppo import TINY

from agents.baselines import heuristic_policy, random_policy
from learning.eval_export import (
    DATA_LABEL,
    EVAL_EPISODE_SCHEMA,
    RUN_MANIFEST_SCHEMA,
    agent_episode_rows,
    config_hash,
    run_episode,
    write_table,
)
from mocks import make_env

HORIZON = 48


def _rollout(key, policy):
    env = make_env("food_collection", max_steps=HORIZON)
    return env, run_episode(env, policy, key, HORIZON, TINY.hidden_size)


def _random(key, obs, info, state, mem):
    return random_policy(key, obs), mem


def test_eval_episode_rows_have_one_row_per_agent_episode():
    env, ep = _rollout(jax.random.PRNGKey(5000), _random)
    rows = agent_episode_rows(
        ep,
        run_id="a_random-1000",
        arm="a_random",
        eval_distribution="train",
        episode_index=0,
        env_seed=5000,
        horizon=HORIZON,
        mode="sampled",
    )
    A = env.cfg.num_slots
    assert 1 <= len(rows) <= A  # every slot has exactly one occupant in this task
    assert set(rows[0]) == set(EVAL_EPISODE_SCHEMA)
    for r in rows:
        assert (
            r["lifetime_ticks"] == int(r["lifetime_ticks"]) and 1 <= r["lifetime_ticks"] <= HORIZON
        )
        assert r["end_energy"] <= 1.0 + 1e-6 and r["start_energy"] >= 0.0
        assert r["energy_gained"] >= 0.0 and r["energy_spent"] >= 0.0
        assert r["censored"] == (r["deaths"] == 0)
    assert sum(r["censored"] for r in rows) + sum(r["deaths"] for r in rows) == len(rows)


def test_censored_agents_stop_at_the_horizon_and_heuristic_survives():
    env = make_env("food_collection", max_steps=HORIZON)

    def heuristic(key, obs, info, state, mem):
        ob = jax.tree.map(lambda x: x[None], obs)
        st = jax.tree.map(lambda x: x[None], state)
        return jax.tree.map(lambda x: x[0], heuristic_policy(key, ob, st, env.cfg)), mem

    ep = run_episode(env, heuristic, jax.random.PRNGKey(5000), HORIZON, TINY.hidden_size)
    rows = agent_episode_rows(
        ep,
        run_id="b_heuristic-1000",
        arm="b_heuristic",
        eval_distribution="train",
        episode_index=0,
        env_seed=5000,
        horizon=HORIZON,
        mode="sampled",
    )
    assert all(r["lifetime_ticks"] <= HORIZON for r in rows)
    assert np.mean([r["censored"] for r in rows]) >= 0.8
    assert sum(r["food_consumed"] for r in rows) > 0


def test_parquet_roundtrip_carries_schema_and_labels(tmp_path):
    env, ep = _rollout(jax.random.PRNGKey(5001), _random)
    rows = agent_episode_rows(
        ep,
        run_id="a_random-1000",
        arm="a_random",
        eval_distribution="train",
        episode_index=0,
        env_seed=5001,
        horizon=HORIZON,
        mode="sampled",
    )
    path = write_table(rows, str(tmp_path / "eval_episode_train.parquet"), EVAL_EPISODE_SCHEMA)
    t = pq.read_table(path)
    assert t.num_rows == len(rows) and t.schema.names == list(EVAL_EPISODE_SCHEMA)
    assert set(t.column("data_label").to_pylist()) == {DATA_LABEL}
    assert t.schema.metadata[b"schema_version"] == b"0.1.0"
    manifest = dict(
        schema_version="0.1.0",
        run_id="a_random-1000",
        arm="a_random",
        seed=1000,
        config_hash=config_hash({"policy": "random"}),
        git_sha="test",
        env_seeds_train=[5001],
        env_seeds_heldout=[6001],
        agent_step_budget=0,
        wall_time_s=0.1,
        hardware="test",
        mock_or_real="mock",
        status="done",
        exclusion_reason=None,
        data_label=DATA_LABEL,
    )
    m = pq.read_table(
        write_table([manifest], str(tmp_path / "run_manifest.parquet"), RUN_MANIFEST_SCHEMA)
    )
    assert m.num_rows == 1 and m.column("env_seeds_train").to_pylist() == [[5001]]


def test_audit_rows_and_run_metrics():
    from learning.audit import episode_audit, summarize_audit
    from learning.metrics import km_rmst, run_metrics

    env, ep = _rollout(jax.random.PRNGKey(5002), _random)
    rows = agent_episode_rows(
        ep,
        run_id="a_random-1000",
        arm="a_random",
        eval_distribution="train",
        episode_index=0,
        env_seed=5002,
        horizon=HORIZON,
        mode="sampled",
    )
    audit = episode_audit(rows, ep["trace"], 0, "a_random-1000", "a_random", "train", "a_random")
    assert audit["energy_ledger_error"] < 1e-4
    assert 0.0 <= audit["noop_fraction"] <= 1.0
    assert isinstance(audit["action_ngram_top10"], str) and audit["action_ngram_top10"].startswith(
        "["
    )
    s = summarize_audit([audit])
    assert s["energy_ledger_closed"] is True and s["episodes"] == 1

    m = run_metrics(rows, HORIZON)
    assert set(m) == {
        "lifespan_mean_ticks",
        "lifespan_rmst_ticks",
        "lifespan_censoring_fraction",
        "energy_efficiency",
        "food_per_tick_alive",
        "population_integral",
        "reproductive_success",
        "eval_episodes_n",
    }
    assert m["lifespan_mean_ticks"] <= HORIZON and 0.0 <= m["population_integral"] <= 1.0
    assert km_rmst([10, 10, 10], [True] * 3, 10) == 10.0
    assert km_rmst([4, 4, 4], [False] * 3, 10) == 4.0
    assert abs(km_rmst([2, 2, 8, 8], [False, False, True, True], 10) - 6.0) < 1e-9
