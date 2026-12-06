# Experiment 1 export (learning-engine side)

Status: implemented and exercised on the mock; the confirmatory n = 10 runs are an analytics
run, not this PR. Schema source: [docs/analytics/exp1_analysis_plan.md](../analytics/exp1_analysis_plan.md)
§2 and §5 (Engineer 3). Code: `learning/eval_export.py`, `experiments/exp1_export.py`.

## What is produced

```bash
python -m experiments.exp1_export --task food_collection \
    --arms a_random b_heuristic c_ff_ppo d_gru_ppo --runs 2 --updates 40 \
    --out experiments/exp1
```

Hive-partitioned under `<out>/runs/arm=<arm>/run_id=<run_id>/`:

| table | rows per run (measured) | notes |
|---|---|---|
| `eval_episode_train` / `eval_episode_held_out` | 256 for 32 episodes × 8 slots | one row per **agent-episode**, all 26 plan §2b columns |
| `reward_audit_train` / `_held_out` | 32 | per-episode audit aggregates; n-gram and inventory fields are `null` because the mock does not expose them |
| `training_curve` | 480 for 40 updates (12 metrics) | per-update loss, entropy, KL, clip fraction, explained variance, grad norm, alive, food, reward, deaths |
| `run_manifest` | 1 | `config_hash` (sha256 of the resolved config), `git_sha` (with `-dirty` if the tree was dirty), env seed lists, agent-step budget, wall time, hardware, `status` |

`run_metrics` is the analysis workstream's table (it reduces `eval_episode`); the engine does
not write it.

## Semantics the analysis depends on

- **Agent-episode**: one occupant of one slot while it lives inside one evaluation episode. A
  slot reused inside the episode closes the previous occupant's row and opens a new one
  (`birth_tick` = the tick the new occupant appeared); a slot still occupied at the horizon is
  censored at `horizon`. The exporter raises rather than dropping rows if a slot exceeds 4
  occupants per episode.
- **`censored`** is `alive at the end of the episode` (`StepInfo.truncated` reachable without
  auto-reset): the evaluation harness steps the env **without** auto-reset, so the horizon
  behaves as administrative censoring and `lifetime_ticks` never exceeds `horizon`.
- **`energy_gained` / `energy_spent`** are the positive and negative parts of `energy_delta`
  summed over the agent's valid ticks; `start_energy` is its energy when it first acted and
  `end_energy` its energy after its last act. `damage_received` stays 0 because the mock folds
  damage into `energy_delta` (plan §5 asks for the env addition separately), so the audit's
  ledger residual, not zero, is the honest outcome for combat worlds.
- **Evaluation protocol**: E = 32 episodes × A slots per distribution, sampled actions by
  default (`--greedy` adds the greedy secondary tables). Episode keys are
  `PRNGKey(env_seed)`; `env_seed` is written to every row and never regenerated. Run `r` uses
  its own episode block (base + 100 r + i) in every arm, so arms are paired run-by-run and runs
  are independent.
- **Distributions**: `train` (seeds 1000+) and `held_out` (seeds 5000+). The mock has no
  separate held-out *distribution* (different resource density / layout); in these exports
  `held_out` means unseen environment seeds only. The real IV2 level needs Engineer 1's
  simulation and is marked **projected** until then.

## Measured example (2 runs per arm, 40 updates, `food_collection`, 32 episodes × 8 slots)

| arm | agent-episodes/run | mean lifetime ticks | censored frac | food per episode |
|---|---|---|---|---|
| a_random | 256 | 112.5 / 101.4 | 0.043 / 0.016 | 17.1 / 13.2 |
| b_heuristic (HEURISTIC BASELINE) | 256 | 253.5 / 253.5 | 0.973 / 0.965 | 209.3 / 216.8 |
| c_ff_ppo | 256 | 256.0 / 256.0 | 1.000 / 1.000 | 256.3 / 259.4 |
| d_gru_ppo | 256 | 256.0 / 256.0 | 1.000 / 1.000 | 252.7 / 255.4 |

Two numbers = the two runs (each has its own episode-seed block). Values are read from the
committed Parquet files in `experiments/exp1/`. The learned arms
survive the whole episode, so their lifespan distribution is fully censored and RMST is the
only meaningful statistic — exactly the case the plan's `censored` requirement exists for.
