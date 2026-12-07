# Experiment 2 results (emergent communication, M5 non-rival)

Measured output of `experiments/exp2_comm.py` on the mock `information_sharing` task. This is a
mock experiment, not the production simulation; every number is from this machine (4 vCPU, CPU
only) and labelled `REAL` in the tables because it is measured, not synthetic.

## Layout

```
runs/arm=<arm>/run_id=<arm>-s<seed>/
  run_manifest.parquet          one row: seed, config hash, git sha, agent-step budget, wall time
  eval_episode.parquet          per episode, intact channel: listener food/tick, lifetime, emissions
  intervention_episode.parquet  per episode for each intervention (learned-recurrent arm only)
  comm_ticks.parquet            per tick per slot: received/emitted symbols, action, position,
                                patch centre, distance (N1 null input); emit_probs[17] only on
                                ticks where the slot spoke (99% of ticks are SILENT)
  comm_episode_stats.parquet    per episode sufficient statistics (CIC sums, marginals, joints)
  training_curve.parquet        per update: loss, entropy, entropy_emitted_symbol, food, emissions
comm_stats.parquet              per run x statistic x null: observed, null mean/p95, p, informative
summary.parquet                 per run x intervention: mean + 95% CI of the dependent variables
contrasts.parquet               pre-registered Holm family (H2.1-H2.4; H2.5 not attempted)
analysis.md                     generated report with the tables above
```

Schemas live in `experiments/exp2_comm.py` (the `*_SCHEMA` dicts); the writer is
`learning/eval_export.write_table`, which stamps the schema version and data label.

## Reproducing

```bash
uv pip install -e ".[dev]"
python -m experiments.exp2_comm run --arms learned_recurrent --runs 10 --updates 200 \
    --worlds 8 --rollout-len 64 --episodes 32 --horizon 128 --interventions
python -m experiments.exp2_comm analyse
python -m experiments.exp2_comm compact   # zstd + 32-bit emit_probs
```

Training seeds are `7000 + 100 * arm_index + run_index`; evaluation uses held-out env seeds
`5000 + episode`. Runs of one arm reuse one compiled trainer, so a process should handle all
runs of an arm at once. The campaign was run as five processes (one or two arms each) with
`OMP_NUM_THREADS=1` and `intra_op_parallelism_threads=1`.

## Interpreting

- The run is the experimental unit; CIs are over the 32 evaluation episodes inside a run, and
  across-run tests use Welch t on per-run values with Holm correction over the pre-registered
  family.
- CIC's N1 "informative" flag cannot reject a response that is a fixed map of the message
  (CIC = H(m) under any episode marginal); treat it as descriptive. Causal claims come from the
  interventions and the across-arm contrasts.
- Silence in most runs is expected at this scale (n = 10 per arm detects only large effects,
  d ≳ 1.3). Report it; never call a symbol–state correlation language.
