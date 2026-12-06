# experiments/synthetic/ — SYNTHETIC data for Engineer 3

**Everything in `data/` is SYNTHETIC. None of it is a training or simulation result.**

Regenerate: `python -m experiments.synthetic.generate_synthetic --seed 0` (defaults: 2 worlds,
128 ticks). Each file is labelled SYNTHETIC by its `SYNTHETIC_` file-name prefix, by a
`data_label` column equal to `"SYNTHETIC"`, and by Parquet key-value metadata
(`data_label=SYNTHETIC`, `source`, `seed`, `generator`, `warning`, plus `contract` and
`schema_version`).

| file | contract schema | how it was made |
|---|---|---|
| `SYNTHETIC_training_metrics.parquet` | TrainingMetric | hand-written parametric curves + noise for 3 fake runs × 200 updates (episode_return, mean_lifespan, policy_entropy, value_loss, approx_kl, population). **No training happened.** |
| `SYNTHETIC_simulation_events.parquet` | SimulationEvent (+ `data_label`) | the mock gridworld (`mocks/`, task `reproduction` with communication, inventory actions and attack on) driven by the uniform-random baseline; event types `consume`, `give`, `attack`, `emit`, `death` |
| `SYNTHETIC_birth_events.parquet` | BirthEvent (+ `data_label`) | same mock run; initial agents at tick 0 (no parent) and reproduction births with `parent_id` |
| `SYNTHETIC_world_snapshots.parquet` | WorldSnapshot (+ `data_label`) | same mock run, every 16 ticks; terrain = walls, resources = food `[H][W][1]`, visual state = energy |
| `SYNTHETIC_world_interventions.parquet` | WorldIntervention (+ `data_label`) | two hand-written example rows |

Read with `contracts.schemas.read_table(kind, path)`, which validates the contract columns.
Action events (`consume`, `give`, `attack`, `emit`) carry the tick of the observation the
action was chosen from; `death` carries the tick after the step.
