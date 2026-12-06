# experiments/ — learning experiments (Engineer 2)

Every number reported from these scripts is produced by the command shown, with its seed and
config saved next to it in `experiments/results/*.json`. The experimental unit is one
independent run (a training seed for learned arms, an evaluation seed for baselines); agents
inside a world are not independent samples. Results are computed on the `mocks/` gridworld,
which is a learning-development mock, not Engineer 1's simulation.

| script | what it measures | results |
|---|---|---|
| `survival_baselines.py` | Experiment 1 first pass: recurrent PPO vs feedforward PPO vs random vs HEURISTIC BASELINE on `food_collection` and `partial_observability`, 5 seeds per arm, mean ± 95% CI (t, df = n−1) per run-level metric | `results/survival_food_collection.json`, `results/survival_partial_observability.json` |
| `memory_cue.py` | Implementation-plan criterion 2.8: GRU vs feedforward on M2 `cue_memory` (cue at t=0, MOVE masked for D ticks, 50% chance), success = food eaten in the episode | `results/memory_cue_d16.json` |

```bash
python -m experiments.survival_baselines --task food_collection \
    --seeds 0 1 2 3 4 --updates 40 --out experiments/results/survival_food_collection.json
python -m experiments.survival_baselines --task partial_observability \
    --seeds 0 1 2 3 4 --updates 40 --out experiments/results/survival_partial_observability.json
python -m experiments.memory_cue --delay 16 --seeds 0 1 2 3 4 --updates 100 \
    --out experiments/results/memory_cue_d16.json
```

Evaluation is on fresh worlds with evaluation seeds `10000 + run seed`, disjoint from the
training seeds. Learned arms are evaluated with their config's `num_worlds` replaced by
`--eval-worlds` (32 by default), greedy-free (sampled, not argmax) so the reported numbers
include the policy's own stochasticity.
