# Experiment 1 (first pass): survival adaptation on the mock, 5 seeds

Status: first honest result on the mock gridworld (`mocks/`), **not** Engineer 1's simulation.
Everything below is measured; commands and seeds are given. SYNTHETIC data is not involved.

```bash
python -m experiments.survival_baselines --task food_collection --seeds 0 1 2 3 4 \
    --updates 40 --out experiments/results/survival_food_collection.json
python -m experiments.survival_baselines --task partial_observability --seeds 0 1 2 3 4 \
    --updates 40 --out experiments/results/survival_partial_observability.json
```

Design. Arms: **recurrent PPO** (GRU 64, `SMALL` controller, 114,544 params), **feedforward
PPO** (same encoders, GRU replaced by a Dense layer, 85,680 params), **random** (masked uniform,
`agents.baselines.random_policy`), **HEURISTIC BASELINE** (privileged: reads the true food map
and walks to the nearest food, `agents.baselines.heuristic_policy`). Reward: `survival`
(0.01 per tick alive + clipped energy delta − 1.0 on death). 40 PPO updates x 16 worlds x 8
slots x 128-tick rollouts = 655,360 slot-steps per run; lr 3e-4, gamma 0.99, GAE 0.95, clip
0.2, entropy 0.01, 4 epochs x 4 minibatches, seq_len 32. Evaluation: 32 fresh worlds per run for
one episode (256 ticks), evaluation seeds 10000 + run seed (disjoint from training seeds).
The unit is one independent run: a training seed for the learned arms, an evaluation seed for
the baselines. CIs are t intervals with df = n − 1 = 4.

## Results (mean ± 95% CI over 5 runs)

### `food_collection` (fully observable, food regrows)

| arm | food per slot per episode | mean alive fraction | final alive fraction | deaths per world | mean lifespan (ticks) |
|---|---|---|---|---|---|
| recurrent PPO | **30.78 ± 2.27** | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 256.0 ± 0.0 |
| feedforward PPO | **31.79 ± 0.65** | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 256.0 ± 0.0 |
| random | 1.92 ± 0.19 | 0.419 ± 0.017 | 0.029 ± 0.013 | 7.77 ± 0.11 | 107.3 ± 4.3 |
| heuristic (privileged) | 26.11 ± 0.75 | 0.990 ± 0.004 | 0.966 ± 0.009 | 0.275 ± 0.075 | 253.3 ± 1.1 |

### `partial_observability` (food visible to each agent with probability 0.2 per tick)

| arm | food per slot per episode | mean alive fraction | final alive fraction | deaths per world | mean lifespan (ticks) |
|---|---|---|---|---|---|
| recurrent PPO | **3.04 ± 1.04** | 0.510 ± 0.080 | 0.118 ± 0.100 | 7.056 ± 0.800 | 130.4 ± 20.5 |
| feedforward PPO | **1.96 ± 1.21** | 0.419 ± 0.099 | 0.048 ± 0.092 | 7.612 ± 0.736 | 107.3 ± 25.3 |
| random | 0.48 ± 0.04 | 0.285 ± 0.004 | 0.000 ± 0.000 | 8.000 ± 0.000 | 72.9 ± 1.0 |
| heuristic (privileged) | 7.30 ± 0.20 | 0.714 ± 0.004 | 0.417 ± 0.006 | 4.662 ± 0.051 | 182.9 ± 1.1 |

Wall clock on this 4-vCPU CPU-only machine: 1,745 s (recurrent, food_collection), 1,457 s
(feedforward), 1,523 s / 1,419 s (partial observability), ~20 s per baseline arm.

## What the numbers say

1. **Both learned arms learn survival.** On `food_collection` they go from random's 1.92 food
   per slot to ~31 and keep every agent alive for the whole episode, against 0.03 of slots alive
   for the random baseline. Learning works in minutes of CPU time, from random initialization,
   with no scripted behaviour and no pretrained weights.
2. **On the fully observable task, recurrence does not help** (30.78 vs 31.79, CIs overlap;
   the feedforward arm is even slightly better as a point estimate). This task needs no memory.
3. **On the partially observable task, recurrence is ahead** (3.04 vs 1.96 food per slot;
   +55% on the point estimate) with heavily overlapping CIs at n = 5. Paired per-seed
   differences (recurrent − feedforward, same seed): +1.05, +1.62, +0.76, +1.32, +0.68 — 5/5 in
   the same direction, mean +1.09 food/slot. On `food_collection` the same pairing gives −0.19,
   −2.80, −2.05, −0.20, +0.20 (1/5 in favor of recurrence). Directionally consistent, **not** a confirmed effect at this sample size; a
   confirmatory n = 10 run with a pre-registered Welch/MWU contrast is the next step
   (implementation plan §2, H1.2).
4. **The learned policies beat the privileged heuristic on `food_collection`** (30.78 vs 26.11)
   but are far behind it on `partial_observability` (3.04 vs 7.30). The heuristic reads the true
   food map every tick, which is exactly the information the partial-observability task hides;
   the gap there measures how much of the task still depends on memory the learned policy has
   not acquired in 655K slot-steps. It is a baseline comparison, not a claim about ceilings.
5. **Nobody dies of starvation in either learned arm on `food_collection`**, so lifespan is
   fully censored at 256 ticks and RMST (= 256) is the only lifespan statistic with information
   there. The `eval_episode` export carries `censored` for this reason.

## Threats to validity

- Mock environment (`mocks/`): small grid, one resource, no reproduction pressure. Numbers do
  not transfer to Engineer 1's simulation.
- 40 updates is a budget set by CPU time, not a tuning result; no hyperparameter search was run
  (one config, chosen from the brief's defaults, with `lr` and layout in `SMALL` for the small
  controller). The heuristic's 0.05 exploration rate was not tuned either.
- n = 5, so only large effects are detectable (implementation plan §0 power analysis).
- The learned arms are evaluated with sampled actions (the primary protocol), so their reported
  numbers include policy stochasticity.
