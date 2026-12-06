# Criterion 2.8: memory on M2 (cue_memory) — design, preset fix, protocol

Status: preset fixed and validated on 2026-12-06 (Captain ruling on the first null result);
the confirmatory runs are exported under `benchmarks/learning/results/exp1/`.

## What went wrong first

The original `cue_memory` preset (`energy_decay=0.005`, `max_steps=32`, `initial_energy=0.5`)
never killed an agent inside an episode: 32 ticks cost 0.16 energy of 0.5. Under the brief's
primary survival reward (`0.01` per tick alive + clipped energy delta − `1.0` on death) the only
consequence of eating was a one-off `+0.1` energy reward, so nothing pushed the agent toward the
cued site, and both GRU and feedforward arms measured 0.0 success (5 seeds, 100 updates,
`experiments/results/memory_cue_d16.json`). Adding starvation alone (`energy_decay=0.02`) killed
every agent at ~tick 30 — before it could walk the 4 cells to a site after a 16-tick reveal
delay — and still measured 0.0.

## The fixed preset (contract-neutral)

`mocks/tasks.py` now derives the M2 energy budget from the reveal delay D:

| quantity | value | why |
|---|---|---|
| horizon | `D + 16` | 12 ticks of starvation margin plus 4 ticks of slack |
| `energy_decay` | `initial_energy / (D + 12)` | the agent starves at exactly tick `D + 12` without food |
| distance to either site | 4 diagonal moves from the start cell `(H−1, W/2)` | reachable within 12 ticks of the reveal |
| food energy | 0.25 | one CONSUME leaves enough energy to pass the horizon |

At D ∈ {4, 16, 64} the starvation tick is 16 / 28 / 76 for horizons 20 / 32 / 80. Measured
baselines on this preset (32 episodes each, evaluation seeds 5000+):

| D | random success | heuristic (HEURISTIC BASELINE) success |
|---|---|---|
| 4 | 0.000 | 1.000 |
| 16 | 0.000 | 1.000 |
| 64 | 0.000 | 1.000 |

A random walk practically never reaches a site inside 12 ticks, and the privileged heuristic
always does. Chance for a *memoryless learned* policy is therefore 0.5, not 0: a memoryless
policy can at best commit to one site ("always go left") and be right half the time. The
criterion is that the reward structures make the cue worth remembering, which it now is.

## Protocol

- Arms: `c_ff_ppo` (feedforward, same encoders, Dense core) and `d_gru_ppo` (GRU 64), everything
  else equal; `a_random` and `b_heuristic` as references.
- D ∈ {4, 16, 64}; 5 seeds per arm and D; 100 updates x 64 worlds x 1 slot x 128-tick rollouts.
- Evaluation: 32 episodes x 1 slot per distribution, sampled actions, episode seeds 1000+ and
  5000+ (held-out = wider maze).
- **Success** = at least one unit of food eaten in the episode, read from the exported
  `eval_episode` table (`food_consumed` summed per episode > 0). The primary DV of the
  confirmatory analysis stays lifespan RMST; success is the memory-specific measure.
- Reported statistic: success rate per run, mean over runs, with a 95% bootstrap interval over
  runs. A GRU advantage is only called out if the intervals separate; otherwise it is reported
  as inconclusive, not as null and not as a claim that "memory helps".

## Known confound

The GRU arm has more parameters (114,544 vs 85,680) and a different core, so a GRU advantage is
"memory or capacity". A capacity-matched control (GRU with the same parameter count as the
feedforward arm) is the follow-up if the effect is large enough to be worth confirming.
