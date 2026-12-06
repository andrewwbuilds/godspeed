# AND-27 and AND-28: preset fixes and the pre-registered protocol

Both issues' presets were changed in `mocks/tasks.py` (contract-neutral: Observation, Action and
StepInfo are untouched) and validated against the baselines before any training was spent.
Preset changes and their validation are recorded in `mocks/README.md`.

## AND-27: `cue_memory`, starvation offset

| | before | now |
|---|---|---|
| horizon | `D + 16` | `D + 16` |
| starve at | `D + 12` | `D + 15` |
| ticks available after the reveal | 12 | 15 |
| moves needed to a site | 4 (diagonal) | 4 (diagonal) |

At `D = 64` the old budget killed the agent at tick 76 of 80, leaving 12 post-reveal ticks and
producing 0.000 success in every arm — an untestable delay. Measured on the re-fixed preset,
16 episodes per cell, seeds 5000+:

| D | random success / mean lifespan / censoring | heuristic success / mean lifespan / censoring |
|---|---|---|
| 4 | 0.000 / 20.0 / 0.00 | 1.000 / 20.0 / 1.00 |
| 16 | 0.000 / 32.0 / 0.00 | 1.000 / 32.0 / 1.00 |
| 64 | 0.000 / 79.0 / 0.00 | 1.000 / 80.0 / 1.00 |

Random still never reaches a site, the privileged heuristic always does, and at `D = 64` a
non-foraging agent now dies on tick 79 rather than 76 — the delay is testable.

**Ladder protocol.** `cue_memory`, `D = 16`, arms `c_ff_ppo` and `d_gru_ppo`, 5 seeds
(1000-1004), three budgets at `--worlds 32`:

| rung | `--updates` | agent-steps per run | multiple of the confirmatory budget |
|---|---|---|---|
| 1x | 60 | 245,760 | 1x |
| 4x | 240 | 983,040 | 4x |
| 16x | 960 | 3,932,160 | 16x |

Plus one `D = 64` cell per arm at 16x, to answer "does the longer delay become testable?".
Success = at least one food unit eaten in the episode; chance = 0.5 for a memoryless policy that
commits to a site. The fitted curve is success vs log(agent-steps) with a 95 % bootstrap interval
over runs, and the verdict is stated as "budget artefact" (still rising at 16x) or "real limit"
(flat well below the clause).

## AND-28: `delayed_reward_hard`

| parameter | `delayed_reward` (easy) | `delayed_reward_hard` |
|---|---|---|
| `food_delay` | 10 | **100** |
| `energy_decay` | 0.005 | 0.007 |
| `food_energy` | 0.25 | 0.25 |
| food | 24 / 24, spawn 0.5 | **4 / 12, spawn 0.15** |
| gamma^delay at 0.99 / 0.995 / 0.999 | 0.90 / 0.95 / 0.99 | **0.37 / 0.61 / 0.91** |

The delay now exceeds `1/(1-gamma)` for `gamma <= 0.99`, so the discount actually changes the
value of eating, and energy is tight enough that even a competent forager dies before the
horizon. Selected from a 24-cell validation sweep over `energy_decay {0.005, 0.007, 0.009}` x
`food_energy {0.15, 0.25}` x `spawn_prob {0.05, 0.15}` x `initial_food {4, 8}`, scored on the
heuristic baseline (16 episodes each, seeds 6000+). The chosen cell:

| baseline | mean lifespan (of 256) | censoring | food per agent |
|---|---|---|---|
| heuristic (privileged) | 154.2 | **0.13** (< 0.2 as required) | 4.42 |

With `energy_decay = 0.009` every baseline dies at exactly tick 89 regardless of food — the
100-tick delay then pays out after death, which is why that end of the grid is degenerate and was
not chosen.

**Protocol.** arms `c_ff_ppo` and `d_gru_ppo`, gamma in {0.99, 0.995, 0.999}, 5 seeds
(1000-1004), 40 updates x 16 worlds x 8 slots x 128-tick rollouts = 655,360 agent-steps per run,
plus `a_random` and `b_heuristic` for reference. Primary DV: lifespan RMST to tau = 256 with a
bootstrap interval over runs; the ranking is reported only if the intervals separate, otherwise
it is a stated null.

## AND-27 follow-up: the memory-requirement gate

Recorded after the ladder's control arm: see `and27_cue_gate.md` for the measurement and
`mocks/README.md` for the presets. Two additions, both contract-neutral (no channel, action or
`StepInfo` change):

* `cue_wrong_site_penalty` (default 0) — energy per tick while an agent stands on the decoy site;
  used by the new `cue_memory_gated` preset at 0.05. `cue_memory` itself is frozen.
* `cue_every_tick` (default False) — keeps the cue lit for the whole episode; used by the new
  `cue_memory_visible` preset for the learnability diagnosis.

The gate is a property of the episode design, not of these parameters: with two equidistant,
equally cued sites and food only at the cued one, a policy without the cue is capped at 0.5
success however the presets are tuned. Measured ceilings (scripted policies, seeds 6000+, 4 x 512
episodes): privileged 1.000, blind 0.489, random 0.001 — so memory is required and sufficient, and
the ladder's learned arms sit at or below the blind ceiling.
