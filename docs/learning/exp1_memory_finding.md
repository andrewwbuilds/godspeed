# Experiment 1 memory finding: recurrent vs feedforward on a task where a blind commitment loses

The M2 ladder ended in a null that turned out to be a property of the preset: on `cue_memory` two
equidistant sites and food only at the cued one give a cue-blind policy an expected success of
exactly 0.5, and every learned arm found that commitment and stopped there — perfect site-commit
policies scoring 1.000 on the episodes cued to their site and 0.000 on the rest. The ladder was
therefore measuring how often a habit got installed, not memory (`and27_cue_gate.md`, and the
cue-split measurement in `benchmarks/learning/and27_cue_split.py`). This is the task that fixes
that, and the result on it.

## Task: `cue_memory_switch`

5x11 grid, agent starts at the bottom centre. Three candidate sites on the top row, at columns 1, 5
and 9 — each exactly **4 moves** from spawn. A cue at tick 0 marks the site holding the single food
unit. At `cue_switch_tick = 15` a **fresh cue names a different site** and the food relocates there
on that tick; MOVE unlocks at tick 2, so the agent can start walking on the first cue and has to
redirect. Horizon 30 ticks. CONSUME on a site other than the currently cued one costs the trial.

Scripted ceilings, measured on one identical episode set (4 episodes x 512 worlds, seeds 6000+),
not assumed:

| strategy | success | why |
|---|---|---|
| follows the latest cue (privileged) | **1.000** | the current site always holds the food |
| commits to a fixed site, reads no cue | **0.345** | correct only in the 1/3 of episodes cued there |
| remembers the first cue only | **0.000** | the second cue never names the first site |
| uniform random valid action | 0.002 | — |

The gate: a blind commitment scores 0.345, which is the analytic 1/3, and a cue-follower scores
1.000 on the same episodes. Nothing about the task depends on which site a blind policy picks,
because all three are equidistant — the layout was corrected for exactly this reason after an
asymmetric pilot, whose runs are kept under tag `AND27-switch-u240` and are superseded.

## Confirmatory contrast

`c_ff_ppo` vs `d_gru_ppo`, seeds 1000-1004, 32 worlds, 240 and 960 updates (983,040 and 3,932,160
agent-steps per run), tag `AND27-switch2-*`. Unit = run. Success = episode `food_consumed > 0`;
95 % bootstrap over the five runs.

| budget | arm | train success | held-out | per-run train |
|---|---|---|---|---|
| 240 | feedforward | 0.300 [0.000, 0.650] | 0.281 | 0.000, 0.875, 0.000, 0.625, 0.000 |
| 240 | **recurrent** | **0.750 [0.694, 0.812]** | 0.706 | 0.844, 0.719, 0.656, 0.812, 0.719 |
| 960 | feedforward | 0.512 [0.212, 0.800] | 0.512 | 0.812, 0.875, 0.000, 0.625, 0.250 |
| 960 | **recurrent** | **0.863 [0.781, 0.944]** | 0.787 | 0.875, 1.000, 0.875, 0.844, 0.719 |
| — | scripted cue-follower | 1.000 | — | — |
| — | scripted blind commit | 0.345 | — | — |

**Paired recurrent-minus-feedforward, per run:**

| budget | difference | 95 % bootstrap | what happened to each arm |
|---|---|---|---|
| 240 | **+0.450** [0.112, 0.756] | excludes 0 | feedforward 3/5 seeds at 0.000 |
| 960 | **+0.350** [0.125, 0.631] | excludes 0 | feedforward +0.212 [0.000, 0.538], recurrent +0.112 [0.019, 0.219] |

The advantage **survives the higher budget and does not close**: the feedforward arm does improve
(+0.21, from 0.30 to 0.51) but the recurrent arm improves too (+0.11, from 0.75 to 0.86) and lands
near the 1.000 ceiling. At 960 updates the recurrent arm is at five of five seeds between 0.72 and
1.000, while the feedforward arm still holds two seeds at or near zero. This is the opposite of the
`cue_memory` ladder, where the two arms were statistically indistinguishable at every rung.

**Per-cue strata** (by the site the *second* cue names), which the equidistant layout makes
comparable:

| budget | arm | cued site 1 | cued site 5 | cued site 9 |
|---|---|---|---|---|
| 240 | feedforward | 0.257 | 0.400 | 0.227 |
| 240 | recurrent | 0.546 | 0.945 | 0.703 |
| 960 | feedforward | 0.337 | 0.800 | 0.427 |
| 960 | recurrent | 0.673 | 1.000 | 0.854 |

Both arms do best when the second cue names the centre site and worst on a corner, at every
budget, and the reason is redirect cost rather than observation: the agent has already walked
towards the first cue by the time the second appears, and a corner-to-corner redirect costs 8 of the
15 post-switch ticks while a redirect into the centre site costs 4. This gradient is identical for
both arms — same layout, same seeds, same observation construction (measured: the cue is inside the
agent's 11x11 window at spawn for all three sites, so nothing is clipped) — so it can lower the
success an arm achieves on corner-cued episodes but cannot manufacture a difference between the
arms. It compresses both, and the recurrent arm still separates.

## What this settles

* **PPO conditions on the cue when not conditioning is clearly worse.** Both arms beat the 0.345
  blind ceiling at 960 (0.51 and 0.86); at 240 only the recurrent arm does.
* **The recurrent arm's advantage is a memory effect.** It appears exactly on the task where
  commitment stops paying, it is large (+0.35 to +0.45 per run), it excludes zero at both budgets,
  and it is absent on the `cue_memory` preset where a commitment already scores 0.5.
* **The earlier ladder's null was the preset, not the architecture.** On `cue_memory` the
  GRU-minus-feedforward contrast was +0.106 [0.000, 0.281] at 240 updates, with every committing run
  scoring 1.000/0.000 across cue halves. Any memory claim from that preset was unmakeable in
  principle, not merely unproven.

## Future work (named, not started)

The residual gap between the recurrent arm (0.86) and the cue-follower script (1.000) is an
exploration question rather than a budget one: the arm reads the cue in every seed by 960 updates
and still loses roughly one episode in seven. Hypotheses in cheap-first order: entropy coefficient
(the sweep's `hp*` runs show the sensitivity), initialisation, and population-based search over
seeds, which the evolution thread already has. Also open: the observation-window effect on the
corner sites above, which an 11-wide window or a wider-cued layout would isolate.

## Limits

One delay (15 ticks), one horizon (30), one layout, five seeds per arm, two budgets. Success is a
single bit per episode, so the unit is the run and the intervals are wide. The pilot on the
asymmetric layout is retained in the tree under tag `AND27-switch-u240` for the record but is not
part of any number above.
