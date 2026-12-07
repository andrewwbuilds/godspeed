# A memory gate a blind commitment cannot pass: `cue_memory_switch`

Why this exists: on `cue_memory` the learned arms converge to a perfect site-commit policy — success
1.000 on the episodes whose cue matches the committed site and 0.000 on the rest — so the ladder
measured how often that habit was installed, not memory (`and27_cue_gate.md`, and the
cue-split measurement in `benchmarks/learning/and27_cue_split.py`). This preset makes the blind
commit strictly suboptimal by construction, gates on scripted policies, and then asks the one
learning question that matters: **does PPO condition on the cue at all when not doing so is
clearly worse?**

## The episode

Three candidate sites on the top row (columns 0, 5, 10 of a 5x11 grid), agent starts at the bottom
centre. A cue at tick 0 marks the site holding the single food unit; a second cue at
`cue_switch_tick = 15` marks a **different** site and the food relocates there on that tick. MOVE
unlocks at tick 2, so the agent can begin walking on the first cue and has to redirect when the
second appears; the horizon is 30 ticks. CONSUME at a site other than the currently cued one still
costs the trial.

Analytic ceilings, before anything was run:

| strategy | ceiling | because |
|---|---|---|
| follows the latest cue | **1.000** | the current site is always the one with food |
| commits to a fixed site | **1/3** | it is the current site only in the 1/3 of episodes cued there |
| remembers only the first cue | **0.000** | the second cue never names the first site |
| uniform random | ~0 | four actions of which CONSUME must happen on the right cell |

## Gate, measured on one episode set

`benchmarks/learning/and27_cue_gate.py`, 4 independent episodes x 512 worlds (2048 episodes),
seeds 6000+, the identical episode set for all four policies:

| scripted policy | success | analytic |
|---|---|---|
| follows the latest cue (privileged) | **1.000** (0.000) | 1.000 |
| commits to site 0, reads no cue | **0.345** (0.017) | 0.333 |
| remembers the first cue only | **0.000** (0.000) | 0.000 |
| uniform random valid action | 0.002 (0.002) | ~0 |

The gate the Captain set: a blind commit must score <= 0.35 and a cue-conditioned script >= 0.9.
Both hold with the same episodes, and the measured numbers land on the analytic ceilings, so the
gap between the two strategies is a property of the task rather than of a script's luck.

## Learning check

The confirmatory contrast (240 and 960 updates, both arms, equidistant layout, tag
`AND27-switch2-*`) is written up in `exp1_memory_finding.md`, with the per-cue strata and the
scripted ceilings above as its reference points. An earlier pilot on an asymmetric layout (tag
`AND27-switch-u240`) is retained in the tree for the record and is not cited.
