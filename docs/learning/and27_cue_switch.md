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

`c_ff_ppo` and `d_gru_ppo`, `cue_memory_switch`, D = 16, 240 updates, 32 worlds, seeds 1000-1004
(run tag `AND27-switch-u240`), scored with the cue-split analysis against the **second** cue, the
one that decides the episode:

| arm | train success (95 % bootstrap over 5 runs) | held-out | per-run train |
|---|---|---|---|
| `c_ff_ppo` (feedforward) | 0.538 [0.281, 0.681] | 0.506 | 0.688, 0.031, 0.656, 0.625, 0.688 |
| `d_gru_ppo` (recurrent) | **0.712 [0.669, 0.744]** | 0.681 | 0.750, 0.719, 0.750, 0.625, 0.719 |
| scripted cue-follower | 1.000 | — | — |
| scripted blind commit | 0.345 | — | — |

Paired GRU-minus-feedforward: **+0.175 per run, 95 % bootstrap [0.025, 0.431]** — the recurrent arm
is ahead on four of five seeds.

Both arms clear the blind-commit ceiling by a wide margin (feedforward +0.19, recurrent +0.37 over
the 0.345 a scripted commit scores on the same episode set), so **PPO does condition on the cue when
not conditioning is clearly worse** — the question this gate was built to ask. Neither arm comes
close to the cue-following ceiling of 1.000, so conditioning is partial: the recurrent arm averages
roughly two-thirds of what a two-line script achieves with the same information.

The per-cue stratum rates are less informative than they look and are not evidence of commit
behaviour here: the centre site is 4 moves from the start and the two corner sites 5, so a
cue-following arm scores more often when the second cue names the centre. The comparable statistics
are the overall rates against scripted policies scored on the identical episodes.


## What it means

On the `cue_memory` family, a cue-blind commitment is optimal-adjacent (expected 0.5) and every
learned arm found it, so no memory claim could be made. With the switch gate, non-conditioning is
worth 0.345 and cue-following 1.000, and now the arms move: to 0.71 (recurrent) and 0.54
(feedforward). The task change converted an ambiguous null into a measurable difference, and the
recurrent advantage is the first contrast in this experiment that points at the thing the ladder was
supposed to measure.

Two things stay open, both named rather than pursued:

* **The residual gap to 1.000.** Neither arm is at the scripted ceiling, so there is headroom that
  is not about whether the cue is used but about how reliably it is used after the switch. The next
  lever is exploration-side (entropy, initialisation, population-based search over seeds), not more
  budget — at 240 updates the arms already read the cue in four or five of five seeds.
* **The corner/centre travel asymmetry.** It is why stratum-level rates differ, and a symmetric
  layout (equidistant sites) is the cleaner design if this preset is promoted to a confirmatory
  cell.

Also note what this does *not* show: it is one budget (240 updates), one delay, five seeds per arm,
and a single episode design. It is evidence that the gate works and that PPO conditions when it has
to, not a memory measurement at the standard of the confirmatory protocol.

