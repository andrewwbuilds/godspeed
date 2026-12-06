# The M2 memory-requirement gate (`cue_memory` / `cue_memory_gated`)

Why this exists: the AND-27 ladder reported 0.275 train success for the memoryless feedforward arm
on `cue_memory`, which reads as "the task does not really need memory". This gate measures the
memoryless ceiling instead of assuming it, and adds the costly-wrong-guess variant the Captain
asked for. Headline: **the task already requires memory — a policy without the cue is capped at
0.5 by construction and measures 0.489 — so the ladder's failure is not a missing memory
requirement.** The penalty changes what a wrong guess costs, not who can succeed.

## The gate is arithmetic, not a knob

`cue_memory` puts two sites in the top corners, equidistant from the start cell (4 diagonal moves),
with food only ever at the site the tick-0 cue marks, and the cue site sampled 50/50 per episode. A
policy that never reads the cue must commit to one site (or mix between them), so it succeeds only
on the episodes whose cue matches its choice: **ceiling 0.5, for any memoryless learner, at any
budget**. No preset change can lower that ceiling below 0.5, because the episode set is symmetric.
The only way the gate can fail is if the *memory* ceiling is also near 0.5 — i.e. if knowing the cue
does not help. It does: the privileged heuristic scores 1.000.

## Measured ceilings

`benchmarks/learning/and27_cue_gate.py`, 4 independent evaluation episodes of 512 worlds each
(2048 episodes per cell), success = the episode's `food_consumed > 0`; mean over episodes with the
standard deviation across the 4 episodes in parentheses. Seeds 6000+.

| preset | D | privileged (reads the cue) | blind (fixed site, no cue) | random |
|---|---|---|---|---|
| `cue_memory` | 16 | 1.000 (0.000) | **0.489** (0.018) | 0.001 (0.001) |
| `cue_memory` | 64 | 1.000 (0.000) | **0.489** (0.018) | 0.001 (0.002) |
| `cue_memory_gated` | 16 | 1.000 (0.000) | **0.489** (0.018) | 0.001 (0.001) |
| `cue_memory_gated` | 64 | 1.000 (0.000) | **0.489** (0.018) | 0.001 (0.002) |

Mean lifespan in ticks, same cells — the only quantity the wrong-site penalty moves:

| preset | D | privileged | blind | random |
|---|---|---|---|---|
| `cue_memory` | 16 | 32.0 | 31.5 | 31.0 |
| `cue_memory_gated` | 16 | 32.0 | **26.9** | 31.0 |
| `cue_memory` | 64 | 80.0 | 79.0 | 78.0 |
| `cue_memory_gated` | 64 | 80.0 | **74.4** | 78.0 |

0.489 is the 0.5 ceiling less the blind policy's own 5 % exploration noise (it is also the exact
fraction of 512-world episodes whose cue matched the committed site); the two presets agree to
three decimals, which is the point — the gate is met in both.

## What this says about the ladder

The two learned arms, same task, 5 seeds: feedforward 0.275 [0.081, 0.469] and GRU 0.381
[0.188, 0.512] train success at 16x. Both sit **at or below** the 0.489 memoryless ceiling, and the
GRU's interval spans it. So neither arm demonstrably used the cue; the recurring "0.275 means the
task is too easy" reading was backwards, since 0.275 is what wandering looks like, not what a blind
learner looks like. The correct statement of the AND-27 limit is therefore sharper than "budget did
not help": at 16x the arm had not learned the approach-with-memory policy that is worth 1.000 and
capturable by a two-line scripted rule.

## `cue_memory_gated`

New preset, added because `cue_memory` is frozen (its numbers are committed in andrewwbuilds/godspeed#35).
Identical geometry, cue, horizon and energy derivation, plus `cue_wrong_site_penalty = 0.05` per
tick on the decoy site (per-tick decay is 0.0161, so standing on the wrong site is the most
expensive thing an agent can do). Both sites remain equidistant and equally cued; only the cued
site yields food; the cued site charges nothing. Recorded in `mocks/README.md`.

The penalty does not and cannot move the memoryless ceiling — the table above shows it does not —
but it makes a wrong guess cost ~5 ticks of life rather than nothing, so a ladder on the gated
preset measures memory *and* penalises guessing, which is what the Captain's spec asked for.

Memorised-policy check on the gated preset: `c_ff_ppo`, D = 16, 960 updates, 32 worlds, seeds
1000-1004 (run tag `AND27-gate-d16-u960`, 3,932,160 agent-steps per run, 1,900-1,999 s per run):

| arm | train success | held-out success | per-run train |
|---|---|---|---|
| `c_ff_ppo` on `cue_memory_gated` | **0.087 [0.000, 0.225]** | 0.087 [0.000, 0.206] | 0.000, 0.062, 0.000, 0.375, 0.000 |
| `c_ff_ppo` on `cue_memory` (same budget) | 0.275 [0.081, 0.469] | 0.144 [0.006, 0.325] | see `exp1_ladder_and27_ff.md` |

So the gate clears by a wide margin on the learned arm too — 0.087 against the 0.6 threshold and
against a 0.489 blind ceiling, with four of five seeds at or near zero — and the penalty does not
create a shortcut an arm could ride: the same feedforward network scores *lower* on the gated
preset than on the ungated one, which is what "guessing now costs something" should look like.
