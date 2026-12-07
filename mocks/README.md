# mocks/ — mock multi-agent gridworld (learning development only)

> **This is a small mock for developing and testing the learning stack. It is NOT a production
> simulation and must not grow into one.** Engineer 1 owns the world simulation; this mock only
> emits the contract types (`contracts/`, schema 0.1.0) so Engineer 2 can build and validate
> controllers, PPO and evolution before the real simulation lands. Shared with Engineers 1 and 3.

Pure JAX, functional and fully jittable/vmappable. One world has `A = num_slots` agent slots;
batches are `[W worlds, A slots, ...]`.

```python
import jax
from mocks import make_env
from agents.baselines import random_policy

env = make_env("food_collection", num_slots=32, initial_agents=32)
state, obs, info = env.reset_batch(jax.random.key(0), num_worlds=16)  # [16, 32, ...]
action = random_policy(jax.random.key(1), obs)
state, obs, info, final_obs = env.step_autoreset_batch(state, action, jax.random.key(2))
```

- `reset(key)`, `step(state, action, key)`: single world, no auto-reset.
- `step_autoreset(state, action, key)` → `(state, obs, info, final_obs)`: resets a world when it
  hits `max_steps` (or is extinct with no birth mechanism). `final_obs` is the pre-reset
  observation, the bootstrap target for `truncated` slots.
- `reset_batch / step_batch / step_autoreset_batch`: the same, vmapped over worlds.
- `refresh(state)`: recompute obs/masks after hand-editing a state (fixtures, tests).
- `world_done(state)`.

## No reward in the env

The env returns no reward. `StepInfo` carries only primitive physical quantities: `alive,
agent_id, born, energy, age` (occupant of the returned obs) and `terminated, truncated,
energy_delta, food_consumed` (transition of the agent that acted). Reward functions live in
`learning/rewards.py` (owned by the learning/PPO workstream). Privileged env state used by
baselines or by learning-side experiments (e.g. `EnvState.seer`, `patch_center`, `cue_site`,
`parent_id`) is not part of any observation.

## Physics (primitive on purpose)

- Energy in `[0, max_energy]`; each tick costs `energy_decay`, plus `move_cost` per successful
  move, `comm_cost` per non-silent emission, `attack_cost` per attack and damage received.
- CONSUME on a food cell eats 1 unit and restores `food_energy` (or `food_delay` ticks later in
  the delayed-reward task). CONSUME on an empty cell eats from inventory if carrying food.
- Death when energy reaches 0 (`terminated`, slot becomes empty, `agent_id = -1`).
- Agents may share cells. Contested food on one cell goes to takers in a fresh random priority
  order each tick (no slot bias).
- Births go into the lowest-index slot that was empty at the start of the tick (or also freed
  this tick when `rebirth_same_tick=True`), always with a new, never reused `agent_id`.
  Mechanisms: periodic spontaneous birth (`birth_interval`) and the M6 reproduction rule
  (`reproduction=True`: a living agent with energy ≥ `reproduce_threshold` pays
  `reproduce_cost` and an offspring with `offspring_energy` appears on its cell in a free slot,
  `EnvState.parent_id` set; the cost shows in the parent's `energy_delta`).
- Food respawns by `food_spawn_attempts` random draws per tick with probability
  `food_spawn_prob` onto empty non-wall cells while total food < `max_food`.
- Invalid actions (under the mask returned with the obs) are executed as the default NOOP
  action.

## Action semantics

| action | target | direction | parameter | effect |
|---|---|---|---|---|
| NOOP | NO_TARGET | NONE | 0 | nothing |
| MOVE | NO_TARGET | 8 compass dirs (blocked by walls/bounds) | 0 | move one cell |
| CONSUME | NO_TARGET | NONE | 0 | eat 1 food unit on own cell, else from inventory |
| PICKUP | NO_TARGET | NONE | 0 | take 1 food unit into inventory (multi_agent only) |
| DROP | NO_TARGET | NONE | amount−1 | drop `min(p+1, inventory)` units on own cell (multi_agent) |
| GIVE | nearby agent within `interact_range` | NONE | amount−1 | transfer `min(p+1, inventory)` units; receiver overflow above capacity is lost (multi_agent) |
| ATTACK | nearby agent within `interact_range` | NONE | 0 | target loses `attack_damage` energy (multi_agent) |
| MANIPULATE | — | — | — | never valid in the mock |

Masks never leak hidden information: where food is hidden from an agent, CONSUME (and PICKUP)
stay valid regardless of whether food is under it. Non-silent symbols are valid iff
`comm_enabled` and energy ≥ `comm_cost`. Empty slots get the sentinel mask (NOOP only).

## Observation layout (mock-specific meanings within the contract shapes)

`spatial_grid [11, 11, 8]`, agent at `[5, 5]`, row 0 = north:

| ch | meaning |
|---|---|
| 0 | wall (1 also outside the world) |
| 1 | outside the world |
| 2 | food units / 4, clipped to 1 (zero where food is hidden from this agent this tick) |
| 3 | other living agents on the cell / 4, clipped |
| 4 | other agents on the cell that emitted a symbol last tick / 4, clipped |
| 5 | self marker (1 at centre) |
| 6 | cue_memory: cue, 1 at the real food site at tick 0 only |
| 7 | cue_memory: both candidate food sites |

`biological_state [8]`: 0 energy / max_energy, 1 hydration (constant 1, not modelled), 2 health
(constant 1, not modelled), 3 age / max_steps (clipped), 4 last energy_delta / food_energy
(clipped to [−1, 1]), 5 can-move flag (0 for immobile speakers), 6–7 zero.

`inventory [8]`: 0 food units / inventory_capacity, 1–7 zero.

`nearby_agents [8, 16]` (living agents within Chebyshev 5, nearest first, ties by slot):
0 drow/5, 1 dcol/5, 2 euclidean distance/5, 3 energy, 4 carrying food, 5 emitted a symbol
last tick, 6 within interact range, 7–15 zero. No ids.

`nearby_objects [16, 16]` (visible food cells in the window, nearest first): 0 drow/5,
1 dcol/5, 2 distance/5, 3 is-food (1), 4 units/4, 5–15 zero. Object targets are never valid in
the mock (food is consumed on the agent's own cell).

`received_signals [8]` / `received_signal_features [8, 4]`: per contract (1-tick delay,
Chebyshev `comm_range`, nearest first, `[drow/R, dcol/R, dist/R, 1]`). Senders that die in the
tick they emit still have their symbol delivered; positions are post-move.

## Tasks and the implementation-plan mapping (docs/learning/implementation_plan.md §0)

| plan ID | preset (`make_env(name)`) | what it is |
|---|---|---|
| M0 | `slot_reuse_fixture`, `mocks/fixtures.py` | SYNTHETIC transition fixtures: deterministic deaths (energy for exactly 8·(i+1) ticks), births every 5 ticks into reused slots; `fixtures.FIXTURES`: death→gap→birth, death→birth next tick, same-tick death+birth (terminated & born), truncation with auto-reset (truncated & born), all-dead, reproduction |
| M1 | `food_collection` | 16×16, 8 agents, regrowing food; single-agent: `make_env("food_collection", num_slots=1, initial_agents=1)` |
| M1 (variant) | `partial_observability` | food visible to each agent only with probability 0.2 per tick (independent per agent), static sparse food; needs memory |
| M1 (variant) | `multi_agent` | 10×10, scarce food (contested), PICKUP/DROP/GIVE/ATTACK and communication enabled |
| M2 | `cue_memory` | T-maze-like, one agent per world: starts at the bottom centre; two identical candidate sites in the top corners (ch 7); the real one (50/50 per episode) is marked by the cue (ch 6) at tick 0 only; MOVE is masked for `cue_delay` ticks (D, default 16; sweep with `make_env("cue_memory", cue_delay=D)`); food is never visible; CONSUME at the real site yields food, at the decoy it removes the real food (trial lost). Episode = D + 16 ticks. **Food is necessary and reachable** (preset change, 2026-12-06): `energy_decay = initial_energy / (D + 15)`, so idling starves the agent one tick before the horizon at every D, while one CONSUME at the real site carries it past the horizon; the sites are 4 diagonal moves from the start cell, so the 15 ticks after the reveal are enough to arrive and eat. The first correction used `D + 12`, which starved agents at D=64 with only 12 post-reveal ticks and made the delay untestable (every arm measured 0.000 success); AND-27 needs agents alive through the whole post-reveal window |
| M2 (gate) | `cue_memory_gated` | the memory-requirement gate requested after the AND-27 ladder, kept separate so `cue_memory` stays frozen and #35's numbers reproduce. Same geometry, cue and horizon, plus `cue_wrong_site_penalty = 0.05` per tick while the agent stands on the decoy site (10x the per-tick decay of 0.0161), so a wrong guess costs roughly 5 ticks of life instead of merely wasting the trip; the cued site is free. The gate itself is arithmetic, not a parameter: with two equidistant, equally cued sites where only the cued one ever yields food, any policy without the cue succeeds only on the episodes whose cue happens to match its committed site, so its ceiling is 0.5 whatever the penalty. Measured with `benchmarks/learning/and27_cue_gate.py`: privileged heuristic 1.000, blind fixed-site 0.489, random 0.001 at D = 16 and D = 64 on both presets; the penalty shows up only in lifespan (blind 31.5 -> 26.9 ticks at D = 16, 79.0 -> 74.4 at D = 64) |
| M2 (visible) | `cue_memory_visible` | learnability diagnosis (a) for AND-27: identical to `cue_memory` but `cue_every_tick = True`, so the cue (ch 6) is visible on every tick instead of only at tick 0. MOVE stays masked for `cue_delay` ticks, so the timing and the reward are unchanged and only the memory requirement is removed. If a memoryless arm learns this and not `cue_memory`, the bottleneck is credit assignment across the delay, not the approach |
| M2 (switch) | `cue_memory_switch` | the gate a blind commitment cannot pass. 5×11, three candidate sites at the top row (cols 0, 5, 10), start at the bottom centre; a cue at tick 0 marks the first site (where the single food unit is) and a second cue at `cue_switch_tick = 15` marks a **different** site, where the food relocates on that tick. MOVE unlocks at tick 2, so the agent can start walking on the first cue and must redirect when the second appears; horizon 30 ticks. Analytic ceilings on this episode set: a policy that follows the latest cue succeeds in every episode (measured 1.000), one that commits to a fixed site only in the 1/3 of episodes whose second site is that site (0.345), one that remembers only the first cue never (0.000, since the second site is never the first), random 0.002. CONSUME at a non-current site still costs the trial |
| M3 | `obstacle_navigation` | 25% random walls (connectivity not guaranteed), sparse food |
| M4 | `delayed_reward`, `delayed_reward_hard` | food energy arrives `food_delay` ticks after CONSUME (hidden pending queue). `delayed_reward` uses a 10-tick delay (easy: every learned arm survives the whole episode). `delayed_reward_hard` (added for AND-28) uses a **100-tick delay**, `energy_decay=0.007`, `food_energy=0.25`, scarce food (`initial_food=4`, `max_food=12`, spawn prob 0.15), so the delay exceeds `1/(1-gamma)` for gamma <= 0.99 and even the privileged heuristic dies before the horizon (measured: mean lifespan 154.2 of 256 ticks, censoring 0.13) — the precondition for lifespan to rank discount factors |
| M5 | `information_sharing` (non-rival), `information_sharing_rival` | 11×11; even slots are speakers, immobile at the centre, whose 11×11 view covers the whole world and sees the hidden food patch; odd slots are listeners who never see food. Non-rival: 3×3 patch, CONSUME on it never depletes it (feeds everyone). Rival: 1-unit patch, the first consumer takes it. The patch relocates every 32 ticks or when depleted. Communication range 10, cost 0.005. Mobile speakers: `speaker_can_move=True` (then they see the patch only within 5 cells). **Oracle-message arm (PRIVILEGED BASELINE):** `oracle_messages=True` writes the true compass direction (0..7 = N..NW, 8 = on the patch centre) from each listener to the patch into `received_signals[0]` with features `[0, 0, 0, 1]` |
| M5 (survival) | `information_sharing_survival` (non-rival), `information_sharing_survival_rival` | Redesign of M5 for Experiment 2 (`AND-25`): the same role split (even slots are immobile speakers at the centre with the whole-map view and the hidden food patch; odd slots are blind listeners) but the patch **pays for finding it**. A single-cell patch relocates every 24 ticks; `patch_feed=True` gives any living agent standing on a patch cell `food_energy` (0.4) per tick and counts it in `food_consumed` (no CONSUME action needed — the patch is a feeding station, not a resource race, in the non-rival preset). Listeners start at 0.5 energy with `energy_decay` 0.02, so a wasted trip kills them in ~25 ticks, while speakers start with a 3.0 reserve (`initial_energy_schedule`) so the information source survives the 128-tick episode. Communication range 10 (whole map), cost 0.002. Nothing reveals the patch to listeners and nothing pays for speaking. The original `information_sharing` preset is unchanged and keeps the archived Experiment 2 result. |
| M5 (survival, inherit) | `information_sharing_survival_inherit` | `information_sharing_survival` with the existing reproduction rule on (`reproduce_threshold` 2.2, `reproduce_cost` 0.6, `offspring_energy` 0.6), added for Experiment 2b (`AND-33`). It exists so that blood relatives exist at all: without births every agent is a founder and a kin-weighted reward collapses to the independent one. Every other knob, the role split, the patch and the communication cost are unchanged, and the three reward structures of Experiment 2b share this single environment. No new mechanic: reproduction and `parent_id` already existed (M6). |
| M6 | `reproduction` | food world with the reproduction rule (threshold 0.9, cost 0.5, offspring energy 0.4, 32 slots, 8 initial agents); parent ids in `EnvState.parent_id` for BirthEvents |

`patch_feed` is a contract-neutral mechanic (no observation or action change): it only changes the
energy ledger, and it exists so that "being at the patch" — not "guessing the CONSUME action" —
is what the information is for. The rival survival preset keeps `patch_rival=True` and does not
use `patch_feed` (the patch is a 1-unit race).

Who gets which role in M5 (and the pairing between speakers and listeners) is env-level
privileged information. A team or shared reward over roles would be a learning-side choice and
an inductive bias (common interest) that the experiment must document; the env does not
provide one.

## Baselines

`agents/baselines/`: `random_policy` (uniform over valid actions, masked; lower reference) and
`heuristic_policy` (**HEURISTIC BASELINE**, privileged: reads the true food map, BFS to the
nearest food, CONSUME on arrival). Measured gap: `benchmarks/learning/results/baseline_gap.md`.

## Limitations

- Small and simplified on purpose: integer grid, no terrain types, no water/temperature, one
  resource type, no objects other than food, MANIPULATE unsupported, obstacle connectivity not
  checked, multiple agents may share a cell.
- `agent_id` is int32 and unique per world (`(world_id, agent_id)` is the global key).
- Throughput numbers are for this mock only and say nothing about Engineer 1's simulation.
