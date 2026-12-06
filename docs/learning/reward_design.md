# Reward design (learning side)

Status: v0, Engineer 2 (GODS-4). Code: `learning/rewards.py`, config `learning.config.RewardConfig`.

## Principle

The simulation emits **no reward**. It reports primitive, physical quantities per slot in
`contracts.StepInfo` (`alive`, `born`, `energy`, `terminated`, `truncated`, `energy_delta`,
`food_consumed`, ...). Rewards are computed on the learning side from these primitives, so
reward variants are swappable without touching the simulation, and every assumption lives
in one file.

Rewards only reference survival and internal energy. Nothing rewards communication
frequency, cooperation, resource transfers, construction, technology, social organization,
specialization or complexity (brief §8). `food_consumed` is exposed by the env but is
**not** used by any reward variant: eating matters only through its effect on energy and
survival, so the agent is never paid for the act of eating itself.

## Quantities and timing

For the transition t -> t+1 of the agent that acted in a slot at t:

| symbol | source | note |
|---|---|---|
| `valid` | `StepInfo.alive` returned with obs_t | a living agent acted; otherwise reward = 0 |
| `terminated` | `StepInfo.terminated` returned with obs_{t+1} | died during the transition |
| `dE` | `StepInfo.energy_delta` | energy change of the acting agent (death clamps energy to 0) |
| `E_t` | `StepInfo.energy` returned with obs_t | energy of the acting agent at t |
| `E_{t+1}` | `E_t + dE` | **not** `StepInfo.energy` of obs_{t+1}, which describes the newborn when a slot is reused in the same tick |

## Variants

| `kind` | formula (per transition, valid slots) | purpose |
|---|---|---|
| `survival` (primary, brief §8) | `u * 1[alive after] + clip(k * dE, -c, c) - d * 1[terminated]` | survival utility + bounded energy-utility change - death penalty |
| `alive_only` | `u * 1[alive after] - d * 1[terminated]` | sparsest survival objective; reference for the shaped variants |
| `potential_shaped` | `alive_only + gamma * phi(E_{t+1}) - phi(E_t)`, `phi(E) = k * E`, `phi(dead) = 0` | dense signal with the same optimal policy as `alive_only` (Ng, Harada & Russell 1999) |
| `homeostatic` | `alive_only + k * (D(E_t) - D(E_{t+1}))`, `D(E) = abs(setpoint - E)` | drive reduction (Keramati & Gutkin 2014): eating beyond the set point costs reward |

Defaults: `u = 0.01`, `k = 1.0`, `c = 0.1`, `d = 1.0`, `setpoint = 0.8`. These are hypotheses
to sweep, not tuned values. Energy is assumed normalized to roughly [0, 1] by the env (true
for mocks/; Engineer 1's simulation must document its scale, and `energy_scale` absorbs it).

### Assumptions

1. Energy is the only internal state that is rewarded. Hydration, health and temperature
   are observed (biological_state) but not rewarded in v0; they matter only through death.
2. Death is the terminal event (no bootstrap). The death penalty and the loss of future
   survival utility both discourage dying; with `u > 0` and `gamma < 1`, a longer life is
   always worth more.
3. The `survival` energy term `clip(k * dE)` is *not* potential-based (it lacks the gamma
   factor and is clipped), so it can change the optimal policy slightly; `potential_shaped`
   is the policy-invariant control for that question.
4. Truncation (time limit) is not death: the learner bootstraps from V(final obs).
5. Reproduction is not rewarded. Reproductive success acts through evolutionary selection
   (evolution thread); any reproduction reward would be a separate, documented experiment.

## Reward-hacking audit plan

Each audit is a run-level measurement (unit = independent run/world), reported with every
result that uses a learned policy (implementation plan criterion 3.3).

| risk | how it could appear | detector (measured per run) | mitigation if found |
|---|---|---|---|
| energy-generation exploit | a mechanic yields net energy without the intended cost (e.g. a sim bug, GIVE loops between agents with the shared policy) | energy-balance check: sum of `dE` vs food energy consumed minus metabolic cost; flag any agent with `dE > 0` and `food_consumed = 0` | fix in sim / mock; never patch by reward |
| artificially prolonged survival | idling to minimize metabolic cost instead of foraging (dominant if movement costs energy and food is scarce) | fraction of NOOP actions vs baseline; lifespan vs food eaten; compare with `alive_only` | report; it may be genuinely optimal under the physics |
| degenerate inactivity | entropy collapse onto NOOP early in training | per-head entropy (logged every update), action-type histogram | entropy coefficient sweep; never force actions |
| hoarding | gathering items/energy beyond need under the `survival` energy term | inventory and energy distribution over time; compare `survival` vs `homeostatic` | switch to `homeostatic` as primary if hoarding harms survival |
| excessive reproduction | (only once reproduction exists) births at the expense of survival | births per agent-lifetime vs lifespan | reproduction is not rewarded; selection-only |
| birth/death boundary exploit | value or reward leaking across slot reuse (a newborn inheriting the previous occupant's return) | unit tests: GAE never bootstraps across `terminated` / `born` (`tests/learning/test_gae.py`); `E_{t+1}` is computed from `E_t + dE`, never from the newborn's energy (`tests/learning/test_rewards.py`) | already prevented by construction |
| clipping artefacts | `clip(k * dE)` hides large energy events | count of clipped transitions per update | adjust `c` or `k` |

The audit compares at least two reward variants on the same seeds; a behaviour that appears
only under one variant is attributed to that reward, not to the environment.
