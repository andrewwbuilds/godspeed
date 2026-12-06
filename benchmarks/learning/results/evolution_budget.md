python -m experiments.exp1.evolution_budget --seeds 0 1 2 3 4 5 6 7 8 9

### Evolution-only at larger candidate budgets (mock M1 food collection)

OpenES on the production SMALL recurrent actor-critic (114,544 parameters), 10 seeds per arm, frozen evaluation on 32 held-out episodes of 256 ticks (environment seeds 5000+, never seen in training). Experimental unit = run; CIs are 1.96 x sd / sqrt(n). Every candidate evaluation is real environment interaction, so `agent-step budget` is the total environment steps the arm was allowed.

| arm | candidates | slot-steps per candidate | agent-step budget | food/slot | lifespan ticks |
|---|---|---|---|---|---|
| c640_p1024 | 640 | 1024 | 655,360 | 4.566 +- 1.529 | 146.5 +- 21.7 |
| c2560_p256 | 2560 | 256 | 655,360 | 5.031 +- 1.108 | 155.3 +- 17.2 |
| c2560_p1024 | 2560 | 1024 | 2,621,440 | 7.179 +- 2.012 | 177.3 +- 22.4 |
| c10240_p256 | 10240 | 256 | 2,621,440 | 7.350 +- 1.585 | 183.4 +- 19.8 |

Paired per-seed contrasts (same seeds in both arms, so run-to-run spread cancels):

| contrast | mean difference (food/slot) | 95% CI | n | budget parity |
|---|---|---|---|---|
| c2560_p256 - c640_p1024 | +0.466 | +-1.566 | 10 | same budget 655,360 |
| c10240_p256 - c2560_p256 | +2.318 | +-1.857 | 10 | budget differs |

Multiple regression over all 40 runs (`food/slot ~ 1 + log2(agent steps) + log2(candidates)`), R^2 0.207: each doubling of the agent-step budget is worth +1.074 +- 1.110 food/slot; each doubling of the candidate count, at fixed steps per candidate, is worth +0.159 +- 0.785 food/slot.
