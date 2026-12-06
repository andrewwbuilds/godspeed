python -m experiments.learning.evolution_selection --criterion 43 --seeds 0 1 2 3 4 5 6 7 8 9

### Criterion 4.3 - selection sanity (trait `metabolic_efficiency`)

Arm A: the trait multiplies energy gained from food (predicted direction: up). Arm B (control): identical worlds/seeds/policy/mutation, every agent's trait effect fixed at 1.0, so deaths are independent of the heritable trait. DV: mean trait over living agents, time-averaged over 2000 ticks. Unit: run (seed), 4 worlds per run.

| arm | per-run DV (n=10) | mean +- sd |
|---|---|---|
| selection | 1.156, 1.192, 1.107, 1.127, 1.203, 1.203, 1.229, 1.226, 1.118, 1.127 | 1.169 +- 0.047 |
| control | 0.983, 1.051, 0.989, 0.990, 1.012, 1.027, 1.011, 1.001, 0.915, 0.941 | 0.992 +- 0.040 |

Welch t = 9.09, df = 17.5, p = 4.74e-08; direction selection > control; criterion met: yes.

Turnover per world over 2000 ticks in the selection arm: 38 births, 30 deaths.
