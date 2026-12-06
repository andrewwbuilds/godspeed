python -m experiments.learning.evolution_selection --criterion 45 --seeds 0 1 2 3 4

### Criterion 4.5 - per-regime exploratory runs (3000 ticks, 5 seeds x 4 worlds)

Each agent runs a gradient-free (1+1) lifetime hill-climb on its action bias every 8 ticks, so Lamarckian inheritance has an acquired component to transmit.

| regime | trait (time-avg) | trait sd (final) | alive frac | births | deaths | food/slot | mean lifetime | max gen | newborn vs parent birth params | newborn vs parent learned params |
|---|---|---|---|---|---|---|---|---|---|---|
| darwinian | 1.193 ± 0.090 | 0.103 ± 0.047 | 0.99 ± 0.01 | 67 ± 10 | 59 ± 10 | 0.011 ± 0.000 | 517.5 ± 66.5 | 6.0 ± 1.4 | 0.016 ± 0.001 | 0.595 ± 0.074 |
| lamarckian | 1.178 ± 0.131 | 0.081 ± 0.040 | 0.99 ± 0.01 | 55 ± 11 | 47 ± 11 | 0.012 ± 0.000 | 598.6 ± 91.2 | 6.0 ± 1.5 | 0.557 ± 0.046 | 0.016 ± 0.001 |
| cultural_control | 1.195 ± 0.086 | 0.130 ± 0.063 | 0.99 ± 0.01 | 66 ± 9 | 58 ± 9 | 0.011 ± 0.000 | 514.0 ± 59.3 | 5.9 ± 1.5 | 0.112 ± 0.005 | 0.633 ± 0.086 |
