python -m experiments.learning.evolution_selection --criterion 44 --seeds 0 1 2 3 4 5 6 7 8 9

### Criterion 4.4 - evolution-only persistence, no gradients (T = 100000 ticks)

One world per seed, 10 seeds. Criterion: population survives in >= 8/10 worlds.

| seed | survived | extinction tick | alive final | births | deaths | mean trait | max gen |
|---|---|---|---|---|---|---|---|
| 0 | yes | - | 16 | 716 | 708 | 1.373 | 43 |
| 1 | yes | - | 16 | 760 | 752 | 1.330 | 46 |
| 2 | yes | - | 16 | 698 | 690 | 1.415 | 41 |
| 3 | yes | - | 16 | 723 | 715 | 1.396 | 54 |
| 4 | yes | - | 16 | 820 | 812 | 1.328 | 55 |
| 5 | yes | - | 16 | 864 | 856 | 1.270 | 53 |
| 6 | yes | - | 16 | 750 | 742 | 1.424 | 40 |
| 7 | yes | - | 16 | 632 | 624 | 1.395 | 47 |
| 8 | yes | - | 16 | 854 | 846 | 1.370 | 60 |
| 9 | yes | - | 16 | 686 | 678 | 1.390 | 43 |

Survivors: 10/10 (extinction rate 0.00); criterion met: yes.
