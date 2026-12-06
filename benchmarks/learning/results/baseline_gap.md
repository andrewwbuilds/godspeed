Measured with `python benchmarks/learning/baseline_gap.py --worlds 16 --steps 256 --seeds 0 1 2`.

| task | policy | ticks | food/slot (mean ± 95% CI) | alive frac | deaths/world | n |
|---|---|---|---|---|---|---|
| food_collection | random (masked uniform) | 256 | 1.87 ± 0.22 | 0.412 | 7.83 | 48 |
| food_collection | HEURISTIC BASELINE | 256 | 26.49 ± 0.75 | 0.993 | 0.19 | 48 |
| obstacle_navigation | random (masked uniform) | 256 | 0.65 ± 0.09 | 0.298 | 8.00 | 48 |
| obstacle_navigation | HEURISTIC BASELINE | 256 | 11.13 ± 0.31 | 0.848 | 2.73 | 48 |
| partial_observability | random (masked uniform) | 256 | 0.57 ± 0.09 | 0.290 | 8.00 | 48 |
| partial_observability | HEURISTIC BASELINE | 256 | 7.42 ± 0.25 | 0.716 | 4.75 | 48 |
| delayed_reward | random (masked uniform) | 256 | 4.01 ± 0.25 | 0.958 | 1.44 | 48 |
| delayed_reward | HEURISTIC BASELINE | 256 | 26.49 ± 0.75 | 1.000 | 0.00 | 48 |
| multi_agent | random (masked uniform) | 256 | 0.19 ± 0.05 | 0.081 | 8.00 | 48 |
| multi_agent | HEURISTIC BASELINE | 256 | 8.20 ± 0.17 | 0.580 | 5.08 | 48 |
| cue_memory | random (masked uniform) | 32 | 0.00 ± 0.00 | 1.000 | 0.00 | 48 |
| cue_memory | HEURISTIC BASELINE | 32 | 1.00 ± 0.00 | 1.000 | 0.00 | 48 |
| information_sharing | random (masked uniform) | 128 | 1.11 ± 0.31 | 0.770 | 3.33 | 48 |
| information_sharing | HEURISTIC BASELINE | 128 | 54.89 ± 0.47 | 1.000 | 0.00 | 48 |
| information_sharing_rival | random (masked uniform) | 128 | 0.06 ± 0.03 | 0.727 | 4.00 | 48 |
| information_sharing_rival | HEURISTIC BASELINE | 128 | 5.04 ± 0.14 | 1.000 | 0.00 | 48 |
| reproduction | random (masked uniform) | 256 | 1.15 ± 0.11 | 0.161 | 10.31 | 48 |
| reproduction | HEURISTIC BASELINE | 256 | 14.67 ± 0.17 | 0.937 | 27.31 | 48 |
