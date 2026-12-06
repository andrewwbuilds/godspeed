python -m experiments.exp2.hybrid_learning_sweep --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --generations 20

### Where Lamarckian inheritance stops being a no-op

Mock M6-style hybrid world (one world per run), 3-16 (per cell in the JSON) seeds per cell, 20 generations, one PPO update per lifetime. `drift` is the mean L2 distance between a living agent's learned and birth parameters, averaged over generations; `mutation` is the realised L2 norm of the heredity noise (Darwinian arm, same setting); `ratio` = drift / mutation.

| lr | lifetime ticks | regime | drift | mutation | ratio | learned-policy divergence first -> last | births | deaths | alive end | KL/update | food/gen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0003 | 64 | darwinian | 0.66 +- 0.08 | 6.77 | 0.10 | 54.0 -> 35.6 | 8 | 5 | 7.3 | 1.4e-03 | 8.02 |
| 0.0003 | 64 | lamarckian | 0.61 +- 0.08 | 6.77 | 0.09 | 54.0 -> 41.0 | 11 | 8 | 7.0 | 1.6e-03 | 7.93 |
| 0.0003 | 128 | darwinian | 0.66 +- 0.08 | 6.77 | 0.10 | 51.7 -> 26.4 | 12 | 8 | 7.7 | 1.7e-03 | 20.67 |
| 0.0003 | 128 | lamarckian | 0.54 +- 0.24 | 6.77 | 0.08 | 51.7 -> 23.2 | 8 | 7 | 5.0 | 1.2e-03 | 16.72 |
| 0.0003 | 256 | darwinian | 0.64 +- 0.10 | 6.77 | 0.09 | 51.7 -> 26.6 | 14 | 10 | 8.0 | 1.4e-03 | 42.00 |
| 0.0003 | 256 | lamarckian | 0.51 +- 0.04 | 6.77 | 0.08 | 51.7 -> 27.0 | 18 | 14 | 8.0 | 1.6e-03 | 38.37 |
| 0.003 | 64 | darwinian | 3.56 +- 0.39 | 6.77 | 0.53 | 54.0 -> 31.3 | 11 | 9 | 6.3 | 1.5e-02 | 8.03 |
| 0.003 | 64 | lamarckian | 3.17 +- 0.18 | 6.77 | 0.47 | 54.0 -> 14.6 | 11 | 10 | 5.0 | 1.4e-02 | 6.85 |
| 0.003 | 128 | darwinian | 3.56 +- 0.23 | 6.77 | 0.53 | 51.8 -> 26.5 | 14 | 12 | 6.3 | 1.4e-02 | 16.50 |
| 0.003 | 128 | lamarckian | 3.34 +- 0.30 | 6.77 | 0.49 | 51.7 -> 25.5 | 13 | 10 | 6.7 | 1.3e-02 | 19.90 |
| 0.003 | 256 | darwinian | 3.14 +- 0.30 | 6.77 | 0.46 | 51.8 -> 19.8 | 18 | 15 | 7.7 | 1.1e-02 | 34.67 |
| 0.003 | 256 | lamarckian | 3.04 +- 0.39 | 6.77 | 0.45 | 51.8 -> 34.8 | 16 | 12 | 8.0 | 1.2e-02 | 45.80 |
| 0.01 | 64 | darwinian | 8.43 +- 2.56 | 6.77 | 1.25 | 54.4 -> 20.5 | 11 | 10 | 5.0 | 4.7e-02 | 6.03 |
| 0.01 | 64 | lamarckian | 8.41 +- 1.66 | 6.77 | 1.24 | 54.4 -> 32.1 | 12 | 9 | 7.3 | 4.0e-02 | 9.50 |
| 0.01 | 128 | darwinian | 7.13 +- 3.28 | 6.77 | 1.05 | 52.2 -> 13.8 | 13 | 13 | 4.0 | 3.9e-02 | 11.57 |
| 0.01 | 128 | lamarckian | 6.19 +- 1.82 | 6.77 | 0.91 | 52.1 -> 17.4 | 11 | 10 | 5.3 | 2.6e-02 | 15.60 |
| 0.01 | 256 | control | 8.60 +- 2.79 | 6.77 | 1.27 | 56.5 -> 47.7 | 15 | 13 | 6.1 | 2.9e-02 | 36.53 |
| 0.01 | 256 | darwinian | 7.54 +- 3.44 | 6.77 | 1.11 | 50.8 -> 21.9 | 14 | 13 | 4.6 | 3.0e-02 | 30.20 |
| 0.01 | 256 | lamarckian | 5.80 +- 2.95 | 6.77 | 0.86 | 50.6 -> 21.8 | 11 | 10 | 5.1 | 1.8e-02 | 37.76 |

Per-run values: `benchmarks/learning/results/hybrid_learning_sweep.parquet`; per-generation trajectories: `hybrid_learning_sweep_trace.parquet`.

Sanity arm: Lamarckian minus Darwinian, paired per seed. If weight inheritance does anything, it should first show as a newborn born closer to its parent's *learned* parameters (`newborn vs parent learned`), and only then, if at all, in behaviour and survivorship.

| cell | newborn vs parent learned | learned-policy divergence (last gen) | deaths | births | alive end | food/gen |
|---|---|---|---|---|---|---|
| pooled | -3.22 +- 0.84 | +1.07 +- 7.07 | -1.25 +- 2.06 | -1.05 +- 2.62 | +0.20 +- 1.30 | +4.01 +- 6.77 |
| lr0.0003_len64 | -0.03 +- 0.00 | +5.42 +- 7.61 | +3.67 +- 3.64 | +3.33 +- 2.85 | -0.33 +- 1.73 | -0.08 +- 2.12 |
| lr0.0003_len128 | -0.03 +- 0.00 | -3.23 +- 10.74 | -1.33 +- 2.36 | -4.00 +- 2.99 | -2.67 +- 5.23 | -3.95 +- 10.14 |
| lr0.0003_len256 | -0.04 +- 0.01 | +0.42 +- 14.49 | +3.67 +- 3.97 | +3.67 +- 3.97 | +0.00 +- 0.00 | -3.63 +- 5.30 |
| lr0.003_len64 | -0.89 +- 0.16 | -16.70 +- 11.43 | +1.00 +- 3.39 | -0.33 +- 6.63 | -1.33 +- 6.91 | -1.18 +- 1.55 |
| lr0.003_len128 | -1.10 +- 0.11 | -1.07 +- 8.53 | -2.00 +- 6.79 | -1.67 +- 7.36 | +0.33 +- 0.65 | +3.40 +- 8.08 |
| lr0.003_len256 | -0.97 +- 0.18 | +15.00 +- 19.86 | -2.33 +- 10.51 | -2.00 +- 9.87 | +0.33 +- 0.65 | +11.13 +- 14.34 |
| lr0.01_len64 | -5.73 +- 2.23 | +11.66 +- 22.17 | -1.33 +- 5.70 | +1.00 +- 10.91 | +2.33 +- 5.58 | +3.47 +- 2.69 |
| lr0.01_len128 | -5.74 +- 0.49 | +3.62 +- 12.96 | -3.00 +- 4.53 | -1.67 +- 2.61 | +1.33 +- 2.61 | +4.03 +- 3.90 |
| lr0.01_len256 | -5.34 +- 0.75 | -0.16 +- 15.84 | -2.81 +- 4.21 | -2.31 +- 5.71 | +0.50 +- 2.69 | +7.56 +- 16.55 |
