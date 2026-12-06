Measured with `python -m learning.evolution.validate mock_food --seeds 0 1 2 3 4 --generations 200 --pop-size 64 --train-worlds 2 --train-steps 256 --es-sigma 0.05 --es-lr 0.01 --ga-sigma 0.02 --methods openes truncation_ga`.

Task food_collection (mocks M1); metric food units eaten per slot over 256 ticks on fresh
evaluation worlds (seed 1000 + run seed). A run (seed) is the experimental unit; within a
run, the per-run value is the mean over evaluation worlds.

| policy | per-run food/slot | mean ± sd over runs | n runs |
|---|---|---|---|
| random policy (masked uniform, BASELINE) | 2.16, 2.19, 1.70, 1.77, 1.75 | 1.91 ± 0.24 | 5 |
| ForagerMLP at random init (no evolution) | 1.89, 1.27, 1.68, 1.50, 1.48 | 1.56 ± 0.23 | 5 |
| ForagerMLP evolved with OpenES | 17.94, 18.23, 17.80, 18.65, 18.33 | 18.19 ± 0.33 | 5 |
| ForagerMLP evolved with TruncationGA | 15.19, 15.95, 15.41, 15.49, 15.30 | 15.47 ± 0.29 | 5 |
