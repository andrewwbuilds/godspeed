Measured with `python benchmarks/learning/bench_mock_env.py --steps 1024 --repeats 3` on ['cpu:0'] (4 CPUs), jax 0.10.2.

| mode | W | A | world-steps/s | agent-steps/s | compile+first run (s) |
|---|---|---|---|---|---|
| env_only | 1 | 8 | 26,534 | 212,270 | 2.564 |
| env_only | 16 | 8 | 33,559 | 268,473 | 3.696 |
| env_only | 64 | 8 | 70,301 | 562,411 | 5.673 |
| env_only | 1 | 32 | 9,814 | 314,051 | 3.38 |
| env_only | 16 | 32 | 18,748 | 599,924 | 5.001 |
| env_only | 64 | 32 | 19,760 | 632,329 | 6.563 |
| env+random | 1 | 8 | 13,944 | 111,551 | 2.695 |
| env+random | 16 | 8 | 28,167 | 225,335 | 3.795 |
| env+random | 64 | 8 | 38,621 | 308,967 | 4.735 |
| env+random | 1 | 32 | 7,589 | 242,845 | 2.499 |
| env+random | 16 | 32 | 12,836 | 410,742 | 4.758 |
| env+random | 64 | 32 | 8,411 | 269,140 | 7.154 |
