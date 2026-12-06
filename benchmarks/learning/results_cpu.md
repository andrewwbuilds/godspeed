Measured on 4 vCPU (`x86_64`), JAX 0.12.1 backend `cpu`; GPU numbers are **not measured** (no GPU on the dev machine). Command: `benchmarks/learning/bench_engine.py --worlds 16 --rollout-len 64 --out benchmarks/learning/results_cpu.json`

| A slots | GRU | params | inference agent-steps/s | rollout agent-transitions/s | PPO update s | train-step s | train agent-transitions/s | compile (act / rollout / update) s | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 32 | 296,616 | 21,546 | 31,786 | 8.3 | 8.6 | 953 | 1.8 / 4.7 / 20.0 | 1,789 |
| 8 | 64 | 338,728 | 20,174 | 33,314 | 8.0 | 8.3 | 988 | 1.8 / 4.7 / 19.2 | 1,754 |
| 8 | 128 | 441,384 | 14,827 | 31,318 | 8.3 | 8.5 | 959 | 1.8 / 4.6 / 19.5 | 1,868 |
| 8 | 256 | 720,424 | 19,382 | 29,139 | 10.0 | 10.3 | 799 | 1.6 / 4.8 / 20.4 | 1,871 |
| 32 | 32 | 296,616 | 42,648 | 37,958 | 33.7 | 34.5 | 949 | 2.2 / 6.1 / 48.2 | 3,125 |
| 32 | 64 | 338,728 | 45,441 | 39,066 | 33.4 | 34.2 | 957 | 1.7 / 5.7 / 44.3 | 3,150 |
| 32 | 128 | 441,384 | 43,280 | 38,861 | 32.6 | 33.4 | 981 | 2.0 / 5.8 / 44.1 | 3,209 |
| 32 | 256 | 720,424 | 45,226 | 36,874 | 32.9 | 33.8 | 969 | 1.8 / 5.4 / 44.5 | 3,084 |
| 128 | 32 | 296,616 | 35,434 | 37,399 | 148.8 | 152.3 | 861 | 1.9 / 8.2 / 172.5 | 7,799 |
| 128 | 64 | 338,728 | 34,620 | 36,343 | 154.7 | 158.3 | 828 | 1.9 / 8.1 / 166.4 | 7,921 |
| 128 | 128 | 441,384 | 33,104 | 35,895 | 151.3 | 154.9 | 846 | 1.9 / 8.2 / 168.7 | 8,058 |
| 128 | 256 | 720,424 | 32,817 | 34,437 | 156.3 | 160.1 | 819 | 1.9 / 8.3 / 166.6 | 8,308 |

W = 16 worlds, rollout length 64 ticks, 4 epochs x 4 minibatches, `mocks.food_collection`. Each row is a fresh process (compile times and peak RSS are per process).
