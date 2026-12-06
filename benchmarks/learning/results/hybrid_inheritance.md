python -m experiments.exp2.hybrid_inheritance --seeds 0 1 2 3 4 --generations 40

### Hybrid RL+evolution: Darwinian vs Lamarckian vs cultural control (exploratory)

Within-lifetime recurrent PPO (independent per-slot policies, one PPO update per generation) plus between-generation selection through genome inheritance on the mock M6-style reproduction world. 5 seeds per regime, 40 generations of 64 ticks.

| regime | trait (time-avg) | trait var | trait (final) | births | deaths | gens w/ death | alive end | extinct | policy divergence first -> last | newborn vs parent birth params | newborn vs parent learned params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cultural_control | 0.943 +- 0.119 | 0.0343 +- 0.0246 | 0.951 +- 0.134 | 13 | 9 | 0.20 | 7.6 | 0.0 | 56.1 -> 56.2 | 56.165 | 56.174 |
| darwinian | 1.030 +- 0.158 | 0.0319 +- 0.0174 | 1.111 +- 0.169 | 14 | 11 | 0.23 | 7.0 | 0.0 | 52.6 -> 22.8 | 6.767 | 6.827 |
| lamarckian | 1.030 +- 0.135 | 0.0348 +- 0.0280 | 1.079 +- 0.154 | 14 | 12 | 0.24 | 6.0 | 0.2 | 52.6 -> 18.2 | 6.822 | 6.769 |

Per-run values are in `benchmarks/learning/results/hybrid_inheritance.parquet` and the per-generation trajectories in `hybrid_inheritance_trace.parquet`.

Cultural control shares no weights with the parent: the newborn is an independent random draw, so any behavioural resemblance in that arm cannot be inheritance. A shared or per-lineage policy would hand a newborn a jointly trained parameter set, which is weight sharing rather than cultural transmission; `HybridConfig.validate` refuses it.
