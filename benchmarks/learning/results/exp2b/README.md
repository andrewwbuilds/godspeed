# Experiment 2b (AND-33): incentive-structure ablation

Measured output of `experiments/exp2_comm.py` on `information_sharing_survival_inherit`, the
survival preset plus the mock's existing reproduction rule, so that blood relatives exist for a
kin-weighted reward (see `mocks/README.md`, `docs/learning/communication.md` §8).

Three reward structures, **never pooled**: `independent` (INDEPENDENT REWARD (NO BIAS)), `team`
(TEAM REWARD (INDUCTIVE BIAS), the mean survival utility of the world's living agents) and `kin`
(KIN REWARD (INDUCTIVE BIAS), the same over living blood relatives). Every table carries a
`reward_structure` column, and the run ids of the biased structures carry the structure
(`<arm>-team-s7100`, `<arm>-kin-s7100`); the no-bias run ids keep the Experiment-2 form.

Five arms per structure (`no_comm`, `random_messages`, `learned_recurrent`, `oracle_messages`
PRIVILEGED, `frozen_symbol_head`), n = 3 runs per arm and structure, 600 updates × 8 worlds × 4
slots × 64 rollout (1,228,800 agent-steps per run), 32 held-out episodes of 128 ticks, the seven
causal interventions on the learned arm. Seeds are identical across structures (7000/7100/7200 […]
plus the arm offset).

```
runs/arm=<arm>/run_id=<run_id>/eval_episode.parquet          per-episode evaluation (all interventions)
runs/arm=<arm>/run_id=<run_id>/intervention_episode.parquet  one row per episode per intervention
runs/arm=<arm>/run_id=<run_id>/comm_ticks.parquet            per-tick channel and position trace
runs/arm=<arm>/run_id=<run_id>/comm_episode_stats.parquet    CIC sufficient statistics
runs/arm=<arm>/run_id=<run_id>/training_curve.parquet        per-update training metrics
runs/arm=<arm>/run_id=<run_id>/config.json                   full config incl. reward structure
runs/arm=<arm>/run_id=<run_id>/run_manifest.parquet          budget, seeds, wall time, git SHA
summary.parquet      per run × intervention: food, lifetime, H(m), routine-symbol share, emit
contrasts.parquet    the four pre-registered contrasts inside each structure (one Holm family)
comm_stats.parquet   MI statistics with the N1 episode-permutation null and shuffle-subtracted value
analysis.md          the tables of docs/learning/communication.md §8.4, generated
```

Reproducing (five shards, one per arm, each running the three structures):

```bash
~/.capy/work/run_exp2b_all.sh     # wraps, per arm:
python -m experiments.exp2_comm run --arms <arm> \
    --reward-structures independent team kin \
    --task information_sharing_survival_inherit --out benchmarks/learning/results/exp2b \
    --runs 3 --updates 600 --worlds 8 --rollout-len 64 --episodes 32 --horizon 128 \
    --interventions
python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2b
python -m experiments.exp2_comm compact --out benchmarks/learning/results/exp2b
```

Result in one line: the biases raise emission 1.4-2.2x on point estimates but move no listener —
the interventions stay flat to 4e-4 food/listener/tick, CIC stays at 1e-5 nats against ceilings of
0.13-0.23, and no contrast survives Holm in any structure. See §8.4-8.5 for the numbers and what
they do and do not license.
