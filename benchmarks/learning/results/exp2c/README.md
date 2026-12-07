# Experiment 2c (AND-34): scaffolded co-adaptation vs plain training

Measured output of `experiments/exp2_comm.py` on `information_sharing_survival_inherit`, two
cells, learned recurrent arms, independent reward (see `docs/learning/communication.md` §9).

- cell `none`: the plain protocol, identical to the Experiment-2b arms.
- cell `scaffold`: **SCAFFOLDING (INDUCTIVE BIAS)** — for the first third of the run the
  environment writes the true patch direction into each listener while the speaker is held silent
  (the `receive_only` channel mode masks the emitted-symbol head to SILENT), then the head is
  released and the pair co-adapts for the remaining two thirds at the same total budget.
  `cell` and `cell_label` appear in every table and in each `config.json`.

n = 5 per cell (seeds 7300-7304), 600 updates × 8 worlds × 4 slots × 64 rollout, 32 held-out
episodes of 128 ticks, the seven causal interventions **plus** the fresh-speaker mismatch test.

```
runs/arm=learned_recurrent/run_id=learned_recurrent-s7300/…           cell none
runs/arm=learned_recurrent/run_id=learned_recurrent-scaffold-s7300/…  cell scaffold
summary.parquet      per run × intervention: food, lifetime, H(m), routine share, emit/delivery
contrasts.parquet    H2.2 (intact−removal) per cell and H2.6 (scaffold vs plain), one Holm family
comm_stats.parquet   MI statistics with the N1 episode-permutation null
analysis.md          the tables of §9.4, generated
```

The mismatch test (`fresh_speaker`, `learning/interventions.py`) keeps the trained listener and
replaces every would-be emission with an independent uniform draw, i.e. an untrained speaker.

Reproducing:

```bash
~/.capy/work/run_exp2c_all.sh
python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2c
python -m experiments.exp2_comm compact --out benchmarks/learning/results/exp2c
```

Result in one line: the scaffold learns to follow the oracle during the scaffold phase (mean 0.666
food per agent-tick by update 199) and loses it within ten updates of release; the released policy
is 0.117 vs 0.092 food/listener/tick for the plain cell (p_holm = 0.17, underpowered) and is
causally independent of messages (fresh speaker −0.001, p = 0.82; removal −0.003, p = 0.35).
