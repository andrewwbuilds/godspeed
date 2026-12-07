# Experiment 2 survival preset (AND-25): oracle gate

Measured output of `experiments/exp2_gate.py` on `information_sharing_survival` — the redesigned
M5 preset where the patch pays for being found (see `mocks/README.md`, `docs/learning/communication.md` §7).

```
gate_oracle_messages.parquet   one row per run: food/listener/tick, listener lifetime
gate_no_comm.parquet           same for the control arm
gate.json                      Hedges' g, Welch p, Holm-adjusted p (family of five), gate pass/fail
```

Reproducing (sharded by arm so both processes run in parallel):

```bash
python -m experiments.exp2_gate --arm oracle_messages --runs 4 --updates 600 \
    --worlds 8 --rollout-len 64
python -m experiments.exp2_gate --arm no_comm --runs 4 --updates 600 \
    --worlds 8 --rollout-len 64
```

The gate passes only if Hedges' g > 1 and the Holm-adjusted Welch p < 0.01. The scripted
privileged follower in `experiments/exp2_scripted_oracle.py` answers the separate question of
whether the environment pays at all; it is a LABELLED PRIVILEGED BASELINE, not a learned result.
