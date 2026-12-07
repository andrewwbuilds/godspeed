# Emergent communication (Experiment 2)

Status: implementation + CPU-scale results on the mock M5 task (`mocks/`, **not** the production
simulation). Every number below comes from `experiments/exp2_comm.py` with the seeds and configs
recorded in `benchmarks/learning/results/exp2/`.

No symbol in this workstream carries a meaning. The channel is a 17-token discrete output head
(16 arbitrary symbols + SILENT) plus a per-receiver received-signal buffer filled by the
environment. Nothing in the reward, the loss or the environment maps a symbol to a concept; a
symbol only has whatever meaning a listener learns to assign to it, and a claim about meaning
requires the causal tests below.

## 1. Channel specification (contract 0.1.0)

| property | value |
|---|---|
| emitted alphabet | 16 arbitrary symbols (0..15) + SILENT = 16 (head size 17) |
| delivery | symbol emitted at tick `t` appears in `received_signals` at `t+1` |
| range | configurable Chebyshev radius (`comm_range`), M5 = 10 (whole map) |
| bandwidth | at most `M = 8` received symbols per agent, nearest senders first |
| cost | `comm_cost` energy per non-silent emission (M5 = 0.005), charged in `energy_delta` only |
| sender features | received `[dx, dy, distance, alive]` of the sender; no identity, no symbol semantics |
| mask | a symbol is valid iff the channel is enabled and energy ≥ cost; SILENT is always valid |
| reward | never reads the symbol head (tested in `tests/learning/test_comm_semantics.py`) |

Environment (M5 `information_sharing`, non-rival): 11×11 grid, 4 slots. Even slots are speakers,
pinned at the centre, blind to the receiver's map but seeing the hidden 3×3 food patch; odd slots
are listeners who never see food. The patch relocates every 32 ticks and feeds everyone. Roles and
the patch centre are environment-privileged: they are used to *label* analysis rows and to build
the oracle baseline, never as a policy input. No team reward: each agent maximises its own
survival reward (`learning/rewards.py`, `kind="survival"`).

## 2. The six arms (configuration, not forks)

Implemented in `learning/arms.py`; each arm sets only fields of `PPOConfig`/`MockEnvConfig`.

| arm | channel | model | what sets it |
|---|---|---|---|
| (i) `no_comm` | absent in train and test | GRU-128 | `comm_mode="silent"`, env `comm_enabled=False` |
| (ii) `random_messages` | delivered symbols scrambled to uniform draws, same delivery mask | GRU-128 | `comm_mode="random"` |
| (iii) `learned_ff` | learned | feedforward core | `agent.recurrent=False` |
| (iv) `learned_recurrent` | learned | GRU-128 | defaults |
| (v) `oracle_messages` | env writes the true patch direction | GRU-128 | env `oracle_messages=True` — **PRIVILEGED UPPER REFERENCE** |
| (vi) `frozen_symbol_head` | learned, no gradient into the symbol head | GRU-128 | `freeze_symbol_head=True` |

In the no-comm arm the symbol head is masked to SILENT, the comm encoder is gated to zero
(`comm_gate=0`) and the environment does not accept emissions, so zeroing or corrupting every
received signal cannot change a decision. Arm (vi) exists because a shared trunk plus a learned
listener produces speaker consistency even when the speakers' head carries no task signal (Lowe
et al. 2019); its gradient mask is tested (`freeze_symbol_grads`).

Ablation knobs used only at test time by the analytics side stay available
(`learning/comm.py::apply_comm_ablation`: `none|zero|shuffle|remove`), and the six arms never
change them during training.

## 3. Causal interventions

`learning/interventions.py`, applied to a trained arm at evaluation time, deterministic under a
seed (`jax.random.fold_in(seed, tick)`):

| intervention | operation | functional-communication prediction |
|---|---|---|
| removal | all received symbols := NO_MESSAGE | performance drops toward the no-comm arm |
| shuffle | rows permuted across slots each tick (marginal kept, sender contingency destroyed) | drop similar to removal; a drop under removal but not shuffle means listeners use message *presence*, not content |
| substitution | each symbol replaced by the one speakers use most for the opposite patch direction (measured from the run) | listeners act on the wrong direction; performance drops |
| delay k | delivery of tick `t-k` (k = 1, 2, 4, 8; k = 1 is the trained delay) | monotone degradation with k |

`learning/comm_eval.py` records every tick (delivered symbols, emitted symbols with their 17-way
policy distribution, actions, positions, patch centre, food) and the sufficient statistics for
one-step causal influence of communication (CIC). `learning/comm_analysis.py` computes the
statistics and their nulls.

## 4. Measures and nulls

Per run (32 held-out episodes, env seeds 5000+, 128 ticks, sampled actions):

- **speaker entropy** H(m) over the 17 tokens, with ceiling ln 17 = 2.833 nats;
- **listening MI** I(m_t ; a_listener,t+1) (plug-in, Miller–Madow shown alongside);
- **CIC** one-step causal influence (Lowe et al. 2019, Algorithm 1) with its entropy ceiling H(m);
- **CIC conditioned on the receiver's own observation** = I(m ; a | receiver cell), pooled over a
  3×3 coarse partition;
- **speaker task information** I(m ; x_private) between the emitted symbol and the emitter's
  discretised direction to the patch.

Null: the adopted amendment (`docs/analytics/exp2_amendment_v1.md`, Engineer 3, signed off here)
**N1 episode-level permutation**, B = 1000, p = (1 + #{T_b ≥ T_obs})/(B + 1). Listening MI and
task information are computed on the actual tick series, pairing episode `i`'s outcomes with
episode `π(i)`'s messages over the ticks valid in both, so each series keeps its autocorrelation
and the effective sample is the number of episodes. For CIC the same pairing replaces the message
marginal of episode `i` with episode `π(i)`'s; a response function that is a fixed map of the
message has CIC = H(m) under any marginal, so the CIC *run flag* is conservative by construction
and is reported as descriptive, while the causal claim rests on the across-arm contrast and the
interventions. The pre-registered i.i.d. permutation is not used (it flags every independent
autocorrelated run: `docs/analytics/exp2_amendment_v1.md` §1).

Across-arm tests: mean of per-run **shuffle-subtracted** statistics, Welch t, Holm over the
pre-registered family; run share with a Wilson interval (descriptive only).

## 5. Commands

```bash
# one process per group of arms; each compiles its trainer once
python -m experiments.exp2_comm run --arms no_comm random_messages --runs 10 \
    --updates 300 --worlds 16 --interventions
python -m experiments.exp2_comm run --arms learned_ff learned_recurrent --runs 10 \
    --updates 300 --worlds 16 --interventions
python -m experiments.exp2_comm run --arms oracle_messages frozen_symbol_head --runs 10 \
    --updates 300 --worlds 16 --interventions

python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2 --b 1000
```

All runs use equal agent-steps per arm (updates × worlds × slots × rollout length), recorded in
each run's manifest.

## 6. Results (measured, M5 non-rival, CPU)

Campaign: n = 10 runs per arm, 200 updates x 8 worlds x 4 slots x 64 rollout
= **409,600 agent-steps per run, equal in every arm** (each run's manifest records the budget).
Evaluation: 32 held-out episodes (env seeds 5000+), 128 ticks, sampled actions. Seeds
`7000 + 100*arm + run`. Commands in §5; tables in
`benchmarks/learning/results/exp2/` (`analysis.md`, `summary.parquet`, `comm_stats.parquet`,
`contrasts.parquet`).

| arm | food/listener/tick [95% CI] | emitter rate | delivery rate | CIC nats [ceiling] | I(m;x_priv) | H(m) / routine share |
|---|---|---|---|---|---|---|
| (i) no_comm | 0.0429 [0.0365, 0.0493] | 0.0000 | 0.0000 | 0 [-0] | 0 | 0 / n/a |
| (ii) random_messages | 0.0589 [0.0463, 0.0714] | 0.0023 | 0.0066 | 2.71e-05 [0.0469] | 0.0024 | 2.28 / 0.20 |
| (iii) learned_ff | 0.0418 [0.0339, 0.0498] | 0.0049 | 0.0146 | 4.09e-06 [0.0937] | 0.0026 | 2.07 / 0.25 |
| (iv) learned_recurrent | 0.0532 [0.0427, 0.0637] | 0.0029 | 0.0083 | 2.63e-05 [0.0469] | 0.0024 | 2.30 / 0.21 |
| (v) oracle_messages (PRIVILEGED) | 0.0462 [0.0352, 0.0573] | 0.0028 | 0.5050 | 4.11e-05 [1.14] | 0.0027 | 2.32 / 0.19 |
| (vi) frozen_symbol_head | 0.0425 [0.0300, 0.0549] | 0.0052 | 0.0151 | 2.52e-05 [0.0798] | 0.0027 | 2.02 / 0.32 |

Every column is the **mean over the arm's 10 runs** (the experimental unit). Rates are per
agent-tick over all living slots; listening lifetime is 128.0 in every run (no listener death
inside the 128-tick episode, so food intake is the only live dependent variable). CIC is in
nats; the ceiling column is the mean of H(m) over the same runs' delivered messages; H(m) is the
per-run pooled entropy of emitted symbols and routine share the share of emissions carried by the
single most frequent symbol.

*Correction (AND-34 follow-up).* An earlier version of this table printed emitter rate, delivery
rate, CIC, I(m;x_priv), H(m) and the ceiling from **one run per arm** (the generator indexed
`rs[0]`) rather than from arm means; food and lifetime were already means. Regenerated from the
committed Parquet with the fixed generator (`experiments/exp2_comm.py`, `analyse`), the changes
are: emitter rate (ii) 0.0018→0.0023, (iii) 0.0115→0.0049, (iv) 0.0040→0.0029, (v) 0.0016→0.0028,
(vi) 0.0091→0.0052; delivery rate (ii) 0.0049→0.0066, (iii) 0.0341→0.0146, (iv) 0.0103→0.0083,
(vi) 0.0269→0.0151; CIC (ii) 1.02e-05→2.71e-05, (iii) 1.56e-05→4.09e-06, (iv) 2.39e-05→2.63e-05,
(v) 2.04e-05→4.11e-05, (vi) 2.82e-05→2.52e-05; and H(m) moves most: (ii) 0.017→2.28,
(iii) 0.093→2.07, (iv) 0.037→2.30, (v) 0.016→2.32, (vi) 0.070→2.02 nats (routine share 0.19-0.32).
The one-run column had made the emitted alphabet look degenerate (one symbol repeated); the arm
means say that when these arms do emit, they spread across symbols. Nothing in the conclusion
depends on it: the near-silence reading rests on the emitter rates (0.23-0.52% of agent-ticks) and
on the CIC/I(m) values, both of which stay 3-4 orders of magnitude below their ceilings.

Interventions on the learned-recurrent arm (same 32 episodes, per run):

| intervention | food/listener/tick [95% CI] |
|---|---|
| none | 0.0532 [0.0427, 0.0637] |
| removal | 0.0530 [0.0427, 0.0634] |
| shuffle | 0.0532 [0.0427, 0.0637] |
| substitution | 0.0532 [0.0427, 0.0637] |
| delay 1 | 0.0534 [0.0429, 0.0639] |
| delay 2 | 0.0533 [0.0429, 0.0638] |
| delay 4 | 0.0531 [0.0427, 0.0634] |
| delay 8 | 0.0530 [0.0427, 0.0634] |

Pre-registered contrasts (Holm over the five; H2.5 not attempted):

| hypothesis | contrast | diff | Welch p | Holm p | reject |
|---|---|---|---|---|---|
| H2.1 | food (iv) vs (i) | +0.0103 | 0.122 | 0.365 | no |
| H2.2 | food (iv) intact − removal (one-sample t) | +0.0002 | 0.193 | 0.387 | no |
| H2.3 | CIC (shuffle-subtracted), (iv) vs (vi) | -0.00003 | 0.702 | 0.702 | no |
| H2.4 | I(m; x_private) (shuffle-subtracted), (iv) vs (vi) | -0.0003 | 0.059 | 0.236 | no |
| H2.5 | cross-play protocol diversity | — | — | — | not attempted |

### What this means (claim taxonomy of R-21)

- **No level above "uninformative" is reached in any arm.** All six arms converge to
  near-silence: median emitter rate <= 0.6% of agent-ticks and 8-10 of 10 runs per channel arm
  emit on under 1% of ticks. The channel's only learned use is to stay out of it, which is the
  rational response when emission costs energy and no listener uses the content.
- **Positive listening is absent:** CIC is 4e-06 to 4e-05 nats against ceilings of 0.05-1.14 nats;
  the listener's action distribution barely moves when an incoming symbol is replaced.
- **Positive signalling is absent:** I(m; x_private) is ~0.002-0.005 nats, i.e. what a
  near-silent emitter can carry, and its shuffle-subtracted value does not differ from the
  frozen-head artifact arm.
- **All four interventions change nothing measurable** (differences <= 0.0004 food/listener/tick,
  within noise), which is consistent with there being nothing to remove, shuffle, relabel or
  delay.
- **The pre-registered sanity check fails:** the oracle arm (v), whose listeners receive the
  true patch direction on 50% of ticks, does not outperform no-comm (0.0462 vs 0.0429,
  overlapping CIs). At this budget the experiment is underpowered for its own validity gate, so
  the confirmatory part is **not interpretable** as evidence for or against functional
  communication; it is a negative result about learnability at 409.6k agent-steps, not about
  the possibility of communication.
- Reportable facts that stand on their own: (a) with a positive emission cost and no listener
  benefit, emission is extinct by ~50 updates in every arm including the oracle arm; (b) the
  communication measures, their nulls and the intervention harness run end to end on real
  data and behave correctly on planted fixtures (`tests/learning/test_comm_analysis.py`);
  (c) no run in any arm produces a candidate protocol, so nothing is called language.

### Deviations and limitations

- The pre-registered plan lists IV2 (shared vs K=4 families) and IV3 (emission cost 0 vs low) as
  pre-registered; at CPU scale only the primary cell (K=1, cost low) was run, as the
  pre-registration anticipated ("exploratory ... unless benchmark 2.10 shows budget").
- Episode horizon 128 and the 200-update budget were set by CPU throughput (0.28 ms/agent-tick
  at 4 threads; 60 runs ~2 h wall on 4 vCPU); the plan's GPU-scale cell is untouched.
- Emitted-symbol distributions are stored only for ticks where a slot spoke (99% of ticks are
  SILENT), so `comm_ticks.parquet` stays small; CIC sufficient statistics are stored per
  episode for every tick.

## 7. M5 redesign for information value (AND-25)

The §6 result was a task-design failure as much as a learning one: the oracle arm could not beat
no-comm, so the gate that makes the confirmatory comparison interpretable did not hold. This
section documents the redesign attempts, in the order they were run; every number is measured
with `experiments/exp2_gate.py` or the pilot script described here.

### 7.1 What was wrong with the original M5

1. **Nobody needed the information.** Initial energy 0.8 and decay 0.004 leave a listener alive
   for 200 ticks, longer than the 128-tick episode, so food only added an energy bump that the
   reward clip capped at +0.1. No trip could be wasted, so no trip had to succeed.
2. **The speaker had no reason to speak** (and cannot, under independent survival rewards unless
   the channel is externally written — which is exactly what the privileged oracle arm does).
3. **The information source died early under death pressure**: speakers are immobile at the
   centre and excluded from the patch, and any energy reserve they were given was silently
   clipped by `max_energy`, so the stream of oracle messages stopped mid-episode.

### 7.2 Design log (attempted presets)

| # | preset | change | oracle | no-comm | verdict |
|---|---|---|---|---|---|
| 1 | `information_sharing_survival` v1 | 1-cell patch, listeners 0.5 energy, decay 0.02 (25 ticks), no feed | 0.0015 | 0.0032 | nobody finds the patch |
| 2 | v2 | 3×3 patch, decay 0.015 (40 ticks), `patch_feed` station | 0.0508 | 0.0645 | random walk finds it; cue not learned |
| 3 | v3 | v2 with `max_energy` 3.2 (speakers survive the episode) and the patch relocating every 16 ticks | 0.072 | 0.136 | environment pays (scripted follower 0.771), learner still ignores the cue |
| scripted | v3 + privileged scripted follower | moves in the oracle direction each tick | 0.771 | — | the preset pays for the information |

Numbers are food per listener per tick, 300 (rows 1-2) or 600 (row 3) training updates, 16
evaluation episodes. Rows 1-3 are single pilot runs, not the gate: they are reported as design
evidence, not as confirmatory results. The scripted row is `experiments/exp2_scripted_oracle.py`
(PRIVILEGED BASELINE: it moves in the direction the oracle writes, nothing else).

### 7.3 Why the gate still fails: the environment pays, the learner does not learn

On the v3 preset the environment clearly pays for the information: the scripted privileged
follower collects 0.771 food per listener per tick with lifetime 128.0 and mean distance 0.96 to
the patch, while a learned no-comm policy collects 0.136 and a learned oracle policy 0.072 at
600 updates. The remaining gap is not the preset: it is that a randomly initialised PPO listener
receives its first reward only when it *arrives* at a patch it cannot see, so there is no
gradient toward "move in the cued direction" until it stumbles there, and at 4 vCPU the required
number of episodes is out of reach. Driving this with reward shaping or a supervised
message→action auxiliary loss would manufacture the behaviour the experiment is supposed to
discover, so it is not done here.

The forced choice, recorded rather than papered over:

1. Keeping arrival sparse (this preset) blocks learning at CPU scale but keeps the task honest.
2. Making arrival dense enough to learn (local food vision, or a 5×5 patch that random walkers
   stumble into) makes no-comm nearly as good as oracle, so the information stops being worth
   anything and the gate fails in the other direction — measured in attempts 1-2 above.

### 7.4 Gate result on the final preset (v3)

`experiments/exp2_gate.py`, 4 runs per arm, 600 updates x 8 worlds x 64 rollout, 32 held-out
episodes:

| arm | food/listener/tick [95% CI] |
|---|---|
| (v) oracle_messages (PRIVILEGED) | 0.627 [0.607, 0.648] |
| (i) no_comm | 0.092 [0.078, 0.105] |

Hedges' g = 26.4; Welch p = 7.6e-8; gate **passes** (g > 1, the oracle's mean above no-comm, and
the uncorrected p < 0.01). The gate is a single comparison, so no family correction applies to it;
a previous version called this p "Holm-adjusted over the five-contrast family", which was wrong —
Holm over one test is the identity. `gate.json` now records `p_uncorrected` = 7.6e-8 and
`p_if_one_of_five` = 3.8e-7 (what it would be as one member of the campaign's five-contrast
family); the five-contrast Holm family belongs to §7.6. The verdict is unchanged either way. Learning is bimodal per seed — an earlier 600-update pilot
at seed 0 stayed at 0.072 — so single runs are not evidence and the gate uses repeated runs.

### 7.5 Six-arm campaign on the validated preset

Run at the gate's budget with **n = 3 runs per arm** (a documented deviation from the
pre-registered n = 10: ~9-15 min per run on 4 vCPU made 60 runs a 3 h block, so far fewer were
affordable). Minimum detectable effect, exact two-sample noncentral t, two-sided alpha 0.05, 80%
power: d = 3.07 at n = 3 and d = 1.80 at n = 6. (An earlier version of this section quoted
1.62/1.97, which is the normal approximation and understates the requirement at these n; corrected
in the AND-34 follow-up, matching the independent recomputation in the research report.) H2.5 cross-play is deferred for
the same budget reason and is stated as deferred, not as a null result.

### 7.6 Measured results on the validated preset (n = 3 per arm)

| arm | food/listener/tick [95% CI] | lifetime | CIC nats [ceiling] | I(m;x_priv) | emit rate | delivery rate | H(m) / routine share |
|---|---|---|---|---|---|---|---|
| (i) no_comm | 0.0917 [0.0713, 0.1121] | 113.2 | 0 [-0] | 0 | 0.0000 | 0.0000 | 0 / n/a |
| (ii) random_messages | 0.0769 [0.0532, 0.1007] | 105.7 | 9.0e-06 [0.103] | 0.0028 | 0.0058 | 0.0166 | 2.22 / 0.29 |
| (iii) learned_ff | 0.0806 [0.0695, 0.0918] | 101.8 | 1.2e-05 [0.132] | 0.0032 | 0.0088 | 0.0254 | 2.22 / 0.32 |
| (iv) learned_recurrent | 0.0944 [0.0683, 0.1205] | 106.6 | 6.5e-06 [0.086] | 0.0034 | 0.0084 | 0.0233 | 2.26 / 0.25 |
| (v) oracle_messages (PRIVILEGED) | 0.6091 [0.5600, 0.6582] | 128.0 | 9.4e-05 [1.04] | 0.0207 | 0.0680 | 0.6076 | 1.78 / 0.45 |
| (vi) frozen_symbol_head | 0.0928 [0.0897, 0.0959] | 107.6 | 1.5e-05 [0.183] | 0.0106 | 0.1047 | 0.2724 | 2.17 / 0.32 |

All columns are means over the arm's runs (regenerated from the committed Parquet in the AND-34
follow-up; CIC and I(m;x_priv) previously showed one run's values, 1.8e-05→9.0e-06,
1.3e-05→1.2e-05, 7.8e-06→6.5e-06, 5.4e-05→9.4e-05, 1.2e-05→1.5e-05 and 0.0029→0.0028,
0.0036→0.0032, 0.0029→0.0034, 0.0026→0.0207, 0.0038→0.0106).

Interventions on (iv) (intact 0.0944): removal, shuffle, substitution and delays 1/2/4/8 all stay
within 0.0004 food/listener/tick of intact. Contrasts (Holm): H2.1 (iv vs i) +0.0027, p_holm 1.00;
H2.2 intact-minus-removal +0.0000, p_holm 1.00; H2.3 CIC -0.00003, p_holm 0.25; H2.4 I(m;x_private)
-0.004, p_holm 0.66. H2.5 deferred.

What the redesigned preset shows:

1. **The environment now pays for information**: the privileged oracle is at 0.609 vs 0.092 for
   no-comm (gate g = 26.4), and the oracle's listeners live the full 128 ticks.
2. **No learned arm uses the channel.** All four learned/control arms sit at 0.077-0.094 — inside
   the no-comm interval — with CIC of 1e-5 nats against ceilings of 0.08-0.18. Listeners do not
   respond to symbols, so the interventions on (iv) change nothing.
3. **The artifact control is visibly an artifact.** The frozen-symbol-head arm emits 12x more
   than the trained arms (10.5% of ticks vs 0.8%) because its head is never shaped by the task,
   and it is the most talkative (emit rate 0.105 of agent-ticks, delivery 0.27, H(m) 2.17 nats at
   a routine-symbol share of 0.32 — the mean over runs; a single-run snapshot in the first version
   of this table showed H(m) = 0.83). Its delivery rate (0.27) is
   therefore far above the learned arms (0.02-0.03) while its task performance and CIC are the
   same as no-comm: speaker-side activity with zero listening, exactly the confound Lowe et al.
   warn about. Reporting delivery-rate or speaker entropy alone would have "detected signalling"
   here; the causal measures do not.
4. **Why learned arms stay silent here too**: speakers are immobile and gain nothing from being
   heard (independent survival rewards, no kin structure, and a shared policy does not make the
   speaker's own advantage depend on the listener's success), so emission stays near its energy
   cost. This is the same qualitative conclusion as §6, now on a preset where the information is
   demonstrably worth having — silence is a property of the incentive structure, not of the
   task's payoff for information.

Caveats: n = 3 per arm (exact two-sample MDE d = 3.07 at alpha 0.05; 1.62 was the normal
approximation, corrected in the AND-34 follow-up), one preset, one model size,
mock task only. Nothing here is called language; no candidate protocol was observed.

## 8. Incentive structure ablation (AND-33, Experiment 2b)

§7 closes on a claim about the incentive structure rather than about the task: on a preset where
the information is demonstrably worth having (privileged oracle 0.609 vs no-comm 0.091
food/listener/tick, scripted follower 0.771), independent survival rewards still produce silence,
because an immobile speaker's own survival never depends on being heard. Experiment 2b tests that
claim directly by adding two **declared inductive biases** and comparing them against the no-bias
baseline under an otherwise identical bucket of arms, seeds, budget and analysis.

The scope rule that makes this legitimate is CREW.md §11: an inductive bias is allowed when it is
documented and compared against no bias. Both biased structures are labeled
`TEAM REWARD (INDUCTIVE BIAS)` and `KIN REWARD (INDUCTIVE BIAS)` in
`learning/config.py:STRUCTURE_LABELS`, in `learning/rewards.py`, in every Parquet table
(`reward_structure` and `reward_structure_label` columns) and in every table of this section. A
positive result is evidence about incentive structure, never about spontaneous emergence.

### 8.1 The three structures

| structure | what it adds to each agent's own survival reward | what it makes payable that the no-bias baseline cannot |
|---|---|---|
| `independent` (**INDEPENDENT REWARD (NO BIAS)**) | nothing | nothing: an agent's reward reads only its own transition, so a speaker that is not itself saved by its cue has no reason to emit one |
| `team` (**TEAM REWARD (INDUCTIVE BIAS)**) | `team_weight` × the mean survival utility of the world's living agents | the listener's survival: the speaker is paid when anyone in the world lives, so its cue becomes instrumentally useful to itself |
| `kin` (**KIN REWARD (INDUCTIVE BIAS)**) | `kin_weight` × the mean survival utility of the agent's living blood relatives (shared lineage root, self excluded) | the survival of descendants: an informed parent is paid when its own offspring reach the patch, so the cue is worth transmitting to kin specifically |

"Survival utility" is the alive/death term only (`survival_utility` for a living agent,
`-death_penalty` for one that died over the transition); the energy term stays individual. Neither
bias can pay for speaking: no reward term reads the emitted message, and a message only ever costs
energy, so any emission that appears is instrumentally motivated by the group term.

Blood relations need a genealogy, and the contract deliberately gives the policy none
(`contracts.Observation` carries no agent or lineage id, `StepInfo` carries `agent_id` but no
parent). The lineage is therefore tracked **learning-side, in the reward only**:
`learning/genealogy.py` keeps an agent-id → founder-root table and advances it from the mock
state's `parent_id` (one documented mock-specific read; nothing about it reaches an observation).
A `kin` run refuses to start without that table (`RewardConfig.kin_capacity`).

### 8.2 The shared environment

Kin weighting is vacuous when every agent is a founder and nothing is ever born, so the three
structures run on `information_sharing_survival_inherit` (`mocks/tasks.py`, documented in
`mocks/README.md`): byte-identical to `information_sharing_survival` except that the mock's
existing reproduction rule is on (`reproduce_threshold` 2.2, `reproduce_cost` 0.6,
`offspring_energy` 0.6). Everywhere else the preset, the role split, the patch, the decay and the
communication cost are unchanged, and **all three structures share this one environment**, so the
comparison is between reward structures only. No new mechanic was added for the reward: patch
feeding and reproduction both already existed.

### 8.3 Forced battery, held identical across structures

Five arms per structure (the six of §2 collapsed to the ones that can bear on this question):
`no_comm`, `random_messages`, `learned_recurrent`, `oracle_messages` (PRIVILEGED) and
`frozen_symbol_head` (the artifact control). Per structure and arm: the intact evaluation, the
seven causal interventions on `learned_recurrent`, CIC with its N1 permutation null, `H(m)` and
the routine-symbol share beside it (§A3.6), and the four pre-registered contrasts. One Holm family
covers all structures × contrasts, so the three structures share a single correction.

Command (five shards, one per arm; each shard runs the three structures at n = 3):

```
~/.capy/work/run_exp2b.sh <arm>   # wraps:
python -m experiments.exp2_comm run --arms <arm> \
  --reward-structures independent team kin \
  --task information_sharing_survival_inherit --out benchmarks/learning/results/exp2b \
  --runs 3 --updates 600 --worlds 8 --rollout-len 64 --episodes 32 --horizon 128 --interventions
python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2b
```

Seeds are identical across structures (`7000 + 100 × arm-index + run`), and the run budget is
1,228,800 agent-steps per run as in §7. At n = 3 per arm and structure the minimum detectable
effect is d = 3.07 (two-sided alpha 0.05, 80% power; 1.62 was the normal approximation, corrected
in the AND-34 follow-up), so only a large effect is detectable; this is stated as a limit, not as
a null result. The n = 10 campaign of
the independent-reward arms remains gated on the compute decision and is not run here.

### 8.4 Measured results (n = 3 per arm and structure)

Every number below is `benchmarks/learning/results/exp2b/summary.parquet` (per-run means and
95% CIs over runs) and `comm_stats.parquet`; the whole battery is in `analysis.md` beside them.

**The environment still pays for information in all three structures** (the payoff, not the
reward structure, sets this):

| structure | oracle (PRIVILEGED) | no_comm | Hedges' g | Welch p |
|---|---|---|---|---|
| independent | 0.669 [0.624, 0.715] | 0.149 [0.108, 0.191] | 13.5 | 8e-05 |
| team (BIAS) | 0.644 [0.601, 0.687] | 0.155 [0.127, 0.183] | 15.3 | 1e-04 |
| kin (BIAS) | 0.670 [0.596, 0.744] | 0.181 [0.150, 0.211] | 9.8 | 2e-03 |

**Reward structure did not produce functional signalling.** Food per listener per tick, per arm:

| structure | no_comm | random_messages | learned_recurrent | frozen_symbol_head | learned vs no_comm (p, p_holm) |
|---|---|---|---|---|---|
| independent (NO BIAS) | 0.149 [0.108, 0.191] | 0.118 [0.085, 0.150] | 0.088 [0.076, 0.100] | 0.103 [0.095, 0.111] | -0.061 (0.09, 1.00) |
| team (BIAS) | 0.155 [0.127, 0.183] | 0.133 [0.097, 0.169] | 0.122 [0.091, 0.153] | 0.138 [0.113, 0.163] | -0.033 (0.20, 1.00) |
| kin (BIAS) | 0.181 [0.150, 0.211] | 0.110 [0.092, 0.129] | 0.104 [0.100, 0.108] | 0.150 [0.139, 0.160] | -0.077 (0.04, 0.44) |

Causal battery on `learned_recurrent`, per structure ((iv) intact minus each intervention,
food/listener/tick):

| structure | removal | shuffle | substitution | delay 1/2/4/8 | CIC nats [ceiling] | I(m;x_priv) |
|---|---|---|---|---|---|---|
| independent | -0.0002 | -0.0001 | -0.0003 | -0.0005 … +0.0005 | 1.8e-05 [0.19] | 0.0048 |
| team | +0.0007 | -0.0001 | 0.0000 | -0.0001 … -0.0001 | 4.5e-06 [0.12] | 0.0066 |
| kin | +0.0002 | +0.0003 | 0.0000 | +0.0001 … +0.0004 | 4.9e-06 [0.12] | 0.0056 |

Nothing moves: no intervention on the learned arm costs a listener food or lifetime in any
structure, CIC stays 3-4 orders of magnitude below its ceiling, no CIC flag survives, and no
contrast survives Holm (H2.2 p_holm 1.00, H2.3 1.00, H2.4 1.00 in every structure).

**The biases did change what agents emit, but not what listeners do with it.** Per-agent-tick
emission rate on (iv): 0.0099 [0.004, 0.016] independent, 0.0221 [-0.002, 0.046] team,
0.0139 [0.002, 0.026] kin; delivery rate 0.0275 [0.011, 0.044] / 0.0627 [-0.007, 0.133] /
0.0402 [0.007, 0.074]. So the group terms raise emission roughly 1.4-2.2x on point estimates
(CIs overlap), and none of that reaches the listener: no structure shows the coupling of message
to movement that makes a protocol functional. The one large effect of a bias is on supply, not on
comprehension.

**The artifact control still fires the naive detectors.** `frozen_symbol_head` emits on 36-56% of
agent-ticks (H(m) 2.4 nats, routine-symbol share 0.43-0.51) with CIC flags in 2 of 3 runs at a
ceiling of ~2 nats, while its food is indistinguishable from no_comm in every structure. Emission
statistics, CIC included, "detect signalling" in a network whose symbols carry nothing.

### 8.5 What this answers, and what it does not

Central question: does a documented incentive make functional signalling appear where independent
rewards produce silence? **Measured answer: no, not at this scale.** A team reward (0.122) and a
kin reward (0.104) leave the learned arm at or below its own no-comm baseline (0.155 / 0.181),
with a flat intervention battery and CIC at noise. Two of three point estimates of the learned arm
are *below* no-comm, and in the kin structure that deficit is nominally significant before
correction (p = 0.037, p_holm = 0.44) — the honest reading is "no gain, possibly a cost of
carrying a channel nobody reads", not "biases hurt".

That is a negative result about incentive structure, and it is informative: paying an agent for
its relatives' survival raises how much it speaks (1.4-2.2x) without raising how much its
relatives gain, so the bottleneck in this system is on the listening side (credit assignment
through a sparse arrival reward), not on the speaker's willingness. A bias that pays for talking
cannot substitute for a learner that can attribute arrival to a cue.

Limits, stated rather than smoothed: n = 3 per cell, so only a very large effect was detectable
(exact two-sample MDE at alpha 0.05, 80% power: d = 3.07 for the between-run contrasts and
d = 3.27 for the paired ones — an earlier draft quoted 1.62/1.97, which is the normal-approximation
value and understates the requirement at this n; corrected here); one model size; one preset; mock task only; the kin arm's
relatives come from a reproduction rule that changes population dynamics relative to §7 (which is
why the `independent` structure is re-run here rather than borrowed from §7.6); H2.5 cross-play is
not attempted. Nothing here is language; no candidate protocol was observed; and the reward
structures are inductive biases, so they say nothing about whether unaided emergence would produce
signalling at a larger budget.

## 9. Scaffolded co-adaptation (AND-34, Experiment 2c)

§8's numbers support two readings: listeners cannot exploit a learned channel, or a co-evolving
pair never bootstraps one because early random messages carry no learnable signal. The oracle arm
(0.669 vs 0.092) shows listeners *can* exploit an informative channel, which points at the second
reading. This section tests it directly.

### 9.1 The two cells

| cell | protocol | label |
|---|---|---|
| `none` | trained exactly as the Experiment-2b arms | none |
| `scaffold` | first third of the run: the environment writes the true patch direction into each listener (`oracle_messages=True`) while the speaker is held silent — the new `receive_only` channel mode masks the emitted-symbol head to SILENT, so the policy hears but cannot speak and pays no emission cost. Then the symbol head is released, the oracle is switched off, and the pair co-adapts for the remaining two thirds at an identical budget. | **SCAFFOLDING (INDUCTIVE BIAS)** |

What the bias makes learnable, in one sentence: it gives the listener a reward-relevant gradient
toward "move in the direction I am told" before it has to discover that a *speaker* could be the
one doing the telling, which is exactly what a randomly initialised pair cannot get on its own.

Labels: `learning/config.py:SCAFFOLD_LABEL`, `learning/comm.py` (`receive_only` docstring), a
`cell` column in every Parquet table and `cell_label` in each `config.json`, and every table below.
Nothing is ever pooled across cells.

### 9.2 Commands

```bash
~/.capy/work/run_exp2c_all.sh   # two shards (one per cell), n = 5, 600 updates, interventions
python -m experiments.exp2_comm analyse --out benchmarks/learning/results/exp2c
```

n = 5 per cell, identical seeds (7300-7304), budget and analysis as §8; exact MDE at alpha 0.05,
80% power is d = 2.03 (between-run) and 1.69 (paired). The six-arm reference points are those of
§8.4 (same preset, seeds and budget), not re-run.

### 9.3 The mismatch test

After release, the listener keeps its trained policy and the speaker it hears becomes an untrained
one: every would-be emission is replaced by an independent uniform draw over the 16 symbols
(`fresh_speaker`, `learning/interventions.py`). A protocol that exists only because the listener
ignores messages does not degrade under it; a real one does. It is reported beside the standard
`removal` intervention, with the same pairing (same policy, same worlds, same seeds).

### 9.4 Measured results (n = 5 per cell, learned recurrent, independent reward)

| cell | food/listener/tick [95% CI] | lifetime | H(m) / routine share | emit rate | delivery rate | CIC nats [ceiling] | I(m;x_priv) |
|---|---|---|---|---|---|---|---|
| `none` (plain) | 0.0921 [0.0837, 0.1004] | 124.5 | 2.40 / 0.24 | 0.0260 | 0.0730 | 1.1e-05 [0.38] | 0.0060 |
| `scaffold` (BIAS) | 0.1168 [0.0984, 0.1352] | 125.0 | 2.38 / 0.23 | 0.1658 | 0.3925 | 1.4e-05 [1.55] | 0.0120 |

All columns are means over the cell's five runs. (The first version of this table printed the
first run's emitter and delivery rates, 0.0096/0.0274 and 0.0209/0.0606; the arm means are above.
Emission is heavy-tailed across seeds in the scaffold cell, which is why the mean is far from that
first run.)

Reference points from §8.4 (`independent` structure, same preset and budget): no_comm 0.149,
random_messages 0.118, oracle_messages (PRIVILEGED) 0.669, frozen_symbol_head 0.103.

The scaffold is +0.0248 food/listener/tick (+27% on the point estimate, Cohen's d = 1.52 against
the cell's own spread), Welch p = 0.056, p_holm = 0.169 (H2.6, added to the same Holm family at the
brief's request and reported whether or not it clears): **not significant at n = 5, and below the
cell's MDE (d = 2.03), so it is a direction, not a demonstrated gain.**

Causal battery on the scaffold cell's learned arm (intact 0.1168; the scaffold cell emits on
16.6% of agent-ticks at a 39% delivery rate, so there is plenty of signal to remove if any of it
mattered):

| intervention | food/listener/tick | delta from intact | paired p |
|---|---|---|---|
| removal | 0.1137 | -0.0031 | 0.35 |
| shuffle | 0.1196 | +0.0028 | — |
| substitution | 0.1147 | -0.0021 | — |
| delay 1/2/4/8 | 0.1168 / 0.1188 / 0.1144 / 0.1150 | 0.0000 … -0.0018 | — |
| **fresh_speaker (mismatch test)** | 0.1178 | **-0.0010** | **0.82** |

Replacing the trained speaker with an untrained one does not hurt the listener at all, and neither
does removing the channel: the released policy's food does not come through messages.

### 9.5 What the scaffold actually did: learnable, then lost

The training curves show the mechanism directly (food per agent-tick from
`training_curve.parquet`, the last scaffold update and the first release updates):

| seed | fd at update 199 (end of scaffold) | update 210 | update 300 | update 599 |
|---|---|---|---|---|
| 7300 | 0.715 | 0.219 | 0.182 | 0.230 |
| 7301 | 1.109 | 0.254 | 0.254 | 0.154 |
| 7302 | 0.377 | 0.230 | 0.172 | 0.246 |
| 7303 | 0.824 | 0.197 | 0.188 | 0.236 |
| 7304 | 0.303 | 0.189 | 0.270 | 0.168 |
| mean | 0.666 | 0.218 | — | — |
| plain cell, update 199 | 0.210 | 0.205 | 0.254 | 0.156 |

Under the oracle the listener does learn to reach the patch (mean 0.666 by the end of the scaffold,
one seed above 1.1 per agent-tick). Within ten updates of the release it is back at the plain
cell's level and stays there: once the oracle is switched off, the only messages available are the
speaker's untrained ones, which are uncorrelated with the patch, so the listener's gradient pushes
it away from the channel and the speaker gets no gradient that would align anything. The scaffold
installs the listener's half of a protocol and co-adaptation throws it away.

### 9.6 Answer to the question, and what it licenses

Does a documented incentive-plus-scaffold make functional signalling appear where plain training
produces silence? **No.** The scaffold cell's food is not distinguishable from the plain cell's
(p_holm = 0.17), and — the sharper result — its behaviour is causally independent of messages: the
fresh-speaker mismatch test costs 0.001 food/listener/tick (p = 0.82) and channel removal costs
0.003 (p = 0.35). Nothing here is a protocol; nothing here is language.

The lever is now measured out at this scale: neither a biased incentive (§8) nor a scaffolded
listener (§9) installs a communication protocol, and the mechanism is visible — the pair can learn
to use a good speaker but cannot *create* one from a random one, because the release has no
correlated signal for either side to climb. What remains, and what the compute decision is about,
is budget and credit-assignment depth: more parallel worlds and more updates give a randomly
initialised speaker more chances to become usefully correlated with a listener's success by
accident, which is the only bridge this setup has.

Limits: n = 5 per cell (MDE d = 2.03/1.69), one model size, one preset, one scaffold fraction
(1/3), mock task only; a scaffold fraction sweep or a longer release were not run, and the
no-scaffold large-budget version that could test the bootstrap claim is proposed, not run.
Nothing here distinguishes "impossible at this scale" from "requires more compute"; it bounds what
this budget buys.
