# GODSEED v1 research report: survival adaptation and emergent communication in a mock world

Status: **v1 draft, 2026-12-06, revised 2026-12-07** (memory section §4.2b added; §4.2 and Q1b superseded, see §8). Every number below is measured and traceable to a committed table: each results subsection names the generated table it comes from, and [reproducibility.md](reproducibility.md) gives the command that rebuilds that table from committed data. Limits are in [known_limitations.md](known_limitations.md); the plan this report tests against is [implementation_plan.md](implementation_plan.md).

**The one-sentence version.** Randomly initialised neural agents learn to survive in a mock gridworld within minutes of CPU time, but nothing in three campaigns produced functional communication: not with independent rewards, not with team rewards, not with kin rewards; and the two results that matter most are that recurrence demonstrates a memory advantage once the task stops rewarding a fixed habit (the original cue task rewarded it, which is why the earlier null is superseded) and that the artifact control would have fooled a statistics-only detector.

## Abstract

We trained randomly initialised policies — feedforward PPO, GRU-128 recurrent PPO, a pooled-critic MAPPO variant, in-world neuroevolution and a hybrid RL+evolution arm — on a JAX mock gridworld with an energy-ledger survival reward, and asked four questions: does learning beat random survival, does recurrence buy memory, does a signalling channel become functional, and does a documented incentive structure make it functional. Learned arms beat random by a wide margin on survival and food collection (food per slot 30.78–31.79 against 1.92 for random, M1, n = 5–10), and the survival DV saturates on the fully observable task, which limits what "adaptation" can mean there. Recurrence produced a confirmed memory advantage, but only on the second cue task: on the original criterion-2.8 preset the GRU reached 0.212 train and 0.172 held-out success against a memoryless ceiling of 0.5 — a null that was later traced to the preset rewarding a fixed site commitment (every committing run scored 1.000 on the episodes cued to its site and 0.000 on the rest), so it measured habit installation rather than memory (§4.2 is superseded by §4.2b). On `cue_memory_switch`, where a blind commitment scores 0.345 against a cue-follower's 1.000, the GRU beats feedforward by +0.450 [0.112, 0.756] at 240 updates and +0.350 [0.125, 0.631] at 960, reaching 0.863 against feedforward's 0.512. No communication arm produced a candidate protocol in any campaign: CIC stayed 10⁻⁵ nats against ceilings of 0.05–1.04, every causal intervention was null, and the frozen-symbol-head artifact emitted 12× more than trained arms (10.5 % vs 0.8 % of ticks) while performing identically to no-comm — exactly the confound that makes emission statistics alone misleading. Under team and kin incentive biases (declared inductive biases), emission rose 1.4–2.2× while listener food did not move. Every contrast in Exp 2 and 2b is at n = 3 per cell, where only d ≥ 3.07 is detectable (the campaign docs' 1.62 is an arithmetic error corrected here); at that sample size most of what we report is a measurement battery that works, plus a set of effects too large to have occurred by chance.

## 1. Questions

| # | Question | Pre-registration | Verdict |
|---|---|---|---|
| Q1 | Which learning mechanisms let randomly initialised agents survive longer, and do gains generalise to held-out worlds? | Exp 1, plan §2 | Answered for the mock: learning works (large effect), recurrence unconfirmed, generalisation gap measurable and large on the saturated task |
| Q1b | Does the GRU beat feedforward when memory is required (M2 cue-memory)? | Criterion 2.8, H1.2, superseded by the AND-27 cue-switch protocol | **Positive on the gate task** (§4.2b): GRU − FF +0.450 [0.112, 0.756] at 240 updates and +0.350 [0.125, 0.631] at 960. The criterion-2.8 negative (§4.2) is superseded: that preset rewarded a cue-blind commitment, so it could not separate memory from habit |
| Q1c | Does the discount factor matter when reward is delayed (M4, γ ∈ {0.99, 0.995, 0.999})? | Plan §3.4 (exploratory) | **Negative**, and the stated mechanism does not hold: no arm reaches the payout at all |
| Q1d | Does a pooled centralized critic beat IPPO? | Criterion 3.5 | **Not adopted.** No matched-budget, fully committed comparison exists |
| Q2 | Does a signalling channel carry information about the speaker's private observation, and does it causally change listener behaviour? | Exp 2, plan §3 | **Negative and uninterpretable as a test of communication**: the task's own validity gate failed at the original budget |
| Q2b | On a task where information is demonstrably worth money, do learned arms use it? | Exp 2 validated preset | **Negative**: all learned arms at no-comm level, all interventions null |
| Q2c | Does a declared incentive bias (team reward, kin reward) produce functional signalling where independent rewards do not? | Exp 2b | **Negative at this scale**: emission rises, comprehension does not |
| Q3 | Does the evolution machinery select, transmit and persist as claimed? | Criteria 4.3–4.5 | Partly answered: selection machinery works on a planted trait, weight-level transmission is resolved, regime fitness effects are not |

## 2. System

### 2.1 Controller and learning engine

One shared policy across agent slots, acting on the contract `Observation` (11×11 egocentric grid, biological state, inventory, nearby agents and objects, received signals) and emitting the contract `AgentAction` (action type, target, direction, parameter, emitted symbol) — see `contracts/README.md`.

| component | configuration | parameter count |
|---|---|---|
| feedforward PPO (`c_ff_ppo`) | MLP core, entity and communication encoders shared with the recurrent arm | 85,680 |
| recurrent PPO (`d_gru_ppo`) | GRU-128 core | 114,544 |
| MAPPO (`g_mappo`) | IPPO plus pooled centralized critic | see `benchmarks/learning/param_counts.py` |
| evolution (`openes`, `truncation_ga`) | per-agent genomes, no gradients | see `docs/learning/evolution.md` |
| hybrid (`f_hybrid`) | evolved initialisation + within-lifetime PPO | **not run** (no committed `f_hybrid` runs) |

PPO details, seeds and checkpoint format are in `docs/learning/engine.md`; the reward is the survival reward of `docs/learning/reward_design.md` (0.01 per tick alive + clipped energy delta − 1.0 on death), with team and kin terms available only as declared biases (`TEAM REWARD (INDUCTIVE BIAS)`, `KIN REWARD (INDUCTIVE BIAS)` in `learning/config.py:STRUCTURE_LABELS`).

### 2.2 Environment

Mock JAX gridworld, tasks M0–M6 (`mocks/README.md`). All results are **MOCK-ENV**: this is not Engineer 1's simulation, and nothing here tests whether a behaviour survives in a real ecosystem.

| task | what it tests | horizon | key quantity |
|---|---|---|---|
| M0 `slot_reuse_fixture` | contract transitions (death, birth, same-tick reuse, truncation) | vary | fixture only |
| M1 `food_collection` | survival with regrowing food | 256 | food per slot |
| M1′ `partial_observability` | perception-limited survival | 256 | food per slot |
| M2 `cue_memory` | memory: cue at t = 0, movement masked for D, two identical sites | D + 16 | success (food eaten) |
| M3 `obstacle_navigation` | navigation with walls | 128 | food per slot |
| M4 `delayed_reward` / `_hard` | credit assignment with a 10-tick payout delay | 256 | food per slot |
| M5 `information_sharing` (+ `_rival`, `_survival`) | communication: speakers see a hidden patch, listeners do not | 128 | food per listener per tick |
| M6 `reproduction` | birth/death with inherited genomes | 256 | population integral |

### 2.3 Channel

Sixteen symbols plus `SILENT` (no cost), delivered one tick later to at most M nearest agents within range R. Emission costs energy; nothing in the environment pays for being heard. Under independent rewards a speaker's own survival never depends on a listener's behaviour — the structural reason all communication results below are negative, and the reason Exp 2b exists.

## 3. Methods

### 3.1 Units, seeds and budgets

The experimental unit is **one independent run** (a training seed; for baselines, one evaluation seed set). Agents, episodes and ticks are never pooled into a p-value. Seeds: tuning 0–2 (one sweep), development/confirmatory 1000+, held-out environment seeds 5000+, Exp 2 seeds 7000–7509, gate seeds 9000–9003. Budgets are matched across arms inside a campaign and recorded per run in `run_manifest.parquet`; the full inventory is generated in [tables/coverage.md](tables/coverage.md). Campaign size: 253 committed Exp 1 runs, 60 Exp 2 runs, 8 gate runs, 18 validated-preset runs, 45 Exp 2b runs.

### 3.2 Evaluation

Frozen policies, E = 32 episodes per distribution on held-out seeds, sampled actions primary and greedy secondary, each episode's own horizon as τ. Primary DV `lifespan_rmst_ticks` (restricted mean survival time to τ) with censoring flags; task-specific success metrics where lifespan saturates.

### 3.3 Statistics

Primary contrasts are two-sided Welch t-tests on per-run scores with Mann–Whitney U as a robustness check and Holm step-down over the pre-registered family (methods: [docs/analytics/methods.md](../analytics/methods.md) §A2). Effect sizes: Hedges' g and Cliff's δ with 95 % percentile bootstrap CIs over runs (10,000 resamples, seed 20261206). Power at 80 %, α = 0.05: d ≈ 3.07 (n = 3), 2.02 (n = 5), 1.32 (n = 10); under the Holm-worst α = 0.01, 2.38 (n = 6) and 1.69 (n = 10) (`uv run --with statsmodels python -c "from statsmodels.stats.power import TTestIndPower as T; print([round(T().solve_power(nobs1=n, alpha=a, power=0.8),2) for a in (0.05,0.01) for n in (3,5,6,10)])"`). Note: the committed campaign docs quote d = 1.62 at n = 3 and per-arm p-values labelled Holm-adjusted; the corrected values are in the generated tables and this report uses them. A contrast below its MDE is reported **inconclusive**, never as a null. For communication statistics each run's MI is compared with a permutation null (`docs/analytics/exp2_amendment_v1.md`).

### 3.4 Gates

Two gates had to pass before a hypothesis could be tested, and both are part of the record rather than the results:

1. **Oracle payoff gate** (does the task pay for information?). Exp 2's original M5 failed it; the rebuilt preset passes with the privileged oracle at 0.627 [0.607, 0.648] against no-comm 0.092 [0.078, 0.105], g = 26.4, p = 7.6e-8, and a scripted privileged follower at 0.771. The gate's p is labelled Holm-adjusted in the committed script but is a single comparison; the label is wrong.
2. **Memory-requirement gate** (does forgetting kill you?). The rebuilt M2 preset has random success 0.000 and privileged heuristic 1.000 at D ∈ {4, 16, 64}.

### 3.5 Provenance and analysis code

Every run manifest carries task, arm, seed, budget, reward, wall time and the git sha the run executed; tables are generated, never hand-typed (`benchmarks/learning/report_tables.py`, `python -m experiments.exp1_tables`, `python -m experiments.exp2_comm analyse`). The measurement battery itself is tested on planted fixtures (`tests/learning/test_comm_analysis.py`).

## 4. Results

Every table below carries its scale label. "CPU-SCALE" means a CPU-only campaign on 4 vCPU with the budget named in the table; "what this cannot support" is the sentence that keeps the number honest.

### 4.1 Experiment 1: survival adaptation on M1

Generated tables: [tables/exp1_endpoints.md](tables/exp1_endpoints.md), [tables/exp1_contrasts.md](tables/exp1_contrasts.md). Source: `benchmarks/learning/results/exp1/runs/`, 655,360 agent-steps per learned run, seeds 1000–1009 (`g_mappo` 1000–1004 at 983,040).

| arm | n | train RMST (τ = 256) | held-out RMST | censoring |
|---|---|---|---|---|
| a_random | 10 | 107.68 [105.42, 109.94] | 88.01 [86.50, 89.63] | 0.03 |
| b_heuristic (privileged baseline) | 10 | 253.57 [253.00, 254.25] | 203.37 [202.01, 204.64] | 0.97 |
| c_ff_ppo | 10 | 256.00 [256.00, 256.00] | 206.23 [202.25, 210.67] | 1.00 |
| d_gru_ppo | 10 | 256.00 [256.00, 256.00] | 206.14 [201.04, 211.39] | 1.00 |
| g_mappo | 5 | 256.00 [256.00, 256.00] | 214.29 [209.70, 218.71] | 1.00 |

Pre-registered contrasts this campaign can run (generated in [tables/exp1_contrasts.md](tables/exp1_contrasts.md); Holm over H1.1, H1.2 and H1.4, since H1.3 has no runs):

| hypothesis | contrast | n | difference [95 % CI] | Hedges' g | Holm p | verdict |
|---|---|---|---|---|---|---|
| H1.1: d > a, food_collection | d_gru_ppo − a_random | 10 / 10 | +148.32 [+146.06, +150.67] | 51.41 | <1e-4 | rejects (ceiling-limited: both arms at τ) |
| H1.2: d > c, cue_memory D = 16 | d_gru_ppo − c_ff_ppo | 10 / 10 | +0.20 [−0.39, +0.77] | 0.27 | 0.539 | below MDE (inconclusive) — **superseded**: this preset's memoryless ceiling is 0.5 by construction and every arm found the commit (§4.2b) |
| H1.4: d's relative gap < 0.5 | one-sample on per-run gap | 10 | gap 0.195 [0.174, 0.215] vs 0.5 → −0.305 [−0.326, −0.285] | −8.10 | <1e-4 | rejects (gap is 0.195, well below 0.5) |
| H1.3: f ≥ e | unavailable: no `f_hybrid` and no `e_evo` runs exist under `results/exp1/runs` | — | — | — | — | not run |

**Scale: MOCK-ENV, CPU-SCALE, n = 10 (n = 5 for g), 655,360–983,040 agent-steps per run.**
**What this supports.** Learning beats random survival by every measure (random 107.68 vs 256.00 train RMST; food per slot 30.78–31.79 vs 1.92 on the first-pass campaign, `docs/learning/survival_results.md`). The generalisation gap is real and measurable: c and d fall from a saturated 256 train to 206 held-out.
**What this cannot support.** Any ordering between c, d and g on train RMST: the column is saturated, censoring is 1.00, and the MWU p-values printed on those rows are tie artefacts. The MAPPO row is budget-mismatched (983,040 vs 655,360 agent-steps) and n = 5, so it is not an architecture comparison.

### 4.2 Experiment 1b: the memory null on M2 `cue_memory` — SUPERSEDED by §4.2b

Generated table: [tables/exp1_m2.md](tables/exp1_m2.md). Source: seeds 1000–1009, 245,760 agent-steps.

| arm | success, train | success, held-out [95 % CI] |
|---|---|---|
| a_random | 0.003 | 0.000 [0.000, 0.000] |
| b_heuristic (privileged baseline) | 1.000 | 0.491 [0.344, 0.594] |
| c_ff_ppo | 0.147 | 0.128 [0.016, 0.250] |
| d_gru_ppo | 0.212 | 0.172 [0.062, 0.297] |

**Scale: MOCK-ENV, CPU-SCALE, n = 10 per arm, 245,760 agent-steps.**
**Finding (negative, and informative).** Recurrence does not clear the memory-specific bar: the GRU sits at 0.172 held-out against a memoryless chance level of **0.5**, not 0, and five of ten seeds are at exactly 0.000. The one contrast that reaches Holm significance is a 0.63-tick difference in a 32-tick horizon (~2 %), carried by Welch alone (MWU p = 0.82). This is a learnability wall, not a demonstration that memory is impossible: the privileged heuristic also collapses out-of-distribution (1.000 → 0.491), which means the held-out success metric cannot separate "remembers the cue" from "commits to a site".
**What this cannot support.** Any positive memory claim; also any strong impossibility claim, since CIs at n = 10 are wide.

**Superseded, 2026-12-07 — and the reason matters more than the retraction.** The numbers above stand as measurements of this preset, but they cannot be read as a memory result: on two equidistant, equally cued sites with food only at the cued one, a cue-blind commitment has an expected success of exactly 0.5, and a cue-split of every exported episode shows the learned arms reaching it as *pure* commit policies — success 1.000 on the episodes cued to their site and 0.000 on the rest, in 29 of the 50 exported runs across both arms, every budget, and both diagnosis conditions (including runs trained with the cue permanently visible). The truth the paragraph above was reaching for is in §4.2b: the preset could not separate memory from habit, the cue task was rebuilt so that habit loses, and the recurrent advantage then appeared.

### 4.2b Experiment 1b, second pass: recurrence matters where habit cannot win

Full write-up: [exp1_memory_finding.md](exp1_memory_finding.md). Generated table:
[exp1_tables_and27_switch2.md](exp1_tables_and27_switch2.md). Source: tag `AND27-switch2-*`,
seeds 1000–1004, 32 worlds, 983,040 and 3,932,160 agent-steps per run.

The task (`cue_memory_switch`): three candidate sites on the top row, each exactly 4 moves from
spawn; a cue at tick 0 marks the site holding the single food unit; at tick 15 a **fresh cue names
a different site** and the food relocates; movement unlocks at tick 2. Scripted ceilings, measured
on one identical episode set (4 × 512 episodes, seeds 6000+): cue-follower 1.000, fixed-site commit
**0.345** (the analytic 1/3), first-cue-only memory 0.000, random 0.002. So a policy that does not
read the cue cannot pass 0.345, while one that does reaches 1.000.

| budget | arm | train success | held-out | per-run train |
|---|---|---|---|---|
| 240 | feedforward | 0.300 [0.000, 0.650] | 0.281 | 0.000, 0.875, 0.000, 0.625, 0.000 |
| 240 | **recurrent** | **0.750 [0.694, 0.812]** | 0.706 | 0.844, 0.719, 0.656, 0.812, 0.719 |
| 960 | feedforward | 0.512 [0.212, 0.800] | 0.512 | 0.812, 0.875, 0.000, 0.625, 0.250 |
| 960 | **recurrent** | **0.863 [0.781, 0.944]** | 0.787 | 0.875, 1.000, 0.875, 0.844, 0.719 |

Paired recurrent-minus-feedforward per run: **+0.450 [0.112, 0.756]** at 240 updates and
**+0.350 [0.125, 0.631]** at 960. The feedforward arm improves with budget (+0.212) but so does the
recurrent arm (+0.112) and the advantage does not close; at 960 the recurrent arm holds all five
seeds between 0.72 and 1.000 while the feedforward arm still has two at or near zero.

**Scale: MOCK-ENV, CPU-SCALE, n = 5 per arm per budget, five seeds per arm.**
**What this supports.** Recurrence confers a memory advantage when the task is constructed so that
a cue-blind commitment is strictly suboptimal — the contrast excludes zero at both budgets, is large
(+0.35 to +0.45 per run), and is absent on the preset where commitment already scores 0.5.
**What this cannot support.** A claim that the GRU reaches the cue-following ceiling: 0.863 against
1.000 leaves a residual gap, whose named next hypothesis is exploration pressure (entropy,
initialisation, population-based search), not more budget. One delay, one horizon, one layout, five
seeds; success is a single bit per episode, so the unit is the run and the intervals are wide.

### 4.3 Experiment 1c: the delay and budget ladder on M2

Generated tables: [tables/exp1_m2.md](tables/exp1_m2_sweep.md), and the committed `docs/learning/exp1_ladder_and27_gru.md` (byte-identical regeneration).

| cell | D | updates | agent-steps | success train | success held-out |
|---|---|---|---|---|---|
| AND27-d16-u60 | 16 | 60 | 245,760 | 0.081 [0.000, 0.244] | 0.075 [0.000, 0.212] |
| AND27-d16-u240 | 16 | 240 | 983,040 | 0.287 [0.081, 0.494] | 0.163 [0.000, 0.350] |
| AND27-d16-u960 | 16 | 960 | 3,932,160 | 0.381 [0.188, 0.512] | 0.256 [0.069, 0.444] |
| AND27-d64-u960 | 64 | 960 | 3,932,160 | 0.369 [0.175, 0.494] | 0.325 [0.138, 0.494] |

**Scale: MOCK-ENV, CPU-SCALE, n = 5 per cell, up to 3.93M agent-steps per run.**
**Finding.** Success rises 16-fold in budget on the point estimate (0.081 → 0.381 train) and then flattens: the paired 240 → 960 delta is +0.094 per run, 95 % CI [+0.000, +0.281]. At 240 and at 960 updates the five seeds return the *same* success vector (0.469, 0.000, 0.469, 0.406, 0.562), so the flat top is equally consistent with a learner plateau and with five seeds each converged to the same local optimum. The feedforward companion is lower at every rung (train 0.081 / 0.181 / 0.275 / 0.275; held-out 0.069 / 0.056 / 0.144 / 0.031), so **GRU ≥ FF at every rung** — while both remain below chance.
**What this cannot support.** Any claim that budget closes the gap; any formal GRU-vs-FF advantage (no committed test of that contrast, and n = 5 MDE = 2.02); the D = 64 old-preset sweep cell, whose 0.000 is a preset artefact (every run dies at tick 76 by construction).

### 4.4 Experiment 1d: the gamma null on M4

Generated tables: [tables/exp1_gamma.md](tables/exp1_gamma.md) and [tables/exp1_gamma_contrasts.md](tables/exp1_gamma_contrasts.md); committed `docs/learning/exp1_tables_and28.md` (byte-identical regeneration). The γ sweep with any variation runs on `delayed_reward_hard`; the plain `delayed_reward` canonical rows are saturated at RMST = τ and carry nothing.

| γ | RMST c_ff_ppo (train, τ = 256) | RMST d_gru_ppo (train) |
|---|---|---|
| 0.99 | 117.09 [116.31, 118.06] | 116.68 [116.02, 117.34] |
| 0.995 | 117.53 [117.04, 118.05] | 117.25 [116.24, 118.21] |
| 0.999 | 117.42 [116.40, 118.58] | 117.12 [116.34, 117.91] |

**Scale: MOCK-ENV, CPU-SCALE, n = 5 per arm per γ (seeds 1000–1004), 655,360 agent-steps.**
**Finding (negative).** No γ changes either arm's outcome, and no c−d contrast at any γ reaches significance (the per-γ contrasts are generated in [tables/exp1_gamma_contrasts.md](tables/exp1_gamma_contrasts.md)). The pre-stated mechanism — at γ ≤ 0.99, γ^100 = 0.37/0.61/0.91, so a larger γ should price delayed food more — **is not borne out**, because no learned arm reaches the delayed payout at all: the reward-hacking audit shows the ledger closed but the arms never collect. The null is therefore about task reachability for the learner, not about discounting.
**What this cannot support.** Any claim about discount sensitivity, or that γ is irrelevant in general. The baseline that solves the task is privileged.

### 4.5 Experiment 1e: MAPPO not adopted

Generated rows: [tables/exp1_endpoints.md](tables/exp1_endpoints.md) (the `g_mappo` cell) and [tables/exp1_contrasts.md](tables/exp1_contrasts.md).

The plan's criterion 3.5 required MAPPO to beat IPPO with g > 0.8 and Holm-adjusted p < 0.05 before adoption. **MAPPO is not adopted.** The only near-matched comparison is 5 MAPPO runs at 983,040 agent-steps against 10 IPPO runs at 655,360 (food_collection held-out 214.29 vs 206.14, g = 0.96, Welch p = 0.0549, Holm p = 0.1646), which is both budget-mismatched and below the n = 5 MDE of ≈2.02. The committed `mappo_vs_ippo_contrast.md` cannot be regenerated: its IPPO reference rests on five runs that were never exported, and the documented command now pools 24 tuning-sweep runs, which changes the conclusion. See [known_limitations.md](known_limitations.md) §8.

### 4.6 Experiment 2: the six-arm communication campaign

Generated table: [tables/exp2_arms.md](tables/exp2_arms.md). Source: `benchmarks/learning/results/exp2/`, n = 10 per arm, 409,600 agent-steps per run, seeds 7000–7509, 32 held-out episodes.

| arm | food/listener/tick [95 % CI] | emitter rate | CIC nats [95 % CI] | ceiling H(m) | I(m; x_priv) |
|---|---|---|---|---|---|
| (i) no_comm | 0.0429 [0.0369, 0.0491] | 0.0000 | 0 [0, 0] | 0 | 0 |
| (ii) random_messages | 0.0589 [0.0464, 0.0703] | 0.0023 | 2.71e-05 [1.09e-05, 5.30e-05] | 0.0575 | 2.39e-03 |
| (iii) learned_ff | 0.0418 [0.0342, 0.0493] | 0.0049 | 4.09e-06 [1.92e-06, 7.07e-06] | 0.0810 | 2.57e-03 |
| (iv) learned_recurrent | 0.0532 [0.0433, 0.0632] | 0.0029 | 2.63e-05 [1.83e-05, 3.57e-05] | 0.0580 | 2.36e-03 |
| (v) oracle_messages (PRIVILEGED) | 0.0462 [0.0361, 0.0567] | 0.0028 | 4.11e-05 [1.22e-05, 9.38e-05] | 1.05 | 2.65e-03 |
| (vi) frozen_symbol_head (artifact) | 0.0425 [0.0303, 0.0543] | 0.0052 | 2.52e-05 [1.53e-05, 3.71e-05] | 0.0796 | 2.70e-03 |

The numbers above are the arm means generated from `comm_stats.parquet`; the same table in `communication.md` §6 prints one representative run's emitter rate, delivery rate, CIC, I(m; x_priv) and H(m) rather than arm means (a generator bug at `experiments/exp2_comm.py:772`, recorded in [known_limitations.md](known_limitations.md) §8), so read this table for arm-level values.

Interventions on (iv) — removal, shuffle, substitution, delays of 1/2/4/8 — all stay within 0.0004 food/listener/tick of intact. Pre-registered contrasts: H2.1 +0.0103 (Holm p = 0.365), H2.2 +0.0002 (0.387), H2.3 −0.00003 (0.702), H2.4 −0.0003 (0.236), H2.5 not attempted. **The sanity gate fails**: the privileged oracle does not beat no-comm (0.0462 vs 0.0429, overlapping CIs).

**Scale: MOCK-ENV, CPU-SCALE, n = 10 per arm, 409,600 agent-steps.**
**Finding.** The confirmatory campaign is a negative result about **learnability at 409.6k agent-steps**, not about the possibility of communication, because its own validity gate did not pass. What it does establish: emission is extinct within ~50 updates in every arm including the oracle arm (the rational response when speaking costs energy and nobody listens); the measurement battery, nulls and intervention harness run end to end on real data; and no run produced a candidate protocol, so nothing here is called language.

### 4.7 Experiment 2 (validated preset): information worth money, still no signalling

Generated table: [tables/exp2_arms.md](tables/exp2_arms.md). Source: `benchmarks/learning/results/exp2_survival/`, n = 3 per arm, 1,228,800 agent-steps, seeds 7400–7405.

| arm | food/listener/tick [95 % CI] | CIC nats [95 % CI] | ceiling H(m) | emit rate | delivery rate |
|---|---|---|---|---|---|
| (i) no_comm | 0.0917 [0.0806, 0.1125] | 0 [0, 0] | 0 | 0.0000 | 0.0000 |
| (ii) random_messages | 0.0769 [0.0608, 0.1007] | 9.02e-06 [3.41e-06, 1.76e-05] | 0.0972 | 0.0058 | 0.0166 |
| (iii) learned_ff | 0.0806 [0.0708, 0.0906] | 1.17e-05 [9.90e-06, 1.33e-05] | 0.121 | 0.0088 | 0.0254 |
| (iv) learned_recurrent | 0.0944 [0.0802, 0.1210] | 6.48e-06 [2.77e-06, 8.88e-06] | 0.116 | 0.0084 | 0.0233 |
| (v) oracle_messages (PRIVILEGED) | 0.6091 [0.5594, 0.6396] | 9.43e-05 [5.31e-05, 1.75e-04] | 1.29 | 0.0680 | 0.6076 |
| (vi) frozen_symbol_head (artifact) | 0.0928 [0.0911, 0.0959] | 1.45e-05 [9.08e-06, 2.24e-05] | 0.718 | 0.1047 | 0.2724 |

**Scale: MOCK-ENV, CPU-SCALE, n = 3 per arm (MDE d = 3.07; the committed campaign docs quote 1.62, which is wrong — see §3.3), 1,228,800 agent-steps.**
**Findings.** (1) The environment now pays for information: privileged oracle 0.609 vs no-comm 0.092. (2) No learned arm uses the channel: all four sit inside the no-comm interval with CIC 10⁵ times below its ceiling, and every intervention on (iv) is null (H2.1 p_holm = 1.00, H2.2 1.00, H2.3 0.25, H2.4 0.66; H2.5 deferred). (3) **The artifact control defeats naive detectors**: `frozen_symbol_head` emits 12× more than trained arms (10.5 % vs 0.8 % of ticks, H(m) = 0.83 nats), delivers 0.27 against 0.02–0.03, and performs exactly like no-comm with CIC at noise — speaker activity with zero listening. Reporting delivery rate or speaker entropy alone would have "detected signalling" in a network whose symbols carry nothing; the causal measures did not.

### 4.8 Experiment 2b: incentive structure ablation

Generated table: [tables/exp2_contrasts.md](tables/exp2_contrasts.md). Source: `benchmarks/learning/results/exp2b/`, n = 3 per arm and structure, 1,228,800 agent-steps.

The payoff survives every structure: privileged oracle vs no-comm with Hedges' g = 10.8 / 12.2 / 7.8 for independent / team / kin (the uncorrected Cohen's d printed in `communication.md` §8.4 is 13.5 / 15.3 / 9.8), so the information is worth having in all three. Kin's gate passes only on the uncorrected p (0.0043). Food per listener per tick on the learned arm does not follow:

| structure | no_comm | learned_recurrent | learned vs no_comm (p, p_holm) |
|---|---|---|---|
| independent (NO BIAS) | 0.149 [0.108, 0.191] | 0.088 [0.076, 0.100] | −0.061 (0.09, 1.00) |
| team (BIAS) | 0.155 [0.127, 0.183] | 0.122 [0.091, 0.153] | −0.033 (0.20, 1.00) |
| kin (BIAS) | 0.181 [0.150, 0.211] | 0.104 [0.100, 0.108] | −0.077 (0.04, 0.44) |

The causal battery is flat in every structure (removal, shuffle, substitution and delays all within ±0.0007; CIC 4.5e-06 to 1.8e-05 against ceilings 0.13–0.23). What the biases *did* change is supply, not comprehension: emission rate 0.0099 independent → 0.0221 team → 0.0139 kin (1.4–2.2× on point estimates, overlapping CIs), delivery 0.0275 / 0.0627 / 0.0402, with no corresponding movement in listener food.

**Scale: MOCK-ENV, CPU-SCALE, n = 3 per cell (MDE 3.07).**
**Finding (negative, and the most informative one we have).** Paying an agent for its relatives' survival raises how much it speaks and not how much its relatives gain. The bottleneck is on the **listening** side — credit assignment through a sparse arrival reward — not on the speaker's willingness. A bias that pays for talking cannot substitute for a learner that can attribute arrival to a cue. Caveat that forbids the stronger claim: the two biases are declared inductive biases, so this says nothing about whether unaided emergence would produce signalling at a larger budget.

### 4.9 Evolution: the selection machinery

Generated tables: `benchmarks/learning/results/evolution_selection_{43,44,45}.md`, `evolution_budget.md`, `hybrid_inheritance.md`, `hybrid_learning_sweep.md` (all regenerated byte-identically from committed Parquet).

| criterion | measurement | verdict |
|---|---|---|
| 4.3 selection sanity on a planted trait | trait mean shifts in the predicted direction against a no-selection control | **passes**; the machinery selects what it is told to select |
| 4.4 evolution-only persistence | population survives the horizon in the recorded share of worlds | pass reported as persistence, not open-endedness |
| 4.5 Darwinian vs Lamarckian | paired Lamarckian − Darwinian, n = 5: newborn-vs-parent learned distance −0.058 ± 0.021 (d = −3.35, p = 0.0017) | the **only resolved difference**; deaths +1.6 ± 11.1, births +0.6 ± 7.9, food/generation +1.28 ± 3.85 (p ≥ 0.4) |
| OpenES/GA vs random | 4.57 food/slot at equal budget vs random, candidate-quadrupling null (d = 0.18) | learning works, but 4× budget reaches only 7.18–7.35 against PPO's 30.8 |
| hybrid inheritance | Lamarckian − Darwinian weight distance −3.22 ± 0.84 pooled over n = 40 paired runs | weight-level transmission resolves; **no fitness effect resolves** |

**Scale: MOCK-ENV, CPU-SCALE, n = 5 (n = 40 pooled for the weight-distance sanity arm).**
**Finding.** The machinery transmits and selects as specified. Rejected: any claim that weight inheritance improves fitness, and any regime fitness ranking — the committed `evolution.md:388` line that calls the regimes "statistically indistinguishable on survival" hides a paired exploratory Lamarckian advantage on deaths (p = 0.0055) and food/slot (p = 0.0004) at n = 5; the honest statement is "no pre-registered regime effect; exploratory paired contrasts at n = 5".
**What this cannot support.** Anything about arbitrary traits or behaviours evolving: this is one synthetic trait in one hand-built world.

### 4.10 Engine and mock-environment throughput (engineering bounds, not results)

Generated: `benchmarks/learning/results_cpu.md`, `benchmarks/learning/results/mock_env_throughput.md`, `python benchmarks/learning/param_counts.py`.

Inference with a ~114K-parameter recurrent policy runs at ≈20,000–45,000 agent-steps/s on 4 vCPU; a PPO update grows roughly linearly in slots (8 → 33 → 152 s for A = 8 → 32 → 128), so acting is cheap and updating at A = 128 is expensive. Peak RSS and compile times are per process in `results_cpu.md`. **No GPU number exists**; nothing here is a claim about accelerator throughput.

## 5. Negative results, consolidated

These are findings, not footnotes. Each states why it is informative and what it does not license.

| # | Negative | Informative because | Does not license |
|---|---|---|---|
| N1 | **Superseded.** Recurrence gave no confirmed memory advantage on the criterion-2.8 preset (0.172 held-out vs a memoryless ceiling of 0.5) | the null was diagnosed rather than accepted: cue-splitting every episode showed the arms were perfect site-commit policies, i.e. the preset rewarded habit, and rebuilding the task so habit loses produced a positive recurrent contrast (§4.2b). The informative negative is the preset's, not the architecture's | "memory cannot be learned", "recurrence is useless" — and, after §4.2b, no longer "recurrence is unproven" either |
| N2 | Budget plateaus: 16× more steps yields +0.094 success per run with CI touching 0 | the plateau is measured with paired seeds and a bootstrap CI, and the seed vectors are identical across rungs | "the task ceiling is reached" — five seeds cannot distinguish a ceiling from five local optima |
| N3 | γ does not matter on M4 (all contrasts p ≥ 0.18) | the preregistered mechanism predicted an ordering and none appeared, and the audit shows why: no arm collects the delayed payout | "discounting is irrelevant"; this is a reachability null |
| N4 | MAPPO not adopted (best p = 0.055, budget-mismatched, n = 5) | adoption criterion was pre-registered and is unmet | "IPPO is better than MAPPO" |
| N5 | No functional communication under independent rewards, twice (n = 10, then n = 3 on a validated preset) | the second campaign ran on a task where the privileged oracle earns 6.6× no-comm (Hedges' g = 12.5, p = 0.0006), so "the task is not worth solving" is ruled out | "communication cannot emerge" — n = 3 (MDE 3.07) and a learnability wall at 1.2M steps |
| N6 | No functional communication under team or kin reward biases | biases raised emission 1.4–2.2× yet left listener food unmoved, locating the bottleneck on the listening side | "incentive structure does not matter" — only two biases, one preset, n = 3 |
| N7 | The frozen-symbol-head artifact matches trained arms on task performance while emitting 12× more | it demonstrates that emission rate, delivery rate and entropy can all rise without any listening; CIC and the interventions did not fire | that any specific detector is sufficient in general; the artifact is a single control |

## 6. Limitations

Summarised here, itemised with evidence in [known_limitations.md](known_limitations.md): mock environment only (§1 there), the 4-vCPU ceiling (§2), saturated primary DVs on M1 and M4 and the metric change they force (§3), seed-limited plateaus (§4), the n = 3/5/10 power ladder (§5), the two gates and their own defects (§6), unconfirmed contract items (§7), and the documentation defects this report resolves (§8).

## 7. Open questions that need compute or a different design

1. **Does functional communication appear at all?** Needs a GPU budget for n = 10 arms at ≥10⁷ agent-steps, or a design where arrival is dense enough to credit-assign without manufacturing the behaviour. The measured obstacle is not speaker willingness but listener credit assignment (`communication.md` §7.3).
2. **Is the M2 wall a learner limit or a metric limit?** Answered by §4.2b: it was the preset. A cue that changes mid-episode makes a blind commitment worth 0.345 against a cue-follower's 1.000, and on that task the recurrent arm beats feedforward at both budgets. What remains open is the residual gap to the ceiling (exploration-side, named there) and a capacity-matched GRU control.
3. **Do these results survive Engineer 1's simulation?** Every number here is from `mocks/`. Nothing transfers until it is re-run.
4. **Does the evolution path scale?** OpenES at 4× budget reaches 7.18–7.35 food/slot against PPO's 30.8 at a smaller budget; whether that gap closes with population size or generations is untested.
5. **Does the incentive result hold with a third structure** (for example a public-goods term) and at n ≥ 10? Two biases at n = 3 is not a map of incentive space.

## 8. Supersession and corrections

Where this report contradicts an earlier doc, this report is the record and the earlier text is superseded:

| earlier claim | where | this report says |
|---|---|---|
| "8 configs × 3 tuning seeds" sweep summary | `docs/learning/exp1_tables_sweep.md` | **updated 2026-12-07**: the tag matcher could not match its numbered tags, so the file was empty; it now accepts a wildcard (`--run-id-tag 'hp*'`) and the table is regenerated from the 24 committed sweep runs |
| "4 arms × 10 seeds" for M1 | `docs/learning/exp1_tables_m1.md` title | five arms, `g_mappo` n = 5 at a different budget |
| MAPPO contrast reproducible from the committed command | `docs/learning/exp1_tables_mappo.md` | not fully reproducible: fifteen of its twenty cells are committed and rebuildable, the five `d_gru_ppo`/`food_collection` 60-update cells are not, and the doc now states this with the retraining command (the overwrite hazard that forced the exclusion no longer exists under budget-tagged ids) |
| 4.5 regimes "statistically indistinguishable on survival" | `docs/learning/evolution.md:388` | no pre-registered regime effect; exploratory paired Lamarckian advantage on deaths and food/slot at n = 5 |
| three M5 preset pilot rows | `docs/learning/communication.md` §7.2 | retained as single-run design evidence, not as measurements |
| "Holm-adjusted" gate p | `experiments/exp2_gate.py` label | a single uncorrected comparison; the value stands, the label does not |
| memory is unconfirmed; the cue task cannot separate memory from habit (Q1b, §4.2, N1) | this report, earlier revisions | **superseded, 2026-12-07**: on `cue_memory` it cannot (memoryless ceiling 0.5, arms found the commit); on `cue_memory_switch` it can, and the recurrent arm wins at 240 and 960 updates (§4.2b) |
| the M2 wall is a learnability wall, "not a demonstration that memory is impossible" | §4.2, earlier revision | the wall was the preset; the memory demonstration exists in §4.2b |
