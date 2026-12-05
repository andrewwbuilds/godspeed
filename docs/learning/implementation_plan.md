# GODSEED Engineer 2: Implementation Plan, Acceptance Criteria and Pre-registration

Status: Phase 1 research document, written before any training. **Every threshold here is a pre-registered target, not a result.** The crew tests criteria on the CPU-only mock environments described in CONTRACT_V0 (contract v0, schema 0.1.0) unless a criterion is marked **[GPU]**, which means it needs more compute than a 4 vCPU / 16 GB machine can give within days. Design rationale is in [architecture_comparison.md](architecture_comparison.md), risks (R-xx) in [risk_register.md](risk_register.md), and prior work in [literature_review.md](literature_review.md).

## 0. Common methodology (applies to every phase and experiment)

**Experimental unit.** One independent run: a training seed plus its world(s). Agents, episodes and timesteps are never units (CREW.md; R-24). Every DV is first aggregated to one number per run.

**Seeds.** Disjoint ranges:
- tuning: seeds 0–99;
- development checks (phase acceptance): seeds 100–199;
- final pre-registered evaluation: seeds 1000+.

Environment seeds for held-out evaluation worlds come from a separate range (5000+), never used in training. Preliminary claims use n ≥ 5 runs per arm. CPU-scale confirmatory claims use n = 10. Final claims use n ≥ 20 where feasible (brief §17); when CPU makes n=20 infeasible, say so and report n=10 as preliminary.

**Evaluation protocol.** Policies frozen (no learning, no mutation unless the arm is an evolution arm being evaluated as a population process). Actions are sampled stochastically, because communication and mixed strategies need sampling; greedy evaluation is reported as secondary. E = 32 evaluation episodes per run on held-out env seeds. Run score = mean over episodes.

**Statistics (default analysis plan).**
- Primary contrasts: two-sided Welch's t-test on per-run scores. Mann–Whitney U is reported as a robustness check, and the claim requires both to agree in direction and significance.
- Family-wise error: Holm–Bonferroni over the pre-registered contrasts of each experiment, α = 0.05.
- Effect sizes: Hedges' g and Cliff's δ, with 95% percentile bootstrap CIs over runs (10,000 resamples).
- Multi-task aggregates: interquartile mean (IQM) with stratified bootstrap CIs and performance profiles, following Agarwal et al. 2021, "Deep RL at the Edge of the Statistical Precipice", arXiv 2108.13264 (opened). Seed-count reasoning follows Colas et al. 2018, arXiv 1806.08295 (opened) and Henderson et al. 2018, arXiv 1709.06560 (opened).
- **Power (analytic).** Minimum detectable effect at 80% power, two-sided two-sample t with equal n per arm (statsmodels `TTestIndPower`, a close approximation for Welch at equal n), α=0.05: n=5 → d≈2.02; n=10 → d≈1.32; n=20 → d≈0.91. With a Holm-worst-case α=0.01: n=10 → d≈1.69; n=20 → d≈1.13. Command: `uv run --with statsmodels python -c "from statsmodels.stats.power import TTestIndPower as T; print([round(T().solve_power(nobs1=n,alpha=a,power=0.8),2) for a in (0.05,0.01) for n in (5,10,20)])"`. Consequence: at n=10 on CPU, only large effects can be confirmed. Smaller effects are reported with CIs as inconclusive, not as null.
- Failed runs (NaN, crash, extinction) stay in the analysis with a pre-declared score (the worst observed value for that DV, or 0 lifespan for extinction) and are counted and reported. Runs are never silently dropped.
- Compute matching: arms are compared at equal **environment agent-steps** (primary) and wall-clock is reported (secondary). Evolution-only arms consume agent-steps too, without gradient updates.

**Provenance.** Every reported number comes from a committed script and config, with seed, git SHA, config hash, command and hardware recorded in the run metadata (Parquet + JSON). Synthetic data and fixtures are labeled SYNTHETIC. Projected numbers are labeled projected.

**Mock environments required (CPU; contract v0 shapes).** The mock suite is owned by the Foundation/mock workstream. The names below are functional requirements to map onto `mocks/` when it lands.

| ID | Mock task | Tests | Notes |
|---|---|---|---|
| M0 | Transition fixtures (SYNTHETIC trajectories) | GAE/bootstrap/reset correctness | death→birth next tick; death→empty gap→birth; truncation; all-dead; same-tick death+birth (both contract readings) |
| M1 | Food foraging, single and multi-agent, regrowing food | survival learning | energy decay per tick; CONSUME on food restores energy |
| M2 | Cue-memory (T-maze-like): a cue shown at t=0 says which of two food sites is real, revealed after a delay D | memory | chance = 50%; D swept {4, 16, 64} |
| M3 | Obstacle navigation to food | spatial encoder | |
| M4 | Delayed resource reward (food yields energy k ticks after CONSUME) | credit assignment, γ | |
| M5 | Information-sharing / asymmetry: some agents (speakers) see the location of a hidden food patch; others (listeners) do not; non-rival (patch feeds all) and rival (patch feeds one) variants | Exp 2 | oracle-message arm writes the true patch direction into the channel (labeled baseline) |
| M6 | Birth/death with slot reuse under a simple reproduction rule | evolution plumbing | parent energy threshold → offspring in a free slot |

## 1. Phases and acceptance criteria

Every phase also needs `pytest tests/learning -q` green and a short phase report with the commands that produced each number.

### Phase 1: Literature review, interfaces, mock environment
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 1.1 | Four research docs merged in docs/learning/ | This PR | — |
| 1.2 | Contract v0 dataclasses/pytrees for Observation, AgentAction, transition fields; shape/dtype tests against the defaults in CONTRACT_V0 | All fields and dtypes asserted, including `[8, head]` conditional masks | CPU |
| 1.3 | M0 fixtures exist with hand-computed expected returns/advantages (SYNTHETIC) | ≥6 fixture cases (list in M0) | CPU |
| 1.4 | Random policy (uniform over valid actions) steps M1 at W=16 worlds × A=32 slots for 1,000 ticks | Zero invalid actions reported by the env; no NaN; measured agent-steps/s recorded as the first benchmark (no threshold yet) | CPU |
| 1.5 | Observation audit: no agent_id/lineage in any obs field | Test passes (R-29) | CPU |

### Phase 2: Recurrent actor-critic + PPO engine
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 2.1 | Network output shapes for all heads at W×A batch; params in budget | Default config 100K–500K params; also reports for GRU 32/64/256 | CPU |
| 2.2 | Masked sampling | 10⁵ samples per head, 0 invalid; fully determined head gives log-prob = 0 and entropy = 0 (|x| < 1e-6); finite grads with all-but-one masked | CPU |
| 2.3 | GAE vs reference NumPy implementation on random tensors with terminated/truncated/born/alive patterns, plus M0 fixtures | max abs error < 1e-5 (float32) | CPU |
| 2.4 | Rollout/update recurrent consistency (R-04) | First-epoch importance ratio = 1 ± 1e-5 on all valid steps | CPU |
| 2.5 | Reset correctness | After `born`, the carry equals zeros (or the inherited init) exactly; changing the predecessor's history does not change the newborn's outputs (bitwise on CPU, one thread) | CPU |
| 2.6 | Reproducibility | Same seed, one CPU thread: identical metrics for 3 updates; different seeds differ | CPU |
| 2.7 | Learning on M1 single-agent (A=1, W=64), recurrent PPO, 5 dev seeds | Each of 5 seeds: final eval return > random baseline mean + 3·SD(random) within a budget of 5×10⁶ agent-steps (*projected* feasible on CPU; recalibrate after 1.4) | CPU |
| 2.8 | Memory on M2 (D=16), 5 seeds | GRU-128 success ≥ 90% in ≥ 4/5 seeds; feedforward success ≤ 60% in all seeds (chance 50%); Welch p < 0.01 | CPU |
| 2.9 | Stability | 0 NaN/Inf over all Phase-2 runs; gradient-norm, approx-KL, clip-fraction, per-head entropy and explained-variance logged every update | CPU |
| 2.10 | Benchmarks recorded (measured): inference agent-steps/s, train-step duration, compile time, peak RAM for W∈{16,64}, A∈{32,128}, GRU∈{32,64,128,256} | Table committed under benchmarks/learning | CPU |

### Phase 3: Survival learning and real-simulator integration
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 3.1 | Multi-agent M1 (A=32), shared recurrent IPPO, 10 dev seeds | Median per-run lifespan ≥ 2× random baseline; Welch and MWU p < 0.01 | CPU |
| 3.2 | vs heuristic forager (labeled baseline) | Report the ratio; no threshold (heuristic is a reference) | CPU |
| 3.3 | Reward-hacking audit (R-12…R-18) on every final checkpoint | Energy ledger closes to < 1e-4 relative error per episode; NOOP fraction, action n-gram top-10, inventory saturation and death-at-low-energy rate reported against random/heuristic | CPU |
| 3.4 | γ sweep {0.99, 0.995, 0.999} on M4 | Report lifespan vs γ with CIs (exploratory) | CPU |
| 3.5 | MAPPO arm on M1/M5 at equal agent-steps | Report the contrast vs IPPO; adopt MAPPO only if g > 0.8 and Holm-adjusted p < 0.05 | CPU |
| 3.6 | Integration with Eng 1 sim: contract tests pass; PPO beats random on lifespan in the real sim, 5 seeds | p < 0.05 (preliminary) | CPU (small world); **[GPU]** for full-size worlds |
| 3.7 | Held-out generalization (Exp 1 H1.4) | See Exp 1 | CPU |

### Phase 4: Reproduction, evolution, lineage policies
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 4.1 | Genome mutation | 10⁶ mutations: 0 out-of-bound traits; empirical mutation mean/SD within 1% of config | CPU |
| 4.2 | Lineage tracking | Every agent except founders has exactly one parent; lineage tree acyclic; extinction events logged | CPU |
| 4.3 | Selection sanity on M6 with one trait having a known fitness gradient (e.g., metabolic efficiency trading off against a fixed cost; SYNTHETIC trait world) vs a control where death is random (no selection) | Trait mean shift in the predicted direction, Welch p < 0.01, 10 seeds | CPU |
| 4.4 | Evolution-only arm (in-world neuroevolution, no gradients) persists | Population survives T=10⁵ ticks in ≥ 8/10 worlds; otherwise report extinction rate as a result | CPU |
| 4.5 | Darwinian hybrid and Lamarckian regimes implemented and labeled; policy-family assignment tests | Tests pass; per-regime runs on M6, 5 seeds (exploratory) | CPU |
| 4.6 | Checkpoint round-trip including genomes, families, RNG | Resume ≡ uninterrupted within the R-10 tolerance | CPU |

### Phase 5: Communication experiments (Experiment 2)
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 5.1 | Delivery timing | A symbol emitted at t appears at t+1 only within range R, at most M nearest, energy cost applied once per non-silent emission (test) | CPU |
| 5.2 | Intervention harness: removal, shuffle, substitution, delay k operate on frozen policies with the same shapes | Unit tests; removal ≡ all NO_MESSAGE | CPU |
| 5.3 | Oracle-message arm (labeled baseline) on M5 beats no-comm | g > 1, p < 0.01 (validates that the task rewards information) | CPU |
| 5.4 | Experiment 2 pre-registered analysis (below) on M5, n=10 | Reported regardless of outcome | CPU |
| 5.5 | Experiment 2 replication in the Eng 1 sim with information asymmetry | n ≥ 10 | **[GPU]** likely |

### Phase 6: Diversity, social learning, ablations
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 6.1 | Ablations: GRU width, entity encoder, head factorization, critic type, K policy families | Each with n ≥ 5, effect sizes and CIs | CPU |
| 6.2 | Social-observation vs individual learning comparison (brief §11) with no imitation loss as the reference arm | Pre-registration written before running | CPU (small) |
| 6.3 | PBT (config D) over lr/entropy/γ with worlds as members vs a fixed-hyperparameter grid at equal budget | Report | CPU (small); **[GPU]** at scale |
| 6.4 | Diversity metrics: lineage count, trait variance, behavioural descriptor archive (MAP-Elites-style) | Reported per run with persistence over time | CPU |

### Phase 7: Specialization, tool use, cultural transmission
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 7.1 | Exp 3 cooperation/specialization with proximity, lineage and shared-policy controls | Pre-registered before running | **[GPU]** |
| 7.2 | Exp 4 tool use: functional benefit (performance drop under object-interaction ablation), recurrence across seeds, generalization to held-out layouts | Pre-registered | **[GPU]** |
| 7.3 | Exp 5 cultural transmission: expert → naive independently initialized agents (no shared weights); controls without experts; expert removal; persistence over ≥ 3 generations | Pre-registered; must beat no-expert control with p < 0.01 | **[GPU]** for full; CPU pilot on M5-like task |

### Phase 8: Optimization, documentation, evaluation
| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 8.1 | Throughput optimization | Measured speed-up vs the 2.10 baseline, same config, reported (no target until 2.10 exists) | CPU |
| 8.2 | Reproduction commands: install, test, train, eval, reproduce for every reported result | A fresh-machine run of the documented commands reproduces each Exp 1/2 headline number within its 95% CI | CPU |
| 8.3 | Research report with negative results, limitations, compute spent | Written | — |
| 8.4 | S5/LRU memory variant (only if the GRU failed a long-horizon criterion) | Resettable-scan test passes | CPU test; **[GPU]** training |

## 2. Experiment 1: Survival adaptation (pre-registration)

**Question.** Which learning mechanisms let randomly initialized agents survive longer in partially observable, resource-limited worlds, and do the gains generalize to held-out worlds?

**Independent variables.**
- IV1, controller/learning arm (6 levels): (a) random over valid actions [baseline]; (b) heuristic forager [labeled baseline, privileged rules]; (c) feedforward PPO; (d) recurrent (GRU-128) PPO; (e) evolution-only (in-world neuroevolution; per-agent weights; no gradients); (f) hybrid Darwinian (evolved init/traits + within-lifetime recurrent PPO; learned weights not inherited).
- IV2, environment: training distribution vs held-out distribution (different resource density/regrowth and map layouts, seeds 5000+). Memory demand is a factor on M2/M4 (delay D).

**Dependent variables.**
- **Primary:** mean agent lifespan in ticks per run (evaluation, frozen policies; agents censored at episode end are handled with restricted mean survival time up to the horizon).
- Secondary: energy efficiency = energy gained from consumption / energy spent (movement + metabolism + emissions); food intake per tick alive; population-integral (Σ alive over time); reproductive success (offspring per agent, arms with reproduction only); generalization gap = (train − held-out)/train.

**Hypotheses (directional, pre-registered).**
- H1.1: (d) > (a) on primary DV (training distribution).
- H1.2: (d) > (c) on M2 at D ≥ 16 (memory-dependent); interaction with D: the (d)−(c) gap increases with D.
- H1.3: (f) ≥ (e) at equal agent-steps (hybrid adapts faster than evolution alone).
- H1.4: generalization gap of (d) < 0.5 on held-out worlds (the policy retains more than half of its training-distribution lifespan).
- Exploratory (no claim): (d) vs (b); (f) vs (d); MAPPO vs IPPO.

**Planned contrasts (Holm family of 4):** d−a, d−c (M2, D=16), f−e, generalization gap of d against 0.5 (one-sample t on per-run gaps).

**Design.** n=10 runs per arm (CPU confirmatory); n=20 **[GPU]** final in the Eng 1 sim. Budget per run: equal agent-steps, set after benchmark 2.10 (*projected* 10⁷ agent-steps on CPU). Hyperparameters tuned on seeds 0–99 only, on the training distribution, with an equal tuning budget per learned arm (≥ 8 configs each).

**Stopping/exclusion.** Fixed budget; no early stopping on eval metrics. Failed runs kept (§0).

**Interpretation rules.** "Agents adapted" requires H1.1. "Memory is used" requires H1.2 plus a perturbation test: zeroing the GRU carry mid-episode reduces M2 success. Reward-hacking audit (3.3) is attached to every result.

## 3. Experiment 2: Emergent communication (pre-registration)

**Question.** Do agents with no predefined symbol meanings develop signalling that carries task-relevant information **and** causally changes listener behaviour in ways that improve survival?

**Environment.** M5 information asymmetry, two variants: non-rival (the patch feeds everyone; signalling costs the speaker only the emission energy) and rival (the patch feeds one; exploratory). Later replication in the Eng 1 sim **[GPU]**. Reward is the primary survival reward only. Emission is never rewarded.

**Independent variables.**
- IV1, channel arm (6 levels): (i) no-comm: channel removed in training and test (received_signals all NO_MESSAGE; symbol head masked to SILENT); (ii) random messages: listeners receive uniformly random symbols at the empirical emission rate during training and test (controls for extra input/noise; the "scrambled channel" ablation of Lowe et al.); (iii) learned, feedforward; (iv) learned + recurrent (GRU-128); (v) oracle messages: the channel carries an encoding of the true patch direction [labeled privileged upper reference]; (vi) artifact control: learned + recurrent with no gradient into the emitted_symbol head (symbol head frozen at init). Any speaker consistency in (vi) is an architectural artifact (Lowe et al.).
- IV2, parameter sharing: shared policy (K=1) vs K=4 policy families with cross-family listening analysis (controls the R-22 confound).
- IV3, emission cost: {0, low}, both pre-registered (R-14).

**Dependent variables.**
- Primary: listener lifespan (or food intake per tick) per run.
- Communication metrics (per run; exact definitions from Lowe et al. 2019, see lit review §Lowe, adapted to the 1-tick delivery delay):
  - **Positive signalling, speaker side:** (a) speaker consistency SC = I(m_t; a_speaker,t+1), Lowe's plug-in MI from (message, action) co-occurrences; (b) task-information I(m; x_private) between the emitted symbol and the speaker's private observation of the patch (discretized direction). Both use plug-in estimators with Miller–Madow correction over eval episodes. **Caveat (established by Lowe et al.):** with a shared trunk and separate heads, SC appears even when the message head is untrained, so positive signalling is never headline evidence on its own.
  - **Positive listening, listener side, causal (headline):** one-step causal influence of communication, CIC (Lowe Algorithm 1). For each listener state in the eval set (stored obs and GRU carry), intervene on every incoming symbol value m_j ∈ {0..15, NO_MESSAGE}, with p(m_j) = the speaker policy's probability of m_j and p(a | m_j) = the frozen listener policy. CIC = Σ_j Σ_a p(a, m_j) log[p(a, m_j) / (p(a) p(m_j))], normalized within each state and averaged over states. This needs one vmapped forward pass over the 17 symbols per in-range speaker. Computed on the action_type and direction heads. Secondary: shuffle influence = E[D_KL(π(a|o,h,m) ‖ π(a|o,h,m′))] with m′ drawn by within-run shuffling.
  - **Instantaneous coordination (IC):** I(m_speaker,t ; a_listener,t+1) for speaker–listener pairs within range. It is not state-conditioned, so it can miss context-dependent listening (Lowe et al.). Reported, not used as a decision criterion.
- Behavioural: time-to-patch and fraction of listeners reaching the patch.
- **Null distributions:** each MI/IC statistic is compared to a per-run permutation null (1,000 permutations of messages across time within the run). A run is "informative" if its statistic exceeds the 95th percentile of its null. Run-level statistics are then tested across runs.

**Causal interventions at evaluation (frozen policies, same states and seeds as intact evaluation).**
| Intervention | Operation | Prediction if communication is functional |
|---|---|---|
| Channel removal | all received_signals := NO_MESSAGE | primary DV drops toward the no-comm arm |
| Shuffle | permute received messages across agents and time within the run (keeps the symbol marginal, destroys contingency) | drop similar to removal; a drop under removal but not shuffle implies listeners respond to message presence/rate, not content |
| Substitution | replace each message with the symbol the speakers use most for a different patch direction (from the measured speaker mapping) | listeners move in the substituted direction (direction-head shift), performance drops |
| Delay | deliver at t+k, k ∈ {1 (trained), 2, 4, 8} | monotone degradation with k; recurrent arm degrades more slowly than feedforward (exploratory) |
| Speaker-side ablation | speakers' private observation of the patch masked | I(m; x_private) → null; listener DV drops |

**Hypotheses (directional, pre-registered).**
- H2.1: (iv) learned+recurrent > (i) no-comm on the primary DV (non-rival, cost low).
- H2.2: for (iv), the intact − removal performance difference > 0, and it is larger than the same difference in (ii) random messages (interaction). Test-time removal shifts the input distribution (Lowe et al.), so H2.2 is interpreted only together with H2.1, which compares against an arm trained from scratch without the channel.
- H2.3: positive listening: one-step CIC in (iv) exceeds each run's permutation null and exceeds CIC in (vi) (Welch across runs).
- H2.4: positive signalling: I(m; x_private) exceeds the permutation null in ≥ 7/10 runs of (iv), the across-run mean exceeds the null, and it exceeds the same statistic in (vi).
- H2.5 (protocol diversity): in independently trained worlds of (iv), cross-play (listeners from world A with speakers from world B) has lower listener performance than self-play (paired t across world pairs), and the symbol→direction mappings differ across worlds (best-permutation agreement below the self-agreement baseline).
- Sanity (must hold or the experiment is invalid): (v) oracle > (i) no-comm (Phase 5.3).
- Exploratory: rival vs non-rival difference in signalling (Cao et al. 2018 cheap-talk prediction); K=4 cross-family CIC vs within-family CIC.

**Planned contrasts (Holm family of 5):** H2.1–H2.5 as stated. n=10 per arm (CPU, M5); 6 arms × 10 runs = 60 training runs for the shared-policy level of IV2 alone, so IV2/IV3 levels beyond the primary cell (K=1, cost low) are exploratory at CPU scale unless benchmark 2.10 shows budget for them. Equal agent-steps across arms.

**Why correlation is not language (interpretation rules, R-20/R-21).**
1. A symbol–state correlation (positive signalling) can exist when no listener uses it, and listeners can respond to messages that carry no information about the task. So a functional claim needs both H2.3/H2.4 **and** the performance dependence of H2.2.
2. Performance gains from adding a channel can come from extra input capacity or noise regularization. The random-message arm (ii) controls for that.
3. With a shared policy, sender and receiver "agreement" is partly built in by weight sharing. Claims about conventions between agents require the K-family or cross-play evidence (H2.5).
4. Single-symbol signalling is not compositional language. Compositionality is tested only after multi-symbol messages exist, with held-out attribute combinations and topographic similarity / posdis / bosdis (Chaabouni et al. 2020), against random-language baselines.
5. Reports use the claim taxonomy of R-21: informative → causally used → conventional → compositional. Each level is claimed only when its test passed.

## 4. Later experiments (pre-registration deferred)
Experiments 3–7 (brief §16) get written pre-registrations, in the same format as above, before any of their runs start, and only after Exp 1 shows reliable survival baselines (brief §21). Required controls are already set: proximity, lineage and shared-policy controls (Exp 3); object-interaction ablation and held-out layouts (Exp 4); naive independently initialized learners, no-expert controls, expert removal and multi-generation persistence, with weight inheritance kept separate from culture (Exp 5; designs from Bhoopchand et al. 2023 and Mesoudi & Thornton 2018 in the lit review); forked identical checkpoints (Exp 6); appearance, usefulness, retention, composition and generalization of novel behaviours against a neutral shadow model (Exp 7; Bedau activity statistics).

## 5. Compute budget policy
- Phase 2 benchmark 2.10 converts every "agent-steps" budget above into wall-clock on the 4-vCPU machine **before** the experiment starts. If an experiment's projected wall-clock exceeds 48 h per arm × seed batch, shrink the world or the horizon and document it, or mark the experiment **[GPU]**.
- No paid cloud without explicit authorization (brief §2, CREW.md).
- Report the compute spent per experiment (CPU-hours, measured).
