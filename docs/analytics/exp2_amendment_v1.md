# Experiment 2 amendment v1: calibrated nulls for signalling and listening

Amendment v1, proposed by Engineer 3, 2026-12-06. Supersedes the null-model and CIC-measurement clauses of Experiment 2 as pre-registered in docs/learning/implementation_plan.md §3. That text is preserved verbatim in §5 of this file, marked superseded, and stands for everything this amendment does not touch.

## 0. Scope

This amendment changes three things: what a per-run null model is, how CIC is tested, and how run-level evidence becomes a claim. It does not change the primary dependent variable, the arms, the independent-variable levels, the Holm family size, the evaluation protocol (E = 32 episodes per run on held-out env seeds 5000+, n = 10 runs per arm) or the emission-cost levels. Engineer 2 owns the pre-registration; this takes effect only after Engineer 2 signs off, and until then every confirmatory table shows the pre-registered and amended numbers side by side.

No GODSEED run has produced communication data: every measured number below is SYNTHETIC fixture output from docs/analytics/probes/ or a closed-form computation, with seed and exact command in the Commands section.

## 1. Why: the pre-registered null is not a null

### 1.1 The rule as written

Exp 2 pre-registers one null for every communication statistic: 1,000 permutations of the message sequence across time within the run, a run counting as "informative" if its statistic exceeds the null's 95th percentile, and H2.4 needing ≥ 7 of 10 such runs. That assumes ticks are exchangeable under H0. They are not: the M5 patch direction is constant for 32 ticks (`patch_duration = 32`), a recurrent speaker repeats its symbol while its observation is unchanged, and messages, contexts and actions are autocorrelated.

### 1.2 Measured: the null flags every independent run

`mi_estimators_probe.py null` (seed 20261206, N = 2,000 ticks, 400 runs per cell, B = 1,000) draws two *independent* Markov chains that keep their value with probability `stay`, so every run is null by construction and the flagged share is a false-positive rate.

| persistence `stay` | nominal run length 1/(1−`stay`) | FPR, pre-registered i.i.d. permutation | FPR, circular shift |
|---|---|---|---|
| 0.0 | 1 | 0.058 | 0.055 |
| 0.9 | 10 | 1.000 | 0.062 |
| 0.98 | 50 | 1.000 | 0.092 |

At the persistence the environment has — 10 ticks is conservative for M5, whose patch period alone is 32 — every independent run is called informative.

### 1.3 Mechanism

The estimator is a plug-in MI over a 17 × 9 table, biased by about (r−1)(c−1)/2N for r occupied symbols, c occupied values and N counting *independent* samples. A 10-tick mean run supplies roughly N/10 independent draws, so the observed statistic carries the bias of N/10 samples while every permuted statistic carries the bias of N: the null sits an order of magnitude below the observed statistic's own scale.

Measured on the evaluation shape (32 episodes × 128 ticks, `stay` = 0.9, 200 runs, B = 1,000, seed 20261211):

| quantity | value (nats) |
|---|---|
| observed MI, mean over runs | 0.1478 (sd 0.0171) |
| i.i.d.-permutation null, mean | 0.0158 |
| i.i.d.-permutation null, 95th percentile, mean over runs | 0.0191 |
| analytic i.i.d. bias (16 × 8)/(2 × 4096) | 0.0156 |
| the same bias times a 10-tick run length | 0.1562 |
| share of runs with observed above own null 95th percentile | 1.000 |

The permuted mean matches the i.i.d. bias to within 0.0002; the observed mean matches ten times that bias, and the null's 95th percentile sits about eight observed standard deviations below the observed mean — hence 1.000 rather than merely high. Permuting messages across time destroys the message–outcome contingency *and* the temporal dependence, so a statistic on whitened data is compared with one on autocorrelated data. The intervention table's "shuffle" row inherits the defect and is a content control only as within-episode, within-tick swaps of sender.

### 1.4 Consequence for H2.4's 7-of-10 rule

The rule is a binomial tail on the count of informative runs. Under the pre-registered null the per-run indicator is 1 with probability 1.000, so P(≥ 7 of 10 | H0) = 1 and a population that signals nothing satisfies it; under a calibrated null at α = 0.05 the same tail is 8.198 × 10⁻⁸, which n = 10 can never reach. Unfalsifiable one way and untestable the other, it becomes descriptive in §3, replaced by an across-run test on continuous per-run statistics.

## 2. The amended null

Which construction a statistic uses is fixed before any run is inspected; each is subject to the gate in §2.5.

**N1, episode-level permutation (primary).** Every run has E = 32 independent evaluation episodes on held-out env seeds. Episode i contributes a message series m_{i,t} and a context series x_{i,t} (the speaker's private patch direction; the listener state sequence for CIC-adjacent statistics). The null pairs episode i's messages with episode j's context, tick-aligned and truncated to the shorter episode, averaged over i. Episodes are exchangeable under H0, so the null is exact up to Monte Carlo error, within-episode autocorrelation is preserved exactly, and the effective sample is honestly 32 episodes rather than 4,096 ticks. Implementation: draw a uniform permutation π_b of {1..E}, build the statistic from (m_{i,·}, x_{π_b(i),·}), average over i. A single-episode run cannot use N1.

**N2, circular shift.** Translate the message series against the outcome series by an offset s drawn uniformly from [T/10, 9T/10] modulo T. Rotation preserves the series' autocorrelation and marginal exactly, and it is the only construction here that preserves the trajectory itself. It is admissible only for long contiguous series; §2.5 shows it is anti-conservative at episode length.

**N3, block permutation.** Permute contiguous blocks of length L without replacement (order permuted, contents not resampled), preserving dependence within L ticks and destroying it across L. A block *bootstrap*, resampling with replacement, is not a permutation and is not admissible: measured below it is more liberal at every length tested. Choose L from the data: estimate the integrated autocorrelation time τ̂ = 1 + 2 Σ_{k=1}^{K} ρ̂_k, truncating at the initial positive sequence (first k where ρ̂_{2k} + ρ̂_{2k+1} ≤ 0) per Geyer's estimator, on the change indicator 1[m_t ≠ m_{t−1}] whose autocorrelation time is the mean run length. Set L = max(⌈10 τ̂⌉, 8), capped at T; L = T reduces N3 to N1 over whole episodes. Report τ̂ and L with every result. Fixture default: the M5 patch period is 32 ticks, so the private-observation series has τ ≈ 32 and L_default = 32 with T = 128 gives four blocks per episode — why N3 is not primary at fixture scale.

**Selection rules.**

| design situation | null used | diagnostic retained |
|---|---|---|
| any run with E ≥ 2 evaluation episodes | N1 | N2 on the concatenated series, flagged on disagreement |
| single-episode run | N2, only if T ≥ 10 τ̂ | none |
| contiguous single-episode series, T ≥ 10 τ̂ | N2 | N3 with L = ⌈10 τ̂⌉ |
| pre-registered i.i.d. permutation | never | displayed, labelled "autocorrelation-sensitive" |

**p-values, B, and the calibration gate.** Every p is Monte Carlo-exact in the sense of Phipson & Smyth: p = (1 + #{b : T_b ≥ T_obs})/(B + 1), never b/B and never 0. B = 1,000 confirmatory, 10,000 for exploratory scans over 50 cells; the floors are 0.000999 and 0.0001. A (statistic, null) pair is admissible only if, over at least 200 SYNTHETIC null fixtures, its false-positive rate at α = 0.05 falls inside the binomial 95% interval for n = 200 — 4 to 16 flags, [0.02, 0.08]. The gate runs per harness build and per statistic; a failing pair grants no L2 label.

Gate results at the evaluation shape (32 × 128 ticks, B = 1,000, 300 runs per cell, seed 20261211):

| null construction | FPR, `stay` = 0.9 | FPR, `stay` = 0.98 |
|---|---|---|
| N1 episode permutation | 0.060 | 0.033 |
| N2 shift, per episode | 0.133 | 0.480 |
| N2 shift, whole 4,096-tick run | 0.120 | 0.430 |
| N3 block order, L = 32 | 0.293 | 1.000 |
| N3 block bootstrap, L = 32 | 0.323 | 1.000 |
| N3 block order, L = 128 (= T, reduces to N1) | 0.060 | 0.040 |
| i.i.d. time permutation | 1.000 | 1.000 |

Only N1 passes at both persistence levels. A per-episode shift on 128 ticks is anti-conservative because there are few distinct alignments, degrading to 0.480 once the decorrelation time approaches a third of the episode; block permutation with L = 32 at a 50-tick decorrelation time is worthless, and L = T is N1 again. At fixture scale the confirmatory null is N1. N2 stays for long contiguous series, where an earlier fixture (N = 2,000, 400 runs) measured 0.062 at `stay` = 0.9 and 0.092 at 0.98; that 0.092 is outside the gate, so N2 must be re-gated whenever series length changes.

## 3. Amended acceptance thresholds

| # | rule | exact statement |
|---|---|---|
| (i) | a run is informative | its statistic exceeds the 95th percentile of its own amended null (N1 for E ≥ 2; N2 only for a single-episode run with T ≥ 10 τ̂), with p = (1 + #{T_b ≥ T_obs})/(B + 1) |
| (ii) | an across-run claim | the across-run mean exceeds the mean of the per-run nulls and a Holm-adjusted Welch test on per-run values gives p < 0.05 at n = 10 per arm; the family remains the 5 pre-registered contrasts |
| (iii) | run share | descriptive only: count of informative runs per arm with a Wilson 95% interval, never a decision criterion |
| (iv) | primary across-arm test | unchanged: two-sided Welch t on per-run statistics, Holm-corrected |

Rule (iii) follows from the tail: with a calibrated null the per-run indicator is Bernoulli(0.05) and P(≥ 7 of 10 | p = 0.05) = 8.198 × 10⁻⁸, while power at true rates 0.3 / 0.5 / 0.7 / 0.9 is 0.0106 / 0.1719 / 0.6496 / 0.9872. The rule needs a true rate of at least 0.7 for 65% power and fires 17% of the time at 0.5, so it stays a readable summary of how widespread signalling is, never a criterion.

Rule (ii) uses the shuffle-subtracted statistic (observed − own null mean), not raw MI: plug-in bias depends on occupied cells, and arms with different symbol marginals — (iv) against the frozen-head arm (vi) — differ in occupancy, so a Welch test on raw MI can detect a bias difference alone. Subtraction uses each run's own null, so it is arm-fair.

## 4. Measurements beside CIC

### 4.1 CIC is bounded by the speaker's policy entropy

Lowe's CIC weights each intervened symbol by the speaker's own p(m_j | o_s), so per state CIC ≤ H(π_speaker(· | o_s)): a confident speaker cannot score high however well the listener listens. Measured (`cic_probe.py`, seed 20261208, listener mapping symbol → direction with probability 0.9, 17 symbols, 9 directions):

| speaker | H(speaker policy), nats | CIC, nats | shuffle-influence KL, nats |
|---|---|---|---|
| uniform | 2.8332 (= ln 17) | 1.5788 | 3.3096 |
| 94% of the mass on one symbol | 0.3737 | 0.1887 | 3.3096 |
| deterministic | 0.0000 | 0.0000 | 3.3096 |

A listener that ignores symbols scores 0 on all three. A converged, near-deterministic population can therefore fail H2.3 while communicating perfectly.

Adopted: every CIC value carries the mean speaker policy entropy over the same stored states across the 17-value alphabet including SILENT, the shuffle-influence KL appears beside every CIC, and no CIC variant is reported without its entropy.

### 4.2 CIC_marg

Beyond the pre-registration, CIC_marg sets p(m_j) to the run-level empirical emission marginal instead of the per-state speaker policy. It removes the entropy ceiling and is closer to Lowe's Def. 3.2 sensitivity notion, but asks a different question: whether the listener separates symbols in proportion to how often they occur, which is what a population-level protocol looks like, rather than whether it responds to this speaker's distribution at this state.

### 4.3 The CIC null

CIC is a policy-level counterfactual, not a sample statistic: with exact policy probabilities there is no co-occurrence table, so the pre-registered time permutation is not miscalibrated but undefined for it. Two constructions replace it.

**Cross-arm contrast (primary).** CIC in (iv) against (ii) (uniformly random messages at the empirical emission rate) and (vi) (frozen symbol head), by Welch t on per-run values inside the Holm family: H2.3 minus the per-run null, and the only construction that answers whether learning rather than architecture created the listening.

**State-shuffle null (per run).** Store for every listener decision point the tuple (episode, tick, listener slot, obs_{t+1} with the received slot, saved GRU carry h_{t+1}, observed received value m, speaker slot and tick, speaker policy distribution q = π_speaker(· | o_{s,t}) over the 17 emitted values). With K stored points and CIC(s_i, q) Lowe's per-state value of listener state s_i under symbol distribution q:

- CIC_obs = (1/K) Σ_i CIC(s_i, q_i);
- for b = 1..B draw a uniform derangement π_b of {1..K} (redraw while any fixed point remains) and set CIC_b = (1/K) Σ_i CIC(s_i, q_{π_b(i)});
- p = (1 + #{b : CIC_b ≥ CIC_obs})/(B + 1).

The permutation never crosses runs or arms and never pairs a listener state with its own speaker distribution. It fixes both marginals and destroys only their correspondence, which is what "the listener is tuned to the messages it actually received" means. It does not test whether the listener responds to the symbol at all; the substitution and removal rows do that, and both are reported together. The null is not degenerate at 0, because CIC is a KL in the listener's action distribution and a listening listener scores above 0 against a foreign distribution: the question is whether the actual pairing carries more than a random pairing of the same two marginals.

CIC_marg has no within-run null: q̂ is constant across states, so permuting labels changes nothing. It is reported only against the cross-arm contrasts and beside the shuffle-influence KL, never with a per-run p-value.

### 4.4 Claim ladder retained

The ladder of methods.md §A3.5 stands: informative (L2) → causally used (L3) → conventional (L3) → compositional (L2, or L3 with held-out generalization). One condition changes: rung 1's "above a calibrated null in ≥ 7/10 runs" becomes "across-run mean above the mean of the per-run amended nulls with Holm-adjusted Welch p < 0.05, and above arm (vi)". Rungs 2–4 are untouched; "language", "word", "means" and "invented" are still never generated.

## 5. Superseded text preserved

Quoted verbatim from docs/learning/implementation_plan.md §3. Each item is **SUPERSEDED by §2–§4 above, retained for the record**.

> - H2.4: positive signalling: I(m; x_private) exceeds the permutation null in ≥ 7/10 runs of (iv), the across-run mean exceeds the null, and it exceeds the same statistic in (vi).

> - **Null distributions:** each MI/IC statistic is compared to a per-run permutation null (1,000 permutations of messages across time within the run). A run is "informative" if its statistic exceeds the 95th percentile of its null. Run-level statistics are then tested across runs.

>   - **Positive listening, listener side, causal (headline):** one-step causal influence of communication, CIC (Lowe Algorithm 1). For each listener state in the eval set (stored obs and GRU carry), intervene on every incoming symbol value m_j ∈ {0..15, NO_MESSAGE}, with p(m_j) = the speaker policy's probability of m_j and p(a | m_j) = the frozen listener policy. CIC = Σ_j Σ_a p(a, m_j) log[p(a, m_j) / (p(a) p(m_j))], normalized within each state and averaged over states. This needs one vmapped forward pass over the 17 symbols per in-range speaker. Computed on the action_type and direction heads. Secondary: shuffle influence = E[D_KL(π(a|o,h,m) ‖ π(a|o,h,m′))] with m′ drawn by within-run shuffling.

Everything else in §3 of the pre-registration — environment, arms, hypothesis directions, interventions, interpretation rules, Holm family, n — is unamended and remains in force.

## 6. Power analysis

At CPU scale, n = 10 runs per arm, α = 0.05, Holm over 5 contrasts. Every entry is a computation, not a projection.

| question | method | result | command |
|---|---|---|---|
| minimum detectable effect, continuous DV | statsmodels `TTestIndPower`, 80% power, n = 10 per arm | d = 1.325 at α = 0.05; d = 1.686 at α = 0.01 | P1 |
| other n | same | d = 2.024 (n = 5), 0.909 (n = 20) | P1 |
| share of informative runs, 10 vs 10 | Fisher exact, all 121 tables, baseline share 0.05 | power 0.0934 / 0.2379 / 0.4314 / 0.8053 / 0.9872 at true shares 0.3 / 0.4 / 0.5 / 0.7 / 0.9 | P2 |
| permutation resolution | 1/(B + 1) | 0.000999 at B = 1,000; 0.0001 at B = 10,000 | arithmetic |
| 7/10 tail | scipy `binom.sf(6, 10, p)` | 8.198 × 10⁻⁸ at p = 0.05; 0.0106 / 0.1719 / 0.6496 / 0.9872 at 0.3 / 0.5 / 0.7 / 0.9 | P3 |

What the design can conclude: effects around d ≥ 1.3 at 80% power, or d ≈ 1.7 at the Holm-worst-case α = 0.01. On shares, Fisher exact has 24% power against a true share of 0.4 with a 0.05 baseline, so a 0.4-versus-0.05 difference is reported as "inconclusive at n = 10" with a Wilson interval, never as a null; 80% power arrives only near a true share of 0.7. What it cannot conclude: effects below d ≈ 1.3, differences between arms both near the 5% floor, any per-symbol or per-episode effect.

## 7. Change log for Engineer 2

1. Statistics: keep SC and I(m; x_private) with Miller–Madow; add the shuffle-subtracted variant as the across-run quantity; add CIC_marg beside CIC; put speaker entropy in every CIC row.
2. Nulls: replace the i.i.d. time permutation with N1 on E ≥ 2 episodes; N2 only for single-episode runs with T ≥ 10 τ̂; N3 with L = max(⌈10 τ̂⌉, 8) capped at T; keep the i.i.d. null as a labelled diagnostic, never a decision.
3. p-values: (1 + #{T_b ≥ T_obs})/(B + 1), B = 1,000 confirmatory and 10,000 exploratory, no reported p of 0; report pre-registered and amended p side by side until sign-off.
4. Thresholds that move: the informative flag switches null; H2.4's ≥ 7/10 becomes descriptive; across-run claims need mean > mean of per-run nulls with Holm-adjusted Welch p < 0.05; the ladder's rung 1 follows.
5. Thresholds that stay: primary DV (listener lifespan or food intake per tick); arms (i)–(vi); Holm family of 5; IV3 emission cost {0, low}; artifact-control arm (vi); n = 10; E = 32 episodes; env seeds 5000+; failed runs kept.
6. Gate: run the 200-fixture gate per (statistic, null) pair on every harness build and archive the FPR with the run metadata.

Artefacts analytics needs per run and per episode: message series with episode index and tick; emitted-symbol series including SILENT; private patch-direction series; for every listener decision point the obs_{t+1} with received slot, saved GRU carry, listener slot, speaker slot and tick, and the speaker policy distribution over 17 values; the run-level emission marginal; per-run statistic, null mean, null 95th percentile and p per (statistic, null) pair; τ̂ and L; and episode ids with environment seeds.

## Commands

All run from the repository root; every script is committed under `docs/analytics/probes/` with its transcript in `docs/analytics/probes/outputs/` and its seed, command, runtime and supported sections in `docs/analytics/probes/README.md`. P-numbers map to the power table in §6.

**C2**, the pre-registered within-run permutation versus a circular shift, including the binomial tails for the 7-of-10 rule (seed 20261206):

    uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py null

**C3**, CIC under three speaker policies and the shuffle-influence KL (seed 20261208):

    uv run -q --with numpy --with scipy python docs/analytics/probes/cic_probe.py

**C6**, the calibration gate at the evaluation shape and the observed/null bias decomposition (seed 20261211, B = 1,000, 300 runs per cell, about 3 minutes on 2 vCPU):

    uv run -q --with numpy --with scipy python docs/analytics/probes/exp2_null_calibration_probe.py

**A1**, speaker-policy entropies (closed form, no seed). Output `H(uniform)=2.8332  H(det)=-0.0000  H(94%)=0.3737  ln17=2.8332`:

    uv run -q --with numpy python -c "import numpy as np; M=17; unif=np.full(M,1/M); det=np.eye(M)[3]; soft=0.94*det+0.06*unif; H=lambda p: float(-(p[p>0]*np.log(p[p>0])).sum()); print('H(uniform)=%.4f  H(det)=%.4f  H(94%%)=%.4f  ln17=%.4f' % (H(unif),H(det),H(soft),np.log(M)))"

**P1-P3**, the power figures in §6 (deterministic, no seed: statsmodels minimum detectable effect, exhaustive Fisher exact over all 121 2x2 tables, scipy binomial tails, permutation p-value floors):

    uv run -q --with numpy --with scipy --with statsmodels python docs/analytics/probes/exp2_power_probe.py

Output of P1-P3 on 2026-12-06 (`docs/analytics/probes/outputs/exp2_power_probe.txt`):

    MDE two-sample t, alpha=0.05, power=0.8: {5: 2.024, 10: 1.325, 20: 0.909}
    MDE two-sample t, alpha=0.01, power=0.8: {5: 2.744, 10: 1.686, 20: 1.13}
    share of informative runs, 10 vs 10, baseline 0.05: true share 0.3 -> power 0.0934
    share of informative runs, 10 vs 10, baseline 0.05: true share 0.4 -> power 0.2379
    share of informative runs, 10 vs 10, baseline 0.05: true share 0.5 -> power 0.4314
    share of informative runs, 10 vs 10, baseline 0.05: true share 0.7 -> power 0.8053
    share of informative runs, 10 vs 10, baseline 0.05: true share 0.9 -> power 0.9872
    P(>=7 of 10 | p=0.05) = 8.198e-08
    P(>=7 of 10 | p=0.3) = 0.01059
    P(>=7 of 10 | p=0.5) = 0.1719
    P(>=7 of 10 | p=0.7) = 0.6496
    P(>=7 of 10 | p=0.9) = 0.9872
    permutation p-value floor at B=1000: 0.000999001
    permutation p-value floor at B=10000: 9.999e-05
