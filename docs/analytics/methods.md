# Analytics methods: the statistics behind the emergence engine

Engineer 3 research for `docs/analytics/methods.md`, written 2026-12-05/06 (brief §2 step 4, §13–§19). This is the methodological contract for everything `emergence/` computes and for every number the client is allowed to show from it. It is written to be implemented, not cited: each section states a definition, an estimator, a null model, its confounds and controls, an implementation note with a CPU cost, a SYNTHETIC fixture that must pass before the analysis reaches the UI, the evidence level it can support, and the wording the UI may use.

Two parts. **Part A (§A0–§A7)** covers information-theoretic measurement of communication: MI estimators and their bias, permutation and calibration of nulls, Lowe et al.'s positive signalling and positive listening and one-step CIC, Jaques et al.'s social influence, conditional information beyond the receiver's own observation, and the mapping from each statistic to a data source and an evidence level. **Part B (§B0–§B10)** covers social structure, economics, technology and culture: interaction-graph construction, null models for social graphs including spatially controlled ones, community detection and persistence, reciprocity/centrality/assortativity, division of labour and exchange, assembly-based technology detection, and cultural-transmission designs.

Ground rules that bind both parts:

- **Consistency with the learning side.** Part A implements the Experiment 2 definitions from [docs/learning/implementation_plan.md](../learning/implementation_plan.md) §3 verbatim (speaker consistency SC, I(m; x_private), instantaneous coordination IC, one-step CIC, shuffle influence, Miller–Madow correction, 1,000-permutation per-run null, run as the experimental unit, Holm over the five pre-registered contrasts). Where this document goes beyond that pre-registration it says **beyond Exp 2 pre-registration** and never redefines a pre-registered statistic silently.
- **The world/run is the unit.** Agents, events, pairs and ticks are never experimental units (CREW.md).
- **Every number is labelled.** Cited, measured on SYNTHETIC data with the exact command, or projected. The probe scripts that produce the measured numbers are in [probes/](probes/) with their outputs in [probes/outputs/](probes/outputs/).
- **Nothing here feeds a policy.** The emergence engine is read-only with respect to agents; no statistic in this document may enter a reward, curriculum or policy input.
- **Evidence ceiling.** Observational statistics from one world cap at L2 (statistical pattern). Only controlled experiments with independent replicate worlds reach L3 (experimentally validated). L4 (speculative) is never machine-generated.

---

## Part A: information and communication statistics

Status: Engineer 3 research draft for `docs/analytics/methods.md` (Part A). No GODSEED training run has produced data yet, so every number below is either cited (with source), measured on SYNTHETIC data with the exact command given in §A6, or labelled projected. Units are nats unless stated.

## A0. Conventions and consistency with Experiment 2

This part must agree with Engineer 2's pre-registration (`docs/learning/implementation_plan.md` §0 and §3 on `origin/eng2/learning`). The engine therefore implements these definitions verbatim and labels anything else **beyond Exp 2 pre-registration**:

| Pre-registered item (Exp 2) | Definition the engine uses |
|---|---|
| Experimental unit | One independent run (training seed plus its worlds). Every statistic is reduced to one number per run before across-run tests. |
| Speaker consistency SC | I(m_t ; a_speaker,t+1), plug-in MI over (message, action) co-occurrences, Miller–Madow corrected, over eval episodes. Silent ticks (SILENT = 16) are a symbol value. |
| Task information | I(m ; x_private): emitted symbol vs. the speaker's private observation of the patch, discretized to direction. |
| One-step CIC | Lowe Algorithm 1 adapted to 1-tick delivery: for each stored listener state (obs + GRU carry), intervene on each incoming symbol m_j ∈ {0..15, NO_MESSAGE}; p(m_j) = speaker policy probability, p(a\|m_j) = frozen listener policy; per-state MI, averaged over states; per head (action_type, direction). |
| Shuffle influence | E[D_KL(π(a\|o,h,m) ‖ π(a\|o,h,m′))], m′ from within-run shuffling. |
| IC | I(m_speaker,t ; a_listener,t+1) over in-range pairs. Reported, not a decision criterion. |
| Null | Per-run permutation null: 1,000 permutations of messages across time within the run; a run is "informative" if its statistic exceeds the null's 95th percentile. |
| Multiplicity | Holm–Bonferroni over the 5 planned contrasts H2.1–H2.5, α = 0.05. |
| Across runs | Welch t on per-run values, Mann–Whitney as robustness, Hedges' g / Cliff's δ with bootstrap CIs over runs. |

Evidence levels used in every section: **L1** directly observed physical event (an `emit` row exists); **L2** statistically detected pattern (a statistic beats a calibrated null); **L3** experimentally validated (a controlled intervention changes behaviour or outcome, with the pre-registered contrast passing Holm across independent runs); **L4** speculative interpretation (any gloss such as "symbol 7 means food"). L4 text is never generated automatically.

Every fixture in this document is synthetic and must carry `data_label = "SYNTHETIC"` (the column already exists on TrainingMetric and is allowed as an extra column on the event tables by `contracts/schemas.py::validate_table`). Analytics refuse to render a fixture without that label.

## A1. Discrete entropy and mutual information estimators

### A1.1 Definitions

For discrete X, Y with joint counts n_xy over N samples: H(X) = −Σ p(x) log p(x); I(X;Y) = H(X) + H(Y) − H(X,Y); conditional I(X;Y\|Z) = H(X,Z) + H(Y,Z) − H(X,Y,Z) − H(Z). In GODSEED the alphabets are fixed by the contract: 17 emitted values (0..15 plus SILENT), 17 received values (0..15 plus NO_MESSAGE), 9 directions, 8 action types (contracts/README.md). A symbol × direction table therefore has 17 × 9 = 153 cells.

### A1.2 Estimators

**Plug-in (MLE).** Ĥ = −Σ p̂ log p̂ with p̂ = n/N. Its entropy bias is negative, with leading term −(m−1)/(2N) nats (Panzeri et al. 2007, Eq. 4, stated there in bits); Paninski (2003) notes bias and variance decay roughly as 1/N for fixed alphabet size m, and that the estimator is consistent when m = o(N) but not when m ~ N. For MI the upward bias under independence is asymptotically (|X|−1)(|Y|−1)/(2N) nats; this is the leading-order term in Panzeri et al. (2007, Eq. 4) and the χ² null quoted in the JIDT paper (2N·I_nats ~ χ²_{(|X|−1)(|Y|−1)}, valid asymptotically, slow for skewed distributions).

**Miller–Madow (MM).** Ĥ_MM = Ĥ_MLE + (m̂ − 1)/(2N), m̂ = number of non-empty bins (equation form as given in Paninski 2003; Miller 1955 [unverified: original not opened, definition taken from Paninski 2003 and Panzeri et al. 2007]). For MI: Î_MM = Î_plug-in + [(m̂_X − 1) + (m̂_Y − 1) − (m̂_XY − 1)]/(2N). Panzeri et al. (2007) note that the naive count m̂ is a lower bound on the number of relevant bins and that higher-order bias terms are positive, so MM usually under-corrects. MM is the pre-registered estimator and is the engine's headline MI value.

**Jackknife (JK).** Ĥ_JK = N·Ĥ_MLE − ((N−1)/N) Σ_j Ĥ_MLE,−j (Paninski 2003, after Efron & Stein 1981 [unverified: not opened]). Vectorized: leave-one-out entropies depend only on the cell of the left-out sample, so Σ_j runs over non-empty cells weighted by their counts; MI jackknife combines the three leave-one-out entropies per joint cell. O(cells), not O(N).

**Panzeri–Treves (PT).** Uses the same asymptotic bias expression (Panzeri et al. 2007, Eq. 4) but replaces naive bin counts with a Bayesian estimate of the number of relevant bins (Panzeri & Treves 1996 [unverified: original not opened; described in Panzeri et al. 2007]). Panzeri et al. (2007) state that by design PT cannot work in the undersampled regime N_s/R̄ < 1. Not implemented in v1: MM plus the shuffle check below covers the same regime for our small alphabets; add only if real data sit in the 1 ≤ N/cells ≤ 4 band often.

**NSB.** Nemenman, Shafee & Bialek (2002) show that fixed near-uniform Dirichlet priors give poor entropy estimates for undersampled distributions, and replace them with an infinite mixture of Dirichlet priors chosen so the induced prior over entropy is approximately flat. Hausser & Strimmer (2009) call NSB one of the best available estimators but computationally expensive; Panzeri et al. (2007) found it gave the least biased I(S;R) in their simulations but was demanding to implement. A Python implementation exists (`ndd` 1.10.6 on PyPI, BSD-3, compiled extension). Recommendation: do not add NSB to v1 (it is not in the pre-registration, adds a compiled dependency to shared infra, and our alphabets are small); keep it as an offline cross-check for per-cell tables in the communication explorer where N/cells < 1.

**Chao–Shen (CS).** Coverage-adjusted estimator: Good–Turing coverage Ĉ = 1 − f₁/N (f₁ = singletons), p̂_i = Ĉ n_i/N, Ĥ_CS = −Σ p̂_i log p̂_i / (1 − (1 − p̂_i)^N), combining the Horvitz–Thompson adjustment for unseen species with sample coverage (Chao & Shen 2003, abstract opened; formula as given by Hausser & Strimmer 2009). It targets unseen categories, which is not GODSEED's main problem (fixed, small alphabets). Measured below: when no bins are singletons it reduces exactly to plug-in and leaves the full (|X|−1)(|Y|−1)/(2N) MI bias in place, and at small N its MI (difference of three CS entropies) can be strongly negative. Use CS only for entropy of open-ended categories (e.g., number of distinct multi-symbol sequences later), never for the Exp 2 MI statistics.

**Shuffle-corrected (bias subtraction).** Î_sh = Î_plug-in − mean_b Î(m_π_b ; y), the mean of the permutation null. It costs nothing extra because the null is computed anyway. Caveat measured below: under dependence it over-corrects at small N, because the shuffled table occupies more cells than the true joint distribution and so has a larger bias. (This is distinct from the Panzeri et al. 2007 "I_sh" shuffling at fixed stimulus, which decorrelates response components; that construction does not apply to a single symbol.) Recommendation **beyond Exp 2 pre-registration**: display Î_sh next to Î_MM, and treat disagreement in sign as "insufficient data".

**KSG for continuous variables.** Kraskov, Stögbauer & Grassberger (2004), estimator 1: Î = ψ(k) − ⟨ψ(n_x + 1) + ψ(n_y + 1)⟩ + ψ(N), with n_x, n_y the marginal neighbour counts within the k-th joint-neighbour distance (max-norm). The authors report that both of their estimators become exact for independent variables in their tests and state this as a conjecture. Use for continuous context variables (energy, distance to patch, sender dx/dy from `received_signal_features`). scikit-learn's `mutual_info_classif`/`mutual_info_regression` implement the KSG approach and a discrete–continuous variant (Ross 2014 [unverified: cited via the scikit-learn docs only]); default `n_neighbors=3`. KSG has no closed-form null and is sensitive to ties (discrete-valued features), so jitter is applied and the permutation null is mandatory.

**Conditional MI and transfer entropy.** Schreiber (2000) defines T_{J→I} = Σ p(i_{n+1}, i_n^{(k)}, j_n^{(l)}) log [p(i_{n+1} \| i_n^{(k)}, j_n^{(l)}) / p(i_{n+1} \| i_n^{(k)})], noting l = 1 is usually preferable computationally. TE is a conditional MI, so it inherits plug-in bias with a much larger table: for a listener's direction history of k = 2 steps, the conditioning alphabet is 9² = 81 and the full table 9 × 17 × 81 = 12,393 cells. GODSEED adaptation (**beyond Exp 2 pre-registration**): T_{speaker→listener} = I(a_listener,t+1 ; m_speaker,t \| a_listener,t, a_listener,t−1), discrete, with k ≤ 2 and the history coarsened to direction only. TE is a predictive (Granger-type) quantity, not an intervention: it cannot separate "the listener used the message" from a shared cause (the patch). It is a screening statistic (L2) and never substitutes for CIC.

### A1.3 Sample size and the undersampling regime

Paninski (2003, §9) concludes that past work with N/m of order 1 or smaller was likely contaminated by bias even with jackknife or Miller correction, and that resampling error bars badly undercover in that regime. Panzeri et al. (2007) give the practical ratios: in their simulation, plug-in I(S;R) bias became negligible at N_s/R̄ ≥ 32; bias-corrected I(S;R) typically needs N_s/R̄ ≥ 4.

Measured (SYNTHETIC, §A6 command C1): 17 × 9 table, independent uniform variables (true I = 0), 500 replicates per N; then a known positive (y = x mod 9 with probability 0.5, otherwise uniform; reference I = 0.5823 from N = 2·10⁶).

| N (N/cells) | analytic bias | plug-in | MM | JK | CS | shuffle-subtracted |
|---|---|---|---|---|---|---|
| null 100 (0.65) | 0.640 | 0.696 ± 0.053 | 0.453 ± 0.066 | 0.177 ± 0.087 | −0.156 ± 0.140 | −0.001 ± 0.050 |
| null 300 (2.0) | 0.213 | 0.248 ± 0.027 | 0.070 ± 0.033 | −0.024 ± 0.037 | −0.120 ± 0.047 | −0.001 ± 0.028 |
| null 1000 (6.5) | 0.064 | 0.067 ± 0.009 | 0.003 ± 0.009 | −0.003 ± 0.008 | 0.034 ± 0.007 | 0.000 ± 0.009 |
| null 5000 (33) | 0.0128 | 0.0128 ± 0.0015 | 0.0000 ± 0.0015 | −0.0001 ± 0.0015 | 0.0128 ± 0.0015 | −0.0001 ± 0.0015 |
| positive 100 | ref 0.582 | 1.137 ± 0.096 | 0.991 ± 0.116 | 0.815 ± 0.138 | 0.702 ± 0.161 | 0.442 ± 0.096 |
| positive 300 | | 0.827 ± 0.064 | 0.699 ± 0.071 | 0.603 ± 0.076 | 0.541 ± 0.076 | 0.578 ± 0.065 |
| positive 1000 | | 0.653 ± 0.034 | 0.591 ± 0.035 | 0.575 ± 0.034 | 0.543 ± 0.032 | 0.586 ± 0.034 |
| positive 5000 | | 0.595 ± 0.017 | 0.582 ± 0.017 | 0.582 ± 0.017 | 0.595 ± 0.017 | 0.582 ± 0.017 |

(mean ± SD over replicates, nats.) Reading: MM is adequate from N/cells ≈ 6 upward, JK is the best point estimate from N/cells ≈ 2, nothing is trustworthy at N/cells < 1, CS is unsuitable for MI here, and the shuffle-subtracted value is unbiased under the null but under-estimates real dependence at small N.

Engine rules (gating, **beyond Exp 2 pre-registration** as UI policy; the pre-registered statistic is still computed and reported):
- Every MI display carries N, the number of cells, and N/cells.
- N/cells < 1: value hidden, "insufficient data".
- 1 ≤ N/cells < 4: MM, JK and shuffle-subtracted shown together, flagged "small-sample".
- N/cells ≥ 4: MM as headline.
- For CMI and TE, the ratio uses the full joint table (|X||Y||Z|), which is what makes them expensive in data.
- N is ticks, not independent samples. When messages and context are autocorrelated, the effective N is much smaller (§A2.2); the ratio rule is necessary, not sufficient.

**Null model.** Permutation (§A2), never the χ² approximation alone.
**Implementation.** One `np.bincount(x * |Y| + y)` per table; B permutations are computed as one batched `bincount` over offset codes (B × N index matrix), entropies via `scipy.special.xlogy`. Measured on this machine (2 vCPU AMD EPYC, 7 GB, not the 4 vCPU / 16 GB target; command C4): 1,000 within-run permutations of a 17 × 9 plug-in MI take 0.22 s at N = 10⁴ and 2.46 s at N = 10⁵, single process. Memory is the B × N int64 index matrix, so chunk B (100 per batch used here). Polars/DuckDB only for the group-by that produces (run, tick, speaker, listener, m, y) rows; estimation stays in NumPy.
**Fixtures (SYNTHETIC).** (a) independent uniform 17 × 9 at N = 1000: \|Î_MM\| < 0.03 nats and permutation p < 0.05 in at most 7% of 400 replicates; (b) y = x mod 9 w.p. 0.5 at N = 1000: Î_MM within 0.05 of 0.5823, p ≤ 1/1001 in every replicate; (c) the JK leave-one-out vectorization equals a naive per-sample loop to 1e-12 on N = 200.
**Evidence level.** An MI value is L2 only when it beats its calibrated null; it is never L3.

## A2. Permutation tests and nulls

### A2.1 The pre-registered within-run time permutation

Per run: permute the message sequence across time (B = 1,000), recompute the statistic, call the run informative if the observed value exceeds the 95th percentile. The engine reports the Monte Carlo p-value p = (b + 1)/(B + 1), b = number of permuted statistics ≥ observed, following Phipson & Smyth (2010), who show the type I error of the naive b/B exceeds α for most practical cases and that b/B must never be reported as 0. With B = 1,000 the smallest attainable p is 1/1001 ≈ 0.001. That suffices for the 95th-percentile rule, but not for BH or Holm across hundreds of exploratory cells, where B must exceed (number of tests)/α; use B = 10,000 for exploratory scans with more than 50 tests. SciPy's `permutation_test` uses the same +1 convention.

### A2.2 Autocorrelation breaks the i.i.d. time permutation (measured)

The i.i.d. time permutation assumes exchangeable ticks under H0. Messages and contexts in a gridworld are persistent: a patch direction stays fixed for many ticks and a recurrent speaker repeats symbols. Measured (SYNTHETIC, command C2): x (17 symbols) and y (9 values) are **independent** Markov chains that keep their previous value with probability `stay`, N = 2,000 ticks per run, 400 runs per cell, B = 1,000.

| persistence `stay` | mean run length (ticks) | FPR, i.i.d. time permutation | FPR, circular shift |
|---|---|---|---|
| 0.0 | 1 | 0.058 | 0.055 |
| 0.9 | 10 | 1.000 | 0.062 |
| 0.98 | 50 | 1.000 | 0.092 |

With modest persistence, the pre-registered null labels every independent run informative. The 7/10-runs criterion of H2.4 is then uninformative too: with a calibrated null and independent runs, P(≥ 7 of 10 | p = 0.05) = 8.2·10⁻⁸ (C2), but with FPR = 1 it is 1. This does not redefine H2.4. It is a validity problem the engine must surface, and Engineer 2 should consider amending the pre-registration before final-evaluation seeds (1000+) are run. Proposed amendment (**beyond Exp 2 pre-registration**), in order of preference:

1. **Episode-level permutation.** Exp 2 evaluates E = 32 episodes per run on held-out env seeds. Permute which episode's message sequence is paired with which episode's context sequence, aligned by time within the episode and truncated to the shorter length. Within-episode autocorrelation is preserved exactly and the null is exact if episodes are exchangeable. The effective sample is then honestly ~32 episodes, not ~32 × T ticks; if the patch direction is constant within an episode, there are only 32 direction draws per run, which is the true information budget.
2. **Circular shift** within each episode (shift ∈ [T/10, 9T/10]). It preserves both autocorrelations, but there are only ~0.8T distinct shifts and it becomes liberal when run length approaches T/40 (0.092 above at mean run length 50 with T = 2,000).
3. **Block permutation** (permute blocks of length L ≥ several autocorrelation times). A compromise when episodes are long and few; L is chosen from the measured symbol autocorrelation and reported.
4. **Phase randomization** (Fourier surrogates: multiply the transform by random phases, which preserves the power spectrum / linear autocorrelation; Schreiber & Schmitz 2000, Eq. 8; Theiler et al. 1992 [unverified: not opened, blocked by bot check]). Valid only for continuous series (energy, food intake per tick, speaker–listener distance). Never apply it to categorical symbols, which have no meaningful Fourier amplitude. Schreiber & Schmitz also document end-point mismatch (periodicity) artefacts, so series are trimmed to matching end points.

The engine computes the pre-registered i.i.d. null **and** the episode-level null and displays both. A run is shown as informative only if it passes both; disagreement is shown as "autocorrelation-sensitive".

### A2.3 Conditional nulls

For I(m; y \| z) (§A4) and TE, a global permutation of m destroys the m–z dependence as well as the m–y dependence, so the null is wrong. The JIDT paper (Lizier 2014, Appendix) describes the conditional null as retaining p(x\|z) and p(y). The engine permutes m **within strata of z** (and within episodes), which preserves p(m\|z). Measured in §A4.

### A2.4 Multiple comparisons

- **Confirmatory:** Holm step-down (statsmodels `multipletests(method="holm")`, "step-down method using Bonferroni adjustments") over exactly the 5 pre-registered contrasts. Holm (1979) proves strong control of the familywise error for any combination of true hypotheses (abstract opened; full text paywalled). The engine never adds tests to this family.
- **Exploratory scans** (per symbol, per symbol × context cell, per speaker–listener pair, per policy family): Benjamini–Hochberg at q = 0.05. BH (1995, procedure (1), p. 293, opened) rejects H_(1..k) for the largest k with P_(k) ≤ (k/m)q, controlling FDR for independent test statistics. Cells of one contingency table are dependent, so the engine uses Benjamini–Yekutieli (`scipy.stats.false_discovery_control(method="by")`, which SciPy documents as controlling FDR under arbitrary dependence) for within-table scans, and BH across runs or families. Exploratory hits are labelled "exploratory pattern (FDR-controlled)" and stay L2.

### A2.5 Combining runs (run as unit)

Per run, the engine stores the observed statistic, the null mean and SD, the null 95th percentile and p. Across runs:
- **Pre-registered:** the count of informative runs (H2.4: ≥ 7/10) and Welch t on run-level statistics between arms.
- **Recommended addition (beyond Exp 2 pre-registration):** test the shuffle-subtracted statistic (observed − null mean) across runs, because the raw plug-in MI has an arm-dependent bias. Two arms with different symbol marginals (e.g., (iv) vs (vi)) have different numbers of occupied cells and therefore different plug-in biases, and a Welch t on raw MI can detect that bias difference alone.
- Report the proportion of informative runs with a Wilson CI (as the lit review recommends).
- Never pool ticks or agents across runs into one table for a p-value.

**Fixtures (SYNTHETIC).** (a) independent i.i.d. sequences: FPR of the 95th-percentile rule in [0.03, 0.08] over 400 runs for every null; (b) independent persistent sequences (stay = 0.9): episode-level and circular nulls in [0.03, 0.08], and the i.i.d. null flagged "autocorrelation-sensitive"; (c) p is never 0 (Phipson–Smyth); (d) Holm and BH outputs equal statsmodels/SciPy on fixed vectors.
**Evidence level.** These procedures decide whether an L2 label is allowed. Holm-passing pre-registered intervention contrasts are the only route to L3.

## A3. Causal communication measures

### A3.1 Lowe et al. (2019): exact definitions

- **Positive signalling** (Def. 3.1): the message sequence is statistically dependent on the agent's observations or actions.
- **Positive listening** (Def. 3.2): there is a message m from another agent with ‖π(o, 0) − π(o, m)‖_τ > 0, where 0 is the zero vector and ‖·‖_τ is a distance between expected trajectories.
- **SC:** MI between an agent's message and its own action from co-occurrences over episodes. A measure of positive signalling only; it is 0 for a deterministic, observation-independent policy. Jaques et al.'s SC is a normalized variant.
- **IC:** the same formula between one agent's message and the other agent's action. It detects only context-independent listening. Lowe's counterexample: a truthful speaker with a best-responding listener under random payoffs gives IC = 0 in expectation.
- **One-step CIC** (Algorithm 1): for each test game, for each message m_j: p(m_j) ← π₂(m_j\|o₂), p(a\|m_j) ← π₁(a\|o₁, m_j), p(a, m_j) = p(a\|m_j)p(m_j), p(a) = Σ_m p(a, m), CIC += (1/T) Σ_a p(a, m_j) log[p(a, m_j)/(p(a)p(m_j))]. Probabilities are normalized within each game, and all variables that affect the listener's action must be conditioned on to block back-door paths.
- **Results that drive our design:** SC appears with a shared trunk even when the message head is untrained or messages are scrambled, and disappears with separate message networks. Table 4 marks only CIC as both necessary and sufficient for positive listening. Message input norm = 0 proves the absence of listening; > 0 proves nothing.

**GODSEED adaptation (1-tick delay, as pre-registered).** A symbol emitted at t arrives in `received_signals` of obs_{t+1}. SC pairs m_t with a_speaker,t+1; IC pairs m_speaker,t with a_listener,t+1; CIC intervenes on the received slot of obs_{t+1} with the stored GRU carry h_{t+1}. Conditioning on (obs, h) at the listener's decision point is what blocks the back-door path through the shared patch.

**Pitfall found while writing this (measured, SYNTHETIC, command C3).** CIC weights each intervention by the speaker's own p(m_j\|o_s), so per state CIC ≤ H(π_speaker(·\|o_s)). A converged, near-deterministic speaker yields CIC ≈ 0 even against a listener that follows every symbol. For a listener that maps symbol → direction with probability 0.9: CIC = 1.579 with a uniform speaker, 0.189 with a speaker putting 94% of its mass on one symbol, exactly 0 with a deterministic speaker. The shuffle-influence KL (m, m′ drawn from the run's empirical marginal) gives 3.310 for the same listener. A listener that ignores the symbol gives 0 on every measure. Consequences:
- H2.3 can fail for a well-communicating, confident population. The pre-registered shuffle-influence KL does not have this problem, which is a reason to keep it prominent.
- The engine always reports mean speaker policy entropy next to CIC.
- **Beyond Exp 2 pre-registration:** also report CIC_marg, where p(m_j) is the run-level empirical emission marginal instead of the per-state speaker policy. This is closer to Lowe's Def. 3.2 sensitivity notion and to the shuffle-KL.

**Ambiguity to resolve with Engineer 2.** H2.3 says CIC must "exceed each run's permutation null", but CIC is computed from exact policy probabilities and has no co-occurrence table to permute. A listener that ignores messages gives CIC = 0 exactly at every state, so the meaningful comparisons are against arms (vi) and (ii). If a per-run null is wanted, one candidate is pairing each listener state with the speaker distribution p(m\|o_s) taken from a randomly permuted state of the same run. The engine will not choose silently; it displays CIC with the (vi)/(ii) comparison until Engineer 2 fixes the definition.

### A3.2 Jaques et al. (2019): social influence

Influence of agent k on agent j: c^k_t = Σ_{j≠k} D_KL[p(a^j_t \| a^k_t, s^j_t) ‖ Σ_ã p(a^j_t \| ã^k_t, s^j_t) p(ã^k_t \| s^j_t)] (Eq. 1). The counterfactual marginal is obtained by sampling the influencer's alternative actions. For messages, a^k_t is replaced by m^k_{t−1} (Eq. 2), which is already a 1-tick delay and matches GODSEED's delivery rule. With a model of other agents, the listener's LSTM state u^j_t is added to the conditioning set to block back-door paths (Eq. 3). In expectation the reward relates to I(a^k; a^j \| s). Empirically, influence exceeded its mean on fewer than 10% of timesteps, and IC between influence agents was high only on those influential moments; baseline agents showed almost no message coordination.

Implications for the engine:
- Jaques-style influence as a **reward** is forbidden in main arms (lit review; CREW science rules). Analytics may compute it only as a metric on frozen policies.
- Influence is sparse in time, so the engine shows its distribution, the fraction of ticks above the run mean, and the top-decile mean, not only averages.
- Same degeneracy as CIC: a deterministic influencer gives a marginal equal to the conditional and KL = 0.

### A3.3 Policy-level counterfactuals vs observational measures

| Quantity | Needs | Who computes |
|---|---|---|
| SC, I(m; x_private), IC, TE, context tables | events + snapshots only | Engine (`emergence/`) |
| CIC, CIC_marg, shuffle-influence KL, Jaques influence, message input norm | frozen policy, stored (obs, GRU carry), vmapped re-evaluation over 17 symbols | Engineer 2 harness (Phase 5.2); engine ingests per-state results |
| Interventions (removal, shuffle, substitution, delay, speaker ablation) | rerunning frozen policies on the same states and seeds | Engineer 2 harness; engine analyses paired outcomes |

Observational measures alone can never establish positive listening (Lowe et al., their §6.2: "without causal intervention, detecting positive listening is difficult"). The engine therefore caps every observational communication result at L2.

### A3.4 Intervention designs (Exp 2 table) and their analytics

Removal (all `received_signals` := NO_MESSAGE), shuffle (permute received messages across agents and time within the run), substitution (replace with the symbol speakers most use for a different direction), delay (k ∈ {1, 2, 4, 8}) and speaker-side ablation are executed by Engineer 2's harness on frozen policies with identical states and seeds. The engine computes:
1. paired per-run differences (intact − intervention) on the primary DV with Welch/Mann–Whitney across runs, Hedges' g and Cliff's δ with bootstrap CIs (H2.2 including the interaction with arm (ii));
2. for substitution, the shift of the listener's direction head toward the substituted direction: the mean probability on the substituted direction minus the intact one, per run;
3. for delay, a monotone-trend statistic over k (Spearman ρ per run, then across runs). The recurrent vs feedforward comparison is exploratory;
4. removal-vs-shuffle discrimination: a drop under removal but not shuffle is labelled "listeners respond to message presence/rate, not content".

Removal is interpreted only together with H2.1 (from-scratch no-comm arm), because test-time removal shifts the input distribution. Intervention results that pass Holm across independent runs are the only communication results labelled L3. Interventions on forks of a single world (timeline forks) test that population only. They are shown as "validated in this world (n forks)", never as a general finding, because forks share trained weights and are not independent runs. Note that the player cannot intervene on the channel directly: that would be agent-side control. A channel-noise or range environment control would be a new WorldIntervention type owned by Engineer 1 and is out of scope here.

### A3.5 "Communication is not language": claim ladder

| Rung | Test that must pass | UI wording when passed | Level |
|---|---|---|---|
| 0. Emission | `emit` events exist | "symbols emitted" | L1 |
| 1. Informative | I(m; x_private) or SC > calibrated null in ≥ 7/10 runs and above arm (vi) | "candidate signaling protocol: symbols carry information about ⟨context⟩" | L2 |
| 2. Causally used | CIC / shuffle-KL > arm (vi) and intervention drop (H2.2) after Holm | "listeners' behaviour depends on symbols (validated by intervention)" | L3 |
| 3. Conventional | cross-play deficit and mapping divergence across independently trained worlds (H2.5), or K-family cross-listening | "population-specific convention" | L3 |
| 4. Compositional | only with multi-symbol messages: topsim/posdis/bosdis above random-language baselines on held-out combinations | "compositional structure detected" | L2, or L3 with held-out generalization |

"Language", "word", "means" and "invented" are never generated. Glosses typed by users are stored as L4 annotations.

**Compositionality metrics (Chaabouni et al. 2020)**, for later use:
- **topsim:** Spearman correlation between pairwise meaning distances and message edit distances (Brighton & Kirby 2006 [unverified: cited via Chaabouni]).
- **posdis:** (1/c_len) Σ_j [I(s_j; a¹_j) − I(s_j; a²_j)]/H(s_j), where a¹ and a² are the attributes with the highest and second-highest MI with position j, ignoring zero-entropy positions.
- **bosdis:** the same over symbol counts n_j, averaged over c_voc.

Chaabouni et al. report weak correlations among the three (topsim/posdis 0.08, topsim/bosdis 0.38, posdis/bosdis 0.31) and no correlation between compositionality and generalization. Report all three, each with a permutation null that shuffles meaning–message pairing. GODSEED v0 emits one symbol per tick, so "messages" would be per-speaker windows of k ticks against an environment-derived meaning tuple. Each MI inside posdis/bosdis is subject to §A1.3 sample-size gating.

### A3.6 Context-conditional probability tables (communication explorer)

For a selected run, the explorer shows p(m \| c) and p(c \| m) for an environment-derived context c (patch direction bin, nearest-resource type, threat present, own energy bin) with:
- raw counts in every cell;
- the MM-corrected MI with its two nulls (§A2.2);
- per-cell standardized residuals (n − E)/√E, with BY-adjusted cell flags;
- the N/cells ratio.

Rows with fewer than 20 counts are greyed out (presentation threshold, not a statistical claim). A cell flag reads "symbol 7 co-occurs with patch-north more than chance (exploratory)", never "symbol 7 means north". A matching table from arm (vi), or from the same run's frozen-head control when available, is shown beside it, because shared-trunk artifacts produce exactly such tables.

### A3.6 Ruling: one-step CIC is descriptive, not causal (GODS-11 caveat, accepted)

**Question.** GODS-11 reports CIC as descriptive rather than as a causal quantity, on the grounds
that under any episode marginal a fixed message → response map also yields CIC = H(m). Is that
framing right, and what may the UI say?

**Ruling: agreed, and it is a stronger constraint than it first looks.** Take any evaluation
episode. If the listener's response is a deterministic function of the message, `p(a | m)` is a
permutation matrix, so

    CIC = Σ_m p(m) Σ_a p(a|m) log [p(a|m)/p(a)] = Σ_m p(m) log [1/p(m)] = H(m),

i.e. one-step CIC coincides with the speaker's message entropy *whatever* the episode marginal is,
and it is therefore bounded above by H(m) in general. Consequences:

1. A confident population that always uses one symbol scores **CIC ≈ 0 while listening perfectly**
   (H(m) ≈ 0). CIC is never displayed without H(m) beside it: `emergence.communication.cue_measures`
   returns `speaker_entropy_bits` (the ceiling), `routine_symbol_share` and the samples-per-cell gate
   with `cic_one_step_bits`, and no surface may show the CIC alone.
2. CIC is a property of the *joint distribution observed in an episode*, not of the policy's use of
   the message: a shared cause (the patch) reaching both speaker and listener through independent
   channels produces the same joint. The event-level estimator in `emergence` is therefore labelled
   L2 at most, and equals the listening MI computed on the same co-occurrences — measured to agree
   with the learning side's sufficient-statistic estimator within 0.03 bits on the shared fixture
   ([crosscheck_cic.md](crosscheck_cic.md)).
3. The causal claim rests on the **interventions plus across-arm contrasts**: removal, shuffle,
   substitution, delay and speaker ablation against the randomized control, after Holm over the
   pre-registered family, with arms (i) no-comm and (vi) frozen symbol head as the null references.
   Only those reach L3, and only for the population they were run on (timeline forks share trained
   weights and are reported as "validated in this world", never as a general finding).
4. The counterfactual CIC of Lowe et al. (re-evaluating the listener over all 17 symbols for the
   same states) is a *different* quantity and is not estimated from logged events at all: the engine
   flags `requires_policy_reevaluation: true` and the learning harness supplies it.

**Wording that follows.** UI copy for an event-derived CIC: "symbols and listeners' responses are
mutually informative (X bits; speaker entropy Y bits)" with evidence level L2. It may say
"listeners' behaviour depends on symbols" only after the intervention contrast passes. It never says
that a symbol *means* anything, that listeners *understand*, or that a protocol exists.

**Fixture and measurement.** `mocks/analytics_fixtures/crosscheck_cic.py` (SYNTHETIC, closed-form
CIC: a fixed map gives exactly H(m) = 2.000 bits for a uniform 4-symbol alphabet; a 0.5-fidelity
channel gives 0.451 bits; independent messages and actions give 0). Both implementations reproduce
those values, and the ceiling identity is checked by construction: the uniform `planted` case is the
case where CIC = H(m) exactly, which is the caveat itself.

## A4. Do symbols carry information unavailable from the receiver's own observations?

### A4.1 Conditional MI

Two variants per run:
- (a) I(m ; x_task \| o_r): does the symbol carry task information the receiver does not already have? x_task is the environment-derived patch direction. This is a signalling-side quantity relative to the receiver.
- (b) I(m ; a_r,t+1 \| o_r): does the receiver's behaviour co-vary with the symbol beyond its own view? This is observational, so L2 only (§A3.3).

o_r is the receiver's observation reduced to a summary (e.g., patch visible? and if so its direction bin). The estimator is the MM-corrected plug-in CMI. The null is a within-stratum, within-episode permutation of m (§A2.3).

Measured (SYNTHETIC, command C5): 16 symbols, 8 directions, receiver summary with 9 states, N = 3,000 ticks per run, 10 runs, B = 1,000.

| World | I(m;y) | plug-in I(m;y\|o) | shuffle-subtracted | runs > 95th pct, stratified null | runs > 95th pct, global null | null mean (strat./global) |
|---|---|---|---|---|---|---|
| Redundant: receiver always sees the patch | 0.938 | 0.074 | 0.001 | 1/10 | 0/10 | 0.074 / 0.116 |
| Complementary: receiver sees it w.p. 0.5 | 1.047 | 0.640 | 0.573 | 10/10 | 10/10 | 0.067 / 0.112 |
| Symbols random | 0.018 | 0.132 | −0.001 | 0/10 | 0/10 | 0.133 / 0.133 |

Lessons:
- Large I(m; y) can be fully redundant with what the receiver already sees.
- Plug-in CMI is badly biased (1,152 cells at N/cells ≈ 2.6), so only null-referenced values are interpretable.
- The global null's mean differs from the correct conditional null (0.116 vs 0.074). Here that made it conservative, but its calibration depends on the m–o dependence and is not guaranteed in either direction.

### A4.2 Decoder probe

Fit a multinomial logistic regression (scikit-learn) predicting y from o_r features with and without one-hot message features, cross-validated **leave-one-run-out** (`LeaveOneGroupOut`, groups = run). The statistic is the held-out log-loss gain in nats per sample. It is estimable with continuous o_r features where CMI tables explode. Measured (C5, same generators, 10 runs × 3,000 ticks): redundant gain −0.0019 (fold range −0.0036 to 0.0010); complementary 0.4806 (0.4662 to 0.5037); random symbols −0.0020 (−0.0035 to −0.0001). The run-level gain is the unit for across-run tests. Its null is the same probe refit with m permuted within o-strata within each run (B ≥ 200, since the probe is costlier than a table). This probe is **beyond Exp 2 pre-registration**.

### A4.3 Pitfalls

- **Residual confounding by the summary.** Anything in the receiver's real observation (or its GRU memory of earlier ticks) that is not in the o_r summary and correlates with m inflates CMI and probe gain. A receiver that saw the patch 5 ticks ago "has" the information in memory. Observational CMI therefore answers "beyond this summary", and the summary is stated in the UI. The policy-level CIC conditioned on the GRU carry is the only fully conditioned measure.
- **Probe capacity.** A sufficiently expressive probe can extract structure the agent never uses. Hewitt & Liang (2019) propose control tasks and report selectivity (task accuracy minus control-task accuracy). The engine reports the gain on a control target (y relabelled through a random per-context mapping) and keeps probes linear on one-hot features.
- **Interaction effects.** In the complementary world the message matters only when the receiver lacks the view. A purely additive probe can under- or over-state this; add o × m interaction features when o_r has few states.
- **Synergy.** CMI cannot distinguish unique information in m from synergistic information that exists only in combination with o_r (e.g., a symbol whose meaning depends on the receiver's position). Williams & Beer (2010) show conditional and interaction information conflate redundancy and synergy. UI wording therefore says "adds information given the receiver's view", not "contains information the receiver lacks".
- **Leakage across runs** if folds split ticks of the same run. Always group by run.
- **Accuracy hides small gains.** Use log-loss.
- **Informative ≠ used.** A positive probe gain still sits at rung 1 (§A3.5).

**Fixtures (SYNTHETIC).** Exactly the three generators above (seeded). Redundant: ≤ 2/10 runs pass the stratified null and the mean probe gain is < 0.01. Complementary: 10/10 runs pass and gain is > 0.3. Random symbols: ≤ 2/10 runs pass and gain is < 0.01.
**Evidence level.** L2 (pattern) at most; L3 only through the intervention route.

## A5. Mapping: metric → data source → evidence level → UI wording

Data notes against contract schema 0.1.0:
- `SimulationEvent` has `event_type = "emit"` (vocabulary owned by Engineer 1), but the payload keys for the symbol are not yet defined.
- Per-tick `AgentAction` and `received_signals` are in the step API, not in the Parquet event tables.
- The receiver set of an emission must be reconstructed from `WorldSnapshot.agent_positions`, the documented range R and the M-nearest rule, or logged directly.
- x_private and o_r summaries are environment-derived from `WorldSnapshot.resources` and positions. They are not the agent's actual observation, and the UI says so.

These are requests for a future contract PR into eng2/learning, not changes made here: an `emit` payload with `symbol`; an optional per-tick action/received-signal log for evaluation runs; and a harness output table (run, tick, listener, head, CIC, CIC_marg, shuffle-KL, speaker entropy).

| Metric | Data source | Max level | UI wording |
|---|---|---|---|
| Emission count, symbol frequencies, entropy (MM) | `emit` SimulationEvent rows | L1 (counts) / descriptive | "symbols emitted: n; distribution entropy H (N, cells)" |
| SC = I(m_t; a_speaker,t+1) | `emit` + per-tick action log (or snapshot position deltas for direction) | L2 | "speaker's symbols predict its own next action (positive signalling; may be an architectural artifact)" |
| I(m; x_private) | `emit` + WorldSnapshot (patch vs speaker position) | L2 | "candidate signaling protocol: symbols co-vary with patch direction" |
| IC | `emit` + reconstructed receivers + listener next action | L2 | "listener actions co-vary with received symbols (context-independent only)" |
| TE speaker→listener | as IC, plus listener history | L2 | "symbols improve prediction of listener moves (not causal)" |
| I(m; y \| o_r), probe gain | as IC, plus o_r summary from snapshots | L2 | "symbols add information given the receiver's view ⟨summary⟩" |
| Context tables, per-cell flags | `emit` + snapshots | L2 (exploratory, FDR) | "co-occurs more than chance (exploratory)" |
| CIC, CIC_marg, shuffle-KL, influence | Engineer 2 harness output on frozen policies | L2 alone; L3 with arm contrasts after Holm | "listeners' policies respond to symbols" / "validated: listeners use symbols" |
| Removal/shuffle/substitution/delay effects | harness outcome tables, paired by seed | L3 (Holm across runs) | "removing/shuffling symbols reduces survival (validated, n runs)" |
| Cross-play, mapping divergence (H2.5) | harness cross-play results | L3 | "population-specific conventions" |
| topsim/posdis/bosdis | multi-symbol windows + meaning tuples | L2 (L3 with held-out generalization) | "compositional structure detected (exploratory)" |
| Any gloss ("means food") | user annotation | L4 | "interpretation (speculative)" |

Every row carries `data_label`. A SYNTHETIC source renders with a persistent "SYNTHETIC fixture" banner and is never counted toward any level.

## A6. Measurement log (all SYNTHETIC)

Scripts live in [probes/](probes/) and each was rerun from the repo root; the recorded transcript of every invocation (exact command, date, `nproc`, `free -g`, full stdout) is in [probes/outputs/](probes/outputs/), and [probes/README.md](probes/README.md) maps each script and section to the doc section it supports. Machine: 2 vCPU AMD EPYC, 7 GB RAM (`nproc`, `lscpu`, `free -g`), CPU only, no GPU. Every statistic below was reproduced bit-identically on the rerun; only wall-clock seconds differ (see the note at the end of this log).

- **C1** (§A1.3): `uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py bias`, seed 20261206. 24.2 s.
- **C2** (§A2.2, binomial tail): `uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py null`, seed 20261206. Outputs: FPR 0.058/0.055, 1.000/0.062, 1.000/0.092; P(≥7/10) = 8.20e-08; P(≥1/10) = 0.401. 82.0 s.
- **C3** (§A3.1): `uv run -q --with numpy --with scipy python docs/analytics/probes/cic_probe.py`, seed 20261208. 0.5 s.
- **C4** (§A1.3 timing): `uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py timing`, seed 20261206. Single process. 3.0 s.
- **C5** (§A4): `uv run -q --with numpy --with scipy --with scikit-learn python docs/analytics/probes/cmi_probe.py`, seed 20261207. 56.1 s.

**Wall-clock caveat.** The C4 timings in §A1.3 were taken on an idle machine; the same script under load returns values up to 3× larger, and the C5 figure moved from 52 s to 56 s between runs. Treat every second in this log as machine- and load-dependent, and every statistic as reproducible.

## A7. Sources

URLs opened in this session (full text unless noted):
- Lowe et al. 2019: https://arxiv.org/abs/1903.05168, https://arxiv.org/html/1903.05168v1, https://arxiv.org/pdf/1903.05168
- Jaques et al. 2019: https://arxiv.org/abs/1810.08647, https://arxiv.org/html/1810.08647v4, https://arxiv.org/pdf/1810.08647
- Paninski 2003: https://www.cns.nyu.edu/pub/lcv/paninski-infoEst-2003.pdf (DOI 10.1162/089976603321780272)
- Panzeri, Senatore, Montemurro & Petersen 2007: https://www.hms.harvard.edu/bss/neuro/bornlab/nb204/statistics/panzeri-etal-petersen-information-jnp2007.pdf (DOI 10.1152/jn.00559.2007)
- Treves & Panzeri 1995 (abstract only): https://direct.mit.edu/neco/article/7/2/399/5866/The-Upward-Bias-in-Measures-of-Information-Derived
- Nemenman, Shafee & Bialek 2002: https://arxiv.org/abs/physics/0108025, https://arxiv.org/pdf/physics/0108025
- `ndd` package page: https://pypi.org/project/ndd/
- Chao & Shen 2003 (abstract only): https://link.springer.com/article/10.1023/A:1026096204727
- Hausser & Strimmer 2009: https://arxiv.org/pdf/0811.3579
- Kraskov, Stögbauer & Grassberger 2004: https://arxiv.org/abs/cond-mat/0305641, https://arxiv.org/pdf/cond-mat/0305641
- Schreiber 2000: https://arxiv.org/abs/nlin/0001042, https://arxiv.org/pdf/nlin/0001042
- Lizier 2014, JIDT: https://arxiv.org/abs/1408.3270, https://arxiv.org/pdf/1408.3270
- Schreiber & Schmitz 2000: https://arxiv.org/abs/chao-dyn/9909037, https://arxiv.org/pdf/chao-dyn/9909037
- Phipson & Smyth 2010: https://arxiv.org/abs/1603.05766, https://arxiv.org/pdf/1603.05766
- Holm 1979 (abstract only): https://www.jstor.org/stable/4615733
- Benjamini & Hochberg 1995 (scanned PDF, pp. 290 and 293 viewed): https://www.stat.purdue.edu/~doerge/BIOINFORM.D/FALL06/Benjamini%20and%20Y%20FDR.pdf
- Library docs: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html, https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html, https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html, https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html
- Chaabouni et al. 2020: https://arxiv.org/abs/2004.09124, https://arxiv.org/pdf/2004.09124
- Hewitt & Liang 2019: https://arxiv.org/abs/1909.03368, https://arxiv.org/pdf/1909.03368
- Williams & Beer 2010: https://arxiv.org/abs/1004.2515, https://arxiv.org/pdf/1004.2515

Not opened, and cited only through the sources above (marked [unverified] inline):
- Miller 1955
- Panzeri & Treves 1996
- Efron & Stein 1981
- Theiler et al. 1992 (bot check at UNT; DOI 10.1016/0167-2789(92)90102-S)
- Ross 2014
- Brighton & Kirby 2006
- Holm and Chao–Shen full texts (paywalled)

---

## Part B: social structure, economics, technology and culture

Status: research draft for Engineer 3 (`emergence/` analytics). Not product code. Nothing here is a result about GODSEED agents. Every numeric output below is **SYNTHETIC**, produced by [probes/social_fixtures_probe.py](probes/social_fixtures_probe.py) and [probes/shift_calibration_probe.py](probes/shift_calibration_probe.py); the transcript of every invocation is in [probes/outputs/](probes/outputs/) and the script-to-section map is in [probes/README.md](probes/README.md). Every statistic below was reproduced bit-identically when the sweep was rerun from the repo root; only wall-clock seconds differ.

Fixture command (Python 3.11, run from the repo root):

```
uv run --python 3.11 --with numpy --with scipy --with networkx==3.6.1 --with igraph --with leidenalg \
  --with pynauty --with scikit-learn --with polars --with duckdb --with pyarrow \
  python docs/analytics/probes/social_fixtures_probe.py <section ...>
```

- **Seeds.** Base seed `SEED = 20261206`. Null replicate k uses `SEED + k` for rewiring, `SEED + 1000 + k` for full-track shifts, `SEED + 2000 + k` for windowed shifts, `SEED + 3000 + k` for the burn-in variants, `SEED + 4000 + k` / `SEED + 5000 + 100w + k` for identity swaps, and `k` for the DOL nulls. `shift_calibration_probe.py` uses world seeds 100–119 and replicate seeds `1000w + k`.
- **Resolved versions.** numpy 2.4.6, scipy 1.17.1, networkx 3.6.1, python-igraph 1.0.0, leidenalg 0.12.0, pynauty 2.8.8.1, scikit-learn 1.9.1, polars 2.2.0, duckdb 2.0.1, pyarrow 26.0.1.
- **Machine as measured.** `nproc` = 2, `free -g` = 7 GB total, AMD EPYC. CREW.md assumes 4 vCPU / 16 GB, so every timing below is an upper bound for the target box.

## B0. Conventions shared with Part A and Engineer 2

**Experimental unit = run/world** (implementation_plan.md §0).
- A within-world permutation test supports a claim about *that world* only, e.g. "this world's transfer graph is more reciprocal than its movement-preserving null".
- A claim about a condition (environment preset, ablation) works per run:
  1. Reduce each run to one number. The default is the standardized effect `z_run = (T_obs − mean(T_null)) / sd(T_null)` or the raw difference.
  2. Compare arms with Welch's t, with Mann–Whitney U as a robustness check that must agree.
  3. Apply Holm–Bonferroni over the experiment's pre-registered contrasts.
  4. Report Hedges' g and Cliff's δ with bootstrap CIs over runs.

  This is identical to Exp 1/2.

**Per-run nulls.** Every null replicate is generated from that run's own event stream: same agents, same tick range, same terrain. Nulls are never pooled across worlds, because worlds differ in density and resource layout.

**Permutation p-values.** `p = (1 + #{T_null ≥ T_obs}) / (1 + B)`.
- With B = 100, the minimum attainable p is 0.0099. The UI therefore prints "p ≤ 0.01 (B=100)".
- When a statistic enters a Holm family of m contrasts, B must make the minimum p smaller than α/m. A safe rule is B ≥ 20·m at α = 0.05.

**Evidence levels (brief §2).**
- **L1**: directly observed physical event.
- **L2**: statistically detected pattern, i.e. beats a stated per-run null.
- **L3**: experimentally validated. Requires a pre-registered intervention or ablation across n runs, Holm-corrected.
- **L4**: speculative interpretation.

Anthropomorphic nouns (friend, ally, leader, trader, money, tool, invention, tradition, culture) appear only at L3, and only for the operational definition that was validated. At L4 they appear in quotes under an "Interpretation" label.

**Null calibration gate.** No (statistic, null) pair reaches the UI until it passes a SYNTHETIC no-social calibration over ≥ 20 fixture worlds: share of p < 0.05 at most 0.05 plus Monte-Carlo error. The fixtures must be matched to the world's residence times and autocorrelation. §B2.4 shows that standard movement-preserving nulls fail this gate for max-type statistics.

**Provenance fields.** Every analytics output row carries `data_label` (REAL|SYNTHETIC, as in `TrainingMetric`) plus `null_model`, `B`, `n_runs`, `p_raw`, `p_holm`, `evidence_level`. If any of these is missing, the UI renders "unavailable", never a default.

**Contract facts used.** Source: origin/eng2/learning `contracts/schemas.py`, schema 0.1.0, flagged "PROPOSAL … awaiting review by Engineers 1 and 3".
- `SimulationEvent(world_id, tick, event_type, agent_id, target_id, location, payload)`. `event_type` vocabulary is owned by Engineer 1, e.g. `give`, `attack`, `emit`, `consume`. `target_id` is a target *agent* id.
- `BirthEvent(parent_id, offspring_id, parent_genome_id, offspring_slot)`.
- `WorldSnapshot(agent_ids, agent_positions, resources, object_states, …)`.
- `WorldIntervention(scheduled_tick, intervention_type, region, parameters)`.
- `ActionType` includes PICKUP, DROP, GIVE, MANIPULATE.
- Observations deliberately carry no agent ids.

**Contract gaps this part depends on.** Proposals only, which need a PR into eng2/learning with Engineer 1 sign-off:
1. `emit` has no receiver. Communication edges must be reconstructed from sender location, comm range and per-tick positions, or the event carries `payload.receivers`.
2. There is no object id. Joint manipulation, transfer of a specific object, and assembly tracking all need `payload.object_id`. Technology detection also needs an assembly event, `payload.parts=[object_ids]` and `payload.product=object_id`.
3. Snapshot cadence must be recorded in metadata. Proximity edges sampled every k ticks are a different estimator from per-tick edges.

---

## B1. Interaction-graph construction from events

**Definition.** For world w and window `[t0, t0+Δ)`, the layer graph `G_ℓ(w,t0,Δ)` has one node per persistent `agent_id` alive in the window. Edge weights come from one layer only. Layers stay separate: a sum across layers is never shown as "the social network".

| layer | directed | weight `x_ij` | source |
|---|---|---|---|
| transfer | yes | count (or summed `parameter`) of `give` with `agent_id=i, target_id=j` | SimulationEvent |
| communication | yes | `emit` by i at t with j inside comm range at t | SimulationEvent + WorldSnapshot (gap 1) |
| proximity (association) | no | sampled ticks with Chebyshev distance ≤ r | WorldSnapshot |
| joint manipulation | no | i and j `MANIPULATE` the same object within τ ticks | SimulationEvent (gap 2) |
| aggression | yes | count of `attack` | SimulationEvent |
| kinship (not behavioural) | yes | parent → offspring | BirthEvent |

**Estimators.**
- **Proximity: correct for co-presence.** Raw counts conflate availability with preference. Use an association index, e.g. the simple ratio index `SRI_ij = x_ij / (x_ij + y_i + y_j + y_ij)`. Here x is ticks together, `y_i`/`y_j` are ticks with only one observed, and `y_ij` is ticks with both observed but apart. Farine & Whitehead 2015 review index choice and bias, and stress "differentiating real from observed networks and controlling for inherent biases".
- **Directed layers: normalize by overlap.** Report counts and rates as `x_ij / overlap_ij` (joint lifespan in ticks). Two agents that coexisted for 10 ticks cannot accumulate 1000-tick edges.
- **Windows.**
  - Δ is fixed in config before analysis. The default is 10× the median inter-event time of the layer, stated in ticks.
  - Always report sensitivity at Δ/2 and 2Δ. A pattern present at one Δ only is captioned "window-dependent".
  - Aggregation destroys time-respecting paths (Holme & Saramäki 2012 treat edges as timed contacts), so diffusion analyses (§B7) use the event sequence, not the aggregate.

**Thresholding pitfalls.**
1. Binarizing at weight ≥ k changes the degree sequence, and with it every configuration-model null. The null must be built on the *same* thresholded object.
2. Tuning thresholds until communities appear is p-hacking. Thresholds are fixed per layer in config, and the weighted analysis is reported alongside the binary one.
3. Short-lived agents fall below thresholds, which turns mortality into "isolation". Condition on overlap time.
4. Key nodes by `agent_id` (`offspring_id`), never by `offspring_slot`. Slots are reused.

**Null / confounds.** See §B2. Construction itself is a deterministic tally.

**Implementation and CPU cost.** Aggregate from Parquet in Polars or DuckDB (`group_by([window, agent_id, target_id]).agg(count)`), then build one python-igraph graph per window. Measured on SYNTHETIC uniform-random `give` events (section `events`):

```
events=1,000,000 agents=1,000: polars group_by 0.18s -> 993,830 windowed edges; duckdb 0.17s -> 993,830; igraph build one window (9,906 edges) 0.004s
events=10,000,000 agents=10,000: polars group_by 2.00s -> 9,994,038 windowed edges; duckdb 1.04s -> 9,994,038; igraph build one window (100,382 edges) 0.101s
```

Uniform endpoints are the worst case for edge cardinality. Real streams with repeated partners compress further.

Proximity is the expensive layer:
- An all-pairs distance per tick is O(N²). The fixture's dense 200×200 per-tick method is fine up to about N = 1k.
- At 10k agents, use a cell hash: bin by `floor(pos/r)` and compare only neighbouring cells, which costs O(N·k̄) per tick. Alternatively, a Polars self-join on `(tick, cell)`.

**Test fixtures (SYNTHETIC).**
- (a) Ten hand-written `give` events yield exactly the expected directed multigraph, with half-open window boundaries.
- (b) A slot reused after death yields two nodes.
- (c) An agent alive for 5 ticks has no edges outside its lifespan.

**Evidence level.** L1 per edge.

**UI wording.** "Observed: 12 transfers #4031→#4107, ticks 2000–2999". Edges are never captioned "relationship".

URLs opened: https://doi.org/10.1111/1365-2656.12418 (Farine & Whitehead 2015, summary); https://arxiv.org/abs/1108.1780 (Holme & Saramäki 2012). [unverified: primary source defining the SRI not opened; the formula is the standard one used in animal SNA.]

---

## B2. Null models for social graphs

This is the core of Part B. In a gridworld, agents with zero social preference produce modular, clustered proximity graphs, because resources are patchy and movement is local. Topological nulls cannot see this.

### B2.1 Topological nulls

- **Erdős–Rényi G(n,m).** Preserves only n and m. Use it as a sanity floor, never as the inferential null: any degree heterogeneity beats it.
- **Configuration model / degree-preserving rewiring.** Maslov & Sneppen (2002) compare protein networks to "a null model of a network, in which al[l] links were randomly rewired" while preserving connectivities.
- **Choice of configuration graph space.** Fosdick, Larremore, Nishimura & Ugander (SIAM Review 2018) show the choice of space matters. Stub- vs vertex-labeling is "inconsequential for studies of simple graphs, but can have a significant impact on analyses of multigraphs or graphs with self-loops". In their vignettes, "only one of the possible configuration models is appropriate".
- **GODSEED default for repeated-event layers.** Transfer and proximity layers are naturally multigraphs. Rewire the *simple* thresholded graph with `nx.double_edge_swap` (undirected) or `nx.directed_edge_swap` (directed). Multigraph rewiring is used only with the labeling stated explicitly.

### B2.2 Spatially and movement-controlled nulls

These are mandatory for proximity-derived layers and for any layer whose opportunities depend on range.

- **Gravity / distance-decay null.** Expert, Evans, Blondel & Lambiotte (PNAS 2011) replace the Newman–Girvan expectation with `P_ij^Spa = N_i N_j f(d_ij)`. Here f is *measured* from data, as the weighted average of `A_ij/(N_i N_j)` at distance d, not fitted. This lets one "factor out the effect of space". GODSEED use: `d_ij` is the distance between home-range centroids within the window, `N_i` is node strength, and the null is used inside spatial modularity for community detection (§B3).
- **Pre-network (data-stream) permutation.** Farine 2017: "permutations of the raw observational (or 'pre-network') data consistently account for underlying structure in the generated social network, and thus can reduce both type I and type II error rates".
- **Movement-path randomization.** Spiegel, Leu, Sih & Bull 2016 randomize "path segments among different time stamps *within each* individual separately". This "retains their original spatial structure while decoupling synchronization among individuals". Windowed variants separate slow environmental change from social synchrony.
  - GODSEED implementation: a **circular time shift of each agent's whole track** (or day-length segments within windows) within its lifespan, then recompute co-location.
  - The shift preserves each agent's space use, speed and autocorrelation, and destroys only synchrony, which is the social signal.
  - **Measured caveat (§B2.4).** The wrap point fragments long residence periods. With independent agents, max-type pair statistics are anti-conservative unless the window is much longer than the residence time. Additive statistics were conservative in the same test.
  - Attribution note: Spiegel et al. contribute movement randomization. The pre-network vs node-label contrast is Farine 2017 and Farine & Carter 2022.
- **Identity swap among co-located agents.** Per tick and cell neighbourhood, permute ids among agents present. This preserves occupancy and density exactly and tests whether *specific* pairs recur more than the local crowd predicts. It is intended for "preferred partner" claims. **Measured caveat (§B2.4):** per-tick swaps destroy the persistence of neighbour pairs, so this null was anti-conservative for the strongest-partner statistic: 10/10 no-social worlds rejected. Swap whole within-patch residence bouts instead, and calibrate before use.
- **Node-label vs pre-network permutation.** Farine & Carter (MEE 2022):
  - Pre-network permutations control "nuisance effects like spatial, temporal or sampling biases, but only when the null hypothesis assumes random social structure".
  - Node-label permutations "can test null hypotheses that include nonrandom social structure, but only when nuisance effects do not shape the observed network".
  - Their "double permutation" first adjusts node/edge values with pre-network permutations, then runs a node permutation test.

  Hart, Weiss, Brent & Franks (Behav Ecol Sociobiol 2022) show node-label permutations "do not automatically account for the non-independences assumed to exist in network data" and reproduce parametric regression p-values. GODSEED nodal regressions (e.g., lineage → centrality) use double permutation, with the run as the replicate.
- **Reference-model taxonomy.** Hobson et al. (Biol Rev 2021) list "permutation, resampling, sampling from a distribution, and generative models". GODSEED owns the generative model: the simulator. The **strongest null is a simulated one**: the same world seed and terrain with random-policy agents, replayed movement, or the social channel ablated in a fork. Use it whenever compute allows. Run as a pre-registered fork contrast, this is an L3 design.
- **Density control.** Edge counts scale roughly with local density squared. Every comparison across windows or worlds reports density `2m/(n(n−1))` and uses density-preserving nulls. Raw edge counts are never compared across populations of different size.

### B2.3 Association vs affiliation

Proximity edges measure *association* (co-occurrence). *Affiliation*, a preference for specific partners, requires two things:
- the dyad recurs above a movement-preserving null, and
- it survives relocation, e.g. a `WorldIntervention` that moves the resource patch.

"Friendship", "alliance" and "group membership" are never inferred from proximity (brief §15).

### B2.4 Fixture and measured behaviour (SYNTHETIC)

Section `spatial`:
- **World.** 200 agents, 300 ticks, 60×60 grid, 4 resource patches. Each agent is pulled to a home patch (discrete Ornstein–Uhlenbeck step plus Gaussian noise) and migrates to a random patch with probability 0.01 per tick. There is **no social term**.
- **Variant.** Adds 50 planted leader–follower pairs: the follower copies the leader's position plus N(0, 0.5) jitter.
- **Edges.** Co-location (Chebyshev ≤ 1) on ≥ 3 ticks.
- **Statistics.** Leiden modularity Q (binary, and weighted by co-location counts), and S = mean over agents of the strongest-partner co-location count.
- **Nulls.** B = 100 per null.

Raw outputs: sections `spatial` (full-track shift and rewiring), `spatialw` (windowed shift, w = 30), `spatialb` (50-tick burn-in dropped), `spatials` (co-located identity swap). Each null uses B = 100, so "p=0.010" means the observed value exceeded all 100 replicates.

```
## 2. full-track circular time shift + degree-preserving rewiring
[no social preference] edges=12081 Q_obs=0.147 | rewire null Q mean=0.042 max=0.045 p=0.010 | time-shift null Q mean=0.135 sd=0.004 p=0.010
[no social preference] weighted Q_obs=0.098 | time-shift null weighted Q mean=0.086 sd=0.0011 p=0.010
[no social preference] strongest-partner S_obs=38.6 | time-shift null S mean=37.5 max=38.3 p=0.010
[planted 50 leader-follower pairs] edges=12218 Q_obs=0.155 | rewire null Q mean=0.040 max=0.044 p=0.010 | time-shift null Q mean=0.130 sd=0.005 p=0.010
[planted 50 leader-follower pairs] weighted Q_obs=0.093 | time-shift null weighted Q mean=0.080 sd=0.0011 p=0.010
[planted 50 leader-follower pairs] strongest-partner S_obs=166.3 | time-shift null S mean=39.0 max=45.3 p=0.010
## 2b. windowed shift (w=30)
[no social preference] window=30: Q_obs=0.147 null mean=0.145 sd=0.0025 p=0.168 | weighted Q_obs=0.098 null mean=0.093 p=0.010 | S_obs=38.6 null mean=37.6 max=38.3 p=0.010
[planted 50 leader-follower pairs] window=30: Q_obs=0.155 null mean=0.148 sd=0.0065 p=0.020 | weighted Q_obs=0.093 null mean=0.091 p=0.030 | S_obs=166.3 null mean=49.5 max=53.3 p=0.010
## 2c. after dropping a 50-tick burn-in
[no social preference] full-track shift: Q_obs=0.179 null mean=0.170 p=0.010 | weighted Q_obs=0.126 null mean=0.112 p=0.010 | S_obs=34.9 null mean=33.6 max=34.5 p=0.010
[no social preference] windowed shift w=30: Q_obs=0.179 null mean=0.182 p=0.822 | weighted Q_obs=0.126 null mean=0.120 p=0.010 | S_obs=34.9 null mean=33.9 max=34.7 p=0.010
[planted 50 leader-follower pairs] full-track shift: Q_obs=0.202 null mean=0.187 p=0.010 | weighted Q_obs=0.126 null mean=0.113 p=0.010 | S_obs=139.9 null mean=36.0 max=39.5 p=0.010
[planted 50 leader-follower pairs] windowed shift w=30: Q_obs=0.202 null mean=0.200 p=0.574 | weighted Q_obs=0.126 null mean=0.123 p=0.020 | S_obs=139.9 null mean=44.3 max=47.2 p=0.010
## 2d. co-located identity swap (agents permuted within the same patch, per tick)
[no social preference] S_obs=38.6 null mean=32.1 max=32.7 p=0.010
[planted 50 leader-follower pairs] S_obs=166.3 null mean=36.3 max=37.2 p=0.010
calibration, 10 independent no-social worlds, B=50: share p<0.05 = 1.00; p-values=[0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]
```

**Type-I calibration of the circular shift.** Run with `uv run --python 3.11 --with numpy python docs/analytics/probes/shift_calibration_probe.py` ([probes/shift_calibration_probe.py](probes/shift_calibration_probe.py)). The setup has no space and no social term: each of 200 agents follows an independent 4-patch membership chain with a 0.01 switch rate (mean residence 100 ticks), world seeds 100–119, and "co-location" means sharing a patch.

```
T=300 switch rate=0.01 (mean sojourn 100 ticks), 20 worlds: share p<0.05 strongest-partner S=1.00, total co-location=0.00
T=3000 switch rate=0.01 (mean sojourn 100 ticks), 20 worlds: share p<0.05 strongest-partner S=0.20, total co-location=0.00
```

(B = 100 at T = 300; B = 40 at T = 3000.)

**Reading.** This is a negative result about our own nulls, and it changes the method.
1. **Degree-preserving rewiring is not a spatial null.** It declares community structure in the no-social world (Q 0.147 vs null max 0.045), the expected spatial false positive.
2. **Movement-preserving nulls also fail for max-type statistics.** The full-track circular shift, the windowed shift and the per-tick co-located identity swap all flag the *no-social* world on the strongest-partner statistic S, and the shift also flags it on weighted Q.
   - **Cause 1: residence fragmentation.** The circular shift inserts a wrap discontinuity into every agent's residence sequence, which fragments shared residence periods. The calibration run confirms this: with independent agents, the S test rejects in 100% of worlds when residence time is T/3, and still 20% at T/30.
   - **Cause 2: lost persistence.** The per-tick identity swap destroys the persistence of within-patch neighbour pairs, which comes from the positions' own autocorrelation.
   - **Total co-location is conservative.** The additive statistic (total co-location) rejected in 0/20 worlds at both T, i.e. at or below nominal.
3. **Effect sizes still separate planted structure from artefact.** S_obs/S_null is 1.03 (full shift), 1.03 (windowed, burn-in) and 1.20 (identity swap) without social structure. With the planted pairs it is 4.3, 3.2 and 4.6.
4. **Binary Q** under the windowed shift behaves correctly in both cases: p = 0.168 / 0.822 with no social preference, and no signal from pairs it was never designed to detect.

**Method changes adopted for GODSEED.**
- **(a) Calibration gate.** Every (statistic, null) pair must pass a SYNTHETIC no-social calibration matched to the world's residence time and autocorrelation: share of p < 0.05 ≤ 0.05 plus Monte-Carlo error over ≥ 20 fixture worlds. This is a CI test in `tests/emergence/`, and pairs that fail are disabled in the UI.
- **(b) Statistic choice.** Prefer additive dyadic statistics (total or mean SRI excess) under the shift null. Use max-type or "preferred partner" statistics only with a calibrated null.
- **(c) Window length.** Observation windows ≥ 30× the median residence time when shift nulls are used. 30× is a projection from the T/30 result, which was still inflated at 20%, so it is a floor to re-check, not a guarantee.
- **(d) Display threshold.** Pair-level claims need both a calibrated p and S_obs/S_null ≥ 1.5. The 1.5 is a GODSEED threshold chosen from these fixtures, not from literature.
- **(e) Generative null as the reference.** Fork the world with agents' social perception masked (`nearby_agents` and `received_signals` zeroed) and compare pair structure across n forks. This is calibrated by construction, because the arms differ only in the intervention. It estimates a different quantity: the effect of social perception, including any behavioural change the masking causes. That makes it an L3 design.

The full `spatial` section took 1061.8 s on 2 vCPU (rerun: 1092.3 s; see the wall-clock caveat in §A6), dominated by 100 NetworkX `double_edge_swap` rewirings of a 12k-edge graph plus 100 dense co-location recomputations. `spatialw` took 97.9 s and `spatials` 275.3 s.
- At 1k–10k agents, use a cell hash or a Polars `(tick, cell)` join, igraph `rewire` instead of NetworkX swaps [unverified: igraph rewire semantics vs Fosdick's graph spaces], B ≤ 200 and sequential early stopping.
- Projected, not measured: the dense method is infeasible at 10k agents (2500× the pairs of N = 200).

**Evidence level.**
- Beating a movement-preserving null in one world is L2 ("pattern in this world").
- Across n runs with Holm, the result is still L2 ("pattern across n worlds").
- L3 requires an intervention: resource relocation, or the simulated social-channel-ablated null as a pre-registered fork contrast.

**UI wording.**
- L2, only with a null that passed the §B0 calibration gate: "#12 and #13 co-occur 3.1× more than their own movement predicts (calibrated time-shift null, B=200, p ≤ 0.005)".
- Not allowed: "#12 and #13 are friends".
- Proximity communities that fail the spatial null are captioned "Spatial cluster (explained by movement/resources)".

URLs opened: https://arxiv.org/abs/cond-mat/0205380 (Maslov & Sneppen); https://arxiv.org/abs/1608.00607 (Fosdick et al.); https://arxiv.org/abs/1012.3409 and https://arxiv.org/pdf/1012.3409 (Expert et al., eqs. 1, 5–6); https://doi.org/10.1111/2041-210X.12772 (Farine 2017); https://doi.org/10.1111/2041-210X.12553 (Spiegel et al. 2016); https://doi.org/10.1111/2041-210X.13741 (Farine & Carter 2022); https://pmc.ncbi.nlm.nih.gov/articles/PMC9617964/ (Hart et al. 2022); https://arxiv.org/abs/2012.04720 and https://doi.org/10.1111/brv.12775 (Hobson et al., Biol Rev 96(6):2716–2734); https://doi.org/10.1111/1365-2656.12418 (Farine & Whitehead 2015).

---

## B3. Community detection and persistence

**Definition.** Modularity, as in Newman 2006 (PNAS):

`Q = (1/2m) Σ_ij [A_ij − γ k_i k_j / 2m] δ(g_i, g_j)`

γ is the resolution. Spatial modularity replaces `k_i k_j/2m` with `P^Spa_ij` (§B2.2).

**Estimators.**
- **Louvain** (Blondel et al. 2008): greedy local moving plus aggregation, demonstrated on "a Belgian mobile phone network of 2.6 million customers".
- **Leiden** (Traag, Waltman & van Eck, Sci Rep 2019).
  - It fixes a Louvain defect: "up to 25% of the communities are badly connected and up to 16% are disconnected".
  - The authors "prove that the Leiden algorithm yields communities that are guaranteed to be connected" (γ-connectivity after every iteration).
  - Iterated, Leiden converges to a partition in which "all subsets of all communities are locally optimally assigned".
- **GODSEED default: Leiden.** A disconnected "community" outlined on the map would be a visible error.

**Resolution limit.** Fortunato & Barthélemy (2007): modules whose internal links number on the order of `√(2L)` or fewer may be merged by modularity optimization. Measured (section `reslim`), ring of 30 K5 cliques joined by single edges:

```
gamma=1.0: nx louvain communities=17, leidenalg communities=17 (true cliques=30)
gamma=2.0: nx louvain communities=30, leidenalg communities=30 (true cliques=30)
Q(30 cliques)=0.8758  Q(15 merged pairs)=0.8879
```

The merged partition scores *higher* Q than the true one. Policy:
- report a γ sweep;
- optionally use CPM, which Traag et al. treat as free of the resolution limit;
- show small groups only if stable across γ.

**Significance against nulls.** Guimerà, Sales-Pardo & Amaral (PRE 2004) show "random graphs and scale-free networks have modularity" from fluctuations. Significance therefore requires a null. Measured (section `er`, Leiden on Erdős–Rényi G(n,m), 5 seeds):

```
n=1000 <k>=4: Q mean=0.540 (min 0.537, max 0.546), communities mean=37
n=1000 <k>=10: Q mean=0.301 (min 0.299, max 0.308), communities mean=12
n=10000 <k>=10: Q mean=0.300 (min 0.297, max 0.302), communities mean=16
```

Q = 0.5 in a sparse GODSEED graph is not evidence of anything.
- Report `Q_obs − Q_null`, with Q maximized on every null replicate by the same algorithm and γ.
- Null by layer: rewiring for transfer graphs; gravity or time-shift for proximity-dependent graphs.
- Optional per-community test: compare internal weight to the same community's internal weight under the null.

**Stochastic block models (optional).** Peixoto's hierarchical SBM addresses methods "oblivious to the statistical evidence supporting the discovered patterns" and the resolution limit, via MDL model selection. Its reference implementation is graph-tool (conda-only, §B8), so it is an offline research option, not a dashboard default.

**Temporal tracking.** Greene, Doyle & Cunningham (ASONAM 2010) match each step community `C_t^a` to dynamic-community "fronts" `F_i` by Jaccard `|C ∩ F| / |C ∪ F|`.
- A match is accepted when the similarity "exceeds a matching threshold θ". Many-to-many matching yields continuation, merge, split, birth and death.
- "If no suitable match is found … above the threshold θ, a new dynamic community is created".
- GODSEED settings:
  - Default θ = 0.3, a GODSEED choice not taken from the paper, with sensitivity at 0.2 and 0.5.
  - Fixed seeds per window.
  - Persistence = median lifetime in windows, compared with tracking run on null-replicate partitions. Chance Jaccard matches are common for large communities.

**Multilayer / temporal modularity.** Mucha et al. (Science 2010):

`Q_multislice = (1/2μ) Σ_ijsr [(A_ijs − γ_s k_is k_js/2m_s) δ_sr + δ_ij C_jsr] δ(g_is, g_jr)`

The inter-slice coupling `C_jsr = ω` ties node j to itself across slices. Sweep ω like γ and report stability. This is an alternative to Jaccard tracking when window graphs are small and noisy.

**Accuracy and speed.** Measured (section `speed`): planted-partition SBM with mean degree ≈ 15, single runs on 2 vCPU, so indicative only.

```
n=1000 m=7507 blocks=10
  networkx.louvain   time=0.081s communities=10 Q=0.572 NMI=1.000
  igraph.multilevel  time=0.005s communities=10 Q=0.572 NMI=1.000
  igraph.leiden      time=0.006s communities=10 Q=0.572 NMI=1.000
  leidenalg          time=0.075s communities=10 Q=0.572 NMI=1.000
n=10000 m=74125 blocks=100
  networkx.louvain   time=1.395s communities=96 Q=0.656 NMI=0.993
  igraph.multilevel  time=0.065s communities=97 Q=0.656 NMI=0.994
  igraph.leiden      time=0.059s communities=98 Q=0.656 NMI=0.996
  leidenalg          time=1.125s communities=98 Q=0.656 NMI=0.996
```

One igraph Leiden pass at 10k nodes takes about 0.06 s, so B = 200 null replicates fit in about 12 s plus rewiring cost. With NetworkX Louvain the same 200 replicates take about 280 s (extrapolated from the single timing).

**NetworkX pitfalls (measured).**
- **3.6.1 (Python 3.11).** On Python 3.11, uv resolves NetworkX 3.6.1. PyPI lists 3.7 as `requires_python >=3.12, !=3.14.1`. In 3.6.1, `nx.community.leiden_communities` raises `NotImplementedError: 'leiden_communities' is not implemented by 'networkx' backend`; it is a backend dispatch stub.
- **3.7 (Python 3.12).** The function runs with signature `(G, *, weight='weight', resolution=1.0, max_level=None, seed=None, metric='cpm', theta=0.01)`. **The default metric is CPM.** On the karate-club graph, `weight=None` with defaults returned 34 singletons (Q = −0.050), while Louvain gave Q = 0.444.
- **Rule.** Pass `metric="modularity"` explicitly, or use igraph.

**Test fixtures (SYNTHETIC).**
- (a) Planted SBM: NMI ≥ 0.95 and `Q_obs − Q_null(rewire)` > 5 null-sd.
- (b) ER with matched n, m: declared non-significant (p > 0.05) in ≥ 95% of 100 seeds.
- (c) Ring of cliques: recovers 30 at γ = 2.
- (d) §B2.4 world: binary-Q proximity communities are non-significant under the windowed time-shift null. Measured p = 0.168, and 0.822 after burn-in. The gravity-null variant is not yet implemented.
- (e) Tracking: a planted split at window 5 is reported as a split. Shuffled-membership windows give no persistence beyond the null lifetime distribution.

**Evidence level.**
- A partition is a description.
- L2 requires Q above the appropriate null; persistence beyond null-replicate persistence is L2.
- "Group", "band" and "tribe" are L4 words.

**UI wording.**
- L2: "Community C7 (34 agents): internal transfer density 4.2× rewired null; persisted 11 windows (null median 2)".
- When the null is not beaten: "Partition shown for navigation only; not distinguishable from random (Q 0.31 vs null 0.30 ± 0.01)".

URLs opened: https://arxiv.org/abs/physics/0602124 (Newman 2006); https://arxiv.org/abs/0803.0476 (Blondel et al.); https://arxiv.org/abs/1810.08473 and https://arxiv.org/pdf/1810.08473 (Traag et al., incl. guarantees table); https://arxiv.org/abs/physics/0607100 (Fortunato & Barthélemy); https://arxiv.org/abs/cond-mat/0403660 (Guimerà et al.); https://arxiv.org/abs/1310.4377 (Peixoto); https://arxiv.org/abs/1108.1780 (Holme & Saramäki); http://derekgreene.com/papers/greene10tracking.pdf (Greene et al., eq. 1); https://arxiv.org/abs/0911.1824, https://arxiv.org/html/0911.1824v3 and https://arxiv.org/pdf/0911.1824 (Mucha et al., eq. 9); https://arxiv.org/abs/0805.4770 (LFR benchmark, recommended for heterogeneous-degree fixtures); https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.leiden.leiden_communities.html; https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html. [unverified: leidenalg multiplex/temporal API docs not opened; check before implementing §B3 multilayer.]

---

## B4. Reciprocity, centrality, assortativity

**Reciprocity.** Classical `r = L↔/L`. Garlaschelli & Loffredo (PRL 2004) propose

`ρ = (r − ā)/(1 − ā)`, with `ā = L/(N(N−1))`.

"The neutral or areciprocal case corresponds to ρ = 0". ρ > 0 means more mutual links than random, ρ < 0 fewer, and the measure removes r's density dependence. Measured (section `recip`, n = 500, m ≈ 2500, null = 50 directed edge swaps):

```
directed G(n,m): r=0.0096 rho=-0.0004 nx.overall_reciprocity=0.0096 | directed-swap null r mean=0.0099 max=0.0144
planted 40% reciprocation: r=0.5664 rho=0.5620 nx.overall_reciprocity=0.5664 | directed-swap null r mean=0.0174 max=0.0232
```

**Reciprocal exchange vs unilateral transfer.** Static ρ counts j→i at any time; exchange needs ordering.
- **Statistic.** `R(τ) = P(j gives to i within τ ticks | i gave to j at t)`.
- **Per-run null 1.** Circularly shift each directed edge's event train in time.
- **Per-run null 2.** Permute recipients among agents within give range at that tick. This spatial control matters: giving is range-limited, so neighbours are mutually available.
- **Item check.** Report the item-type cross-tab. Same-type back-and-forth within τ is indistinguishable from mutual dumping.
- **"Exchange"** requires R(τ) above both nulls *and* an item asymmetry or recurrent pairing. "Trade" is reserved for §B5.

**Assortativity.**
- **Formulas.** Newman 2002 defines degree assortativity as the Pearson correlation of degrees at the two ends of an edge. Newman 2003 generalizes it to categories: `r = (Σ_i e_ii − Σ_i a_i b_i)/(1 − Σ_i a_i b_i)`.
- **Implementation.** `nx.attribute_assortativity_coefficient` for lineage or community labels; `nx.degree_assortativity_coefficient` for degree.
- **Confound.** Lineage assortativity on proximity is confounded by natal philopatry: offspring spawn next to parents.
- **Null.** Lineage permutation *within birth stratum*. Permute lineage labels among agents born in the same region × tick window, so kin proximity stays in the null and lineage-specific preference does not.

**Centrality ≠ leadership.** Degree, strength, betweenness and eigenvector centrality are positions in an aggregate graph. A central agent may simply live by the water. The brief forbids "leader" without causal influence. The ladder:
- (i) **L2 directional temporal coupling.** Nagy et al. (Nature 2010) derive pigeon flock hierarchy "from data concerning leading roles in pairwise interactions, defined on the basis of characteristic delay times between birds' directional choices". GODSEED analogue: the lagged correlation of headings or target choices, tested against the circular time-shift null.
- (ii) **L3 intervention.** Remove or freeze the candidate in forks from a checkpoint. This is a world-state change, so player and analyst control stays environment-only. Measure the follower-response deficit against forks removing a degree-matched random agent, with n forks and run-level stats.
- (iii) **Counterfactual influence** (Jaques et al. 2019: "causal influence is assessed using counterfactual reasoning"). Needs policy access from Engineer 2, so it is a later validated-tool item.

**Test fixtures (SYNTHETIC).**
- (a) ρ = 0 ± 0.01 on directed G(n,m); ρ > 0.5 with planted reciprocation (both measured above).
- (b) A planted return "within 5 ticks with p = 0.5" is detected. Two neighbours alternately dumping without partner preference fail the range-restricted recipient null.
- (c) Planted lineage preference is detected; philopatry-only passes the stratified null.
- (d) A hub agent fixed at a resource (high degree, no influence) shows no lagged leadership.

**Evidence levels.**
- ρ and assortativity are descriptives that become L2 against nulls.
- Leadership is L3 only via removal forks. Otherwise the most allowed is "temporally leading (L2)".

**UI wording.**
- L2: "Transfers here are reciprocated within 20 ticks 2.4× more than the time-shifted null".
- L2: "#88 turns before neighbours more than chance (lag 3)".
- L3: "Removing #88 reduced cohesion by X (forks n=10, Holm p=…)".
- Never: "#88 leads the tribe".

URLs opened: https://arxiv.org/abs/cond-mat/0404521 and https://arxiv.org/pdf/cond-mat/0404521 (Garlaschelli & Loffredo); https://arxiv.org/abs/cond-mat/0205405 (Newman 2002); https://arxiv.org/abs/cond-mat/0209450 (Newman 2003); https://arxiv.org/abs/1010.5394 (Nagy et al.); https://arxiv.org/abs/1810.08647 (Jaques et al.). [unverified: equation number of Newman 2003's categorical r. I opened the paper page, but the formula is quoted from standard usage, not re-read in the full text. The exact ā normalization in Garlaschelli & Loffredo was read from the PDF text extraction, where equation glyphs were partly lost.]

---

## B5. Economics and specialization

**Division of labour.** Gorelick, Bertram, Killeen & Fewell (Am Nat 2004) "divide Shannon's mutual entropy by marginal entropy to quantify division of labor, rendering it robust over changes in number of individuals or tasks". With `p(i,t)` = the share of all acts performed by individual i on task t:

`DOL_{indiv→tasks} = I(X;T)/H(T)`.

Gorelick & Bertram 2007 describe the 2004 normalization as dividing "mutual entropy by the marginal entropy of the individuals", i.e. `I/H(X)`. GODSEED reports both, labelled. [unverified: which normalization the 2004 paper treats as primary. Full text paywalled; read the PubMed abstract and the 2007 review.]

Duarte, Weissing, Pen & Keller (Annu Rev Ecol Evol Syst 2011) review the factors behind task choice and the self-organization vs evolution models. The lesson for GODSEED: task choice responds to local stimuli as well as individual traits, so specialization must be conditioned on local availability.

**Tasks** are observable action × object categories from contract events: CONSUME by resource type, PICKUP/DROP by item type, GIVE, MANIPULATE by object type, ATTACK. They are never inferred "roles".

**Bias.** The plug-in MI estimate is positive under independence. In the random fixture below, DOL = 0.024 where the truth is 0. Always report `DOL_obs − mean(DOL_null)`.

**Geographic coincidence vs specialization.** If zone A has only berries and zone B only water, residents "specialize" without any disposition. Three controls:
1. **Location-matched null.** Permute task labels among acts in the same stratum (zone or cell × time window). This preserves local task availability and destroys individual identity.
2. **Regression.** Multinomial logit of task on local resource availability (from `WorldSnapshot.resources`) plus an agent random effect. Specialization is the agent-effect variance.
3. **L3 intervention.** Relocate resources with `WorldIntervention`. Do individuals keep their task (disposition) or switch with location (coincidence)?

Measured (section `dol`, 80 agents × 40 acts, 4 tasks, 4 zones, B = 500):

```
random generalists: DOL=0.024 | global-perm null mean=0.027 p=0.890 | zone-matched null mean=0.028 p=0.932
planted specialists (p=0.7): DOL=0.453 | global-perm null mean=0.027 p=0.002 | zone-matched null mean=0.056 p=0.002
geography only: DOL=0.588 | global-perm null mean=0.027 p=0.002 | zone-matched null mean=0.588 p=0.435
geography + planted within-zone preference: DOL=0.643 | global-perm null mean=0.027 p=0.002 | zone-matched null mean=0.513 p=0.002
```

The geography-only world has the second-highest raw DOL. It is entirely explained by location, yet a global permutation calls it significant.

**Inequality.** Gini on a non-negative quantity (inventory, energy, transfers received):

`G = Σ_i (2i − n − 1) x_(i) / (n Σx)` over sorted x.

Deltas (2003): "The Gini coefficient is a downward-biased measure of inequality in small populations"; "A small-sample adjustment results in a reduced bias, which can no longer be signed". Use `G·n/(n−1)`. [unverified: that Deltas' adjustment is exactly n/(n−1). Full text paywalled (MIT Press/JSTOR); abstract read on RePEc.] Measured (section `gini`, lognormal σ = 1, true G = 2Φ(1/√2) − 1 = 0.5205):

```
n=5: mean plug-in G=0.3846  mean n/(n-1)-corrected=0.4808
n=10: mean plug-in G=0.4470  mean n/(n-1)-corrected=0.4967
n=30: mean plug-in G=0.4931  mean n/(n-1)-corrected=0.5101
n=100: mean plug-in G=0.5114  mean n/(n-1)-corrected=0.5166
n=1000: mean plug-in G=0.5196  mean n/(n-1)-corrected=0.5202
one n=30 sample: corrected G=0.5184, 95% percentile bootstrap CI=(0.3713, 0.5987)
```

Early worlds and single communities are small, so always show the corrected Gini with a bootstrap CI; the n = 30 CI is about 0.23 wide.
- Gini alone is descriptive.
- Gini against a simulated random-forager null in the same terrain is L2.
- It never implies "class" or "hierarchy".

**Activity diversity.** Shannon `H = −Σ p_t ln p_t` and Simpson `1 − Σ p_t²` over task frequencies, per agent and per population. Compare at equal act counts (rarefaction) or with a bias correction. [unverified: Miller–Madow primary source not opened.]

**Trade routes vs repeated movement.** A route is recurrent transfer flux: an item picked up in region A is given in region B. Movement alone creates recurrence.
- **Null.** Keep every trajectory and randomize *which* ticks carry the agent's transfers (movement-preserving randomized transfers), or swap partners among in-range agents.
- **L2 threshold.** A→B flux above that null.
- **Prior work.** Johanson et al. (2022, DeepMind) report MARL agents where "some agents then discover a niche of transporting goods between regions with different prevailing prices". The phenomenon can emerge, but their environment provides explicit bartering actions. GODSEED must not.
- **Prices.** A GODSEED "price" exists only if exchange is reciprocal (§B4) with a measurable exchange ratio.

**Currency-like use.** All of the following are required:
1. An object type is repeatedly transferred and not consumed by recipients within τ.
2. It passes along ≥ k distinct dyads (chains i→j→k).
3. Receipt is followed by the recipient obtaining a *different* item from a third party more than the time-shifted null predicts.
4. Its exchange ratio against goods is more stable (lower across-window CV) than for other non-consumed objects under the same null.

Even with all four, the label is "currency-like object (pattern)", L2. "Money" is L4. L3 requires an inject/remove intervention across forks that changes exchange volume. Hoarding satisfies criterion 1 and part of 2, hence the conservatism.

**Implementation.** Polars group-bys. MI from `np.add.at` contingency tables, O(acts). The DOL section (4 scenarios × 500 × 2 nulls) ran in 1.0 s. At 10k agents × 10⁶ acts, the cost is B × O(acts) shuffles: projected minutes with numpy, acceptable offline.

**Test fixtures (SYNTHETIC).**
- The four DOL scenarios, with their asserted significance pattern.
- Gini: corrected mean within 0.05 of truth for n ≥ 10.
- Routes: shuttling agents with random-tick transfers fail; planted A-pickup → B-give passes.
- Currency: a hoarded non-consumed object fails criteria 3–4.

**Evidence levels and UI.**
- L1: "Observed: 340 transfers of item type 3".
- L2: "Specializes beyond location (DOL 0.64 vs zone-matched null 0.51, p ≤ 0.002)".
- L2 negative: "Geographic coincidence: task choice explained by local resources".
- L3: "Specialization persisted after resource relocation (forks n=10, Holm p=…)".
- L4: "Interpretation: 'trade route' / 'money'".

URLs opened: https://pubmed.ncbi.nlm.nih.gov/15540157/ (Gorelick et al. 2004 abstract; full text at https://www.journals.uchicago.edu/doi/abs/10.1086/424968 paywalled); https://suebertram.ca/wp-content/uploads/2016/02/gorelick-and-bertram-2007.pdf; https://doi.org/10.1146/annurev-ecolsys-102710-145017 (Duarte et al., abstract); https://ideas.repec.org/a/tpr/restat/v85y2003i1p226-234.html (Deltas, abstract); https://arxiv.org/abs/2205.06760 (Johanson et al.).

---

## B6. Technology detection

**What counts.** Brief §17: "Multi-component != technology: require measured functional advantage". An artifact is a connected assembly graph of parts, from the assembly event of gap 2. A technology claim needs all three of:
- **recurrence**: the same canonical structure, built repeatedly, by several agents, or in several worlds;
- **construction history**: an assembly path;
- **function**: a performance advantage under ablation.

**Canonical identity.**
- **Weisfeiler–Lehman hash.** `nx.weisfeiler_lehman_graph_hash`, after Shervashidze et al. (JMLR 2011), linear in edges.
  - The NetworkX docs promise "identical for isomorphic graphs" and "strong guarantees that non-isomorphic graphs will get different hashes". That is not a guarantee: 1-WL cannot separate graphs with equal colour refinement.
  - The docs also warn that hashes for unattributed or directed graphs **changed in v3.5**, so stored hashes are version-bound.
  - Measured (section `wl`):

```
C6 vs 2xC3: WL equal=True isomorphic=False nauty-certificate equal=False
C8 vs 2xC4 (same degree seq): WL equal=True isomorphic=False nauty-certificate equal=False
with uniform node labels: WL equal= True
```

- **Exact canonical labelling.** nauty/Traces (McKay & Piperno 2014) implement the "refinement-individualization paradigm" and are compared against saucy, Bliss and conauto. The certificate is equal iff the graphs are isomorphic. pynauty exposes `certificate()`. uv built pynauty 2.8.8.1 **from source** on Python 3.11 here, so CI needs a C toolchain. It is GPL-3.
- **GODSEED design.**
  - The WL hash with part-type node labels and joint-type edge labels is the bucket key.
  - Within a bucket, confirm with exact isomorphism: `nx.is_isomorphic` with node/edge matchers for small assemblies, or pynauty as an optional extra.
  - Store the canonical form together with `networkx.__version__`.

**Assembly theory.**
- **Definitions.** Sharma, Czégel, Lachmann, Kempes, Walker & Cronin (Nature 2023) define:
  - the assembly index `a_i`: the number of steps on a minimal recursive joining path from elementary blocks, with reuse;
  - ensemble assembly `A = Σ_{i=1}^{N} e^{a_i}(n_i − 1)/N_T`, where `n_i` is copy number, N the number of unique objects and `N_T` the total number of objects.

  Marshall et al. (Nat Commun 2021) applied the molecular assembly index as a biosignature measured by mass spectrometry.
- **Criticism.** Uthamacumaran, Abrahão, Kiani & Zenil (npj Syst Biol Appl 2024, DOI 10.1038/s41540-024-00403-y) argue the pathway method is "a suboptimal restricted version of Huffman's encoding" and can be misled by simple modular instructions. Jaeger (J Mol Evol 2024): AT "has merit but is not nearly as novel or revolutionary as claimed" and "does not provide any new explanation of biological evolution or natural selection".
- **GODSEED use.**
  - `a_i` and copy number are *descriptive complexity + recurrence* statistics, not a selection detector.
  - The null is a random-assembly shadow model: same part supply, same assembly event rate, random part choice. This matches the neutral shadow already named for Exp 7.
  - "Recurrent beyond chance" (L2) means copy number above that null.
  - Exact `a_i` requires a shortest-path search over sub-assemblies. Restrict it to small assemblies (≤ about 12 parts, an engineering assumption, unmeasured). Otherwise report the observed construction-sequence length as an upper bound.

**Duplicates, sequences, recurrence.**
- **Per canonical id**: copy number per world and window, first-appearance tick, builder ids and builder lineages.
- **Construction-sequence analysis.** Order assembly events per product, then compare sequences across builders by edit distance against a builder-permutation null. A shared *sequence*, not just a shared product, feeds the §B7 transmission tests.
- **Cross-world recurrence.** The same canonical id in independent seeds indicates convergence or an environmental affordance, not transmission.

**Function (required for "technology").** Implementation plan Exp 4: "functional benefit (performance drop under object-interaction ablation), recurrence across seeds, generalization to held-out layouts". L3 protocol:
1. Fork worlds at checkpoint t.
2. Arm A: the artifact type is functional. Arm B: the interaction is ablated, or the artifact made inert or removed. This is an environment-level change.
3. Compare survival or energy per run: n ≥ 10 forks, Welch + MWU, Holm across the artifacts tested.

"Holders live longer" is L2 at best and confounded by agent quality.

**Test fixtures (SYNTHETIC).**
- (a) The WL collision pairs above: the exact check must split the bucket.
- (b) A planted 6-part tree built 50× beats the random-assembly null. Random assembly at the same rate yields no id with excess copies after correction.
- (c) Relabelled isomorphic assemblies get the same id.
- (d) A mock functional artifact (+energy) is detected by the ablation contrast; an inert artifact with equal recurrence is not.

**Evidence levels and UI.**
- L1: "Observed: object #9921 built from 5 parts by #301".
- L2: "Structure S-17 built 48× by 19 agents (random-assembly null max 3)".
- L3: "S-17 confers +23% survival; removal ablation, forks n=12, Holm p=…".
- L4: "Looks like a tool". It must be visually distinct from "functionally validated" (brief: "Distinguish visually recognizable from functionally validated artifacts").

URLs opened: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.graph_hashing.weisfeiler_lehman_graph_hash.html; https://www.jmlr.org/papers/v12/shervashidze11a.html; https://arxiv.org/abs/1301.1493; https://pypi.org/project/pynauty/; https://doi.org/10.1038/s41586-023-06600-9 and https://www.nature.com/articles/s41586-023-06600-9.pdf (Sharma et al., eq. 1); https://doi.org/10.1038/s41467-021-23258-x and https://www.nature.com/articles/s41467-021-23258-x (Marshall et al.); https://arxiv.org/abs/2210.00901 (Uthamacumaran et al.); https://doi.org/10.1007/s00239-024-10163-2 (Jaeger). [unverified: bliss license and packaging not checked.]

---

## B7. Cultural transmission

**Diffusion curves are not diagnostic.**
- Reader (2004): "The use of accelerating curves as a diagnostic is challenging because (1) alternative theoretical models make similar predictions, (2) clear supporting empirical data are lacking, and (3) practical considerations frequently make accurate construction of the diffusion curve difficult."
- Hoppitt, Kandler, Kendal & Laland (2010): "sigmoidal patterns can be generated by entirely asocial processes, and cannot be reliably interpreted as indicators of social learning". They add that task structure "can similarly confound interpretation of network-based diffusion analyses".

Measured (section `curve`), new acquirers per unit time, purely asocial:

```
3-step task (Erlang-3 latency): [82, 244, 259, 179, 125, 53, 28, 19, 8, 0]
1-step task (exponential):      [607, 270, 75, 34, 6, 4, 3, 0, 0, 0]
```

The 3-step task produces an S-shaped cumulative curve without any social learning. The UI never captions an S-curve as cultural spread.

**NBDA.**
- **Origin.** Franz & Nunn (2009) introduced NBDA. It "takes into account that social network structure directs social learning opportunities" and fits social vs asocial models by maximum likelihood with AIC model selection.
- **Framework.** Hoppitt, Boogert & Laland (J Theor Biol 2010) developed the general framework. [unverified: abstract not rendered; only metadata opened.]
- **Review.** Hasenjager, Leadbeater & Hoppitt (J Anim Ecol 2021, 90(1):8–26) define OADA as the "NBDA variant that takes as data the order in which individuals acquired a target behaviour". They cover dynamic and multi-network NBDA and the R `nbda` package.
- **R package.** The R package NBDA (GPL-3) "Fits both order of acquisition diffusion analysis (OADA) and time of acquisition diffusion analysis (TADA)".

**Model (additive OADA).** Naive agent i acquires at rate

`λ_i(t) = λ_0(t) · exp(β·ILV_i) · (s · Σ_j a_ij z_j(t) + 1)`

- `z_j = 1` if j is informed; `a_ij` is the network weight.
- The order likelihood is `Π_events λ_i / Σ_{naive k} λ_k`. The unknown baseline λ_0 cancels: this is OADA's robustness.
- TADA also models times, and gains power when λ_0 is parametric.
- Test s = 0 by LRT against a 50:50 χ²₀/χ²₁ mixture (s ≥ 0 is a boundary), or by AIC as Franz & Nunn do.

**Network choice.** The network must not be built from the behaviour under test. Use pre-diffusion proximity/association (§B1) or the communication layer. Fit several networks and report which carries the signal.

**Option-bias.** Kendal et al. (PLoS ONE 2009): "when ecological and genetic differences are accounted for, social learning will generate greater homogeneity in behaviour between animals than expected in its absence". Observed homogeneity is compared to a randomization distribution. GODSEED use, for two-option designs: within-community option homogeneity against a null that permutes option labels across communities *within habitat type × lineage stratum*.

**GODSEED-specific confounds and required covariates.**
1. **Shared weights / policy family.** Agents sharing parameters or a checkpoint "acquire" together via the gradient, not via observation. `policy_family` is a mandatory ILV/stratum. Transmission claims among weight-sharing agents are inadmissible at L3.
2. **Weight / genetic inheritance.** Offspring that inherit parent weights reproduce parent behaviour. That is vertical inheritance, not culture. Add `lineage` and `parent_informed` ILVs, and require the effect on *lineage-independent* edges (j not an ancestor of i). The implementation plan keeps "weight inheritance … separate from culture".
3. **Common environment.** Agents near the resource learn first and are also near each other. Measured (section `nbda`, 60 agents, proximity network `a_ij = exp(−d/1.5)`, 3 independent diffusions per scenario):

```
[asocial, uniform baseline] no ILV: s_hat=0.10 LRT=0.02 p=0.443 | with distance-to-resource ILV: s_hat=0.00 LRT=0.00 p=0.5
[social s=10] no ILV: s_hat=10.76 LRT=18.80 p=7.26e-06 | with distance-to-resource ILV: s_hat=9.59 LRT=16.41 p=2.55e-05
[asocial, spatially graded baseline (near resource learns first)] no ILV: s_hat=4072.61 LRT=147.95 p=2.43e-34 | with distance-to-resource ILV: s_hat=0.00 LRT=0.00 p=0.5
```

Without the environmental ILV, purely asocial, spatially graded acquisition looks like overwhelming transmission. With it, the artefact vanishes and true transmission (s = 10) is still recovered. **Resource-exposure, lineage and policy-family ILVs are mandatory in GODSEED NBDA.**
4. **Task structure.** For multi-step tasks, acquisition = first *complete* performance, with prior sub-step experience as an ILV (Hoppitt et al. 2010).

**Experimental designs (L3).** These align with Exp 5 (implementation plan §4, Phase 7.3; literature review Part E).
- **Seeded demonstrators, two options.**
  - *Whiten, Horner & de Waal (Nature 2005).* They "trained a high-ranking female from each of two groups … to adopt one of two different tool-use techniques". "All but two of 32 chimpanzees mastered the new technique under the influence of their local expert, whereas none did so in a third population lacking an expert".
  - *Aplin et al. (Nature 2015).* They seeded "two trained birds in each sub-population". Spread ran "through social network ties, to reach an average of 75% of individuals", and the traditions were "stable over two generations, despite a high population turnover".
  - *GODSEED analogue.* Experts are *learned* agents trained on option A or B, not scripted. Naive agents are **independently randomly initialized**: no shared parameters, no inherited weights, zeroed recurrent state. Controls are a no-expert world and density-matched non-expert co-players.
- **Expert dropout / removal.** Bhoopchand et al. (Nat Commun 2023, 14:7536) drop experts in and out probabilistically so agents "learn to observe what a useful demonstrator is doing and then remember and reproduce it when the demonstrator is absent". The literature review adopts their CT metric per world: `CT = ½(A_full − A_solo)/E + ½(A_half − A_solo)/E`. Their experts were "hard-coded bots". GODSEED allows these only as labelled baselines.
- **Retention over generations.** Replacement chains of ≥ 3 generations. Each cohort learns only from the previous one, experts are removed, and option fidelity is measured per world.
- **Cumulative culture is a further step.** Mesoudi & Thornton (2018) core criteria: "(i) a change in behaviour …, (ii) the transfer via social learning …, where (iii) the learned behaviour causes an improvement in performance …, with (iv) the previous three steps repeated in a manner that generates sequential improvement over time". Transmission alone meets only (ii).

**Cultural vs genetic separation (rule).** Spread counts as cultural evidence only if, among independently initialized learners, both hold:
- (a) acquisition follows non-kin network edges beyond the environmental, lineage and policy ILVs (NBDA; L2), and
- (b) a seeded-demonstrator or removal experiment beats the no-expert control at p < 0.01 across worlds (Phase 7.3 threshold, Holm-corrected; L3).

Weight-inherited spread is reported separately as "vertical (weight) inheritance".

**Implementation.** OADA in scipy (Nelder–Mead on log s, β). The section, 6 fits × 3 diffusions × 60 agents, took 1.0 s. The likelihood is O(events × N), vectorized as `A @ z`. At 10k agents with sparse A it is O(events × nnz), which is fine offline. Cross-check estimates against the R `nbda` package before trusting them. The package is GPL-3: use it for validation only and never vendor it.

**Test fixtures (SYNTHETIC).**
- The three OADA scenarios above:
  - asocial-uniform: p > 0.05;
  - social: p < 0.01, with ŝ within a factor of 2 of truth;
  - graded asocial: p < 0.05 without the ILV (documents the trap), p > 0.05 with it.
- A parent-copy-at-birth fixture with a kin-proximity network: it must lose significance once `parent_informed` is an ILV.
- The 3-step asocial S-curve: the UI must not label it social.

**Evidence levels and UI.**
- L1: "Observed: 41 agents performed behaviour B (first at tick 1200)".
- L2: "Acquisition order follows the proximity network beyond resource exposure and lineage (OADA ŝ=9.6, LRT p<0.001; this world)".
- L3: "Naive, independently initialized agents adopted the demonstrated option and retained it 3 generations after expert removal (worlds n=10, Holm p=…)".
- L4: "Interpretation: a 'tradition'".
- Forbidden below L3: "culture emerged".

URLs opened: https://link.springer.com/article/10.3758/BF03196010 (Reader 2004); https://link.springer.com/article/10.3758/LB.38.3.243 (Hoppitt et al. 2010); https://royalsocietypublishing.org/doi/10.1098/rspb.2008.1824 and https://lalandlab.wp.st-andrews.ac.uk/files/2015/08/franz_nunn_2009.pdf (Franz & Nunn); https://doi.org/10.1016/j.jtbi.2010.01.004 (Hoppitt, Boogert & Laland; metadata only); https://besjournals.onlinelibrary.wiley.com/doi/10.1111/1365-2656.13307 (Hasenjager et al.); https://github.com/whoppitt/NBDA/blob/master/DESCRIPTION; https://doi.org/10.1371/journal.pone.0006541 (Kendal et al.); https://www.nature.com/articles/nature04047 (Whiten et al.); https://doi.org/10.1038/nature13998 plus its Europe PMC abstract record https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/nature13998&resultType=core&format=json (Aplin et al.); https://www.nature.com/articles/s41467-023-42875-2 (Bhoopchand et al.); https://doi.org/10.1098/rspb.2018.0712 and https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6015846/fullTextXML (Mesoudi & Thornton).

---

## B8. Mapping table and graph-library choice

### B8.1 Metric → data → null → level → UI

| metric | contract data source | per-run null | max level, observational | with intervention | UI wording at max level |
|---|---|---|---|---|---|
| transfer counts | SimulationEvent `give` | none (tally) | L1 | — | "Observed: n transfers i→j" |
| proximity association (SRI) | WorldSnapshot positions | track time shift; co-located id swap | L2 | L3 (resource relocation) | "co-occur k× more than movement predicts" |
| communication graph | `emit` + positions (gap 1) | time shift; in-range receiver permutation | L2 | L3 (channel-ablation fork) | "signals reach #j beyond range expectation" |
| modularity / communities | any layer | rewire (non-spatial); gravity or time shift (spatial) | L2 | L3 | "community beyond null" or "spatial cluster" |
| community persistence | windowed partitions | tracking on null partitions | L2 | — | "persisted k windows (null m)" |
| reciprocity ρ, R(τ) | `give` + ticks | directed swap; edge-train shift; in-range recipient swap | L2 | L3 | "reciprocated beyond null" |
| lineage assortativity | BirthEvent + layer | lineage permutation within birth region × time | L2 | — | "lineage-assortative beyond kin proximity" |
| centrality | any layer | rewire | descriptive | — | "most connected" (never "leader") |
| temporal leadership | positions/headings | circular time shift | L2 | L3 (removal fork) | "moves first (lag k)"; L3: "removal reduced cohesion" |
| DOL (MI) | task-coded events | zone × window matched permutation | L2 | L3 (relocation) | "specializes beyond location" |
| Gini | snapshot inventory/energy | bootstrap CI; simulated random-forager | descriptive / L2 | — | "inequality G = … [CI]" |
| trade route | PICKUP/`give` + positions | movement-preserving randomized transfers | L2 | L3 | "transfer flux A→B beyond movement" |
| currency-like object | `give`, CONSUME, object ids (gap 2) | time shift + item-type swap | L2 ("currency-like") | L3 (inject/remove fork) | "currency-like object (pattern)"; "money" = L4 |
| assembly recurrence, a_i | assembly events (gap 2) | random-assembly shadow | L2 | — | "built k× (null max m)" |
| technology function | forks + survival | ablation arm | — | L3 | "confers +x% survival (forks n)" |
| diffusion curve | first-performance ticks | none valid | L1 | — | "n adopters over time" (no inference) |
| NBDA ŝ | acquisition order + pre-diffusion network | s = 0 LRT with resource/lineage/policy ILVs | L2 | — | "spread follows network beyond exposure and lineage" |
| option-bias | option per agent | option permutation within habitat × lineage | L2 | — | "groups more homogeneous than expected" |
| cultural transmission | Exp 5 arms (eval metrics) | no-expert control; expert removal | — | L3 | "naive agents adopted and retained" |

### B8.2 Graph-library choice (evidence)

| | NetworkX | python-igraph | leidenalg | graph-tool | pynauty |
|---|---|---|---|---|---|
| license (source) | 3-clause BSD (PyPI) | GPL (PyPI: "GNU General Public License (GPL)") | GPL-3.0-or-later (PyPI) | LGPLv3 (project home page) | GPL v3 (PyPI); nauty has separate terms |
| Python 3.11 via uv (measured) | 3.6.1 (3.7 needs ≥ 3.12) | 1.0.0 | 0.12.0 | not pip-installable: C++ deps "not installable via Python-only package management systems such as pip"; conda-forge recommended | 2.8.8.1, built from source |
| Leiden | 3.6.1: stub (NotImplementedError); 3.7: native, default `metric='cpm'` | `community_leiden(objective_function="modularity")` | reference implementation; multiplex | none (SBM inference instead) | — |
| 10k nodes / 74k edges, 2 vCPU (measured) | Louvain 1.40 s | multilevel 0.065 s; Leiden 0.059 s | 1.13 s | not measured | — |

**Recommendation.**
- **NetworkX**: construction, small-graph algorithms, edge swaps, assortativity, WL hashing.
- **python-igraph** `community_leiden`: community detection and all null replicates.
- **leidenalg**: only if multilayer modularity is adopted.
- **graph-tool and pynauty**: optional extras, kept out of the default dependency set. graph-tool is conda-only; pynauty is GPL and builds from source.

**Decision (Captain, 2026-12-06).** Use **python-igraph** for Leiden and for null-model ensembles, as an **optional analytics extra only**: it is GPL, which is acceptable because GODSEED is an open-source, publicly distributed project, and GPL obligations attach to distribution of the combined work, which is already public. Recorded requirements for the implementation:

- `igraph` goes in the `[project.optional-dependencies].analytics` extra, never in the core dependency set, so `pip install godspeed` stays free of GPL code.
- `emergence/` imports it lazily inside the functions that need it and raises a clear, actionable error when it is missing (naming the extra, e.g. `pip install 'godspeed[analytics]'`), instead of failing at import time or silently falling back to a slower and different algorithm.
- **NetworkX stays the default graph layer** for construction, small-graph algorithms, edge swaps, assortativity, WL hashing and anything NetworkX does correctly, so results are reproducible with BSD-only dependencies.
- The BSD-only fallback path (NetworkX Louvain) stays implemented and tested, selected by configuration, so a future non-GPL distribution only loses the Leiden criterion (about 20x slower at 10k nodes), not the analysis.
- `leidenalg` is not needed: `igraph.community_leiden(objective_function="modularity")` is the measured fast path. It would only be added for multiplex or CPM quality functions.
- Licence text for both packages goes in the repository's notices when the dependency lands; today the repo still has no LICENSE file, which is a person's call.

URLs opened: https://pypi.org/project/networkx/; https://pypi.org/pypi/networkx/json; https://pypi.org/project/igraph/; https://pypi.org/project/leidenalg/; https://graph-tool.skewed.de/ and https://graph-tool.skewed.de/installation.html; https://pypi.org/project/pynauty/.

---

## B9. Borrow / avoid

**Borrow:**
- movement-preserving data-stream nulls (Spiegel; Farine);
- double permutation for nodal regressions (Farine & Carter);
- the gravity null for spatial communities (Expert et al.);
- Leiden with γ sweeps, and Jaccard tracking with null-calibrated lifetimes;
- ρ and time-lagged reciprocity;
- MI-based DOL with location-matched nulls;
- corrected Gini with bootstrap CIs;
- WL bucketing plus exact isomorphism;
- OADA with mandatory resource, lineage and policy-family ILVs;
- seeded-demonstrator two-option designs with independently initialized naive learners;
- the simulator itself as the strongest null (forks and ablations).

**Avoid:**
- configuration-model nulls on proximity-derived graphs;
- uncalibrated movement nulls (time shift, per-tick identity swap) for max-type or preferred-partner statistics;
- raw Q as evidence;
- post hoc thresholds;
- centrality as leadership;
- diffusion-curve shape as culture;
- assembly index as a selection detector;
- agents as replicates;
- anthropomorphic labels below L3.

## B10. Not verified in this session

- The primary source for the SRI association index.
- Which normalization Gorelick et al. 2004 treat as primary (paywalled).
- Whether Deltas' small-sample adjustment is exactly n/(n−1) (paywalled).
- The Miller–Madow primary source.
- The Hoppitt, Boogert & Laland 2010 abstract text (metadata only).
- leidenalg multiplex/temporal API docs.
- bliss license and packaging.
- The equation numbering of Newman 2003's categorical assortativity.
- graph-tool performance (not installed).
- Whether bout-level identity swaps and windows ≥ 30× residence time actually pass the calibration gate. Proposed, not run.
- The hardware gap. All timings are from a 2 vCPU / 7 GB machine, not the 4 vCPU / 16 GB box in CREW.md. 10k-agent costs for proximity nulls are projected, not measured.

---

## Part C: implementation order and gate list

The order below follows the phases in [../game/implementation_plan.md](../game/implementation_plan.md); each item ships only when its fixture gate is green.

| Order | Item | Section | Gate |
|---|---|---|---|
| 1 | Event-to-feature extraction (Polars/DuckDB), symbol and context tables | §A0, §B1 | Deterministic on fixtures; query latency gate (implementation_plan 5.3) |
| 2 | Entropy/MI with MM and jackknife, sample-size gating | §A1 | Bias table reproduced by [probes/mi_estimators_probe.py](probes/mi_estimators_probe.py) |
| 3 | Calibrated nulls: episode-level permutation, circular shift, plus the (statistic, null) calibration gate | §A2, §B0, §B2 | FPR in the binomial band on ≥ 200 null fixtures |
| 4 | Communication explorer statistics at L1/L2 (frequencies, context tables, IC, informative tests) | §A3, §A4 | Power ≥ 0.8 on planted protocol fixtures; 0 promotions of non-causal fixtures |
| 5 | Social graph build + Leiden with Q_obs − Q_null under the movement-preserving null | §B1–§B3 | Planted partition NMI ≥ 0.9 at μ ≤ 0.3; proximity-only fixture not significant |
| 6 | Economics: reciprocity, DOL with zone-matched null, Gini with correction and CI | §B4, §B5 | Geography-only fixture not flagged; planted DOL detected |
| 7 | Technology: canonical assembly hashing with exact isomorphism confirmation | §B6 | Isomorphism invariance; no WL collisions counted as duplicates |
| 8 | Culture: diffusion-with-covariates and NBDA-style designs | §B7 | Resource-covariate fixture reproduces ŝ ≈ 0 with the covariate |
| 9 | CIC, shuffle influence, CIC_marg from the Engineer 2 harness | §A3.1 | INT: needs frozen-policy harness; values agree with Engineer 2's implementation on a shared fixture |
