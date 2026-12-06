# Emergence analytics engine (`emergence/`)

Read-only analysis of logged simulation events for GODSEED: it turns raw event Parquet into
typed `Finding` records with explicit evidence levels, and nowhere else. It never writes to the
event store and cannot import `agents/`, `learning/`, `experiments/` or `simulation/`, so no
finding can reach a policy or a reward (`tests/emergence/test_boundary.py`).

- [evidence_model.md](evidence_model.md) — the `Finding` record, evidence ladder, units, BH
  correction, data labels, wording rules.
- [api.md](api.md) — the server entry point `emergence.api.analyze(kind, source)`.
- [calibration.md](calibration.md) — measured false-positive rate and power per detector (generated).
- [benchmarks.md](benchmarks.md) — measured query/analysis latency vs events (generated).

## Pipeline

```mermaid
flowchart LR
  A[EventStore: contracts Parquet, read-only] --> B[features: Polars tables]
  B --> C[domain analyses: stats']
  C --> D[candidate detectors]
  D --> E[BH correction over the run]
  E --> F[Finding dicts + validation requests]
  F --> G[InterventionSpec to sim/learning side]
  G --> H[promote to experimentally_validated]
```

## Modules

| module | brief | public API |
|---|---|---|
| `evidence.py` | §13 | `Finding`, `StatTest`, `EffectSize`, `ExperimentResult`, `Provenance`, `EventRef`, `EvidenceLevel`, `Outcome`, `DataLabel`, `promote`, `benjamini_hochberg` |
| `store.py` | §12 | `EventStore.open/from_source/from_frames`, `scan/table/events/births`, `duckdb()`, `data_label()`, `provenance()`, `memo()` |
| `features.py` | §13 | payload/position/message/action/context/transfer extractors (Polars) |
| `stats.py` | — | entropy, MI, CMI, permutation tests with strata, Fisher combination over worlds, CIs, Hedges g, Gini, JSD |
| `vocab.py` | §12 | `Vocabulary` of event types and payload keys (Engineer 1's vocabulary, configurable) |
| `communication.py` | §14 | `symbol_statistics`, `conditional_distributions`, `sender_receiver_graph`, `response_latency`, `temporal_dependence`, `cross_population`, `detect_symbol_context_association`, `detect_information_beyond_own_observation`, `detect_candidate_signaling_protocol`, `summary` |
| `social.py` | §15 | `interaction_graph`, `proximity_edges`, `exposure_matrix`, `detect_communities`, `modularity`, `reciprocity`, `centrality`, `community_persistence`, `attribute_assortativity`, `temporal_evolution`, `detect_community_beyond_proximity`, `detect_reciprocity`, `detect_modularity`, `detect_assortativity`, `summary` |
| `economic.py` | §16 | `production`, `consumption`, `transfer_volume`, `reciprocal_exchange_rate`, `activity_specialization`, `storage`, `concentration`, `productivity`, `sustainability`, `pass_through_flow`, `route_recurrence`, `detect_reciprocal_exchange`, `detect_specialization`, `summary` |
| `technology.py` | §17 | `assemblies`, `design_recurrence`, `duplicates`, `wl_hash`/`canonical_design_ids`, `sequence_signature`, `detect_recurring_designs`, `detect_functional_association`, `summary` |
| `culture.py` | §18 | `profile_matrix`, `behavioural_similarity`, `behavioural_clusters`, `adoption_summary`, `transmission_paths`, `detect_social_transmission`, `FounderRemovalSpec`, `evaluate_founder_removal`, `summary` |
| `genealogy.py` | §12 | `Genealogy` (parents, children, ancestors, descendants, roots, generations, lineages, persistence, extinction), `extinction_findings`, `summary` |
| `civilization.py` | §19 | `dashboard(store, findings)` — ten independent dimensions + a labeled gameplay composite |
| `interventions.py` | §14/§18 | `InterventionSpec`, `InterventionExecutor`, `evaluate`, `validate`, `communication_specs` |
| `pipeline.py` | §13 | `run(store) -> PipelineResult`, `detectors()` |
| `api.py` | §11 | `analyze(kind, source) -> dict` |

## What the engine refuses to say

Each detector names its null model and reports `outcome: not_detected` when it loses, so negative
results stay visible. Below `experimentally_validated` the wording is policed by the `Finding`
constructor: no language, alliance, leader, friendship, technology, tool, culture, tradition,
currency, market or unqualified protocol. Community detection on interaction graphs is
"interaction community beyond proximity"; centrality is "high centrality"; recurring assemblies are
"recurring multi-part assemblies" with a "functional association"; item flows are "pass-through
item flow"; adoption patterns are "candidate social transmission".

`detect_modularity` and `detect_reciprocity`'s configuration-model arm are documented as tests that
*do* fire on proximity-driven clustering; only `detect_community_beyond_proximity`, with the
exposure-matched held-out null, is evidence of structure beyond co-location.

## SYNTHETIC fixtures

`mocks/analytics_fixtures/` (package `godspeed.mocks.analytics_fixtures`) generates, per domain, a
planted pattern and matched nulls with the same marginals, each labeled `SYNTHETIC` in every row
and in the Parquet metadata:

| module | planted pattern | matched nulls |
|---|---|---|
| `communication.py` | symbol conditioned on the sender's hidden context; receiver decodes and acts | `null:random` (symbols uniform), `null:correlated` (symbols follow context but receivers ignore them) |
| `social.py` | social communities whose members interact beyond co-location | `null:proximity` (interactions purely exposure-proportional), `null:erdos_renyi` |
| `economic.py` | reciprocal exchange, activity specialization | `null:unilateral`, `null:geographic`, `null:region` |
| `technology.py` | recurring designs whose use raises yield | `null:junk` (random assemblies), `null:recurring_nonfunctional` |
| `culture.py` | adoption hazard rises with prior adopter contacts | `null:environment` (region trigger), `null:shared_weights` (same policy id) |
| `lineage.py` | branching trees with extinctions and their exact truth | (genealogy is observed-event only) |
| `mixed.py` | all families combined, for integration tests and benchmarks | — |

`FixtureBundle.write(data_dir)` writes the server's exact event-store layout, so tests exercise
the same reader path as production. `calibration.py` provides the
`CalibrationCase` + `run_case` count how often a detector fires over independent fixtures.

## Autocorrelation, nulls and cue measures (GODS-9 findings)

The three methodological findings from the research thread are implemented here and covered by
SYNTHETIC fixtures:

1. **The i.i.d. time permutation is invalid on autocorrelated event series.**
   `communication.detect_sequential_dependence` takes `null="circular"` (default), `"block"` or
   `"iid"`; the statistic is I(s_t; s_t+1) averaged over senders, and the sequence-preserving nulls
   re-compute it on contiguous windows at non-wrapping circular shifts (or whole blocks of
   4 × the integrated autocorrelation time), so the observed window is one of the surrogate family.
   Measured on independent persistent Markov chains (`mocks/analytics_fixtures/persistence.py`,
   mean run length 10 and 50, 4 worlds/fixture, n_perm 99): the i.i.d. shuffle fires at
   p ≤ 1/1001 in every world (FPR ≈ 1.0, exactly the reported failure) while the circular and
   block nulls give FPR 0.133 / 0.142 (stay 0.9) and 0.083 (stay 0.98) over 120 fixtures — far
   from calibrated at alpha = 0.05, and reported as such: every such finding carries the limitation
   "liberal on strongly persistent series … read the p-value as a screening value, and the
   effective sample is the number of independent windows, not the number of ticks".
   `communication.temporal_dependence` reports both nulls side by side and flags
   `autocorrelation_sensitive` when they disagree (methods.md §A2.2).
2. **One-step CIC is bounded by speaker entropy and is not CIC.** `communication.cue_measures`
   returns, per world and in aggregate, `speaker_entropy_bits` (the ceiling), `routine_symbol_share`,
   `listening_mi_bits` (IC), `cic_one_step_bits` (from logged events this estimator equals IC; the
   counterfactual CIC over all 17 symbols needs the frozen policy and is flagged
   `requires_policy_reevaluation`), `cic_given_own_context_bits`, and the undersampling gate
   (`n_samples`, `n_cells`, `samples_per_cell`; nothing is reported below 1 sample/cell).
   All three are shown together in `analyze("communications", ...).result.cue`.
3. **Community detection uses Leiden, not networkx's dispatch stub.**
   `social.detect_communities` calls `leidenalg.find_partition` on a `python-igraph` graph
   (connected communities guaranteed), falling back to networkx Louvain only if igraph/leidenalg
   are missing; `social.community_method()` reports which one ran. `python-igraph` and `leidenalg`
   are added to the `analytics` extra for this reason.

## Null selection (Exp 2 amendment v1, merged #17)

`communication.choose_null` implements the amendment's selection table, fixed before any run is
inspected:

| design situation | null |
|---|---|
| any run with >= 2 evaluation episodes | **N1 episode-level permutation** (primary) |
| single episode with T >= 10 * tau_hat | N2 circular shift of the whole series |
| single episode with T < 10 * tau_hat | no admissible null: the analysis is reported unavailable |
| block permutation (N3) | diagnostic; L = ceil(10 * tau_hat), reduces to N1 when L = T |
| pre-registered i.i.d. permutation | never a primary test; computed only as a labelled diagnostic |

tau_hat is Geyer's integrated autocorrelation time (`stats.geyer_tau`), and every finding records
`null`, `tau_hat`, `n_episodes` and `n_samples` per world in `metrics["null_per_world"]`. The
`>= 7/10 runs` criterion is reported as descriptive only.

The gate is reproduced on this engine's estimators by
`python benchmarks/emergence/null_gate.py --runs 200` →
[null_calibration.md](null_calibration.md); measured FPR at alpha = 0.05 over 200 independent
persistent-chain fixtures (32 episodes x 128 ticks, 199 permutations): **N1 episode 0.030 / 0.035**
(stay 0.9 / 0.98), N2 whole-run shift 0.070 / 0.085, N2 per-episode shift 0.575 / 1.000, N3 block
L=32 0.350 / 1.000, N3 block L=episode 0.120 / 0.495, i.i.d. permutation 1.000 / 1.000. Only N1
passes the binomial gate at both persistence levels, which is why it is the primary null for
message-vs-outcome statistics. `tests/emergence/test_persistence.py` asserts N1 stays inside the
gate and that `choose_null` follows the table above.

## Known limits (measured, not projected)

- The exposure-matched social nulls build a dense `[ticks, agents, 2]` position grid;
  `social.MAX_GRID_CELLS = 4e7` makes them raise `AnalysisTooLarge`, which the API reports as
  `status: "unavailable"` with the reason instead of exhausting memory. Measured
  ([benchmarks.md](benchmarks.md)) on a 9.43M-row SYNTHETIC store with 457k ticks × 14.9k agents,
  `communities`, `assortativity` and `reciprocal_exchange` are therefore unavailable and the rest
  still run.
- Permutation nulls dominate cost: the whole detector suite takes 3.3 s at 1e5 rows, 38 s at 0.9M
  rows and 485 s at 9.4M rows (of which `culture.detect_social_transmission` 416 s). The query
  layer (Polars/DuckDB counts, histograms, agent lookups) stays at 2–62 ms across the same range.
  Serve analytics from a worker with caching, not on the request path.
- Fisher combination across worlds assumes independent worlds; forks of one checkpoint are not
  independent and are analyzed as one timeline.

## Running

```bash
uv venv .venv && . .venv/bin/activate && uv pip install -e ".[dev,analytics]"
pytest tests/emergence -q -n auto                      # ~2 min on 4 vCPU
python benchmarks/emergence/calibration.py             # FPR/power -> docs/analytics/calibration.md
python benchmarks/emergence/bench_latency.py \
    --sizes 1e5 1e6 1e7                                # latency -> docs/analytics/benchmarks.md
```

## Limitations

- Detectors combine per-world permutation p-values with Fisher's method, which assumes
  independent worlds: branches forked from one checkpoint are not independent and are analyzed as
  one timeline (the server passes segments with their fork bounds).
- Event vocabulary is Engineer 1's; the names in `vocab.py` are the current proposal.
- Nothing here is causal without an executed intervention; the engine only specifies and
  evaluates them.
- All numbers in the generated tables come from SYNTHETIC fixtures.
