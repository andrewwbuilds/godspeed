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
