# Evidence model (emergence analytics)

Every claim the analytics engine makes is a `Finding` (`emergence/evidence.py`). Nothing else is
reported as a discovery. The record is designed so that the UI can never show more than the
evidence supports, and so that a reader can reproduce every number.

## Evidence ladder

| level | meaning | required to construct |
|---|---|---|
| `observed_event` | a directly logged physical event (birth, death, transfer, extinction) | at least one `EventRef` (world, tick, event type, agent ids); no statistics |
| `statistical_pattern` | the data beat a stated null model | at least one `StatTest` with a named null model, a p-value or Bayes factor, and `n_units >= 1` independent worlds or runs; `outcome = detected` only if the tests pass under the finding's `decision_rule` (default `all`) |
| `experimentally_validated` | a controlled intervention confirmed the pattern | everything above **plus** an attached `ExperimentResult` from a randomized treatment vs control comparison with >= 2 independent runs per arm that rejects its null |
| `speculative` | an interpretation | allowed for notes, flagged `is_evidence: false`, never displayed as a result |

The constructor raises `EvidenceError` on any violation. A finding cannot be built at
`experimentally_validated` without an experiment; the supported path is
`promote(finding, experiment)` (or `interventions.validate`, which runs both arms through an
executor owned by the simulation/learning side and then calls `promote`). If the experiment does
not reject its null, `promote` returns the original pattern with the failed validation recorded in
`metrics["failed_validation"]` and a limitation, so negative results stay visible.

## Fields

```text
Finding
  domain, kind            e.g. communication / candidate_signaling_protocol
  claim                   plain-language statement; wording is policed (below)
  evidence_level          observed_event | statistical_pattern | experimentally_validated | speculative
  outcome                 detected | not_detected | inconclusive   (negative results are kept)
  data_label              REAL | SYNTHETIC | MOCK | UNLABELED
  provenance              world_ids, tick_range, branch_id, experiment_id, run_ids, seeds,
                          config_hash, sim_version, policy_version, schema_version, source,
                          analysis_version
  tests[]  StatTest       test, statistic_name, statistic, null_model, n_units, unit (world|run),
                          p_value | bayes_factor, alpha, effect_size {name, value, CI, method},
                          n_permutations, alternative, correction, p_adjusted, per_unit_p[]
  experiment              ExperimentResult: intervention, control, metric, n_treatment, n_control,
                          effect_size (Hedges g + CI), p_value, test, randomized, executed_by,
                          experiment_id, unit=run
  events[]                EventRef for observed events
  metrics                 descriptive numbers behind the claim (JSON-safe)
  limitations[]           caveats (single world, SYNTHETIC data, observational design, ...)
  validation_hooks[]      the controlled experiments that could promote it
  decision_rule           all | any  over `tests`
  id                      sha256 of (domain, kind, provenance, label), stable across runs
```

`Finding.to_dict()` is strict JSON (`NaN`/`inf` become `null`) and round-trips through
`Finding.from_dict`.

## Units of analysis

The experimental unit is the independent world (observational analyses) or the independent run
(interventions). `Unit` deliberately has no `agent` member. Observational detectors compute a
statistic per world, build a per-world null distribution by permutation or resampling under the
named null model, and combine the per-world permutation p-values with Fisher's method
(`stats.world_permutation_test`). The effect size is the mean across worlds of the standardized
excess over the null, with a Student-t CI over worlds; with one world the CI is `null` and the
finding carries a "single world" limitation (a within-world test describes that world only).

Permutation p-values use `(1 + #{null >= observed}) / (1 + P)`, which is valid under
exchangeability. Fisher's method assumes independent worlds, which holds for separately seeded
worlds and does not hold for branches forked from one checkpoint: branches of one origin should be
analyzed as one unit or compared as treatment arms.

## Multiple comparisons

`pipeline.run` applies Benjamini-Hochberg across every p-value produced in one run
(`benjamini_hochberg`), stores `p_adjusted` and `correction = "BH(m=...)"` on each test, and
re-derives `outcome` from the adjusted values. A pattern that only passes before correction is
reported as `not_detected`.

## Data labels

`EventStore.data_label()` reads the `data_label` and `mock` columns (or Parquet metadata) of
every table behind a handle. `mock = true` yields `MOCK`; a missing label yields `UNLABELED`.
REAL data mixed with any non-REAL data raises `StoreError` unless explicitly allowed, and the
label of a result is the least-real label of its inputs (`MOCK > SYNTHETIC > UNLABELED > REAL`).
Non-REAL findings carry the limitation "data are SYNTHETIC; not a simulation result". Every
fixture in `mocks/analytics_fixtures/` writes `data_label = "SYNTHETIC"` in each row and in the
Parquet key-value metadata.

## Wording rules

Below `experimentally_validated`, a claim may not use the terms in
`evidence.RESTRICTED_TERMS`: language, word, grammar, alliance, friendship, leader, tribe,
institution, technology, tool, invention, culture, tradition, currency, money, market, trade
route, civilization, or "protocol" unless it is "candidate signaling protocol". Consequences:

- communication patterns are "symbol-context association" or "candidate signaling protocol";
- social structure is "interaction community beyond proximity", never an alliance; central agents
  are "high centrality", never leaders;
- multi-part objects are "recurring multi-part assemblies" and "functional association", never
  technology, until a with/without intervention validates the advantage;
- item flows are "pass-through item flow", never currency;
- adoption patterns are "candidate social transmission", never culture.

## Pipeline position

```mermaid
flowchart LR
  A[events Parquet, read-only] --> B[feature extraction]
  B --> C[statistical / structural analysis]
  C --> D[candidate detection: Finding statistical_pattern]
  D --> E[BH correction]
  E --> F[validation hooks: InterventionSpec]
  F -->|executed by sim / learning side| G[ExperimentResult]
  G --> H[promote: experimentally_validated]
```

The engine never writes to the event store and cannot import `agents/`, `learning/`,
`experiments/` or `simulation/` (`tests/emergence/test_boundary.py`), so no finding, index or
score can reach a policy or reward.
