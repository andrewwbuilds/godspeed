# Client analytics screens: payload map

Each screen is a pure renderer of what `GET /worlds/{id}/…` returns. Nothing is computed client
side beyond layout (sorting, top-N, series downsampling, building a pedigree from recorded
birth rows). The response envelope is
`{status, reason, result: {status, data_label, evidence_legend, elapsed_s, result: <domain payload>}}`;
the client unwraps it in `client/src/api/analytics.ts` and keeps `unavailable` distinct from
`ok`.

## Civilization (`GET /worlds/{id}/analytics`)

| panel | payload path | honesty rule |
|---|---|---|
| Population | stream frames (`session.series`) | labelled "observed, live stream"; no server history exists |
| Resource dynamics | stream resource channel 0 mean per cell | unavailable when the stream carries no grid |
| Lineage distribution | `result.civilization`? no — `GET /genealogy` → `lineages[]` (`size`, `living`) | descriptive chip; observed birth/death rows |
| Behavioural diversity | `result.civilization.dimensions[name=behavioral_diversity]` | value + CI + evidence badge, or the payload's `reason` |
| Candidate communities | `GET /communities` → `worlds[]`, `findings{status}` | "community" is graph clustering, never an alliance |
| Validated discoveries | `result.pipeline.findings[]` filtered to `evidence_level == experimentally_validated` | zero means "none validated", never a made-up example |
| Civilization index | `result.civilization.composite` + `dimensions[]` | weights table, coverage, missing dims struck through, payload's own gameplay label |

The pipeline's statistical findings (with `tests[0].n_units`) are available from the same
payload; the dashboard surfaces the counts per evidence level next to the validated list.

## Genealogy (`GET /worlds/{id}/genealogy`)

- `lineages[]`: `root_id`, `size`, `living`, `max_generation`, `founding_tick`,
  `extinct`, `extinction_tick`, `persistence` → lifespan bars and table.
- `worlds[]`: per-world totals (`n_agents`, `n_founders`, `n_extinct`, `living_at_end`).
- `findings[]`: extinction findings with their evidence level.
- `GET /worlds/{id}/history/births?limit=5000` → `parent_id`/`offspring_id`/`tick` build the
  agent pedigree; the panel states how many births were loaded and that generation is counted
  from founders in that window.
- Branch filter re-runs `GET /genealogy?branch_id=…`; branch list from `GET /branches?world_id=`.

## Communication (`GET /worlds/{id}/communications`)

| panel | payload path |
|---|---|
| Candidate-protocol banner | `findings[]` whose kind/claim mentions a protocol; "not established" otherwise. The copy never asserts meaning. |
| Symbol frequencies + entropy | `symbols.per_world[*].frequencies`, `entropy_bits_mm`, `entropy_bits_plugin` |
| MI vs null | `temporal.circular_null.metrics.per_world[*].bigram_mi_bits` vs `null_mean_bits`, p and `n_units` from `tests[0]` |
| Sender → receiver graph | `sender_receiver_graph.edges` / `n_edges`; 0 edges → unavailable ("no addressed messages") |
| Response latency | `response_latency.status` / `reason` |
| Temporal findings | `temporal.circular_null`, `temporal.iid_null` with `evidence_level`, `tests[0].null_model`, p, limitations |
| Cue / cross-population | `cue.status`, `cue.cic_note`, `cue.requires_policy_reevaluation`, `cross_population.reason` |

Temporal dependence is shown as a screening result with the engine's own limitations; it is
never presented as communication.

## Technology (`GET /worlds/{id}/technologies`)

- `designs[]`: `design_id` (WL hash + isomorphism refinement), `n_parts`, `n_types`, `n_edges`,
  `n_cycles`, `n_assemblies`, `n_worlds`, `mean_lifetime`, `recurring`, `cross_world`.
- `worlds[]`: per-world assembly counts, median lifetime, censored fraction.
- `duplicates[]`: identical canonical designs within a world.
- `findings[]`: `recurring_designs` and, when present, `functional_association`. The panel says
  **"Functional benefit: not measured"** unless a with/without comparison is in the payload;
  a recurring design is labelled "recurring multi-part assembly", never "technology".

Adapters that never log `attach`/`detach` return `status: unavailable`, reason `no attach
events`; the screen shows exactly that.

## Timeline (`/events`, `/checkpoints`, `/branches`, `/analytics?branch_id=`)

- Events: `GET /worlds/{id}/events` with `event_type`, `agent_id`, `tick_from`, `limit`,
  `offset`; rows show tick/type/agent/target/location/payload preview.
- Checkpoints: `GET|POST /worlds/{id}/checkpoints`; creating one is explicit.
- Branch tree: `GET /branches?world_id=` → `parent_branch_id`, `fork_tick`, `seed`,
  `policy_mode`, `live`.
- Comparison: for each chosen branch, `GET /analytics?branch_id=` → composite value + every
  dimension; an unavailable branch shows the server reason, not a zero.

## Laboratory (`/experiments`, `/export`)

- `POST /experiments` with `{name, base: WorldCreate, arms: [{name, overrides, interventions}],
  seeds, initialize}`. The form only offers scalar overrides the server accepts; the response's
  `unit_of_analysis` is displayed.
- `GET /experiments` table: arms, seeds, world ids, created time.
- Export: `GET /worlds/{id}/export?table=events|births|interventions|snapshots&format=csv|json|parquet`
  as download links; the server answers 404 for an empty table.
