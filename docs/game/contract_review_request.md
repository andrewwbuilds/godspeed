# Contract review request: 0.1.0 decisions, nine additions, three learning questions

From Engineer 3 (game engine, visualization, emergence analytics) to Engineers 1 and 2, routed via the Captain and Andrew. Written 2026-12-06 against schema 0.1.0 as merged into `eng3/research2`. The Captain's brief said "Engineers 1 and 3", but in this crew the contract owners are Engineers 1 and 2 and Engineer 3 is the requester, so that is the routing used here.

One brief reference does not resolve and is stated plainly rather than assumed away: `learning/rewards.py`, named by `contracts/README.md` and `mocks/README.md`, is not in the tree yet, so Part 2 (i) and Q3 specify the interface we need instead of reading it. Two companion documents are now in the same PR and are cross-referenced from Part 3: `docs/analytics/exp2_amendment_v1.md` and `docs/analytics/exp1_analysis_plan.md`.

## How to read this

Every item states the decision, what Engineer 3 needs, the default if nobody answers, and the cost of changing it later (`cheap`, `moderate`, `expensive`, with the reason).
"Accept" means we build against 0.1.0 as written and raise it no more; "accept with note" means the note belongs to a later contract PR; "query" means we need an answer before the criterion named in the row.
Silence is safe: every default is reversible or accepted as permanent. Some stop being cheap once a REAL run is stored, notably Part 2 (a), (c) and (e), which is why Part 5 has a deadline.

## Part 1: the twelve decisions of 0.1.0

| # | Item | Verdict | What we need | Default if silent | Cost to change |
|---|---|---|---|---|---|
| 1 | `action_mask` is an `ActionMask` struct | accept | nothing; masks never reach Parquet or the stream | as written | cheap; host-side only |
| 2 | `emitted_symbol` mask unconditional `[17]` | accept | nothing | as written | cheap |
| 3 | Row guarantee; no `parameter` sentinel, index 0 guaranteed | query, see 2(h) | one value meaning "no parameter" for logged actions | we read `parameter` only where the mask says the head is used | expensive once action logs exist |
| 4 | Masks must not leak hidden information | accept | nothing from us | as written | cheap |
| 5 | `StepInfo` split; `born` may co-occur with `terminated`/`truncated` | accept with note | one `BirthEvent` per `born`, including reset | `BirthEvent` is the only birth record | expensive; genealogy keys, stream resets, fixtures |
| 6 | `agent_id` int32, never reused; key `(world_id, agent_id)` | accept | nothing | as written | expensive; every key we hold |
| 7 | `born` true at reset for every agent | accept with note | whether tick-0 births are recorded | recorded, `parent_id` null | moderate; tick-0 row count |
| 8 | `received_signal_features` `[dx/R, dy/R, dist/R, valid]` | accept | R recorded somewhere, see 2(c) | we take R from run config | cheap |
| 9 | `target_id` indexes obs at t; objects offset by Ka | accept with note | confirmation that event `target_id` is an agent id | we read event `target_id` as an agent id | cheap |
| 10 | Grid convention `(row, col)`, row south | accept | nothing | as written | cheap |
| 11 | `payload`/`parameters` JSON strings; snapshot nested lists | accept with note | payload values may be lists, see 2(f) | flat payloads only; no `payload.parts` | expensive after data exists |
| 12 | `TrainingMetric` added, mandatory `data_label` | accept with note | `data_label` on the other four tables, see 2(a) | we append it as an extra column | cheap now, expensive after files carry it |

**Masks must not leak (4).** The one rule Engineer 3 cannot check from outside: masks reach us only through an adapter, and non-leakage is a property of the environment, not of stored rows. We test the visible half on the mock, where CONSUME and PICKUP stay valid over hidden food. Recorded so no report claims we verified it.

**Slot reuse with `born` and `terminated` co-occurring (5, 7).** This answers the GODS-3 question the way genealogy needs it: we key nodes on `(world_id, agent_id)`, never on slot, and criterion 5.6 tests exact trees including same-tick death and birth. What follows from decision 7: if `born` is true for every agent at reset, either the store writes one `BirthEvent` per agent at tick 0, or the contract says reset births are not recorded. The first is a uniform code path, and `server/adapters/fixture.py` already returns a tick-0 `BirthBatch` from `reset`; the second makes the initial population's lineage an initial condition our UI must label "lineage unknown". We default to the first.

**`payload` and `parameters` as JSON strings (11).** Workable: DuckDB reads them with `json_extract_string`, and `encode_payload` sorts keys so files are byte-comparable. `encode_payload` rejects `Mapping`, `list` and `tuple` values, so a list of part ids cannot be expressed today, which is what 2(f) needs; the nesting rule and (f) are one decision.

**`WorldSnapshot` nested lists (11).** The archival form is right and we keep it: the stream already sends quantized `uint8` arrays through a keyframe-plus-delta protocol, so nobody streams the table directly. One request travels with it: record snapshot cadence in metadata, because `docs/analytics/methods.md` §B0 gap 3 notes that proximity edges sampled every k ticks are a different estimator, and `snapshot_every` defaults to 0.

**`TrainingMetric`'s mandatory `data_label` versus the other four tables (12).** It is a contract column on one of five schemas while criterion 1.5 depends on it on every stored row, and `validate_table` allows extra columns, so a table without it passes validation; the label survives only because `server/eventstore.py` writes it from the branch record. Second point: the contract vocabulary is `REAL`/`SYNTHETIC`, implementation plan §0.5 allows `{REAL, SYNTHETIC, MOCK}`, and the store writes a separate `mock` boolean. We ask that contract files carry `REAL`/`SYNTHETIC` only, mockness in its own boolean, which is what we already do.

## Part 2: Engineer 3's additions, ranked by cost of delay

Letters match the circulated list; the order is the rank.

**(a) `data_label` mandatory on the four event tables.** Need: a non-null contract column on `SimulationEvent`, `BirthEvent`, `WorldSnapshot` and `WorldIntervention`, so `validate_table` fails without it. Why: criterion 1.5 and honesty rule 1; a file copied out of the store loses the metadata and path that carried the label, and export criterion 5.5 needs it on exported files. Default: we append it in `EXTRA_COLUMNS` and refuse to write without it. Cost: cheap now; expensive later, because every stored file and export re-joins a label only the path knows.

**(b) An emitted-symbol key in the `emit` payload.** Need: `payload.symbol`, domain `0..16`, `SILENT` never stored, so a row exists if and only if a symbol was emitted. Why: every Part A metric keys on it, and `docs/analytics/methods.md` §A5 lists the missing key as a gap; `server/adapters/fixture.py` writes `{"symbol": n}` and the mock adapter writes `emit` rows, but both are adapter conventions. Default: a missing key marks the row unavailable and increments a header-error counter, never 0. Cost: cheap.

**(c) Recipients per symbol, or a written statement plus a versioned delivery rule.** Need: either `payload.receivers` (agent ids) on each `emit` row, or a contract sentence saying analytics reconstructs the set from positions, range R and the at-most-M-nearest rule, with the rule identified by a comparable version. Why: the communication graph, IC and the CIC joins need it, and reconstruction is fragile. The default store keeps no per-tick positions (`movement` telemetry defaults to `aggregated`, `snapshot_every` to 0, in `docs/game/server.md`), so a default run cannot be reconstructed at all; and M-nearest truncation means an in-range receiver may not have received a given emission, so deciding which M senders won needs every emission that tick plus each receiver's ranking. Default: reconstruct when positions and version match, log the version as provenance, mark the metric unavailable otherwise (honesty rule 3). Cost: expensive after a real experiment; the only repair is re-running it.

**(e) Standardised provenance columns.** Need: `branch_id, run_id, experiment_id, seed, config_hash, sim_version, policy_version, checkpoint_ref` as column names and types on the four event tables. Why: the store writes five as columns (`branch_id, experiment_id, data_label, mock, source`) and the rest as per-file key-value metadata, and `run_id` appears nowhere. Key-value metadata cannot be grouped by in SQL across parts, so per-run aggregates would need one metadata read per file, and the export would drop them. Default: join on `(world_id, branch_id)`, read seed and config hash from metadata, copy them into columns at export. Cost: moderate now, expensive when partitions are rewritten.

**(g) A provisional `event_type` and `intervention_type` vocabulary.** Need: a string list, provisional until Engineer 1 owns the final one, stable enough to version. Why: the strings exist in code and nowhere in the contract. `server/adapters/fixture.py` declares `consume, emit, death, birth, intervention_applied`, the server adds `branch_created, policy_assigned, checkpoint_created`, the mock adapter reports `consume, emit, death` and births, and criterion 1.4 wants one test per expressible family, the rest as gaps. Our proposal: `move, consume, pickup, drop, give, attack, manipulate, attach, detach, emit, death, environment_changed`, the four server types, and `set_terrain, add_resource, remove_resource, set_regrowth_rate` for interventions. Default: our adapter emits the fixture list, and analytics maps unknown types to "other" and reports the count. Cost: cheap.

**(d) A lineage or root id, in the render state or an endpoint.** Need: a documented slot in `agent_visual_states` for a lineage id, or a genealogy endpoint answering `lineage(agent_id)`. Why: lineage colours and §B8's lineage-assortativity row. The fixture adapter already puts `lineage_id` in `agent_visual` (`VISUAL_FIELDS`) and the stream carries it, but the contract calls those fields "environment-documented", so a second environment may omit them and nothing fails. Default: derive lineage from `BirthEvent` parent chains and render agents without a birth row as "lineage unknown". Cost: moderate. Never in observations: R-29, criterion 1.5.

**(f) `payload.object_id` and an assembly (compose or attach) event.** Need: an object id on manipulate, pickup, drop, give and consume rows, and one assembly event carrying parts and product. Why: §B6 needs a construction path and §B1's joint-manipulation layer a shared object key, while `WorldSnapshot.object_states` holds float vectors with no ids, so no object can be keyed across ticks. Default: no object analysis; the technology screen shows "unavailable, no object identity in events". Cost: expensive, since it needs the payload nesting change from item 11 as well as a new event type.

**(i) Whether `StepInfo` is the source for the Experiment 1 efficiency DV.** Need: a ruling on which side owns the DV, energy gained from consumption over energy spent (§2, secondary DVs). `StepInfo` carries `energy_delta`, net and clamped at death, and `food_consumed` in resource units, so neither is "energy gained"; units times `food_energy` is the gain only when reward is immediate, which M4 `delayed_reward` breaks by ten ticks, and `StepInfo` is in no Parquet table, so analytics cannot compute the DV from stored data at all. Options: learning exports the per-run DV as `TrainingMetric` rows, the engine adds a per-tick ledger, or `StepInfo` becomes a table. We prefer the first, since it is already a per-run aggregate and learning must close the energy ledger to 1e-4 (criterion 3.3) anyway. Default: the report shows "source: learning export" and renders nothing until rows arrive. Cost: cheap under the first, expensive if learning exports a different definition later.

**(h) A sentinel for the parameter head.** Need: a value meaning "no parameter", or a written statement that index 0 is both "one unit" and "unused" and the mask is the only disambiguator. Why: the mask suffices at runtime, but a logged action or replay row has none, and `mocks/README.md` defines DROP and GIVE as `min(p+1, inventory)`, so parameter 0 means one unit while a NOOP row also carries 0. Default: record the mask beside any action log and never read `parameter` on a row whose action type does not use it. Cost: cheap now; expensive once logged rows exist, because logged rows are facts.

## Part 3: questions for Engineer 2

**Q1, the CIC and shuffle-influence harness output table.** One row per (run, checkpoint, episode, tick, listener, received slot, head): `run_id, world_id, branch_id, checkpoint_ref, seed, episode, env_seed, tick, listener_id, slot_index, speaker_id, head, cic, cic_marg, shuffle_kl, speaker_entropy, n_states, policy_version, data_label`, with `head` in `{action_type, direction}`. Three decisions are yours. Is `NO_MESSAGE` one of the seventeen intervention values, as §3 writes it? What null does H2.3 compare CIC against, given that CIC comes from exact policy probabilities and has no co-occurrence table to permute; §A3.1 leaves it open and we will not choose silently. And can each row carry a `state_id` joined to a side table of `(episode, tick, listener_id, carry_hash)`, the only way the explorer can show a state's CIC beside the agents on screen.

**Q2, the amended Experiment 2 null.** `docs/analytics/exp2_amendment_v1.md` is in this PR. It replaces the pre-registered 1,000-permutation within-run time null with N1 episode-level permutation as the primary construction (measured FPR 0.060 at the evaluation shape, inside the [0.02, 0.08] gate), keeps circular shift (N2) for long contiguous series only and block permutation (N3) with L = max(ceil(10 tau_hat), 8), and preserves the pre-registered text verbatim, marked superseded. It also moves H2.4's "at least 7 of 10 runs" to descriptive only: under a calibrated null P(>= 7/10) is 8.2e-08, while power at true shares 0.3/0.5/0.7/0.9 is 0.011/0.172/0.65/0.987, so the rule needs a true share of at least 0.7 to be found with 65% power. The ruling we need from Engineer 2 is sign-off or a counter-proposal on that one clause: we are not free to amend a pre-registration unilaterally. Pending sign-off, both statistics render side by side and no claim exceeds L2.

**Q3, the export format for per-run training metrics the Experiment 1 report consumes.** The schema table and the report's fixed table order are in `docs/analytics/exp1_analysis_plan.md` in this PR. `TRAINING_METRIC_SCHEMA` already fits: one row per `(run_id, metric, value)` at run end with `world_id` null. Fix: the exact `metric` strings for the primary DV (mean lifespan, with the restricted-mean treatment of censoring) and the five secondary ones; one run-end row per DV so the report regenerates from Parquet alone; the pre-declared score for failed runs as a flagged row, since a missing row is indistinguishable from a lost run; `data_label = REAL` on final-evaluation exports; and whether per-update learning curves are exported too.

## Part 4: what Engineer 3 does without answers

Each paragraph names today's behaviour.

**(a)** We append `data_label` to all four event tables from the branch record via `EXTRA_COLUMNS` in `server/eventstore.py`, write nothing without it, and carry it into exports.

**(b)** We read `payload.symbol`; a missing key marks the row unavailable and increments a header-error counter, never symbol 0.

**(c)** We reconstruct recipients from positions, R and the at-most-M-nearest rule when the tick has full positions, record the delivery-rule version as provenance, and mark the metric unavailable if either changes.

**(d)** We treat lineage as derivable from `BirthEvent` parent chains and render agents without a birth row in a neutral "lineage unknown" palette.

**(e)** We join on `(world_id, branch_id)`, read seed and config hash from Parquet key-value metadata, and the export writer copies them into columns.

**(f)** We skip object analysis; the technology screen shows "unavailable" and no assembly index is computed.

**(g)** Our adapter emits the provisional list in 2(g) and counts unmapped event types in a coverage line rather than dropping them.

**(h)** We record the action mask beside any action log we write and never read `parameter` on rows whose action type does not use it.

**(i)** The efficiency DV renders "source: learning export" and stays unavailable until `TrainingMetric` rows arrive.

## Part 5: answer form

Fill five lines and reply.

1. Defaults: accept all defaults (yes / no).
2. Reject: item numbers, one line of reason each.
3. Counter-proposal: item number, and the wording you propose.
4. Part 3: Q1, Q2, Q3 by count.
5. Corrections: anything I have misread.

**Deadline rule.** Answer before Phase 3 integration, before the first REAL run is written to the store. Blocking on (a), (b), (c) and (e): any recorded experiment, because those decide what a stored row can be labelled, joined and grouped by. Blocking on (g): the mock adapter's contract tests under criterion 1.4. Blocking on (f): all of Phase 6. Blocking on (i): the Experiment 1 secondary DV and whether we build a ledger. Nothing else waits; the Part 4 defaults hold from today.

Counts come from the repository root on 2026-12-06: `grep -c '^[0-9]\+\. \*\*' contracts/CHANGELOG.md` returns 12; a field count over `contracts.schemas.SCHEMAS` returns 8, 7, 10, 6 and 10, `data_label` only in `TrainingMetric`; `grep -rn "run_id" server/` and `grep -rln "SimulationEvent" mocks/` both return nothing.
