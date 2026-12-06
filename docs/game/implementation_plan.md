# GODSEED Engineer 3: Implementation Plan and Acceptance Criteria

Status: Phase 1 research document for Engineer 3 (game engine, visualization, emergence analytics), written before any Engineer 3 code exists. **Every threshold here is a target, not a result.** Numbers labeled *measured* come from the probes in [probes/](probes/) and are reproducible with the commands in [architecture_comparison.md](architecture_comparison.md). Everything else is a target or labeled *projected*. Companion documents: [prior_art.md](prior_art.md) (design lessons), [architecture_comparison.md](architecture_comparison.md) (stack decisions and measured probes), [../analytics/methods.md](../analytics/methods.md) (the statistics behind every analytics criterion). The learning-side plan this one must stay consistent with is [docs/learning/implementation_plan.md](../learning/implementation_plan.md) (Exp 1/2 pre-registrations, phases 1–8, mock tasks M0–M6).

## 0. Conventions

### 0.1 Where a criterion can be measured

Every criterion carries one scale tag:

| tag | meaning |
|---|---|
| **CPU** | Measurable on our dev machines (4 vCPU, 16 GB, no GPU, headless Chromium with software rendering). Correctness, latency on localhost, bandwidth, throughput, statistical calibration, coverage, E2E flows. |
| **CPU-rel** | Measurable here only as a *relative* regression gate against a stored baseline on the same machine class (for example, frame time vs the render probe). Never quoted as an absolute performance claim. |
| **REP-HW** | Needs representative hardware: a real GPU and a hardware-accelerated browser. Absolute FPS, GPU frame time, WebGPU path. We cannot run these on our machines; they need a person with a reference laptop/desktop to run the benchmark page (§0.3). |
| **INT** | Needs Engineer 1's simulation or Engineer 2's trained policies/harness. Measured on mocks first (CPU) and repeated on the real system. |

Browser numbers measured on the dev VM are software-rendered (SwiftShader/llvmpipe on 4 vCPU). They are labeled SOFTWARE-RENDERED in every table and are never projected to representative hardware (CREW.md).

### 0.2 Reference configurations

To keep every phase comparable, benchmarks use one grid, matching the server (GODS-6) and client (GODS-7) briefs:

- Map sizes: 64², 128², 256² tiles.
- Populations: 100, 1k, 10k, 50k agents (50k is the stress point for LOD and degradation; the initial game configurations are expected to sit at 100–1k).
- Tick rates: 2, 10, 30 ticks/s; render target 60 frames/s, independent of the tick rate.
- Default "initial configuration" for headline criteria: **map 128², 1k agents, 10 ticks/s, all default overlays on.**

### 0.3 Representative hardware

Two reference tiers, both on a current stable Chrome and Firefox, 1920×1080 window, devicePixelRatio as the device reports:

- **R1 (target floor):** a mainstream laptop with an integrated GPU (for example Intel Iris Xe class or Apple M1 class).
- **R2:** a desktop with a discrete GPU.

The client ships a benchmark route (`/bench?map=128&pop=1000&ticks=10&seconds=30`) that plays a deterministic SYNTHETIC session and prints a JSON report (frame-time p50/p95/p99, mean FPS, dropped frames, JS heap, renderer backend, GPU string from `WEBGL_debug_renderer_info` when exposed). A person runs it on R1/R2 and pastes the JSON into `benchmarks/client/rep_hw/` with the machine description. Until then every REP-HW criterion is reported as **not yet measured**.

### 0.4 Frame-time measurement protocol

`requestAnimationFrame` timestamps over 30 s after a 5 s warm-up; report mean FPS, frame-time p50/p95/p99 and the fraction of frames over 33.3 ms; three repeats, median reported; the session is the deterministic SYNTHETIC fixture with a fixed seed so runs are comparable. "≥ 60 FPS" means mean ≥ 58 and p95 frame time ≤ 20 ms (vsync jitter allowance). "≥ 30 FPS" means mean ≥ 29 and p95 ≤ 40 ms.

### 0.5 Honesty rules that every phase inherits

1. Every streamed payload, stored table and exported file carries `data_label ∈ {REAL, SYNTHETIC, MOCK}` and `schema_version`. A mock session is labeled in the UI chrome on every screen ("SYNTHETIC / MOCK SESSION").
2. Every inferred statement in the UI is a Finding with an evidence level (observed event / statistical pattern / experimentally validated / speculative; record format in GODS-8's `docs/analytics/evidence_model.md`), its test, null model, effect size, CI and *n of independent worlds/runs*. Nothing goes past statistical pattern without an attached controlled-experiment result.
3. Missing or unvalidated metrics display as *unavailable*, never as zero and never as a placeholder number.
4. The experimental unit is the world/run (CREW.md). Agent-level counts are descriptive only.
5. Emergence analytics are read-only with respect to agents: nothing computed in `emergence/` or shown in the client feeds a policy, reward or curriculum. Enforced by an import-boundary test.

## 1. Dependency map

```mermaid
flowchart LR
  C[contracts/ 0.1.0<br/>eng2/learning] --> M[Eng2 mocks/<br/>JAX gridworld + baselines]
  C --> S[server/ GODS-6<br/>orchestration, WS, event store, branching]
  M --> S
  S --> CL[client/ GODS-7<br/>renderer, inspector, screens]
  S --> E[emergence/ GODS-8<br/>analytics engine]
  F[mocks/analytics_fixtures<br/>planted + null, SYNTHETIC] --> E
  E --> S
  L[Eng2 learning API<br/>frozen policies, intervention harness] -.INT.-> S
  L -.Exp 2 metrics.-> E
  SIM[Eng1 simulation<br/>not ours] -.INT.-> S
```

Phases are ordered as brief §26 requires, but they overlap: an early interactive renderer on mock data comes before the backend is complete, and integration starts as soon as a phase has a usable interface (brief §26: "don't delay integration until all analytics are done").

## 2. Phases and acceptance criteria

### Phase 1: Contracts, mock event sources, visual design

Owners: GODS-6 (adapter fixture), GODS-7 (visual design), GODS-8 (analytics fixtures), this research (GODS-9).

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 1.1 | Research docs: prior_art.md, architecture_comparison.md (with probes), analytics/methods.md, this plan | Merged into eng3/game | — |
| 1.2 | Engineer 3 review of contract 0.1.0 filed as a PR or issue list into eng2/learning (see §5 for the gaps found by this review) | Every gap either resolved in contracts/CHANGELOG.md or recorded as an open question with an owner | — |
| 1.3 | Deterministic fixture adapter (until Eng 2 mocks land): same seed ⇒ byte-identical event Parquet and snapshot stream; different seeds differ | Test passes | CPU |
| 1.4 | Fixture coverage: the fixture emits every §12 event family the contract can express (movement, consume, acquire/pickup, drop, give/transfer, manipulate/attach/detach, emit, birth, death, environment change, intervention, checkpoint, branch) | One test per family; families the contract cannot express are listed as contract gaps, not faked | CPU |
| 1.5 | SYNTHETIC labeling: every fixture row, Parquet key-value metadata and WS envelope carries `data_label`; the UI chrome shows the mock banner on every screen | Unit + Playwright test | CPU |
| 1.6 | Analytics fixtures (GODS-8): for each analysis family, a planted-structure generator *and* matched nulls (brief §22 list: protocol vs random vs context-correlated-but-non-causal; communities vs proximity-only vs Erdős–Rényi; reciprocal vs unilateral vs geographic coincidence; functional assemblies vs junk; lineages with extinction; cultural spread vs common environment vs shared weights) | All generators seeded, labeled SYNTHETIC, documented with ground truth | CPU |
| 1.7 | Visual design doc (GODS-7 `docs/game/visual_design.md`): palette, biome colors, lineage color scheme, evidence-level iconography | Lineage palette: adjacent-lineage colors remain distinguishable under simulated deuteranopia/protanopia (ΔE2000 ≥ 10 between any two of the first 12 lineage hues after simulation); UI text contrast ≥ 4.5:1 (WCAG 2.x AA) | CPU |
| 1.8 | Mock/SYNTHETIC data never shown as a result: a lint test fails if any client screen renders a numeric statistic whose source Finding is missing or whose data_label is not displayed | Test passes | CPU |

### Phase 2: Renderer and agent inspection

Owner: GODS-7. Decisions: PixiJS v8 world renderer outside React, React panels, Zustand for UI state, per-tick render buffers as typed arrays (rationale and measurements: architecture_comparison.md §1, §3).

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 2.1 | Initial configuration frame rate (map 128², 1k agents, 10 ticks/s, default overlays) | ≥ 60 FPS (§0.4) on R1 | REP-HW |
| 2.2 | Dense configuration (map 256², 10k agents) with LOD | ≥ 60 FPS on R2, ≥ 30 FPS on R1 | REP-HW |
| 2.3 | Stress (50k agents) graceful degradation | LOD switches to dots then a density heatmap; ≥ 30 FPS on R1; no frame over 250 ms after warm-up; no crash or context loss | REP-HW |
| 2.4 | Software-rendered regression gate at 1k and 10k agents | Frame time p50 within 1.5× of the PixiJS render probe at the same sprite count on the same machine class (probe numbers: architecture_comparison.md §1); no >20% regression vs the stored client baseline between PRs | CPU-rel |
| 2.5 | Tick-rate independence | At 2, 10 and 30 ticks/s the render loop targets display refresh; positions drawn at a tick boundary equal the authoritative positions exactly; interpolation is linear between the last two authoritative ticks and never extrapolates more than one tick | CPU (unit + Playwright) |
| 2.6 | Interpolation never alters authoritative state | Authoritative tick buffers are immutable (frozen/readonly); hash of the buffer identical before and after 10⁴ interpolated frames | CPU |
| 2.7 | Viewport culling and batching | Drawn agent count equals the in-viewport count (±1 tile margin) in 100 random camera poses; draw calls for agents stay O(1) in agent count (one batch/particle container per layer) | CPU |
| 2.8 | Selection correctness | Click/tap on an agent selects it at zoom levels {0.25, 1, 4}: 100% of 200 scripted clicks on a deterministic fixture select the correct persistent id; region select returns exactly the agents inside the rectangle | CPU |
| 2.9 | Selection/inspector latency | Click → inspector populated p95 ≤ 100 ms at 1k agents | CPU (localhost, software-rendered; stated as such) |
| 2.10 | Camera tracking | A tracked agent stays within the central 20% of the viewport across 1,000 ticks of movement; tracking survives the agent's death (inspector shows death event, camera stops) | CPU |
| 2.11 | Inspector shows only permitted observables | Field allowlist derived from contract types (persistent id, age, lineage via BirthEvent chain, position, energy/hydration/health as the environment documents them, inventory, recent actions/events, communication and interaction history from events); a test fails if any other field (policy parameters, hidden state, recurrent carry, value estimates, rewards) reaches the inspector | CPU |
| 2.12 | Browser memory stability | JS heap growth ≤ 10% between minute 1 and minute 10 of a 1k-agent stream (no leak); measured via `performance.memory` in Chromium | CPU |
| 2.13 | Accessibility/responsiveness basics | Keyboard pan/zoom/select, focus-visible panels, no layout overflow at 1280×720 and 1920×1080; axe-core: 0 serious/critical violations on panels | CPU |
| 2.14 | Client test coverage | Vitest line coverage ≥ 80% on `client/src/engine`, `client/src/state`, `client/src/data` | CPU |

### Phase 3: Backend orchestration and streaming

Owner: GODS-6. Decisions: FastAPI + one worker process per world, JSON first with a binary path ready, keyframe + delta, per-client bounded queues with drop-to-keyframe (architecture_comparison.md §2, §4).

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 3.1 | Run-state machine | Every legal transition of {created, initializing, running, paused, stepping, checkpointing, restoring, error} tested; every illegal transition returns 409 with a typed error body; malformed requests return 422; unknown ids 404 | CPU |
| 3.2 | Sim never blocked by clients | Tick throughput with 10 WS clients, one of which stops reading entirely, is ≥ 95% of the 0-client throughput (median of 3 × 60 s runs, map 128², 1k agents, mock adapter) | CPU |
| 3.3 | Event-loop health | asyncio loop lag p99 ≤ 10 ms under the 3.2 load (loop-lag monitor); no inference, analytics or Parquet writes run on the loop (enforced by design review + a test that patches the heavy functions to assert they run off-loop) | CPU |
| 3.4 | Stream latency | Tick commit → client message receipt p95 ≤ 50 ms, p99 ≤ 100 ms on localhost at the initial configuration | CPU |
| 3.5 | Bandwidth | Steady-state per-client bandwidth at the initial configuration ≤ the budget derived from the encoding probe (architecture_comparison.md §2), and delta frames ≤ 35% of keyframe bytes when ≤ 30% of agents moved | CPU |
| 3.6 | Envelope integrity | Every message carries `schema_version, world_id, branch_id, seq, tick, server_time, kind, data_label`; `seq` strictly increasing per (world, branch, client) | CPU |
| 3.7 | Reconnect and resync | After a forced disconnect of 1–30 s, the client resumes from its last seq (ring-buffer replay) or receives a keyframe; the client's reconstructed state hash equals the server's render-state hash at the same tick; resync completes ≤ 1 s on localhost | CPU |
| 3.8 | Backpressure | A slow client's queue never exceeds its bound; on overflow it is dropped to the next keyframe and a `status` message says so; memory per client bounded (test with a client that reads at 1 msg/s) | CPU |
| 3.9 | Concurrent sessions | 4 worlds run concurrently on 4 vCPU with independent tick clocks; per-world throughput at 4 worlds reported (measured, no threshold until baseline) and no cross-session state leakage (test) | CPU |
| 3.10 | OpenAPI and typed client | `docs/game/openapi.json` regenerated in CI and diff-clean; generated TS client typechecks; a contract test round-trips each response model through Pydantic and the TS types | CPU |
| 3.11 | State separation | Authoritative sim state, learning state, render state, analytics state and history are separate modules/stores; a render snapshot type cannot be passed where a checkpoint is required (type-level + runtime test) | CPU |
| 3.12 | Server test coverage | pytest line coverage ≥ 85% on `server/` | CPU |

### Phase 4: Player controls and interventions

Owners: GODS-6 (validation, scheduling, recording), GODS-7 (controls UI).

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 4.1 | Capability-gated controls | The adapter declares a capability list; the API rejects any intervention outside it (422, typed error) and the UI only renders controls for declared capabilities | CPU |
| 4.2 | No agent instruction | An API audit test enumerates all routes and fails if any accepts an agent-directed action (move/act/say for a specific agent) | CPU |
| 4.3 | Documented boundary | An intervention scheduled for tick t is applied before tick t's step and recorded as a `WorldIntervention` row and an intervention event; region semantics half-open `(row0, col0, row1, col1)` as in contracts | CPU |
| 4.4 | Replay determinism | Same seed + same intervention log ⇒ identical event-log hash on the mock adapter, independent of wall-clock speed, pause/resume pattern and number of clients | CPU; INT on Eng 1 sim |
| 4.5 | Time controls | `step` advances exactly one tick; pause halts within one tick; speed changes alter only wall-clock rate | CPU |
| 4.6 | Intervention latency | UI action → applied at next tick boundary; acknowledgement visible ≤ 1 tick + 100 ms on localhost | CPU |
| 4.7 | Intervention provenance in analytics | Every Finding whose tick range overlaps an intervention lists it; Parallel Worlds comparisons show the intervention diff between branches | CPU |

### Phase 5: Event storage, genealogy, communication analytics

Owners: GODS-6 (event store), GODS-8 (genealogy, communication analytics), GODS-7 (explorer screens in a later wave).

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 5.1 | Append-only store | Parquet partitioned by world/branch; rows never rewritten; schema validated with `contracts.schemas.validate_table`; extra provenance columns (branch_id, run_id, experiment_id, seed, config_hash, sim/policy version, checkpoint ref) present | CPU |
| 5.2 | Write throughput without stalling | Sustained append ≥ 10× the event rate of the initial configuration measured on the mock adapter, from a writer process off the event loop; 3.2 still holds while writing | CPU |
| 5.3 | Query latency | Standard dashboard queries (counts by type per tick window, per-agent transfer totals, time-range scan) p95 ≤ 500 ms at 10⁷ events on 4 vCPU (the storage probe's measured timings are the baseline, architecture_comparison.md §5) | CPU |
| 5.4 | Telemetry granularity | Movement sampled/aggregated per configuration; all other event families stored in full; a configured experiment's required events are never sampled (test with a config that requires full movement) | CPU |
| 5.5 | Export | CSV/Parquet/JSON exports round-trip losslessly (Parquet) or within documented type coercions (CSV/JSON); exported files carry data_label and provenance | CPU |
| 5.6 | Genealogy correctness | On SYNTHETIC lineage fixtures with known trees (including extinctions and slot reuse where `born` and `terminated` co-occur): 100% exact parent, descendant, generation and extinction answers | CPU |
| 5.7 | Communication analytics calibration | On ≥ 200 random-symbol null fixtures at α = 0.05, the empirical false-positive rate of each "informative" test lies in the binomial 95% band [0.02, 0.08] (n = 200; command in §6) | CPU |
| 5.8 | Communication analytics power | On planted-protocol fixtures at the documented effect size and sample size, detection power ≥ 0.80 (estimated over 200 fixtures, SE ≈ 0.028) | CPU |
| 5.9 | Non-causal fixtures never promoted | Context-correlated-but-non-causal symbol fixtures: 0 of 200 promoted beyond "statistical pattern"; "candidate signaling protocol" is the strongest wording without intervention results | CPU |
| 5.10 | Consistency with Experiment 2 | SC, I(m; x_private), IC, one-step CIC and shuffle influence are computed with the definitions, Miller–Madow correction and per-run 1,000-permutation null of docs/learning/implementation_plan.md §3; when Engineer 2's implementation exists, both give the same values on a shared SYNTHETIC fixture (abs diff < 1e-6) | CPU; INT for CIC (needs frozen policies) |
| 5.11 | Analytics test coverage | pytest line coverage ≥ 85% on `emergence/` | CPU |

### Phase 6: Social, economic and technology analysis

Owner: GODS-8 (methods in analytics/methods.md).

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 6.1 | Community detection on planted partitions | NMI ≥ 0.9 vs ground truth at mixing μ ≤ 0.3 on 1k-node planted-partition graphs. Measured baselines are in architecture_comparison.md §6 (igraph `community_leiden` 1.000 at 1k and 10k; NetworkX Louvain 0.969–1.000); at μ = 0.5 only igraph Leiden held NMI 0.974, so the criterion is met by igraph Leiden, or by NetworkX Louvain at low mixing only. **Verified caveat:** under the CI interpreter (Python 3.11) NetworkX resolves to 3.6.1, whose `leiden_communities` raises `NotImplementedError` (dispatch stub with no backend; command in §8), so a Leiden criterion implies python-igraph (GPL, §7 D1) | CPU |
| 6.2 | Proximity-only fixture | Agents co-located with no real interactions: communities are *not* significant under the spatially controlled null; FPR in the binomial band of 6.x calibration (§6) | CPU |
| 6.3 | Reciprocity vs unilateral transfer vs geographic coincidence | Each fixture classified correctly at α = 0.05 with calibrated FPR on its nulls | CPU |
| 6.4 | Specialization vs geographic coincidence | Location-matched null: geographic-coincidence fixtures not flagged as specialization (FPR in band); planted division of labour detected with power ≥ 0.8 | CPU |
| 6.5 | Leadership wording | No UI or API string uses "leader", "alliance", "friendship", "trade route" or "currency" unless the Finding carries the required causal/validated evidence; string audit test | CPU |
| 6.6 | Assembly canonicalization | 100% of isomorphic relabelings of 1,000 random assemblies get the same canonical hash; WL-hash collisions on non-isomorphic pairs are resolved by an exact isomorphism check before two assemblies are counted as duplicates | CPU |
| 6.7 | Technology wording | "Technology" appears only on Findings with a measured functional advantage from a with/without comparison; recurring multi-part assemblies without it are "recurring assembly" | CPU |
| 6.8 | Analytics performance | Social analysis (graph build + community detection + 100 null rewirings) at 10k agents / 10⁶ interactions completes ≤ 120 s on 4 vCPU, off the event loop (baseline: graph probe) | CPU |

### Phase 7: Checkpoints, replay and branching

Owner: GODS-6 (orchestration, branch metadata), GODS-7 (timeline UI). Engineers 1 and 2 serialize their own state; we orchestrate.

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 7.1 | Checkpoint round trip | Restore at tick t, run N = 1,000 ticks ⇒ event-log hash identical to the uninterrupted run (mock adapter, frozen policy, single-threaded CPU); with continued learning, equality within Engineer 2's R-10 tolerance | CPU; INT |
| 7.2 | Manifest completeness | Checkpoint manifest references physical state, agent biological state, sim RNG, neural params, optimizer, recurrent carry, genetics, curriculum, analytics cursor, pending interventions; restore refuses a manifest with a missing required ref | CPU (mock owners); INT |
| 7.3 | Branch metadata | Branch tree keeps parent checkpoint, interventions since fork, name, creation time; safeguarded deletion refuses while children exist unless forced, and forced deletion is logged | CPU |
| 7.4 | Branch init time | Fork at map 128², 1k agents ≤ 5 s on the mock adapter (measured and reported; INT number reported separately) | CPU; INT |
| 7.5 | Replay | Timeline scrub to any recorded tick reconstructs a render state equal to the stored keyframe + events at that tick (hash) | CPU |
| 7.6 | Checkpoint overhead | Storage per checkpoint and per 10⁴ ticks of history measured and documented for the reference grid | CPU |
| 7.7 | Render snapshot is never a checkpoint | Type-level and API-level test (see 3.11) | CPU |
| 7.8 | Synchronized comparison | Two branches play side by side at the same tick; metric comparison shows per-branch values with CIs only when ≥ 2 independent worlds per branch exist, else "single world: descriptive only" | CPU |

### Phase 8: Research UI, game modes, optimization, integration

Owners: all Engineer 3 threads.

| # | Criterion | Threshold | Scale |
|---|---|---|---|
| 8.1 | E2E: Genesis flow (Playwright) | Create world → watch → open inspector → see observed events in feed → pause/step → checkpoint; on mock, then on the real stack | CPU; INT |
| 8.2 | E2E: Sandbox flow | Apply each declared intervention → see it applied at the next boundary → see it in the history and in Findings provenance | CPU; INT |
| 8.3 | E2E: Parallel Worlds flow | Fork 3 branches from one checkpoint with different interventions → run → synchronized comparison → export | CPU; INT |
| 8.4 | E2E: Research lab flow | Configure an experiment with n worlds per arm and controls → run → export metrics → reproduce the analysis from the export with one documented command | CPU |
| 8.5 | Headless training unaffected | Engineer 2 training throughput with server + client attached (sampled render stream) ≥ 95% of headless throughput, same config | INT (CPU) |
| 8.6 | Real-sim swap | Replacing the mock adapter with Engineer 1's adapter needs no client change; contract tests pass | INT |
| 8.7 | Profile-driven optimization | Before/after measurements for each optimization in benchmarks/; documented limits (max population at ≥ 30 FPS on R1, max worlds per machine) | CPU; REP-HW |
| 8.8 | Reproducible commands | Install, run app, run with mock data, connect real sim, tests, benchmarks: each documented command runs on a fresh machine | CPU |
| 8.9 | Known limitations doc | Lists every REP-HW criterion not yet measured and every INT criterion measured only on mocks | — |

## 3. Game modes: first release (Genesis, Sandbox, Parallel Worlds)

Brief §21 sets the first release to Genesis, Sandbox and Parallel Worlds, with discoveries only when backed by observed behavior and no scripted progression. The design lessons behind this section are in prior_art.md (synthesis sections).

The core honesty problem is that most runs will show little: the learning-side literature review predicts that under individual rewards most runs develop no functional communication (docs/learning implementation_plan, Exp 2), and CPU-scale runs can only confirm large effects (n = 10 runs per arm detects d ≈ 1.32 at 80% power). A god game whose fun depends on civilization appearing would have to lie. So each mode is designed so that observed survival, death, migration, lineage dynamics and the player's own environmental experiments are the content, and statistical discoveries are rare, earned events.

### 3.1 Genesis

**Loop.** The player generates a world (seeded terrain, climate, resources), seeds a founding population (random-init policies or a labeled baseline), and watches. Controls: time (pause, step, speed), camera, inspector, overlays, checkpoints.

**What it shows.** The world view, the observed event feed (births, deaths, consumption, transfers, emissions as spatial ripples without meanings), population and lineage charts, and a Discoveries panel that starts empty.

**Honest when nothing emerges.**
- The feed is made only of observed events (level 1), so it is never empty while agents live; extinction is shown as an outcome with its cause chain (starvation, hazard), not hidden.
- The Discoveries panel lists the tests being run and their status: "Signalling: not detected (per-world permutation test, 1 world, 14,200 emissions, α = 0.05)". A single world can only support descriptive and statistical-pattern claims; validated claims need controlled replicates and the panel says so.
- Milestones are observational facts, not achievements unlocked by script: "first birth", "lineage reached generation 10", "population survived a drought". They are generated from events with a fixed definition; there is no scripted tech tree or stage progression.
- No storyteller authors behavior. An optional "environment director" may schedule environmental events (droughts, seasons) for pacing; each is a logged `WorldIntervention`, it is off by default, and any Finding overlapping its ticks lists it as a confound.

### 3.2 Sandbox

**Loop.** Genesis plus the declared intervention set: terrain edits, resource add/remove, temperature, moisture, cycles, barriers, isolation/connection of regions, supported hazards, permitted evolutionary parameters. Everything goes through the authoritative backend at tick boundaries and is recorded.

**Honest when nothing emerges.**
- The player's interventions are the experiment's independent variables, so the mode always produces a legible cause→effect story at the observed level: "after the barrier at tick 4,100, region B's population fell 38%". These are labeled *observed* (a before/after description of one world), not *causal*: one world has no counterfactual. The UI offers "fork and compare" (Parallel Worlds) as the way to get a counterfactual.
- Controls the backend does not support are absent, not faked.
- Undo is restore-from-checkpoint, which keeps the history honest (the abandoned timeline remains a branch).

### 3.3 Parallel Worlds

**Loop.** Fork one checkpoint into branches (for example A reduced food, B abundance, C isolation), run them independently, watch side by side, compare metrics, export.

**Honest by construction.** Parallel Worlds is the mode where the game's comparison *is* an experiment, so its UI follows the methods doc:
- The unit is the branch/world. With one world per branch the comparison panel shows "descriptive: 1 world per branch" and no p-values. With k ≥ 2 independent worlds per branch (independent seeds forked from replicated checkpoints) it shows effect sizes with bootstrap CIs over worlds and, at the pre-declared n, a test with Holm correction across the panel's metrics.
- The panel states the minimum detectable effect for the current n (from the same power calculation the learning plan uses), so "no difference detected" reads as "inconclusive at this n" when appropriate, not as "no effect".
- Branch differences are only the recorded interventions; the panel lists them, so the player sees exactly what was manipulated.
- Frozen-policy vs continued-learning branches are labeled, because they answer different questions.

### 3.4 Later modes (not in the first release)

Survival, Isolation, First Contact and Research Laboratory reuse the same pieces: Isolation and First Contact are Parallel-Worlds templates (barrier, then barrier removal with cross-population analytics such as cross-play and protocol divergence from Exp 2 H2.5); Survival is Sandbox with a hazard schedule; Research Laboratory exposes the experiment configuration, controls and exports directly (Phase 8.4). None of them adds scripted progression.

## 4. Testing and benchmarking summary

| Layer | Tool | Target |
|---|---|---|
| Client logic | Vitest | ≥ 80% line coverage on engine/state/data (2.14) |
| Client E2E | Playwright (headless Chromium, software GL) | rendering smoke, selection, camera, overlays, timeline, dashboards, error states, reconnection, 10k-agent render, accessibility basics; Genesis/Sandbox/Parallel Worlds/Research flows (8.1–8.4) |
| Server | pytest + httpx + websockets | ≥ 85% coverage (3.12); lifecycle, validation, scheduling, WS sync, backpressure, concurrency, checkpoint/branch |
| Analytics | pytest + fixtures | ≥ 85% coverage (5.11); FPR in binomial band, power ≥ 0.8 on planted fixtures, canonicalization invariance, genealogy exactness |
| Benchmarks | benchmarks/{client,server,emergence} | FPS + frame-time distribution, CPU, browser memory, snapshot size, WS bandwidth, event throughput, query latency, concurrency, branch init, checkpoint overhead, on the §0.2 grid |

## 5. Contract review findings (input to criterion 1.2)

Read against contracts 0.1.0 on eng2/learning. These are questions for Engineers 1 and 2, routed through the Captain; none is changed by this PR.

1. **Provenance columns.** `SimulationEvent`, `BirthEvent` and `WorldSnapshot` have `world_id` but no `branch_id`, `run_id`, `experiment_id`, `seed` or `config_hash` (brief §12). `validate_table` allows extra columns after the contract columns, so the event store can append them, but they should be standardized (column names and types) in the contract so analytics and exports agree.
2. **Communication recipients.** An `emit` `SimulationEvent` records the sender; the receiver set (which agents got the symbol in `received_signals` at t+1) is needed for sender–receiver graphs, IC and CIC. Either the payload carries the recipient ids, or analytics reconstructs them from positions and the delivery rule (range R, at most M nearest). The contract should say which; reconstruction is fragile if the delivery rule changes.
3. **Lineage on snapshots.** Lineage colors need a lineage/root id per living agent. It is derivable from `BirthEvent.parent_id` chains, but a client joining mid-run needs either a lineage column in `WorldSnapshot` or a genealogy endpoint. Note: lineage must never enter observations (contracts R-29); this is a render/analytics field only.
4. **Event vocabulary.** `event_type` and `intervention_type` vocabularies are "owned by Engineer 1" / "Engineers 1 and 3" and not yet defined. Engineer 3 needs a provisional vocabulary covering §12 (including attach/detach and environment change) for the mocks, marked provisional.
5. **Slot reuse.** The GODS-3 open question (can a slot have `terminated` and `born` at the same tick) is answered in CHANGELOG item 5 (yes, `born` may co-occur with `terminated`), so genealogy keys on `(world_id, agent_id)`, never on slot.
6. **`data_label` coverage.** `data_label` is a contract column only on `TrainingMetric`; `SimulationEvent`, `BirthEvent`, `WorldSnapshot` and `WorldIntervention` accept it only as an extra column. Our writers must add it themselves, or the contract should make it mandatory, because criterion 1.5 depends on it.
7. **Symbol identity in events.** The `emit` payload has no defined symbol key, and `AgentAction`/`received_signals` are not in the Parquet tables. Communication analytics needs the emitted symbol per event and (see 2) the recipient set; neither can be rebuilt from positions alone.
8. **Object identity for assemblies.** Technology detection needs a `payload.object_id` and an assembly (compose/attach) event; the current vocabulary cannot express a multi-part object's composition history.
9. **Snapshot size.** `WorldSnapshot` stores `terrain [H][W]` and `resources [H][W][R]` per row as nested lists. Good for archival, wasteful for streaming: the stream should send terrain once per keyframe and resources as quantized deltas (architecture_comparison.md §2), with the Parquet table as the archival form.

## 7. Open decisions and cross-thread needs

None of these is Engineer 3's to settle alone; they go through the Captain.

| # | Decision or need | Owner | Recommendation |
|---|---|---|---|
| D1 | Graph-library licence: python-igraph and leidenalg are GPL, the repository has no LICENSE file, and the crew stack names NetworkX only. Criterion 6.1 (Leiden) and 6.8 (null-model speed) are hard to meet without igraph | **Resolved 2026-12-06 (Captain):** GPL is acceptable for this open-source project. `igraph` goes in the `analytics` extra only (never the core dependency set), imported lazily with a clear error naming the extra; NetworkX stays the default graph layer; the BSD-only Louvain fallback stays implemented and configurable; `leidenalg` is not needed. Action for the Foundation thread / GODS-8: add `igraph` to the extra and a notices entry when it lands. Recorded in analytics/methods.md §B8.2 and architecture_comparison.md §8 | — |
| D2 | New dependencies implied by architecture_comparison.md (`msgpack`, `duckdb`, `polars`, `igraph`; JS `pixi.js`, `zustand`, `@msgpack/msgpack`, `apache-arrow`) | Captain (root pyproject is the Foundation thread's; GODS-6 already added server/analytics extras) | Add only what a phase uses, versions pinned in CI |
| D3 | The Exp 2 pre-registered per-run time-permutation null is miscalibrated on autocorrelated data (FPR 1.000 in a SYNTHETIC check; analytics/methods.md §A2.2), and H2.4's "≥ 7/10 runs" rule inherits it | Engineer 2 (GODS-4), before final seeds 1000+ | Run the episode-level permutation (32 eval episodes per run) beside the pre-registered null and require both to pass; the engine reports both |
| D4 | One-step CIC goes to zero for confident speakers (methods.md §A3.1), so H2.3 can fail for a well-communicating population; H2.3 also asks CIC to beat a "permutation null" that is undefined for exact policy probabilities | Engineer 2 (GODS-4) | Report speaker entropy and CIC_marg beside CIC, and define the CIC null explicitly before final runs |
| D5 | CIC and shuffle influence need frozen-policy access and a harness output table | Engineer 2 (GODS-4) | Export per-state listener action distributions under symbol interventions so analytics does not re-implement the policy |
| D6 | Provisional event vocabulary for the mock adapters | Engineers 1 and 2, via the Captain | Engineer 3 proposes a provisional list on the mocks, marked provisional, until Eng 1 defines the authoritative one |

## 8. Commands behind numbers in this document

- Binomial 95% band for FPR calibration with n null fixtures at α = 0.05: `uv run --with scipy python -c "from scipy.stats import binom; [print(n, binom.ppf(0.025,n,0.05)/n, binom.ppf(0.975,n,0.05)/n) for n in (200,500,1000)]"` → n=200: [0.02, 0.08]; n=500: [0.032, 0.07]; n=1000: [0.037, 0.064].
- Standard error of a power estimate of 0.8 from 200 fixtures: √(0.8·0.2/200) ≈ 0.028.
- Minimum detectable effects at n = 5/10/20 runs per arm (d ≈ 2.02/1.32/0.91 at α = 0.05, 80% power) are quoted from docs/learning/implementation_plan.md §0 with its command.
- All probe-derived baselines: architecture_comparison.md, each with its command, seed, library versions and machine description.
- NetworkX Leiden under the CI interpreter: `uv run -q --python 3.11 --with networkx==3.6.1 python -c "import networkx as nx; G=nx.karate_club_graph(); print(nx.__version__); print(len(nx.community.leiden_communities(G, seed=0)))"` → `3.6.1`, then `NotImplementedError: 'leiden_communities' is not implemented by 'networkx' backend`; `louvain_communities` on the same graph returns 4 communities.
- Analytics fixtures, estimator checks and calibration gates: scripts under `../analytics/probes/` with saved outputs in `../analytics/probes/outputs/`.
