# Implementation plan: world simulation (Engineer 1)

Status legend: done / in progress / planned. Each milestone is a separate PR,
stacked in order.

| Phase | Scope | Status | Acceptance criteria |
| --- | --- | --- | --- |
| 1 | Engine-native interface (`simulation/spec.py`, `simulation/types.py`) | done | Constants and PyTree types import without JAX. Sentinels are disjoint from valid ranges. |
| 1b | CONTRACT_V0 alignment: adapter in `simulation/` plus a proposed contract amendment for missing primitives | adapter done; amendment proposed | Engineer 2's mock-env tests pass against the real engine through the adapter. The amendment is reviewed by Engineers 2 and 3. |
| 1-2 | Deterministic grid world: generation, ecology, movement, observations, biology | done | Same seed gives identical worlds and trajectories. 32-256 maps generate. Observations match `observation_spec`. Leakage tests pass. |
| 3 | Reproduction, death, events, persistence | done | Slot never reused in the death tick. Births never create energy. Checkpoint restore continues bit for bit. Events export to JSON. |
| 4 | Materials, objects, joints, pushing, rafts, tools, shelter | done (first version) | Mineral mass conserved over 300 random ticks. Unique-object contention has a single winner. Attached groups move rigidly only when force exceeds friction. |
| 5 | Vectorisation and multi-world execution | done (first version) | `batch_*` matches single-world execution. Benchmarks recorded (CPU). |
| 5b | Optimisation pass | planned | Same tests pass, and 128x128 world ticks/s at least 2x the current CPU baseline. |
| 6 | Integration with the learning engine and engine/analytics, stress tests, docs | in progress | Engineer 2 runs PPO on `env.batch_step` without touching `simulation/`. Engineer 3 renders snapshots and events. The 5,000-tick stability test passes in CI. |

## Dependencies and coordination

* **Engineer 2**: trait bounds (`WorldConfig.trait_*`), the
  `apply_inheritance` call after each `BirthEvent`, reward signals from
  `Transition`, and the communication ablation hooks.
* **Engineer 3**: snapshot and event formats, the intervention API, and nesting
  the world checkpoint into full session checkpoints.
* Any change to `contracts/` bumps `SCHEMA_VERSION` and goes through a
  separate PR.
