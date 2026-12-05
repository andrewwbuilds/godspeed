# contracts/ changelog

Status: **PROPOSAL from Engineer 2, awaiting Engineers 1 and 3.** Every change to contracts/
is recorded here with its author and reason.

## 0.1.0 — 2026-12-05 (Engineer 2 Foundation thread, GODS crew)

Initial implementation of the Captain's CONTRACT_V0 as flax.struct pytrees, validators and
Parquet schemas. Decisions where CONTRACT_V0 was silent or underspecified:

1. **`action_mask` is an `ActionMask` struct, not a dict.** Same five keys, same shapes; a
   struct gives typed field access and is still a pytree.
2. **`emitted_symbol` mask is unconditional** (`[17]`), since speaking is orthogonal to the
   physical action. `target_id`, `direction`, `parameter` are `[8, head]` conditional masks as
   specified.
3. **Row guarantee made precise:** in rows of action types that do not use a head, in rows of
   invalid action types and in empty slots, exactly the defaults (NO_TARGET / NONE /
   parameter 0) are valid. `parameter` has no sentinel in v0, so index 0 is the guaranteed entry.
4. **Masks must not leak hidden information** (rule added).
5. **`StepInfo` struct added** carrying the per-slot primitives: `alive, agent_id, born, energy,
   age` (occupant of obs_{t+1}) and `terminated, truncated, energy_delta, food_consumed`
   (transition of the agent that acted at t). This split resolves the ambiguity of a slot that
   dies and is refilled: `born` may co-occur with `terminated` or `truncated`, and
   `terminated` and `truncated` are exclusive. No reward field: rewards are learning-side.
6. **`agent_id` is int32**, unique within a world, `-1` for empty slots; the global key is
   `(world_id, agent_id)`. JAX x64 stays disabled for speed and default compatibility. In
   Parquet, ids are widened to int64.
7. **`born` is true for every agent at reset**, so recurrent state initialisation uses the same
   code path as births.
8. **`received_signal_features` layout fixed** to `[dx/R, dy/R, dist/R, valid]` (Fs = 4),
   nearest sender first, ties by sender slot; range uses Chebyshev distance by default.
9. **`target_id` indexes the observation at tick t**; object targets are offset by Ka.
10. **Grid convention:** `(row, col)`, row grows south; directions `N, NE, E, SE, S, SW, W, NW,
    NONE`.
11. **Events:** `payload` / `parameters` are JSON-object strings (Parquet has no flat
    heterogeneous dict type). `BirthEvent` gained `schema_version`, `world_id`, `tick` and
    `WorldIntervention` gained `schema_version`, because without them rows cannot be joined
    across worlds or time. `location` is `(row, col)` float32 so continuous positions fit.
    `WorldSnapshot` arrays are nested lists (`terrain [H][W]`, `resources [H][W][R]`).
12. **`TrainingMetric` schema added** (long format) so Engineer 3 can ingest learning metrics,
    with a mandatory `data_label` (`REAL` / `SYNTHETIC`).
