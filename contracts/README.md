# contracts/ — learning-side contract, schema 0.2.0

> **Status: PROPOSAL from Engineer 2 (Neural Intelligence & Emergent Learning), awaiting review
> by Engineer 1 (World Simulation) and Engineer 3 (Engine, Visualization & Analytics).**
> It implements the Captain's CONTRACT_V0 (2026-12-05). Nothing here is final until Engineers 1
> and 3 sign off; every change is recorded in [CHANGELOG.md](CHANGELOG.md).

Code: `config.py` (sizes, enums, sentinels), `types.py` (flax.struct pytrees), `validation.py`
(host-side checks), `schemas.py` (Parquet schemas and I/O).

```python
import contracts as c
cfg = c.ContractConfig()                 # all sizes; defaults = CONTRACT_V0
obs = c.zeros_observation((W, A), cfg)   # valid empty observation
c.check_observation(obs, cfg)            # raises c.ContractError; returns batch shape
ok = c.action_is_valid(action, obs.action_mask)   # jit-safe bool [W, A]
```

## Conventions

- Every field is a JAX array. Batch axes lead: `[W worlds, A agent slots, ...]`. Validators
  accept any leading batch shape and check the trailing (per-slot) shape exactly.
- Grid coordinates are `(row, col)`; row grows south, col grows east. Directions `0..7` are
  `N, NE, E, SE, S, SW, W, NW`, `8 = NONE` (`contracts.DIRECTION_DELTAS`).
- JAX default precision: floats are `float32`, ints `int32` (x64 stays disabled; see CHANGELOG).
- All sizes live in one frozen dataclass `ContractConfig`. Derived: `num_targets = Ka + Ko + 1`,
  `no_target = Ka + Ko` (24 by default), `num_emitted_symbols = 17`, `view_radius = G // 2`.

## Sentinels and enums

| name | value | meaning |
|---|---|---|
| `NO_MESSAGE` | 16 | `received_signals` slot holds no message |
| `SILENT` | 16 | `emitted_symbol` value for "emit nothing" (no energy cost) |
| `NO_TARGET` | `Ka + Ko` (24) | `target_id` value for "no target" (`cfg.no_target` for non-default sizes) |
| `DIRECTION_NONE` | 8 | no direction |
| `ActionType` | `NOOP=0, MOVE=1, CONSUME=2, PICKUP=3, DROP=4, GIVE=5, ATTACK=6, MANIPULATE=7, REST=8, REPRODUCE=9, WRITE=10, READ=11` | 8–11 proposed in 0.2.0 by Engineer 1 |

## Observation (per agent slot)

| field | dtype | shape (default) | meaning |
|---|---|---|---|
| `spatial_grid` | f32 | `[G, G, C]` = `[11, 11, 8]` | egocentric local grid, agent at centre `[G//2, G//2]`, row 0 = north. Channel meanings are documented per environment (mock: `mocks/README.md`). |
| `biological_state` | f32 | `[B]` = `[8]` | internal state, normalised to ~[0, 1]. Recommended slots: 0 energy, 1 hydration, 2 health, 3 age_norm; 4–7 environment-documented. Environments must document every slot they use. |
| `inventory` | f32 | `[I]` = `[8]` | per item type count, normalised by capacity |
| `nearby_agents` | f32 | `[Ka, Fa]` = `[8, 16]` | other visible agents, nearest first. Features are physical/visible only (relative position, visible state). **No agent_id, no lineage id, no group id.** |
| `nearby_agents_mask` | bool | `[Ka]` | valid rows of `nearby_agents`; invalid rows are all zeros |
| `nearby_objects` | f32 | `[Ko, Fo]` = `[16, 16]` | visible objects/resources, nearest first |
| `nearby_objects_mask` | bool | `[Ko]` | valid rows of `nearby_objects`; invalid rows are all zeros |
| `received_signals` | i32 | `[M]` = `[8]` | symbols `0..15` received this tick, nearest sender first, `16 = NO_MESSAGE` padding |
| `received_signal_features` | f32 | `[M, Fs]` = `[8, 4]` | permitted sender info per received symbol: `[dx / R, dy / R, dist / R, 1.0]` (rows, cols relative to receiver; R = comm range; last = valid flag). No identity. Zero where `NO_MESSAGE`. |
| `action_mask` | `ActionMask` | see below | per-head validity computed by the simulation |

## AgentAction (per agent slot, all int32 scalars)

| head | size (default) | meaning |
|---|---|---|
| `action_type` | 12 | `ActionType` |
| `target_id` | `Ka + Ko + 1` = 25 | `0..Ka-1` index into this tick's `nearby_agents`; `Ka..Ka+Ko-1` index into `nearby_objects` (offset by Ka); `Ka+Ko` = `NO_TARGET` |
| `direction` | 9 | `Direction` |
| `parameter` | `P` = 4 | discretised amount/intensity; meaning per action type documented by the environment |
| `emitted_symbol` | 17 | `0..15` arbitrary symbols with no predefined meaning, `16 = SILENT` |

`target_id` indexes the observation the action was chosen from (obs at tick t). The simulation
resolves it to an entity; the policy never sees entity ids.

REPRODUCE is an action from 0.2.0 (requested by Engineer 1). It is an attempt: the simulation
checks physical eligibility (energy, maturity, cooldown, free tile, free slot) and charges the cost.

## ActionMask

| field | shape | conditional on action_type? |
|---|---|---|
| `action_type` | `[8]` | no |
| `target_id` | `[8, Ka+Ko+1]` | yes: row k used when `action_type == k` |
| `direction` | `[8, 9]` | yes |
| `parameter` | `[8, P]` | yes |
| `emitted_symbol` | `[17]` | no (an agent may emit a symbol together with any action) |

Guarantees (checked by `check_action_mask`): every row of every head has at least one valid
entry. The defaults NOOP (action_type 0), NO_TARGET, NONE, parameter 0 and SILENT are always
valid in rows whose action type does not use that head, in rows of invalid action types, and in
empty (dead) slots. A policy samples `action_type`, then masks the conditional heads with the
sampled row, so no probability mass falls on invalid actions. Masks must not leak information
that is absent from the observation (e.g. "CONSUME valid" must not reveal hidden food).

## StepInfo (per agent slot, returned with every observation)

The simulation returns no reward. `reward` is computed by learning-side code
(`learning/rewards.py`) from these primitive quantities so reward variants are swappable.

Occupant fields describe the agent in the slot **in the returned observation obs_{t+1}**:

| field | dtype | meaning |
|---|---|---|
| `alive` | bool | slot holds a living agent in obs_{t+1} |
| `agent_id` | i32 | unique within its world forever, never reused, separate from slot index; `-1` for empty slots. Global key = `(world_id, agent_id)`. |
| `born` | bool | a new agent occupies the slot starting with obs_{t+1} (also true for every agent at reset) |
| `energy` | f32 | occupant energy (0 for empty slots) |
| `age` | i32 | ticks since the occupant's birth (0 for empty slots) |

Transition fields describe the transition obs_t → obs_{t+1} **of the agent that acted at t** in
that slot (the previous occupant if `born` is also set):

| field | dtype | meaning |
|---|---|---|
| `terminated` | bool | the acting agent died during this transition (true terminal: no bootstrap) |
| `truncated` | bool | time limit reached while the acting agent was alive (bootstrap from V(final obs)) |
| `energy_delta` | f32 | energy change of the acting agent over the transition (death clamps energy to 0) |
| `food_consumed` | f32 | resource units the acting agent ate this tick |

Rules for learners:
- A transition (obs_t, a_t) is valid iff the slot was `alive` in obs_t.
- `terminated` and `truncated` are exclusive. `born` may co-occur with either (e.g. in an
  auto-resetting step, or if a simulation re-fills a slot in the same tick); in that case
  obs_{t+1} belongs to the newborn and must not be used to bootstrap the previous occupant.
- GAE must cut the trace at `terminated | truncated | born`; never bootstrap across a death into
  a newborn in the same slot. Recurrent state resets (zeros or inherited init) when `born`.

## Communication

A symbol emitted at tick t is delivered in `received_signals` of obs_{t+1} to living agents
within range R (environment config, Chebyshev distance by default) of the sender, excluding the
sender. At most M symbols are received per agent, nearest sender first (ties broken by sender
slot). Each non-silent emission costs energy (environment config). Delay, range and cost are
config values that environments must document.

## Events (Parquet, for Engineer 3)

All event tables carry `schema_version = "0.2.0"` as a column and in the Parquet key-value
metadata (`contract`, `schema_version`). `payload`/`parameters` are flat dicts encoded as a
JSON object string (`schemas.encode_payload`). Locations are `fixed_size_list<float32, 2>`
`(row, col)`. Use `schemas.to_table / write_table / read_table`; `validate_table` allows extra
columns (e.g. `data_label`) after the contract columns.

**SimulationEvent**

| column | type | null | meaning |
|---|---|---|---|
| schema_version | string | no | "0.2.0" |
| world_id | int32 | no | world index within a run |
| tick | int64 | no | tick at which the event happened |
| event_type | string | no | e.g. `death`, `consume`, `give`, `attack`, `emit` (vocabulary owned by Engineer 1) |
| agent_id | int64 | yes | acting agent |
| target_id | int64 | yes | target agent id (not the observation index) |
| location | fixed_size_list<float32,2> | yes | (row, col) |
| payload | string | no | flat JSON dict |

**BirthEvent**

| column | type | null | meaning |
|---|---|---|---|
| schema_version | string | no | "0.2.0" |
| world_id | int32 | no | added (see CHANGELOG) |
| tick | int64 | no | added (see CHANGELOG) |
| parent_id | int64 | yes | null for spontaneous/initial births |
| offspring_id | int64 | no | agent_id of the newborn |
| parent_genome_id | int64 | yes | null when there is no parent genome |
| offspring_slot | int32 | no | slot index the newborn occupies |

**WorldSnapshot**

| column | type | meaning |
|---|---|---|
| schema_version | string | "0.2.0" |
| world_id | int32 | |
| tick | int64 | |
| terrain | list<list<int32>> | `[H][W]` terrain codes (environment-documented) |
| resources | list<list<list<float32>>> | `[H][W][R]` resource amounts per type |
| agent_ids | list<int64> | living agents |
| agent_positions | list<fixed_size_list<float32,2>> | aligned with agent_ids |
| agent_visual_states | list<list<float32>> | aligned with agent_ids; environment-documented features |
| object_states | list<list<float32>> | environment-documented |
| population | int32 | number of living agents |

**WorldIntervention**

| column | type | null | meaning |
|---|---|---|---|
| schema_version | string | no | "0.2.0" (added) |
| world_id | int32 | no | |
| scheduled_tick | int64 | no | |
| intervention_type | string | no | vocabulary owned by Engineers 1 and 3 |
| region | fixed_size_list<int32,4> | yes | `(row0, col0, row1, col1)`, half-open; null = whole world |
| parameters | string | no | flat JSON dict |

**TrainingMetric** (added, learning → Engineer 3; long format, one row per metric value)

| column | type | null | meaning |
|---|---|---|---|
| schema_version | string | no | "0.2.0" |
| run_id | string | no | independent run identifier (the experimental unit) |
| seed | int64 | no | run seed |
| world_id | int32 | yes | null for run-level aggregates |
| update_step | int64 | no | optimiser update index |
| env_steps | int64 | no | cumulative environment steps (world-ticks × slots) |
| wall_time_s | float64 | no | seconds since run start |
| metric | string | no | metric name |
| value | float64 | no | metric value |
| data_label | string | no | `REAL` or `SYNTHETIC` |
