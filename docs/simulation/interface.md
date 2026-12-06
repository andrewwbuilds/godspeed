# Simulation interface

These are the engine's native types. The cross-team contract is CONTRACT_V0 in
`contracts/` (proposed by Engineer 2, schema 0.1.0). See "Relation to
CONTRACT_V0" below for how the two line up.

* `simulation/spec.py`: constants and enumerations (action codes, directions, item kinds,
  materials, terrain, event types, observation channel and feature layouts).
* `simulation/types.py`: `NamedTuple` PyTrees for `Observation`, `AgentAction`,
  `Transition`, `SimulationEvent`, `BirthEvent`, `WorldSnapshot` and
  `WorldIntervention`.

Neither module imports JAX.

## Key semantics

| Topic | Rule |
| --- | --- |
| Identity | `agent_id` is persistent and never reused. Array slots are reused after deaths. |
| Invalid values | `INVALID_ID = -1` for absent ids, targets and padding. `NO_SYMBOL = 16` for "no message". |
| Directions | Always relative to the actor's orientation (`HERE, FORWARD, RIGHT, BACK, LEFT`). |
| Targets | `target_id` indexes the actor's own `nearby_agents` rows (used only by `TRANSFER`). Object actions address the tile in `direction`. |
| Signal timing | A symbol emitted at tick `t` is observable no earlier than tick `t+1`. |
| Birth/death | A slot freed by a death is never refilled in the same tick. `Transition.born` marks a new agent, so reset its recurrent state. Offspring never inherit recurrent memory. |
| Masks | Masks use only observable information. The simulation re-validates every action and is the authority on physical validity. |
| Privileged data | `WorldSnapshot` is global state for rendering and analytics only. Never feed it to decentralised policies. |

## Functional environment API

```python
from simulation import env, WorldConfig

cfg = WorldConfig()                        # static, hashable
state = env.reset(cfg, rng)                # rng: jax.random.PRNGKey
obs = env.observe(cfg, state)              # Observation
state, transition, events, births = env.step(cfg, state, actions, rng)
snapshot = env.get_snapshot(cfg, state)    # WorldSnapshot
state = env.apply_intervention(cfg, state, intervention)
checkpoint = env.serialize(cfg, state)     # dict of numpy arrays + metadata
cfg, state = env.restore(checkpoint)
```

There are batched (`vmap`) and jitted versions for multiple worlds:
`env.batch_reset`, `env.batch_observe` and `env.batch_step`.

`apply_inheritance(cfg, state, slots, traits, genome_ids)` lets the learning
engine set offspring traits and genome references after a `BirthEvent`.

## Relation to CONTRACT_V0

The simulation adopts **CONTRACT_V0** (Engineer 2's `contracts/`, schema 0.1.0)
at its boundary through `simulation/contract_v0.py`. The physics keeps its
native primitives, and the adapter translates both ways. Observations,
masks, actions and `StepInfo` produced through the adapter pass
`contracts.check_observation`, `check_action` (with masks) and
`check_step_info` (see `tests/simulation/test_contract_v0.py`).

| Topic | Engine (native) | CONTRACT_V0 | Adapter |
| --- | --- | --- | --- |
| Frame | Egocentric, rotated by orientation | North-up, absolute | Orientation pinned to NORTH, so native FORWARD/RIGHT/BACK/LEFT = N/E/S/W |
| Directions | 5 relative | 9 absolute | Diagonals are always masked |
| Action types | 15 primitives | 8 types | Mapping documented in the module docstring. MANIPULATE+parameter covers PUSH, ATTACH, DETACH, MODIFY. ATTACK is masked (no physics yet). |
| Missing in V0 | REST, REPRODUCE, WRITE, READ | (none) | Used automatically if the contract defines them (proposed amendment). Until then, reproduction is not reachable through V0. |
| Targets | Nearby agents index (TRANSFER) | Agents + objects, NO_TARGET = Ka + Ko | Object targets are resolved to the orthogonally adjacent tile they occupy |
| Sizes | `WorldConfig` | `ContractConfig` | `contract_config(cfg)`: V0 defaults except grid_channels = 23, bio_dim = 12, num_parameters = 8 |
| Step info | `Transition` | `StepInfo` | Derived. `born` at reset is True for all, and never co-occurs with `terminated` afterwards |
| Events | Fixed buffers | Parquet rows | `events_to_v0_records`, `births_to_v0_records`, `snapshot_to_v0_record`, `intervention_from_v0` |
