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

| Topic | Engine (native) | CONTRACT_V0 | Plan |
| --- | --- | --- | --- |
| Action types | 15 primitives (spec section 7) | 8: NOOP, MOVE, CONSUME, PICKUP, DROP, GIVE, ATTACK, MANIPULATE | Map V0 to native in an adapter. MANIPULATE+parameter covers PUSH/ATTACH/DETACH/MODIFY. REPRODUCE, REST, WRITE and READ have no V0 equivalent and need a contract amendment. ATTACK has no physics yet. |
| Directions | 5, relative to orientation | 9 absolute compass directions | The adapter converts absolute to relative. Diagonal moves are masked until the engine supports them. |
| Targets | Index into nearby agents (TRANSFER only) | Index into agents + objects, NO_TARGET = Ka + Ko | The adapter maps object targets to the tile direction they occupy. |
| No-message sentinel | 16 | 16 | Same. |
| Step info | `Transition` (died/born split) | `StepInfo` (occupant / transition split) | The adapter derives StepInfo from Transition. |

