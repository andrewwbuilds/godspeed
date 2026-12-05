# Shared integration contracts

Status: **proposal v1** from Engineer 1 (world simulation). Open for review by
Engineers 2 and 3. Please comment on the PR before we build more on top of it.

* `spec.py`: constants and enumerations (action codes, directions, item kinds,
  materials, terrain, event types, observation channel and feature layouts).
* `types.py`: `NamedTuple` PyTrees for `Observation`, `AgentAction`,
  `Transition`, `SimulationEvent`, `BirthEvent`, `WorldSnapshot` and
  `WorldIntervention`.

The module has no runtime dependencies (it doesn't import JAX), so any
workstream can import it.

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

## Functional environment API (implemented in `simulation/`)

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

## Changing a contract

Bump `SCHEMA_VERSION` for any change to shape, dtype or semantics, describe it
in the PR, and get a review from the owners of the other workstreams.
