# Integrating with the world simulation

Audience: Engineer 2 (learning) and Engineer 3 (game engine, visualisation,
analytics). The engine's native interface types are in `simulation/spec.py`
and `simulation/types.py` (see [interface.md](interface.md)). Alignment with
the shared CONTRACT_V0 in `contracts/` (Engineer 2's proposal) is tracked in
interface.md and will be delivered as an adapter plus a separate contracts PR.

## Install and run

```bash
python -m venv .venv && . .venv/bin/activate
pip install "jax[cpu]" numpy pyyaml pytest hypothesis   # GPU: pip install "jax[cuda12]"
pytest tests/simulation -q                              # unit + property tests
GODSEED_SLOW=1 pytest tests/simulation -q               # adds the 5,000-tick stability run
python -m simulation.run --config configs/worlds/small_32.yaml --ticks 500 --policy heuristic
python benchmarks/simulation/bench_step.py --quick
```

## Through CONTRACT_V0 (recommended for Engineers 2 and 3)

```python
from simulation import contract_v0 as v0
cfg = v0.world_config(height=64, width=64)     # engine sizes matching V0 defaults
ccfg = v0.contract_config(cfg)                 # the matching contracts.ContractConfig
state, obs, info = v0.reset(cfg, key)          # contracts.Observation, contracts.StepInfo
state, obs, info, events, births = v0.step(cfg, state, action, key)   # contracts.AgentAction
states, obs, info = v0.batch_reset(cfg, keys)  # [W, A, ...]
```

The channel, feature and parameter meanings are documented in the
`simulation/contract_v0.py` docstring. Host-side converters produce rows for
`contracts.schemas`.

## For Engineer 2 (native API)

```python
import jax
from simulation import env
from simulation.config import WorldConfig, load_config

cfg = load_config("configs/worlds/medium_64.yaml")       # static, hashable
state = env.reset(cfg, jax.random.PRNGKey(seed))
obs = env.observe(cfg, state)                            # simulation.types.Observation
state, tr, events, births = env.step(cfg, state, actions, key)
```

* **Batching**: `env.batch_reset(cfg, keys[W])`, `env.batch_observe`,
  `env.batch_step(cfg, states, actions[W, A], keys[W])`. Every leaf gets a
  leading world axis.
* **Rollouts**: `env.make_rollout(cfg, policy_fn, T)` compiles a `lax.scan`.
  You can also write your own scan around `simulation.env._step` and
  `simulation.observe.observe` (both are pure functions).
* **Shapes**: `env.observation_spec(cfg)` returns exact shapes and dtypes.
  Channel and feature layouts are the enums in `simulation/spec.py`.
* **Masks**: `obs.action_mask.action_type[A, 15]`,
  `direction[A, 15, 5]` (given type), `parameter[A, 15, 8]` (given type) and
  `target[A, Ka]`. Dead slots allow NO_OP only, so a categorical never sees an
  all-false row. Masks use only observable information. The simulation still
  validates everything, and invalid attempts fail with `action_success=False`
  and pay their attempt cost.
* **Rewards and termination** (`simulation.types.Transition`):
  * `died[i]`: the agent in slot i before the step is dead. Terminate its
    trajectory and don't bootstrap.
  * `born[i]`: a new agent occupies slot i. Start a fresh trajectory and
    reset its recurrent state. `died & born` is always False, because freed
    slots are never refilled in the same tick.
  * `agent_id_before` / `agent_id_after`: persistent ids. Use them, never the
    slot, to key per-agent data.
  * `truncated`: hit `max_ticks` (bootstrap). `terminated`: extinction.
  * `energy_*`, `hydration_*`, `health_*` before and after are there for
    survival utility and bounded energy-change rewards.
* **Births and inheritance**: `births` (`BirthEvent`) lists each offspring's
  slot, its id, the parent id and the parent's `genome_id`. The simulation
  copies the parent's physical traits as a placeholder. After running
  `inherit`, call
  `state = env.apply_inheritance(cfg, state, slots[N], traits[N, 5], genome_ids[N])`
  before the next `step`. Traits are clamped to `cfg.trait_min/trait_max`.
  Pad unused rows with slot `-1`. Trait order is
  `[body_mass, strength, metabolic_efficiency, insulation, lifespan_scale]`.
* **Communication ablations**: actions carry `emitted_symbol`. To remove the
  channel, pass `NO_SYMBOL`. To shuffle or substitute messages, transform
  `obs.received_signals` before it reaches the policy. Delivery delay is
  exactly one tick, and emitting costs `cfg.signal_cost`.
* **Privileged information**: never feed `WorldSnapshot` or `WorldState` into
  decentralised policies. A centralised critic may consume
  `env.get_snapshot` fields, and must document which ones.
* **Development fixtures**: `simulation.fixtures.random_policy` and
  `heuristic_policy` are *labelled baselines* (not learned behaviour).
  `simulation.scenarios` has controlled worlds (`river_crossing`,
  `cold_snap`, `hard_quarry`, `flat_world`).

## For Engineer 3 (engine, visualisation, analytics)

* **Snapshots**: `env.get_snapshot(cfg, state)` returns a `WorldSnapshot`.
  `simulation.snapshot.snapshot_to_dict` converts it to JSON. Layer and field
  names are in `RESOURCE_LAYERS`, `AGENT_VISUAL_FIELDS` and
  `OBJECT_STATE_FIELDS`.
* **Events**: `step` returns a fixed-capacity `SimulationEvent` buffer.
  `simulation.events.events_to_records(events)` converts the valid rows to
  dicts. The row layout and payload meanings are in the
  `simulation/events.py` docstring.
* **Interventions**: build a `simulation.types.WorldIntervention`, then call
  `env.apply_intervention(cfg, state, iv)`. It is validated host-side and
  raises `ValueError` if malformed. A `scheduled_tick` at or before the
  current tick applies immediately. A future tick applies at the start of that
  tick and appears in the previous step's events as `INTERVENTION`.
* **Checkpoints**: `env.serialize` and `env.restore` (an in-memory dict), or
  `simulation.persistence.save_checkpoint` and `load_checkpoint` (`.npz`).
  For a complete world checkpoint, nest this dict with the learning engine's
  checkpoint and your analytics metadata. Continuing from a checkpoint is
  bit-for-bit identical on the same backend and JAX version.
* **Branching / counterfactuals**: restore the same checkpoint into several
  states, apply different interventions to each, and step them with
  different (or identical) keys.
* **Sample data**: `docs/simulation/samples/` contains a snapshot and an event
  stream generated by `python -m simulation.run --export-samples`. The agents
  in it run the *random development policy*.
