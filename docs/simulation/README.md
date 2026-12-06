# GODSEED world simulation (Engineer 1)

A JAX, fixed-shape, deterministic artificial-life world. It defines only
primitive physics and biology. No civilisation mechanics are scripted.

| Doc | Contents |
| --- | --- |
| [architecture.md](architecture.md) | Design, decisions and alternatives, tick semantics, rules |
| [integration.md](integration.md) | How Engineers 2 and 3 use the API |
| [interface.md](interface.md) | Native types and their relation to CONTRACT_V0 |
| [benchmarks.md](benchmarks.md) | Measured throughput |
| [limitations.md](limitations.md) | Known limitations and open issues |
| [plan.md](plan.md) | Milestones and acceptance criteria |
| [samples/](samples/) | Example snapshot and event stream (development policy) |

## Quick start

```bash
pip install "jax[cpu]" numpy pyyaml pytest hypothesis
pytest tests/simulation -q
python -m simulation.run --config configs/worlds/small_32.yaml --ticks 1000 --policy heuristic
python benchmarks/simulation/bench_step.py --quick
```

## Module map

| Module | Responsibility |
| --- | --- |
| `config.py` | `WorldConfig`: every constant, plus the material and geometry tables |
| `state.py` | Structure-of-arrays `WorldState` |
| `worldgen.py` | Procedural generation |
| `ecology.py` | Climate, light, seasons, regrowth, hazards, interventions |
| `grid.py` | Occupancy grids, egocentric windows, nearest-K selection |
| `observe.py` | Observations and action masks |
| `actions.py` | Simultaneous action resolution and object physics |
| `biology.py` | Physiology |
| `lifecycle.py` | Deaths and births |
| `events.py`, `snapshot.py` | Event buffers and snapshots, with JSON export |
| `persistence.py` | Checkpoints |
| `env.py` | Public functional API (single and batched) |
| `fixtures.py` | Random and heuristic development policies |
| `scenarios.py` | Controlled worlds for tests and experiments |
| `run.py` | Headless CLI |
