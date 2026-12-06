# Trained-policy integration (Engineer 2 → Engineer 3 server)

How a world server session is driven by a **real trained policy** from Engineer 2's
`learning/` workstream, what that policy adapter must implement, how checkpoints are laid out,
and how Engineer 1's simulation slots in beside it. Everything here is measured on mock_jax
worlds unless stated: those worlds are SYNTHETIC.

## What runs where

```mermaid
flowchart LR
  subgraph E2["learning/ (Engineer 2)"]
    EXP["experiments.exp1_run<br/>PPO training"] -->|"learning.checkpoint.save<br/>(Orbax)"| CK[("checkpoint dir<br/>state/ + config/")]
    API["learning.api<br/>freeze / act / restore"]
  end
  subgraph E3["server/ (Engineer 3)"]
    AD["PolicyCheckpoint<br/>server/adapters/policy_checkpoint.py"]
    SIM["MockJaxSimulation<br/>(SYNTHETIC)"]
    SES["WorldSession worker thread"]
  end
  CK -->|restore_training_state| AD
  API --> AD
  SES -->|observe| SIM
  SES -->|act: one batched call per tick| AD
  AD -->|AgentAction| SES
  SES -->|step| SIM
```

Training never happens in the server. `PolicyCheckpoint` restores the checkpoint, drops the
optimizer with `learning.api.freeze`, and calls `learning.api.act` once per tick for every slot
of the world. `set_learning(True)` is refused (`policy_mode_unsupported`), so a world can never
silently start training.

## Using a checkpoint

1. Produce one (Exp 1, recurrent PPO, mock task `food_collection`; CPU, a few minutes):

   ```bash
   python -m experiments.exp1_run --task food_collection --arm d_gru_ppo --seed 1000
   ```

   The runner writes `benchmarks/learning/results/exp1/checkpoints/<run_id>/` (gitignored:
   checkpoints are regenerable artifacts) plus its Parquet tables. `<run_id>` is
   `<arm>-<task>-s<seed>`, here `d_gru_ppo-food_collection-s1000`.

2. Name it in the policy registry (`configs/game/policies.yaml`), pinning the directory
   relative to the checkpoint root:

   ```yaml
   schema: policy-registry/1
   checkpoints:
     exp1-food-collection-gru:
       path: d_gru_ppo-food_collection-s1000
       description: Experiment 1 recurrent PPO, food_collection, seed 1000
   ```

3. Create a world with `policy: "checkpoint:<name>"`:

   ```bash
   curl -s -XPOST localhost:8000/worlds -H 'content-type: application/json' -d '{
     "adapter": "mock_jax", "task": "food_collection", "policy": "checkpoint:exp1-food-collection-gru",
     "height": 64, "width": 64, "population": 128, "seed": 1, "tick_rate_hz": 10,
     "initialize": true}'
   curl -s -XPOST localhost:8000/worlds/1/start
   ```

Resolution rules:

* `checkpoint:<name>` first looks the name up in the registry
  (`GODSPEED_POLICY_CONFIG`, default `configs/game/policies.yaml`); otherwise `<name>` is
  treated as a directory relative to `GODSPEED_POLICY_CHECKPOINTS`
  (default `benchmarks/learning/results/exp1/checkpoints`).
* Any path that resolves outside that root is rejected, as is a directory without a `config/`
  Orbax item. Failures are `422 adapter_unavailable` with the reason in the message.
* `/adapters` lists the registry, each entry with `present: true|false`,
  under `adapters.trained_policy.checkpoints`. The client offers the present ones in its policy
  picker.

### Determinism

* Actions are chosen deterministically (argmax over the valid-action mask) and the per-tick RNG
  key is `split(key(seed ^ 0x5EED))`, so two worlds with one seed and one checkpoint produce
  identical render snapshots.
* The recurrent memory and the key are part of the policy's checkpoint part
  (`memory.npz`, `policy.json`, hashed into the manifest), so restore-then-step is identical to
  continuing, and a fork continues the same policy memory. Forking a checkpoint world with a
  *different* `checkpoint:` reference is refused (`checkpoint_path_mismatch`).

## What a policy adapter must implement

`server/adapters/base.py:PolicyAdapter` is the boundary; `PolicyCheckpoint` is the reference
implementation.

```python
class PolicyAdapter(Protocol):
    def info(self) -> PolicyInfo: ...                      # kind, version, baseline flag, metadata
    def reset(self, seed: int) -> None: ...                # fresh world (no checkpoint)
    def act(self, observation: Any) -> Any: ...            # one batched decision per tick
    def set_learning(self, enabled: bool) -> None: ...     # False or raise
    def save_state(self, directory: Path) -> StatePart: ...# memory + RNG, hashed into manifest
    def load_state(self, directory: Path, part: StatePart) -> None: ...
```

Rules the orchestrator relies on (all asserted in `tests/server/test_policy_checkpoint.py`):

1. **One call per tick, batched over slots.** `act` receives whatever
   `SimulationAdapter.observe()` returned and must return one action per slot; never iterate
   agents in Python.
2. **`info()` must be honest.** `kind="trained"`, `is_baseline=False`, a `version` naming the
   checkpoint and its update step, and `metadata` with the sharing mode, trained slot count,
   hidden size, reward kind and counters. It is served in `GET /worlds/{id}` (`policy_info`),
   `GET /worlds/{id}/capabilities` (`policy`) and `GET /worlds/{id}/config`, and recorded in
   every event-store row's branch key-value metadata (`policy_version`).
3. **Fixtures for the simulation → policy interface.** For `mock_jax`, `observe()` returns
   `{"format", "obs" (contracts.Observation, [A, ...]), "state", "cfg", "tick", "born"}`.
   `born` is the per-slot "new occupant" mask that resets recurrent memory; a simulation
   adapter that emits it works with the same policy adapter without changes.
4. **State part.** `save_state` writes only the files the adapter owns and returns hashes;
   `load_state` restores from them. Anything not saved is lost on restore (the manifest lists
   it under `not_included`).
5. **Frozen by default.** Continued learning inside the server is out of scope.

A policy that was trained with `sharing != "shared"` binds policies to slots, so it can only
drive a world with exactly that slot count; the adapter refuses a mismatch with a clear error.
Exp 1's arms use `sharing="shared"`, so the same checkpoint drives any population.

## Checkpoint layout and compatibility

```text
<checkpoint>/
  config/         Orbax JSON item: TrainConfig (agent, ppo, reward) — the network geometry
  state/          Orbax StandardCheckpoint: params, opt_state, memory, policy_id, agent_id,
                  update_step, env_steps, agent_steps, nan_skips, rng
```

`learning.checkpoint.restore` rebuilds the abstract `TrainingState` from the stored
`TrainConfig` and restores into it, so a checkpoint is accepted exactly when the current
`agents/` + `learning/` code can build a `TrainConfig` of the same geometry. If Engineer 2
changes the network config, old checkpoints need re-training (or a compatibility shim in
`learning/`, not in the server). The server never writes to a checkpoint directory.

Engine 1's `SimulationAdapter` supplies `contracts.Observation` batches directly, so the same
`PolicyCheckpoint` drives the real simulation once Engineer 1 exposes the contract: nothing in
this adapter is mock-specific. The only requirement is the observation format the checkpoint
was trained on (`contract-<version>`), which `PolicyInfo.observation_format` declares.

## Running the whole stack locally

```bash
uv venv -p 3.11 .venv && . .venv/bin/activate
uv pip install -e ".[dev,server,analytics]"

# 1. trained policy (once; writes a gitignored checkpoint)
python -m experiments.exp1_run --task food_collection --arm d_gru_ppo --seed 1000

# 2. server (defaults already point at that checkpoint root)
uvicorn server.app:app --host 127.0.0.1 --port 8000
#   GODSPEED_POLICY_CONFIG=configs/game/policies.yaml
#   GODSPEED_POLICY_CHECKPOINTS=benchmarks/learning/results/exp1/checkpoints
#   GODSPEED_DATA_DIR=data/godspeed

# 3. client
cd client && pnpm install && pnpm dev     # http://localhost:5173
#    Connect screen -> adapter mock_jax -> policy "trained: exp1-food-collection-gru"
```

Without a checkpoint the server still starts; the trained entry reports `present: false` and a
world asking for it gets `422 adapter_unavailable` naming the missing directory.

## Measured cost of the trained policy

`python benchmarks/server/bench_policy.py` measures tick throughput through the same
`POST /worlds/{id}/step` path as `bench_mock_jax.py`, at populations 128 and 1024, random
baseline vs the frozen Exp 1 checkpoint (shared GRU policy, deterministic inference). Numbers
and the exact command are in [benchmarks/server/README.md](../../benchmarks/server/README.md)
and `benchmarks/server/results/policy_checkpoint.json`; `docs/game/server.md` summarises them.
The learning API call runs in the world's worker thread, never on the asyncio event loop, and
WorldSession creation (checkpoint restore) is dispatched with `asyncio.to_thread`.
