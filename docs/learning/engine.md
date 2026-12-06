# Recurrent actor-critic and IPPO engine

Owner: Engineer 2 (GODS-4). Code: `agents/` (network), `learning/` (engine, API), configs in
`configs/training/`. Built against `contracts/` schema 0.1.0 and validated on `mocks/`.

## Controller (`agents/network.py`)

One forward call = one tick for a flat batch of agent slots.

```mermaid
flowchart LR
  G[spatial_grid 11x11xC] --> CNN[CNN 3 conv + Dense]
  B[biological_state + inventory] --> MLP[MLP]
  NA[nearby_agents + mask] --> SA[masked self-attention / DeepSets + masked mean/max pool]
  NO[nearby_objects + mask] --> SO[masked self-attention / DeepSets + masked mean/max pool]
  RS[received_signals + sender features] --> CE[17-token embedding + MLP, NO_MESSAGE masked, pooled, x comm_gate]
  CNN & MLP & SA & SO & CE --> F[fusion Dense]
  F --> GRU[GRU, reset on born]
  GRU --> AT[action_type head]
  AT -->|sampled type embedding| C[conditional torso]
  C --> DIR[direction head]
  C --> PAR[parameter head]
  C --> PTR[pointer head over entity embeddings + NO_TARGET]
  GRU --> SYM[emitted_symbol head]
  GRU --> V[value head]
```

- **Entity encoder**: per-entity embedding, one masked multi-head self-attention block (or
  DeepSets), masked mean + max pooling + valid count. Masked items are zeroed and never
  influence the output; the pooled output is permutation invariant and the per-item
  embeddings are permutation equivariant (tested).
- **Communication encoder**: learned embeddings over 17 tokens (16 arbitrary symbols +
  NO_MESSAGE), concatenated with the permitted sender features `[drow, dcol, dist, valid]`,
  masked pooling over received messages. No symbol has a predefined meaning.
- **Memory**: `nn.GRUCell` (hidden 32/64/128/256, default 128). `reset` (= `StepInfo.born`)
  replaces the carry by exact zeros before the cell, so a newborn's outputs are bitwise
  independent of the previous occupant's history (tested). `recurrent=False` swaps the GRU
  for a Dense layer (feedforward control).
- **Factorized heads with conditional masking**: `action_type` is sampled first; its
  embedding conditions the target/direction/parameter heads, whose masks are the rows
  `mask[action_type]` of the contract's `[8, head]` conditional masks. `emitted_symbol` is
  unconditional. The target head is a pointer: dot products between a query and the
  per-entity embeddings (agents first, then objects, as in the contract) plus a NO_TARGET
  logit. Invalid logits are set to -1e9 (finite, never NaN); log-probabilities and entropies
  are computed under the mask, so masked entries have exactly zero probability. The joint
  log-prob is the sum of head log-probs; the joint entropy is the sum of head entropies, with
  the conditional heads evaluated at the sampled action type (a single-sample estimate of the
  conditional entropy). A head whose row has a single valid entry contributes log 1 = 0.
- **Critic**: decentralized value head on the GRU output. Optional centralized critic
  (`critic="centralized"`): the value head also receives a **privileged input** that is
  used only for training and never for acting: for each world, the mean over living agents
  of `[biological_state, inventory]` plus the fraction of slots alive (dimension B + I + 1 =
  17), broadcast to every slot (`learning.rollout.privileged_features`).

Parameter counts (one policy, `python benchmarks/learning/param_counts.py`):

| config | params |
|---|---|
| default, GRU 32 | 296,616 |
| default, GRU 64 | 338,728 |
| default, GRU 128 | 441,384 |
| default, GRU 256 | 720,424 |
| default, feedforward core 128 | 326,312 |
| default, DeepSets entity encoder | 399,272 |
| default, centralized critic | 460,072 |
| SMALL (GRU 64) | 114,544 |
| SMALL feedforward | 85,680 |

The default (GRU 128) is 441K, inside the 100K–500K target. GRU 256 exceeds it (720K).
`SMALL` is used for the CPU experiments.

## Recurrent IPPO (`learning/rollout.py`, `learning/gae.py`, `learning/ppo.py`)

- **Rollout**: one `lax.scan` over `rollout_len` ticks over all `[W, A]` slots, using
  `env.step_autoreset_batch`. Stored per tick: (ablated) observation, action, log-prob, value,
  reward, `valid = alive_t`, `terminated`, `truncated`, `reset = born_t`, the carry fed to the
  network *before* the reset, the truncation bootstrap value and the policy id. Truncated slots
  bootstrap from V(final_obs) computed with the agent's own carry; the post-reset observation
  is never used for the previous occupant.
- **GAE** with slot semantics: continuation `cont_t = valid_t & ~terminated_t & ~truncated_t &
  valid_{t+1} & ~reset_{t+1}`. Terminated: no bootstrap. Truncated: bootstrap from V(final obs)
  and cut. Slot reuse: the trace is cut at `born`, so nothing is bootstrapped across a death
  into the newborn, including same-tick death + birth.
- **Training**: the rollout is cut into chunks of `seq_len`; every (chunk, world, slot) triple
  is one agent-sequence re-run from its stored initial carry with the stored resets. Minibatches
  are random subsets of agent-sequences. The first-epoch importance ratio equals 1 within 1e-5
  in all sharing modes (test). Loss: clipped PPO + 0.5 x (optionally clipped) value loss -
  entropy bonus, advantages normalized per policy per minibatch. Adam with per-policy global
  grad-norm clipping, constant or linear LR schedule.
- **Monitoring** (every update): loss terms, per-head entropy, approx KL, clip fraction, grad
  norm (mean and max), explained variance, advantage mean, NaN/Inf skip counter, non-finite
  input flag, and rollout stats (alive, deaths, births, food, reward, lifetime at death).
  **NaN guards**: a policy whose loss or gradients are non-finite in a minibatch keeps its
  params and optimizer state; a trajectory with non-finite rewards/values/log-probs skips the
  whole update; both increment `nan_skips`.
- **PRNG**: every random draw derives from explicit keys split from the run seed; same seed
  gives identical metrics (test, CPU). Not guaranteed bitwise across XLA versions, thread
  counts or backends (GPU reductions are non-deterministic by default).

### Parameter sharing (`learning/policy.py`)

Parameters always carry a leading policy axis P.

| mode | P | assignment | cost |
|---|---|---|---|
| `shared` | 1 | all slots | 1x |
| `family` (per-lineage) | small | `policy_id[W, A]`, set by `assign_policy` | P x (each policy evaluated on all agents, output of the slot's policy selected; gradients reach only that policy) |
| `independent` | A | policy i bound to slot i, vmapped over the slot axis | 1x |

Each policy has its own Adam state and grad-norm clipping (optimizer vmapped over P); a
policy with no samples in a minibatch is not updated.

## API (`learning/api.py`, brief §14)

| function | purpose |
|---|---|
| `initialize_policy(config, rng)` | fresh random policies + optimizer + per-slot memory (TrainingState) |
| `act(policy_state, observations, memory, rng, reset=None, privileged=None, deterministic=False, comm_ablation=None)` | `(AgentAction, next_memory, PolicyOutput)` for all `[W, A]` slots |
| `update(training_state, trajectories, rng)` | one PPO update, returns `(state, metrics)` |
| `inherit(parent_genome, parent_policy, inheritance_config, rng)` | call site; implementation in `learning.evolution` |
| `save_training_state(state, directory)` / `restore_training_state(checkpoint)` | Orbax: params, opt state, memory, policy ids, agent ids, counters, RNG, config JSON |
| `freeze(state)` | frozen-policy inference (`act` works on it; no optimizer) |
| `OnlineLearner(state, rng, learning_enabled)` | online learning hook for an externally stepped world: `act` / `observe` once per tick, PPO update every `rollout_len` ticks |
| `train_offline(state, trajectories, rng, passes)` + `save_trajectories` / `load_trajectories` | PPO updates on stored on-policy batches (PPO tolerates only small policy drift) |
| `comm_ablation` (`none` / `zero` / `shuffle` / `remove`) | `learning/comm.py`: zero = empty channel; shuffle = permute received rows across slots of a world; remove = gate the comm encoder output to 0 |
| `assign_policy(state, slot_mask, policy_id)` | policy assignment (family mode) |
| `reinitialize_policies(state, policy_mask, rng)` | independent agent init: fresh random params + optimizer for chosen policies |
| `install_policy_params(state, idx, params)` | write offspring / external params into a policy |
| `reset_memory(memory, mask, init=None)` | recurrent-state reset to zeros or an inherited init |

Engineer 3 can orchestrate a session with `initialize_policy`, `act`/`OnlineLearner`,
`save_training_state` and `restore_training_state` without touching network internals.

## Rewards

See [reward_design.md](reward_design.md).

## Known limitations

- `family` mode costs P x compute; it is meant for a handful of lineage families.
- Counters are int32 (overflow at 2^31 agent-steps).
- The rollout requires an env with the mocks' batched API (`reset_batch`,
  `step_autoreset_batch` returning `final_obs`); Engineer 1's simulation needs a thin adapter.
- The joint entropy bonus uses the sampled action type for the conditional heads.
- `train_offline` replays data with stored behaviour log-probs; it is not an off-policy
  correction method.
