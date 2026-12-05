# GODSEED Engineer 2: Architecture and Algorithm Comparison

Status: research document (Phase 1). No experimental results are reported here. Every claim about prior work points to an entry in [literature_review.md](literature_review.md), where sources are verified and cited. Numbers marked *analytic* come from a formula given inline. Numbers marked *projected* are estimates, not measurements. Every benchmark this document asks for is listed in [implementation_plan.md](implementation_plan.md).

## 1. Constraints that decide the comparison

| Constraint | Source | Consequence for design |
|---|---|---|
| Random init; no pretrained weights; no hardcoded meanings or strategies | Brief §4, CREW.md | Every inductive bias (attention, imitation loss, pooling choice) is documented and ablated. |
| Observation contract v0: 11×11×8 grid, 8 bio, 8 inventory, ≤8 agents × 16 features, ≤16 objects × 16 features, ≤8 received symbols (17 tokens) with 4 sender features, per-head action masks | CONTRACT_V0 | Four encoders (spatial, biological+inventory, entity set, communication set) feed one fused vector. |
| Action contract v0: 5 heads, action_type 8, target 25 (Ka+Ko+1), direction 9, parameter 4, symbol 17; conditional masks of shape [8, head_size] | CONTRACT_V0 | Heads must handle masks conditioned on action_type. The target head indexes entity slots, so it should be a pointer over entity embeddings, not a fixed linear layer. |
| Slot reuse: `terminated`, `truncated`, `born`, `alive`; never bootstrap across death into a newborn | CONTRACT_V0, Brief §7 | The memory module needs cheap per-step resets in both rollout and training. This rules against architectures that cannot reset mid-sequence cheaply. |
| No agent_id or lineage id in observations | CONTRACT_V0 | Parameter-shared policies cannot condition on identity. Any role differentiation has to come from state, history or genome traits. |
| CPU-only dev machines: 4 vCPU, 16 GB, no paid cloud | CREW.md | Per-step compute per agent is the binding cost. Models with long-context attention or very large populations of independent weights are GPU-phase only. |
| 100K–500K params per policy (benchmarkable) | Brief §6 | Hidden width 64–256, small CNN. |

## 2. Controller memory: GRU vs LSTM vs S5/linear recurrence vs Transformer-XL

| Criterion | Feedforward (no memory) | GRU | LSTM | S5 / LRU (linear recurrent SSM) | Transformer-XL / GTrXL |
|---|---|---|---|---|---|
| Memory | None beyond the current obs | Gated, unbounded in principle | Gated, separate cell state | Long-range with linear dynamics; strong on long-horizon memory benchmarks (Lu et al. 2023; Morad et al. 2023 POPGym; see lit review) | Explicit attention over a cached window; strong in large-scale RL (Parisotto et al. 2020) |
| Training parallelism over time | Full | Sequential `lax.scan` | Sequential `lax.scan` | Parallel associative scan, O(log T) depth | Parallel within the window |
| Reset at `born`/`terminated` mid-sequence | Trivial | Trivial: multiply carry by `(1-reset)` | Trivial | Needs a resettable associative operator. Lu et al. 2023 give one; it is implementable but easy to get wrong | Needs attention masks that block across episode boundaries plus memory-cache clearing; most complex |
| Per-step inference cost on CPU (one agent) | Lowest | ~3 matvecs of h×(d+h) | ~4/3 of GRU | Comparable to GRU at the same state size; the advantage is in training on long sequences | O(window × d) per step plus cache; highest |
| Params at d=256 fused input (*analytic*, ≈3(dh+h²) for GRU, ≈4(dh+h²) for LSTM) | n/a | h=32: ~28K; 64: ~62K; 128: ~148K; 256: ~395K | h=128: ~197K | Depends on state size P and H; comparable at matched width | Several ×100K per layer at d=128 |
| Flax/JAX maturity | Trivial | `flax.linen.GRUCell`; PureJaxRL and JaxMARL recurrent IPPO/MAPPO use GRU baselines (see lit review) | `flax.linen.OptimizedLSTMCell` | Reference JAX code exists (S5 in RL repo; see lit review); no linen built-in | Third-party; no linen built-in |
| Evidence in model-free RL on POMDPs | Fails on memory tasks by construction | Ni et al. 2022: well-tuned recurrent model-free RL is a strong baseline across many POMDPs; POPGym found GRU among the most reliable memory models (see lit review for the exact claims) | Similar to GRU in most reports; slower | Strong on long-horizon and in-context tasks (Lu et al. 2023) | Strong at large scale with gating (GTrXL); data-hungry |
| Risk for GODSEED | Cannot express memory-dependent strategies | Truncated BPTT shorter than the useful horizon | Same as GRU, more compute | Reset-scan bugs; less reference code | CPU cost; boundary masking across slot reuse |

**Recommendation.**
1. **Default: GRU, hidden 128.** It is the cheapest reliable recurrent cell, resets with a mask, has reference implementations in the JAX MARL stack we mirror, and fits the 100K–500K budget. Benchmark widths 32, 64 and 256 as the brief asks.
2. **Mandatory ablation: feedforward controller** with the same encoders. This is an independent variable in Experiment 1 and a control in Experiment 2 (learned vs learned+recurrent).
3. **Secondary: LSTM-128**, run once on the memory mock task (M2) to confirm the choice does not matter there. Not carried further unless it wins by a pre-registered margin.
4. **Deferred (Phase 8 / GPU): S5 or LRU** with a resettable scan, only if the GRU fails a long-horizon criterion (memory over more than about 2× the BPTT chunk length). A dedicated reset test is required first.
5. **Out of scope on CPU: Transformer-XL/GTrXL.** Revisit only with GPU access and a demonstrated memory-horizon failure of GRU and S5.

**BPTT and horizon.** Rollout length 256 with GRU state stored at the start of each training chunk, in the style of R2D2 stored-state (see lit review). Train on chunks of length L ∈ {32, 64, 128} (swept) from those stored states. Reset masks inside the training scan must equal those in the rollout; a unit test enforces this. γ=0.99 gives an effective horizon of about 1/(1-γ)=100 ticks (*analytic*), shorter than plausible lifespans. Sweep γ ∈ {0.99, 0.995, 0.999} with λ adjusted (brief §7, "longer effective horizons").

## 3. Encoders

### 3.1 Spatial (11×11×C)
- **Option A (default):** Conv 3×3×16 → ReLU → Conv 3×3×32 (stride 2) → ReLU → flatten → Dense 128. Translation structure suits egocentric grids. *Analytic*: about 1.2K + 4.6K conv params, plus a 32·6·6·128 ≈ 147K dense layer. The dense layer dominates, so use stride 2 or global pooling to stay in budget.
- **Option B:** flatten → MLP. Simplest; more params; no locality bias.
- **Option C:** Conv → spatial-softmax/global-avg pool → Dense. Fewest params; loses absolute egocentric position unless a coordinate channel is added.
- **Pick A**, with the dense width chosen to meet the parameter budget; benchmark C as the small-net variant.

### 3.2 Biological + inventory
Dense(64)-ReLU-Dense(64) over the concatenation of `biological_state` [8] and `inventory` [8]. Inputs are already normalized to roughly [0,1] (contract). Genome traits visible to the agent itself (e.g., its perception range) may be appended only if the evolution regime documents them as permitted internal observations (brief §4).

### 3.3 Entity set encoder (nearby agents [8×16], nearby objects [16×16])
| Option | Permutation | Cost | Notes |
|---|---|---|---|
| DeepSets: shared per-entity MLP → masked mean + masked max pooling | Invariant | Lowest | Separate MLPs for agents and objects; type embedding if one shared set is used. |
| Masked self-attention (1 layer, 2–4 heads) → masked pooling | Invariant | O(K²) with K ≤ 24, cheap | Models entity–entity relations, e.g. agent near food. |
| Cross-attention with the agent's own state (bio/spatial embedding) as the query | Invariant | O(K) | Lets the agent attend to entities relevant to its internal state. |
| Flatten padded slots | Not invariant | Low | Rejected: depends on simulator ordering (nearest-first) and wastes capacity. |

Requirements for every option:
- **All-masked rows.** Empty neighbourhoods are common and must give a defined output: masked mean with denominator max(count, 1), masked max with a fill value and a validity flag, attention with a guarded softmax (add a learned "null" token). Test that the output is finite when every mask is false.
- **Per-entity embeddings are kept** (before pooling) for the pointer target head (§4).

**Pick:** DeepSets (mean+max) as the default for CPU cost. Use cross-attention from the self-query as the first ablation, because Experiment 3 and later depend on relational selection. Self-attention is a Phase 6 ablation.

### 3.4 Communication encoder (received_signals [8] int32 in 0..16, features [8×4])
- Embedding table of size 17 → 16 dims (16 symbols + NO_MESSAGE). The embedding of a symbol starts random; no meaning is assigned.
- Concatenate with sender features (dx, dy, distance, ...) → per-message MLP(32) → masked mean+max pooling, where NO_MESSAGE slots are masked. Also concatenate the count of received messages.
- Order invariance: received messages are sorted nearest-first by the simulator. Pooling discards the order on purpose, and relative position is kept as an explicit feature.
- Intervention hooks: the encoder input must be replaceable at evaluation time (shuffle, substitute, delay, remove) without retracing the policy. Interventions are applied to the `received_signals` arrays before `act`, with the same shapes.

### 3.5 Fusion
Concatenate [spatial 128, bio 64, entities 64+64, comm 32] (*analytic* ≈ 352) → Dense 256 → LayerNorm → ReLU → GRU(128) → trunk output. LayerNorm before the recurrent cell is a stability choice, ablated once.

## 4. Action heads: factorized vs autoregressive

The joint action space has 8×25×9×4×17 = 122,400 combinations (*analytic*). Most are invalid or irrelevant: direction matters only for MOVE (and possibly ATTACK/GIVE), target only for CONSUME/PICKUP/GIVE/ATTACK/MANIPULATE, parameter only for amount-type actions.

| Option | Description | Pros | Cons |
|---|---|---|---|
| F0: fully factorized, independent | Each head is a categorical on the trunk; log π = Σ heads | Simplest, one forward pass | Cannot apply the [action_type, head] conditional masks before choosing action_type; irrelevant heads add entropy and gradient noise |
| **F1: factorized, conditioned on action_type (recommended)** | Sample action_type → select mask row → embed the sampled action_type, add it to the trunk → sample target/direction/parameter. Symbol head stays independent of action_type | Exact conditional masking; irrelevant heads collapse to one valid choice (log-prob 0, entropy 0), so they add no noise; one extra small matmul | Target/direction/parameter are still conditionally independent given action_type |
| F2: full autoregressive chain | action_type → target → direction → parameter → symbol, each conditioned on all previous | Most expressive (e.g., direction depends on chosen target) | Sequential sampling; ties communication to the physical action choice; harder to ablate communication |

Design decisions:
- **Target head as a pointer.** logit_k = ⟨W_q·trunk, W_k·e_k⟩ for each entity embedding e_k, plus a learned NO_TARGET logit. Masked by `nearby_*_mask` and the action-type row. This is permutation-equivariant and matches the index semantics of `target_id`.
- **Masking implementation.** Use `where(mask, logits, -1e9)`, not `-inf`, so entropy and log-softmax stay finite. Compute entropy from masked probabilities. Tests: 10⁵ samples never yield a masked index; a fully determined head gives log-prob 0 and entropy 0; gradients through masked logits are zero.
- **Symbol head independent of action_type.** Agents can then speak while acting. The SILENT token (index 16) is always valid, and its energy-cost asymmetry lives in the simulator, not in the policy. Ablation: F2 ordering with the symbol last.
- **Per-head entropy logging and per-head entropy coefficients.** The symbol head is the one most likely to collapse to SILENT under an energy cost (risk register R-14). Entropy coefficients are tuning parameters, not communication rewards, and the default is the same coefficient for every head.

## 5. Critic

| Option | Inputs | Use |
|---|---|---|
| **Decentralized V(o_i, h_i), shared trunk (default)** | Agent's own obs and memory | IPPO baseline (brief §6 "decentralized critic first") |
| Decentralized, separate value network | Same inputs, separate weights | Ablation; some single-agent studies report gains from separate networks (see lit review: Andrychowicz et al. 2020) at about 2× params |
| Centralized V(s, o_i) (MAPPO-style) | Own obs + documented privileged inputs: world-level summaries (population, total resources per type, local density maps), and/or an "agent-specific global state" as in MAPPO | Experimental comparison only. Training-time only, never at execution. Privileged inputs listed in configs (brief §13) |

Open-population caveat: MAPPO's centralized state assumes a fixed agent set (see lit review). In GODSEED, agents are born and die, so a global state built by concatenating agents is ill-defined. Build it as a set (pooled over all alive agents within a radius) or as aggregate world fields. Record which one was used.

## 6. Parameter sharing and policy families

| Regime | Description | Compute on CPU | Scientific confound |
|---|---|---|---|
| Fully shared policy | One θ for all agents in a world (agents differ by obs, memory, traits) | Best: one batched matmul over W×A | Speaker and listener are the same network, and gradient updates spread behaviour without any social channel. Fine for Exp 1; a confound for Exp 2 (protocol consistency is partly built in) and for all social-learning claims (brief §9, §11) |
| **Policy families (K shared θ_k; each agent indexes a family, e.g. by lineage)** | θ has a leading [K] axis; agents gather their family's θ via vmap/one-hot einsum | Moderate: K× params, same FLOPs per agent | Lets us test cross-family communication and transmission between agents that share no weights |
| Per-agent independent weights | θ has a leading [A] axis (natural for in-world neuroevolution) | Same FLOPs per agent, but batched matvecs instead of matmuls; memory is A×|θ| (e.g. 256 × 150K floats ≈ 154 MB in fp32, *analytic*) | Cleanest for evolution and cultural claims. With RL, every agent learns only from its own experience: low sample efficiency |

**Recommendation:** shared policy for Phases 2–3 (Exp 1 RL arms). Policy families (K ∈ {1, 4, 16}) as the IV that controls the shared-policy confound in Exp 2 and Phase 6. Per-agent weights for evolution-only and Darwinian/Lamarckian arms (Phase 4).

## 7. Learning algorithms

| Algorithm | What it optimizes | Fit to GODSEED | CPU feasibility | Main risk |
|---|---|---|---|---|
| **Recurrent IPPO** (de Witt et al. 2020; see lit review) | Each agent's own return; critic on local obs | Matches the decentralized, individual-reward design; strong in SMAC for its simplicity; the primary baseline in the brief | Good: PureJaxRL-style fully jitted loop, vmap over worlds | Non-stationarity from co-learners (R-01); slot-reuse bootstrap bugs (R-02) |
| MAPPO (Yu et al. 2022) | Same actor objective; centralized value baseline | Comparison arm. Gains reported in cooperative shared-reward benchmarks; GODSEED rewards are individual and the population is open, so the gain is uncertain | Good | Privileged-state design for open populations; information leakage |
| OpenES / evosax-style ES (Salimans et al. 2017; Lange 2022) | External fitness of a perturbed θ (e.g. mean lifespan of a world run with θ+σε) | A clean "evolution as optimizer" baseline. It is **not** in-world natural selection | Poor-to-moderate on CPU: every population member needs full world rollouts. Feasible for small nets (≤50K) and short worlds, *projected* | Explicit fitness function = a designed objective; low sample efficiency |
| In-world neuroevolution (embodied selection; JaxLife/Polyworld-style; see lit review) | No explicit fitness: reproduction and death in the simulator select genomes and weights | The **evolution-only** arm of Exp 1 and the Darwinian substrate for hybrids | Good: no backprop, just forward passes plus mutation at birth | Slow adaptation; extinction or explosion; needs Eng 1 reproduction rules |
| **Hybrid: Darwinian** (evolved traits + evolved initial weights, within-lifetime PPO, learned weights not inherited) | Both | Brief §9 regime 1; tests Baldwin-style effects | Moderate: needs per-agent or per-family weights for PPO | Agents live too briefly to learn much; credit split between evolution and learning |
| Hybrid: Lamarckian (learned weights inherited) | Both | Brief §9 regime 2 | Moderate | Confounded with culture; must be labeled as weight inheritance, not transmission |
| PBT (Jaderberg et al. 2017) | Hyperparameters and weights across a population of training runs | Brief §12 config D. Natural unit: one world (or world-batch) = one PBT member; exploit/explore on world-level fitness | Good: members are vmapped worlds with per-world hyperparameters inside one jit | Selection on short-term fitness; the population loses diversity |

### Recommendation and order
1. **Phase 2–3: recurrent IPPO with a shared policy and decentralized critic**, PureJaxRL-style (one jitted `train_step`, vmap over W worlds, scan over T). Defaults from brief §7 are treated as hypotheses and swept with a separate tuning seed set.
2. **Phase 3 comparison: MAPPO** with a pooled-set centralized critic, on the same budget. Adopt it only if it beats IPPO on the pre-registered primary metric (implementation_plan §Exp 1).
3. **Phase 4: in-world neuroevolution** (evolution-only arm), then **Darwinian hybrid**, then **Lamarckian**. Run OpenES only as a small-net external-fitness reference, because it answers a different question.
4. **Phase 6: PBT over learning hyperparameters** (lr, entropy coefficient, γ) with worlds as members.

Why IPPO first: it is the brief's primary baseline, matches the decentralized individual-reward setting, has no privileged-state design problem in an open population, and published evidence shows independent PPO is competitive with centralized-critic methods on standard cooperative benchmarks (see lit review: de Witt et al. 2020; Yu et al. 2022 report MAPPO and IPPO close on several tasks). These are established results from fixed-population benchmarks. Whether they transfer to open populations with births and deaths is a hypothesis we test.

## 8. Recommended default configuration (hypotheses to sweep, not results)

| Component | Default | Sweep |
|---|---|---|
| Spatial | Conv16-Conv32(s2)-Dense | Option C (pooling) for small nets |
| Bio/inventory | MLP 64-64 | — |
| Entities | DeepSets mean+max, 64 per set | cross-attention (self-query) |
| Comm | Embed(17,16)+MLP32, masked pooling | channel removed / random / oracle (Exp 2 arms) |
| Fusion | Dense 256 + LayerNorm | without LayerNorm |
| Memory | GRU 128 | 32 / 64 / 256; FF; LSTM-128 once |
| Heads | F1 (action_type-conditioned), pointer target | F0, F2 |
| Critic | decentralized, shared trunk | separate; centralized (MAPPO) |
| Sharing | one policy per world | K families ∈ {4, 16}; per-agent (evolution arms) |
| PPO | lr 3e-4, γ 0.99, λ 0.95, clip 0.2, ent 0.01, rollout 256, epochs 4, grad-norm 0.5, minibatches 4 | lr {1e-4, 3e-4, 1e-3}; γ {0.99, 0.995, 0.999}; ent {0.003, 0.01, 0.03}; BPTT chunk {32, 64, 128} |
| Normalization | advantage normalization per minibatch; no reward normalization by default | value/return normalization (see lit review: 37 details) |
