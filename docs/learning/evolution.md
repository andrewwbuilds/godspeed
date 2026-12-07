# Evolutionary learning framework (`learning/evolution/`)

Genomes, mutation, inheritance regimes, lineage tracking, policy families, diversity metrics and
evolution-only optimisers for GODSEED's Engineer 2 workstream (brief §9, `inherit()` from §14,
genome/lineage checkpointing from §18). Everything is generic over an arbitrary Flax params pytree
and vectorised with `jax.vmap` / `jax.jit`; there are no per-agent Python loops in hot paths. Host
code is only used for Parquet export.

Out of scope here: physical birth (Engineer 1 decides when a birth happens and which slot the child
takes), the PPO engine, and the hybrid RL+evolution loop.

## Module map

| module | contents |
|---|---|
| `traits.py` | `TraitSpec`, `TraitTable`, the **provisional** trait table |
| `genome.py` | `Genome` pytree, founder sampling, trait accessors |
| `mutation.py` | `TraitMutationConfig` (array pytree), `NeuralMutationConfig`, `mutate_traits`, `mutate_params`, `reflect_into` |
| `inheritance.py` | `InheritanceConfig`, `AgentPolicy`, `BirthInfo`, `LineageRecord`, `Offspring`, `inherit`, `inherit_batch`, `crossover` (disabled) |
| `lineage.py` | id allocation, `LineageTable` (device column store), `LineageTracker` (extinction), Parquet export |
| `families.py` | policy-family assignment (shared / per_lineage / independent) |
| `diversity.py` | trait variance, sampled pairwise param distance, surviving lineages, Shannon diversity of families |
| `population.py` | `Population`, `init_population`, `reproduce`, `kill`, pending-birth queue |
| `optimizers.py` | `OpenES`, `TruncationGA`, `evolve` |
| `checkpoint.py` | `EvolutionState` and Orbax save/restore |
| `validate.py` | measured validation runs (`python -m learning.evolution.validate toy`) |

## Genome

```python
@struct.dataclass
class Genome:
    traits: Array  # [T] float32, natural units (table below)
    neural: Any  # params pytree: the agent's BIRTH params (genetic neural init)
    init_seed: Array  # [2] uint32 raw PRNG key the neural component was last drawn from
    genome_id: Array  # int32, unique per world, -1 for empty slots
    parent_genome_id: Array  # int32, -1 for founders
```

A population is the same struct with a leading `[A]` axis on every leaf (`founder_genomes` builds it
with `jax.vmap`). Raw `uint32` keys (`jax.random.PRNGKey`) are used throughout so keys can be
stored, compared and checkpointed as plain arrays.

### Trait table (PROVISIONAL, TO COORDINATE WITH ENGINEER 1)

Engineer 1's simulation is the authority on what each trait physically does. This table fixes only
the names, units, bounds, defaults and default mutation operators the learning side uses. Values are
stored in natural units so the simulation reads them directly.

| trait | low | high | default | units | meaning | default mutation |
|---|---|---|---|---|---|---|
| `metabolic_efficiency` | 0.5 | 1.5 | 1.0 | dimensionless multiplier | energy extracted per unit of food consumed | gaussian, 0.05 × range |
| `movement_cost` | 0.5 | 2.0 | 1.0 | dimensionless multiplier | multiplies the sim's base energy cost per cell moved | gaussian, 0.05 × range |
| `thermal_tolerance` | 2.0 | 20.0 | 8.0 | sim temperature units (half-width) | half-width of the no-damage temperature band | gaussian, 0.05 × range |
| `perception_radius` | 1.0 | 5.0 | 4.0 | grid cells | perception radius; capped at 5 by the 11×11 egocentric grid | gaussian, 0.05 × range |
| `reproductive_investment` | 0.1 | 0.9 | 0.5 | fraction of parent energy | energy share transferred to the offspring at birth | gaussian, 0.05 × range |
| `learning_rate_multiplier` | 0.1 | 10.0 | 1.0 | dimensionless multiplier | multiplies the base optimiser learning rate (Baldwinian knob) | log-normal, σ = 0.1 |

All traits default to reflecting boundaries and per-birth mutation rate 1.0. `TraitTable.replace_spec`
changes any row; the open coordination items are listed under *Open questions*.

## Mutation

`TraitMutationConfig` is a pytree of per-trait arrays (`distribution`, `scale`, `rate`, `boundary`,
`low`, `high`), so it is jit/vmap friendly and checkpointed with the state.

| distribution | proposal | `scale` means |
|---|---|---|
| gaussian | `x + scale·(high−low)·N(0,1)` | std as a fraction of the trait range |
| lognormal (multiplicative) | `x · exp(scale·N(0,1))` (requires `low > 0`) | std of the log factor |
| cauchy (heavy-tailed) | `x + scale·(high−low)·Cauchy(0,1)` | Cauchy scale as a fraction of the range |

Each trait mutates with probability `rate`. Boundaries: **reflect** folds the proposal back into
`[low, high]` by repeated mirroring (a triangle wave, so arbitrarily large Cauchy jumps still land
inside); **clip** saturates at the bound. A final clip guarantees bounds under floating point. Extreme
proposals are clamped before folding (Cauchy draws to ±1e4, log factors to ±80) so results stay
finite; property tests check bounds and finiteness for scales up to 50 × range.

`NeuralMutationConfig` (static, hashable):

- `sigma`: additive Gaussian std; `rate`: per-parameter perturbation probability.
- `layer_scales`: ordered `(substring, factor)` rules matched against the `/`-joined leaf path, for
  example `(("GRUCell", 0.5), ("Dense_0", 0.0))`; first match multiplies `sigma`, unmatched leaves use 1.
- `reseed_prob`: probability that the whole neural component is replaced with `init_fn(new key)`
  (re-seeded init) instead of perturbed. The new key is recorded in `Genome.init_seed`.

**Crossover** is stubbed: `crossover(...)` and `InheritanceConfig(crossover=True)` raise
`NotImplementedError` until asexual inheritance is validated (brief §9).

## Inheritance regimes

```python
offspring = inherit(parent_genome, parent_policy, inheritance_config, rng, birth=BirthInfo(...))
# offspring.genome, offspring.params (initial params), offspring.carry (initial recurrent state),
# offspring.record (LineageRecord)
```

`parent_policy` is an `AgentPolicy(params=<parent's current learned params>, carry=<parent's
recurrent state>)`. `birth` carries ids allocated by the caller (`reproduce` does this) and the
parent's identity fields; it is keyword-only, beyond the brief's four-argument signature.

**Birth params versus learned params.** Every agent has two neural stores that are never mixed:
`Genome.neural` holds the params it was born with, and `Population.policy_params[family_id]` holds
the params it acts and learns with. Darwinian inheritance reads only the first.

```mermaid
flowchart LR
  PG["parent Genome.neural<br/>(birth params)"] -->|"darwinian: mutate"| OP["offspring initial params<br/>= offspring Genome.neural"]
  PL["parent policy params<br/>(learned)"] -->|"lamarckian: mutate"| OP
  R["rng only"] -->|"cultural_control: init_fn(fresh key)"| OP
```

| regime | offspring initial params | reads parent birth params | reads parent learned params |
|---|---|---|---|
| `darwinian` | `mutate(parent_genome.neural)` (or re-seeded) | yes | **never** |
| `lamarckian` | `mutate(parent_policy.params)` (or re-seeded) | no | yes |
| `cultural_control` | `init_fn(fresh key)`, no weight copying | no | no |

In every regime the offspring's initial params become its own `Genome.neural`, so under Lamarckian
inheritance acquired weights become heritable, and under Darwinian inheritance a child's children see
what it was born with, never what it learned. Traits are inherited and mutated in every regime by
default; `trait_inheritance="fresh"` samples them uniformly within bounds instead, for a control that
shares no heritable state at all with the parent.

Recurrent state: the newborn's carry is zeros with the parent's carry structure (contract §StepInfo:
"recurrent state resets to zeros (or inherited init) on born"). It is never copied.

### Cultural-control versus shared policy updates

Cultural-control is the "inherited weights are not culture" control from brief §11. The newborn's
weights are a function of the rng alone (a test checks that two completely different parents give
bit-identical offspring weights under the same key). Any behaviour the newborn later shares with its
parent must therefore have travelled through the environment: observation, signals or artifacts.

That only holds if each agent owns its weights. With a **shared** or **per-lineage** policy family,
all members act with one jointly trained parameter set; a newborn that joins such a family acts with
the family's trained weights from its first tick, and every gradient step from any member changes
every other member's behaviour. Behaviour then spreads through the shared optimiser, which is weight
sharing, not social transmission. `validate_regime_family` therefore rejects `cultural_control` with
any family mode other than `independent`. Conversely, a population trained with a shared policy must
not be reported as cultural transmission even if behaviour spreads.

## Population, birth bridge and pending births

`Population` holds, per slot `[A]`: `genomes`, `carry`, `alive`, `agent_id`, `generation`,
`lineage_id`, `family_id`, `birth_tick`; per family `[F]`: `policy_params`; plus id counters, the
lineage table and the extinction tracker.

`reproduce(pop, BirthRequests(parent_slot, offspring_slot, valid), tick, inheritance_config,
population_config, rng)` applies a fixed-size batch of births: it allocates agent and genome ids
(cumsum over the valid mask; ids are never reused), gathers parent genomes and the parent family's
params, runs `inherit` under `vmap`, assigns families, scatters the offspring into their slots
(invalid rows are dropped, never written) and appends lineage records. It is jitted with the
population config static. Process a tick's births **before** reusing the parent's slot.

`PendingBirths` is a fixed-capacity queue for birth requests that arrive before they can be
materialised (`enqueue_births` reports overflow; `flush_births` applies and clears). It is part of the
checkpoint.

## Lineage tracking

Founders get agent ids `0..n-1` and lineage ids equal to their slot, so a lineage is the clade of
one founder and `max_lineages >= num_founders`. Each birth record holds: `agent_id`, `parent_id`,
`genome_id`, `parent_genome_id`, `birth_tick`, `family_id`, `generation` (parent + 1), `lineage_id`,
`slot`, `world_id`, `regime` and `reseeded`.

- `LineageTable` is a preallocated device column store with a write cursor; rows beyond capacity are
  counted in `dropped` rather than silently lost.
- `update_lineages` / `kill` recount alive members per lineage with `segment_sum` and return the
  lineages that went extinct at this tick; `extinct_tick` records when.
- `write_lineage_parquet` exports the filled rows as a contract **BirthEvent** table
  (`contracts.schemas.BIRTH_EVENT_SCHEMA`: `schema_version`, `world_id` int32, `tick` int64,
  `parent_id` int64 nullable, `offspring_id` int64, `parent_genome_id` int64 nullable,
  `offspring_slot` int32) followed by extra columns `offspring_genome_id`, `family_id`, `generation`,
  `lineage_id`, `regime`, `reseeded` and `trait_<name>` for every trait. It is written through
  `contracts.schemas.write_table`, which validates the contract columns. Founders appear with null
  parent fields and `regime = "founder"`.

## Policy families

`family_id[slot]` indexes `policy_params`. Pure array functions:

| mode | founders | newborn |
|---|---|---|
| `shared` | all family 0 | family 0 |
| `per_lineage` | family = lineage | parent's family; founds a new family if the L2 distance from its initial params to the family's params exceeds `family_threshold` and capacity remains (the new family starts from the newborn's params) |
| `independent` | family = slot (F = A) | family = own slot; the slot's params are overwritten with the offspring's initial params |

`family_threshold = inf` (default) disables founding. Family ids are not recycled yet.

## Diversity metrics

`diversity_metrics(traits, params, alive, lineage_id, family_id, rng, max_lineages, max_families,
sample_size)` returns alive count, per-trait variance over alive agents, mean pairwise L2 parameter
distance over a random sample of alive agents (NaN with fewer than 2 alive), surviving lineages,
surviving families, Shannon entropy of the family distribution (nats) and its exponential (effective
number of families). All are masked fixed-shape computations, usable inside `jit`.

## Evolution-only optimisers

Both strategies flatten the params pytree once and return candidates as a batched pytree
`[N, ...]`, so a fitness function can `vmap` a policy over them. The caller supplies
`fitness_fn(batched_params, rng) -> [N]` (higher is better), typically an environment rollout.

- `OpenES(template, pop_size, sigma, learning_rate, weight_decay)`: antithetic Gaussian sampling,
  centred-rank fitness shaping, Adam on the mean (Salimans et al., 2017).
- `TruncationGA(template, pop_size, num_elites, sigma)`: truncation selection with elitism; elites are
  re-evaluated every generation, which guards against noisy-fitness lucky draws (Such et al., 2017).
- `evolve(strategy, fitness_fn, params0, rng, num_generations)` runs ask/evaluate/tell in one jitted
  `lax.scan` and returns the final state plus per-generation mean and max fitness.

### Measured: toy objective

Command (CPU, 4 vCPU, JAX 0.12.1):

```bash
python -m learning.evolution.validate toy --seeds 0 1 2 3 4 --generations 300 --pop-size 64
```

Task: evolve a 2×32 tanh MLP (1,153 params) to regress `y = sin(3x)` on 64 points in [−1, 1];
fitness is −MSE. Each method gets 300 × 64 = 19,200 fitness evaluations per seed. Random search
reports the best of 19,200 fresh random initialisations; ES/GA report the final mean or top elite.

| method | final MSE, mean ± sd over 5 seeds | min | max |
|---|---|---|---|
| OpenES (σ = 0.05, lr = 0.03) | 0.0041 ± 0.0016 | 0.0027 | 0.0068 |
| TruncationGA (8 elites, σ = 0.03) | 0.0018 ± 0.0006 | 0.0013 | 0.0024 |
| random search (same budget) | 0.0528 ± 0.0043 | 0.0477 | 0.0592 |

Initial MSE of the seed's starting params ranged 0.125–1.235. Each ES/GA run took about 0.5–0.65 s
of wall-clock after compilation. Hyperparameters were not tuned. This validates the optimiser
plumbing on a toy objective only; it says nothing about agent behaviour.

### Measured: mock food collection (mocks/ M1)

The production controller is still being built, so this uses `learning/evolution/mock_food.py`:
`ForagerMLP`, a minimal evolvable feedforward policy (egocentric grid + biological state → masked
logits over `action_type` and `direction`; the other heads take their guaranteed default entry and are
inert in this task). 31,825 parameters, random init, no hand-coded behaviour. Fitness of a candidate
is food per slot averaged over 2 training worlds × 256 ticks with all agents acting on that
candidate (worlds are the unit, common random numbers within a generation).

```bash
python -m learning.evolution.validate mock_food --seeds 0 1 2 3 4 --generations 200 --pop-size 64 \
  --train-worlds 2 --train-steps 256 --es-sigma 0.05 --es-lr 0.01 --ga-sigma 0.02 \
  --out benchmarks/learning/results/evolution_mock_food.json
```

Evaluation uses the protocol of `benchmarks/learning/baseline_gap.py`: 16 fresh worlds per run,
256 ticks, no training. Per-run values are means over the 16 evaluation worlds; a run (seed) is the
experimental unit.

| policy | per-run food/slot | mean ± sd over 5 runs |
|---|---|---|
| random policy (masked uniform, BASELINE) | 2.16, 2.19, 1.70, 1.77, 1.75 | 1.91 ± 0.24 |
| ForagerMLP at random init (no evolution) | 1.89, 1.27, 1.68, 1.50, 1.48 | 1.56 ± 0.23 |
| ForagerMLP evolved with OpenES | 17.94, 18.23, 17.80, 18.65, 18.33 | 18.19 ± 0.33 |
| ForagerMLP evolved with TruncationGA | 15.19, 15.95, 15.41, 15.49, 15.30 | 15.47 ± 0.29 |
| heuristic policy (privileged BASELINE, from `baseline_gap.md`) | — | 26.49 ± 0.75 |

Evolution raises food intake about 9–10× over random and over the unevolved init, on held-out
worlds, and the evolved gap is small relative to the random-to-evolved difference. Hyperparameters
were tuned on a single held-out seed (100) with a small grid: OpenES σ 0.05 / lr 0.01 (17.6–18.8),
and GA σ 0.02 (14.6). Each 200-generation run takes ~66–76 s on this machine's 4 CPUs. The privileged
heuristic baseline is still ahead (26.49), which is expected for a 32K-param reactive policy trained
for 200 generations with no recurrence. These are mock-env numbers and say nothing about Engineer 1's
simulation.

## Checkpointing

`EvolutionState(population, trait_mutation, pending, rng, tick)` holds genomes (birth params),
learned/family params, recurrent state, identities and counters, lineage table and extinction
tracker, trait mutation config, pending births, RNG and tick. `save_evolution_state(path, state,
static_config_dict(inheritance_config, population_config))` writes it with Orbax plus a JSON file for
static configuration (regime, neural mutation rules, family mode, sizes). `restore_evolution_state`
restores against a template; `configs_from_static` rebuilds the configs (the caller passes `init_fn`
again, since it is code). A test checks that a restored state continues bit-identically to the
uninterrupted one on CPU.

## Tests

`pytest tests/learning/evolution -q` covers: trait bounds under every distribution/boundary combination
(Hypothesis property tests, including extreme scales), reflection correctness, mutation statistics
against config (Gaussian std, log-normal log-std, Cauchy median |Δ|, per-trait rates, clip vs
reflect mass at the bound), per-layer neural scaling, sparse neural mutation, re-seeding, Darwinian
never copying learned params (distinct birth vs learned params, output invariant to learned params),
Lamarckian copying them, cultural-control sharing nothing (output invariant to the parent, ~0
correlation), recurrent reset, lineage records, unique ids over many generations, extinction
detection, BirthEvent-compatible Parquet, family modes, pending-birth queue, diversity metrics vs
brute force, ES/GA convergence and reproducibility, the Orbax round-trip, and the mock food-collection
forager (actions valid under the contract mask, shared random numbers within a generation, evolution
driving the fitness up). Tests use small stand-in MLP and GRU params
(`tests/learning/evolution/standins.py`), not the production controller.

## Open questions

- **Engineer 1:** trait bounds, units and the mapping of each trait to sim physics; whether
  `perception_radius` is continuous or rounded; whether REPRODUCE stays a sim rule; who allocates
  `agent_id` (the learning side allocates ids by default; sim-assigned ids can be passed as
  `BirthRequests.offspring_agent_id`).
- Family-id recycling for long runs in `per_lineage` mode, and a sensible `family_threshold` scale
  (depends on the production controller's parameter count).
- Crossover design (uniform vs layer-wise) once asexual inheritance is validated.

## Trait-mediated selection world (`selection.py`)

`SelectionWorld`-style helpers layer an explicit energy ledger, death rule and M6-style
reproduction rule on the mock gridworld, because a heritable trait has to modulate them. The mock
still supplies all physics (movement, food competition, observation, masks); it is built with
`food_energy=0`, `energy_decay=0` and `reproduce_threshold=2.0`, so its own energy and birth
mechanics are inert. Learning-side:

```
e' = clip(e - energy_decay + food_energy * trait_effect * food_consumed, 0, max_energy)
```

`trait_effect` is the agent's `metabolic_efficiency` (or 1.0 in the no-selection control arm). An
agent with `e' <= 0` dies; a living agent with `e' >= reproduce_threshold` pays `reproduce_cost` and
puts an offspring with `offspring_energy` into the lowest-index slot empty at the start of the tick.
Genomes, identities, lineages and families come from `population.reproduce`, so what evolves is the
real `Genome`/`inherit` machinery.

The policy is a `bias` vector of eight logits over `action_type` (random init, masked; the other
heads take a uniformly random valid entry, as in `agents/baselines/random_policy`). With
`adapt_period > 0` each agent also runs a gradient-free (1+1) hill-climb on its own bias: every
`adapt_period` ticks it perturbs the bias and keeps the perturbation only if its energy improved.
That is a lifetime learner with no gradients, so Lamarckian inheritance has an acquired component to
transmit.

`run_worlds(worlds, ticks, seed, ...)` runs independent worlds under one jit/vmap/scan and returns
the final states plus per-chunk totals (births, deaths, food, alive, trait moments, lifetimes, and
the parameter distance of every newborn from its parent's birth and learned params — the last two
identify the inheritance regime quantitatively).

## Experiments (plan criteria 4.3, 4.4, 4.5)

```bash
python -m experiments.learning.evolution_selection --criterion 43 --seeds 0 1 2 3 4 5 6 7 8 9
python -m experiments.learning.evolution_selection --criterion 44 --seeds 0 1 2 3 4 5 6 7 8 9
python -m experiments.learning.evolution_selection --criterion 45 --seeds 0 1 2 3 4
```

Outputs (all MEASURED on the mock, never on the production simulation):
`benchmarks/learning/results/evolution_selection_{43,44,45}.parquet` (per run and per world rows),
`evolution_selection_44_trace.parquet` (per-200-tick trajectory), plus `.json` summaries and `.md`
tables. World parameters were tuned on tuning seed 7 only, both arms; seeds 0-9 are evaluation.

### 4.3 selection sanity - criterion met

One heritable trait with a known gradient: `metabolic_efficiency` multiplies the energy gained from
food. Arm A lets it act (predicted direction: up). Arm B is the control: identical worlds, seeds,
policy and mutation, but every agent's trait effect is fixed at 1.0, so death is independent of the
heritable trait and it can only drift. DV: mean trait over living agents, time-averaged over 2000
ticks. 10 runs per arm, 4 worlds per run, run = experimental unit.

| arm | mean +- sd over 10 runs |
|---|---|
| selection | 1.169 +- 0.047 |
| control | 0.992 +- 0.040 |

Welch t = 9.09, df = 17.5, p = 4.7e-08, direction selection > control. Turnover in the selection arm:
about 38 births and 30 deaths per world over 2000 ticks, so the shift comes from births and deaths,
not from a within-lifetime update.

### 4.4 evolution-only persistence - criterion met

No gradients anywhere, no lifetime adaptation, T = 1e5 ticks, one world per seed, 10 seeds: 10/10
worlds still have agents at the end (extinction rate 0.00), 632-864 births per world, maximum
generation 40-60, and the trait rises to 1.27-1.42 with no learning signal at all. The mean trait
across worlds is 1.373 +- 0.047 at the end. Ages and reproduction are the only selection pressure.

### 4.5 per-regime exploratory runs (3000 ticks, 5 seeds x 4 worlds)

Each agent hill-climbs its action bias every 8 ticks, so there is an acquired component.

| regime | trait (time-avg) | alive frac | births | deaths | mean lifetime | max gen | newborn vs parent birth params | newborn vs parent learned params |
|---|---|---|---|---|---|---|---|---|
| darwinian | 1.193 +- 0.090 | 0.99 | 67 +- 10 | 59 +- 10 | 517.5 +- 66.5 | 6.0 | 0.016 +- 0.001 | 0.595 +- 0.074 |
| lamarckian | 1.178 +- 0.131 | 0.99 | 55 +- 11 | 47 +- 11 | 598.6 +- 91.2 | 6.0 | 0.557 +- 0.046 | 0.016 +- 0.001 |
| cultural_control | 1.195 +- 0.086 | 0.99 | 66 +- 9 | 58 +- 9 | 514.0 +- 59.3 | 5.9 | 0.112 +- 0.005 | 0.633 +- 0.086 |

Interpretation, limited to what the measurements support:

- The inheritance regimes are exactly as specified. A Darwinian newborn sits 0.016 (the mutation
  scale) from the parent's *birth* params and 0.595 from the parent's *learned* params; Lamarckian is
  the mirror image (0.557 / 0.016); cultural-control is 0.112 from both, i.e. an independent draw
  (its size is simply the init scale), so it shares nothing with the parent.
- At this scale the three regimes show no pre-registered regime effect on the population-level
  outcomes measured here (trait mean, survival, births, lifetimes): no criterion for a regime effect
  was pre-registered, and the unpaired SD presentation hides paired per-seed contrasts that the
  committed Parquet does support (Lamarckian better on deaths -11.95 +/- 6.09, p = 0.0055, and
  food/slot +0.00063, p = 0.0004, at n = 5; exploratory, and the deaths result is marginal under a
  Bonferroni correction for the eight outcomes tested). The report states it as "no pre-registered
  regime effect; exploratory paired Lamarckian advantage on deaths and food/slot at n = 5". The behavioural difference that exists is
  in the weights themselves, not in these aggregate outcomes. Reporting a regime advantage here
  would not be supported by these numbers.
- The trait rises under all three regimes in this world because the trait acts through survival, not
  through the neural component; the regimes differ only in what the *policy* inherits.

### Coordinator (`coordinator.py`)

`EvolutionCoordinator` owns one `CoordinatorState` = population (genomes, policies, carry,
identities, lineage table and tracker, counters) + pending inheritance operations + RNG + tick, plus a
free `extra` subtree so the PPO training state can be composed beside it later. `save`/`restore`
round-trip through Orbax with a JSON sidecar of the static configuration (regime, neural mutation,
family mode, sizes, trait table), and `load_coordinator` rebuilds the coordinator from that JSON. A
restored state continues bit-identically to the uninterrupted one, with or without an `extra`
subtree, and the transitions are jit-compatible.

## Experiment 1: evolution-only arm with the production controller

`experiments/exp1/evolution_arm.py` evolves the production recurrent actor-critic
(`agents.config.SMALL`, 114,544 parameters) end to end with OpenES and with a truncation GA. No
gradient is ever computed: the strategies search the flattened parameter vector and each candidate is
scored by rolling the environment out.

Budget matching (plan §0, "arms are compared at equal environment agent-steps"): GODS-4's PPO arms
report `slot_steps_per_run = 655360` (`40 updates x 128 rollout ticks x 16 worlds x 8 slots`, in
`experiments/results/survival_food_collection.json`). The evolution arms spend exactly the same:

```
pop_size x generations x worlds_per_candidate x horizon x num_slots
   16    x     40     x          4           x   32    x     8      = 655,360
```

So each candidate policy is scored on 4 worlds x 32 ticks and the whole search sees 640 candidates per
run — a deliberately small number of candidates, because the budget has to go into environment steps.

```bash
python -m experiments.exp1.evolution_arm --seeds 0 1 2 3 4 5 6 7 8 9
```

Evaluation (plan §1): the evolved parameters are frozen, then `learning.eval_export.evaluate_run`
runs 32 episodes of 256 ticks on held-out worlds (env seeds `5000 + 1000*run + episode`, never used in
training). One row per agent-episode goes to
`experiments/exp1/runs/arm=<arm>/run_id=<run>/eval_episode_held_out.parquet` (the exp1 column set) and
`run_manifest.parquet`; the summary is `experiments/results/exp1_evolution.json`.

| arm | food/slot (mean +- 95% CI over 10 runs) | mean lifespan (ticks) |
|---|---|---|
| OpenES (sigma 0.05, lr 0.02) | 4.57 +- 1.53 | 146.5 +- 21.7 |
| TruncationGA (2 elites, sigma 0.05) | 2.89 +- 1.01 | 119.7 +- 17.7 |
| no evolution (same architecture, random init) | 1.98 +- 0.21 | 108.8 +- 4.8 |

At this budget evolution beats the unevolved controller (about 2.3x food/slot for OpenES) but is far
behind the PPO arms trained at the same 655,360 slot-steps (30.8 +- 2.3 recurrent PPO; 31.8 +- 0.6
feedforward PPO, from `experiments/results/survival_food_collection.json`). That gap is the honest
result: 640 candidate evaluations cannot compete with ~5,000 gradient steps over 114K parameters. The
comparison says nothing about evolution's ceiling at a larger candidate budget.

### Measured: is 4.57 food/slot a candidate-budget artifact or a ceiling?

640 candidates is very few, so the AND-21 evolution-only number could reflect candidate starvation
rather than a limit of evolving this network. `experiments/exp1/evolution_budget.py` moves the
candidate count with the agent-step budget held fixed where it can, and pays for the larger counts
with more environment steps where it cannot (a candidate needs at least one survival-relevant
episode; 256 slot-steps is one 32-tick world, the smallest unit used here):

| arm | candidates | slot-steps per candidate | agent-step budget | food/slot (10 runs) | lifespan ticks |
|---|---|---|---|---|---|
| c640_p1024 (AND-21 baseline) | 640 | 1,024 | 655,360 | 4.566 +- 1.529 | 146.5 +- 21.7 |
| c2560_p256 (parity) | 2,560 | 256 | 655,360 | 5.031 +- 1.108 | 155.3 +- 17.2 |
| c2560_p1024 | 2,560 | 1,024 | 2,621,440 | 7.179 +- 2.012 | 177.3 +- 22.4 |
| c10240_p256 | 10,240 | 256 | 2,621,440 | 7.350 +- 1.585 | 183.4 +- 19.8 |

```bash
python -m experiments.exp1.evolution_budget --seeds 0 1 2 3 4 5 6 7 8 9
```

Paired per-seed contrasts (the same 10 seeds in both arms, so between-seed spread cancels):

| contrast | mean difference | 95% CI | n | budget |
|---|---|---|---|---|
| c2560_p256 - c640_p1024 | +0.466 food/slot | +-1.566 | 10 | both 655,360 agent-steps |
| c10240_p256 - c2560_p256 | +2.318 food/slot | +-1.857 | 10 | 2,621,440 vs 655,360 agent-steps |

Multiple regression over all 40 runs, `food/slot ~ 1 + log2(agent steps) + log2(candidates)`
(R^2 0.21): each doubling of the agent-step budget is worth +1.074 +- 1.110 food/slot, each doubling
of the candidate count +0.159 +- 0.785. Between-seed variance is large (sd ~2.5 food/slot), so these
are wide; the paired contrasts are the sharper statement.

What this says: **4.57 food/slot is not candidate starvation.** Quadrupling the candidate count at a
fixed agent-step budget moves the mean by half a food unit and the paired per-seed CI covers zero.
What the score tracks is environment experience: quadrupling agent-steps (with either 4x candidates
at the same per-candidate evaluation, or 4x candidates at a quarter of the evaluation) lands at 7.2-7.4
food/slot, and the two 2,621,440-step arms are within 0.2 of each other, so the extra candidates add
almost nothing once the steps are there. There is also no sign of a hard ceiling in these four points
— the trend is still upward with steps — but at 4x the AND-21 budget evolution reaches ~7.4 against
PPO's 30.8 at the smaller budget, so the ceiling, wherever it is, is not close to PPO's performance
under this budget regime. Only OpenES is swept; the GA was weaker at the baseline budget and is not
re-run here.

Exports: per-run episodes in the exp1 layout
(`experiments/exp1/runs/arm=openes_c<N>/run_id=openes-s<S>/eval_episode_held_out.parquet` plus
`run_id=all/run_manifest.parquet`) and the summary in
`benchmarks/learning/results/evolution_budget.{json,md,parquet}`.

## Experiment 1: policy-assignment arm (shared vs per-lineage vs independent)

`experiments/exp1/policy_families.py`. M1 has no reproduction, so "lineage" here is founder identity:
`family` gives slots 0-7 two policies (slot mod 2), `independent` gives every slot its own, `shared`
gives all slots one. Equal budget across arms: 20 updates x 128 ticks x 16 worlds x 8 slots =
327,680 slot-steps per run (half the PPO arms' budget, for wall-clock), 5 seeds, the same frozen
held-out protocol (32 episodes x 256 ticks, env seeds 5000+).

```bash
python -m experiments.exp1.policy_families --seeds 0 1 2 3 4 --updates 20 --family-policies 2
```

| mode | policies | food/slot (mean +- 95% CI over 5 runs) | mean lifespan (ticks) |
|---|---|---|---|
| shared | 1 | 21.88 +- 3.84 | 254.1 +- 2.4 |
| family | 2 | 18.19 +- 1.81 | 250.9 +- 3.0 |
| independent | 8 | 10.72 +- 1.17 | 218.7 +- 9.0 |

Splitting one budgeted policy across more parameter sets hurts at fixed agent-steps, monotonically in
the number of policies: 1 policy reaches about twice the food intake of 8. The mechanism is sample
efficiency (each policy sees fewer updates and fewer agent-steps), not a defect of the agents; it also
means an experiment that assigns one policy per agent must pay for it in agent-steps, and so must a
hybrid loop that wants per-agent learning.

## Hybrid RL + evolution (`learning/evolution/hybrid.py`)

Within-lifetime learning and between-generation inheritance in one loop: `rollout_len` ticks of
recurrent PPO per generation with independent per-slot policies (each agent updates only its own
parameters), then one generation boundary where the energy ledger, the M6-style death rule and
reproduction run, and `inherit` decides what the newborn's weights start from. The trait acts on the
energy ledger, so survival and reproduction depend on it, and the regimes differ only in what the
*policy* inherits:

* Darwinian: the parent's birth params (its genome), mutated;
* Lamarckian: the parent's current learned params (after its last PPO update), mutated;
* cultural-control: an independent fresh init — nothing is copied from the parent.

`HybridConfig.validate` requires `num_worlds == 1` (the engine shares `params[policy_index]` across
worlds, so a multi-world hybrid would let one world's births overwrite another's weights), independent
policies, and refuses cultural control with anything but per-agent weights.

```bash
python -m experiments.exp2.hybrid_inheritance --seeds 0 1 2 3 4 --generations 40
```

40 generations of 64 ticks, 5 seeds per regime, one world per seed; results in
`benchmarks/learning/results/hybrid_inheritance.parquet` (per run) and
`hybrid_inheritance_trace.parquet` (per generation).

| regime | trait (time-avg) | trait var | births | deaths | alive at end | extinct | policy divergence, first -> last | newborn vs parent birth params | vs parent learned params |
|---|---|---|---|---|---|---|---|---|---|
| darwinian | 1.030 +- 0.158 | 0.032 +- 0.017 | 13.6 | 10.6 | 7.0 +- 2.0 | 0/5 | 52.6 -> 22.8 | 6.77 +- 0.00 | 6.83 +- 0.02 |
| lamarckian | 1.030 +- 0.135 | 0.035 +- 0.028 | 14.2 | 12.2 | 6.0 +- 3.0 | 1/5 | 52.6 -> 18.2 | 6.82 +- 0.02 | 6.77 +- 0.00 |
| cultural_control | 0.943 +- 0.119 | 0.034 +- 0.025 | 12.6 | 9.0 | 7.6 +- 0.5 | 0/5 | 56.1 -> 56.2 | 56.17 +- 0.02 | 56.17 +- 0.02 |

What the runs support:

- The weight-level signature is exactly as specified. A Darwinian newborn sits 6.77 (the mutation
  scale) from the parent's *birth* params; a Lamarckian newborn sits 6.77 from the parent's *learned*
  params; cultural-control newborns sit 56 from both, i.e. an independent draw at the init scale.
- Inheritance changes the **distribution of learned policies within a generation**: with either weight
  inheritance the population's mean pairwise parameter distance falls from 52.6 to about 20 (clonal
  lineages), while cultural control stays at 56 (every newborn is a fresh draw, so only the
  within-lifetime PPO makes relatives similar). That is the clearest measured regime effect here.
- Trait and survivorship differences between regimes are inside one SD and no regime criterion was
  pre-registered: **no regime advantage is claimed.**
- Darwinian and Lamarckian are nearly equivalent at this scale because a parent's PPO drift within its
  lifetime is small next to the mutation scale (learned-vs-birth distance 6.83 vs 6.77 over a whole
  param vector). The follow-up sweep below measures that ratio directly: longer lifetimes at one
  update per lifetime do not raise it, a higher learning rate does.
- Learning is weak in this loop (PPO KL about 1e-3 per update, ~40 updates per agent): food intake per
  generation is 8-11 units for 8 slots, and the trait is under selection (it drifts to ~1.03-1.11 from
  a 1.0 initial mean) but the population barely turns over (about 10 deaths in 40 generations), so
  selection pressure is mild. This is an exploratory comparison of mechanisms, not a demonstration of
  cumulative evolution.

## Stronger within-lifetime learning: where Lamarckian inheritance stops being a no-op

The hybrid runs above found Darwinian and Lamarckian near-equivalent because a parent's lifetime PPO
drift is small next to the neural mutation scale. `experiments/exp2/hybrid_learning_sweep.py` measures
that directly: `param_drift` is the mean L2 distance between each living agent's learned parameters and
the parameters it was born with, and the mutation scale is the realised L2 norm of the heredity noise
(sigma 0.02 over 114,544 parameters, ~6.77). The sweep moves the two knobs that could raise drift —
learning rate and lifetime length — with still one PPO update per lifetime, 20 generations, one world
per run:

```bash
python -m experiments.exp2.hybrid_learning_sweep --seeds 0 1 2 --generations 20
python -m experiments.exp2.hybrid_learning_sweep --lrs 0.01 --lifetimes 4 --seeds 0 1 2 3 4 5 6 7 \
    8 9 10 11 12 13 14 15 --generations 20   # extended cell, resumes the ones already measured
```

| learning rate | lifetime ticks | drift (Darwinian) | drift / mutation | same ratio, Lamarckian | PPO KL per update | runs per cell |
|---|---|---|---|---|---|---|
| 0.0003 | 64 | 0.66 +- 0.08 | 0.10 | 0.09 | 1.4e-03 | 3 |
| 0.0003 | 128 | 0.66 +- 0.08 | 0.10 | 0.08 | 1.7e-03 | 3 |
| 0.0003 | 256 | 0.64 +- 0.10 | 0.09 | 0.08 | 1.4e-03 | 3 |
| 0.003 | 64 | 3.56 +- 0.39 | 0.53 | 0.47 | 1.5e-02 | 3 |
| 0.003 | 128 | 3.56 +- 0.23 | 0.53 | 0.49 | 1.4e-02 | 3 |
| 0.003 | 256 | 3.14 +- 0.30 | 0.46 | 0.45 | 1.1e-02 | 3 |
| 0.01 | 64 | 8.43 +- 2.56 | 1.25 | 1.24 | 4.7e-02 | 3 |
| 0.01 | 128 | 7.13 +- 3.28 | 1.05 | 0.91 | 3.9e-02 | 3 |
| 0.01 | 256 | 7.54 +- 3.44 | 1.11 | 0.86 | 3.0e-02 | 16 |

Results in `benchmarks/learning/results/hybrid_learning_sweep.parquet` (per run),
`hybrid_learning_sweep_trace.parquet` (per generation) and the JSON/MD summaries beside them.

**Learning rate sets the drift; lifetime length at one update per lifetime does not.** Across a 4x
range of lifetime length (64 to 256 ticks) the drift stays flat within noise at every learning rate;
across the learning-rate range it rises about 10x, from a ratio of 0.09-0.10 (AND-21's 3e-4) through
0.45-0.53 (3e-3) to 0.86-1.27 (1e-2). A longer lifetime at a fixed number of updates mainly adds data
per update, which if anything shrinks the step at a fixed learning rate. So the fair statement is that
**Lamarckian inheritance is a near no-op below lr ~3e-3 and only reaches the mutation scale at lr
1e-2**, where the learned component of a lifetime is as large as the heredity noise.

Sanity arm, Lamarckian minus Darwinian, paired by seed:

| cell | n | newborn vs parent *learned* params | learned-policy divergence (last gen) | deaths | alive at end | food/gen |
|---|---|---|---|---|---|---|
| pooled | 40 | -3.22 +- 0.84 | +1.07 +- 7.07 | -1.25 +- 2.06 | +0.20 +- 1.30 | +4.01 +- 6.77 |
| lr0.0003_len64 | 3 | -0.03 +- 0.00 | +5.42 +- 7.61 | +3.67 +- 3.64 | -0.33 +- 1.73 | -0.08 +- 2.12 |
| lr0.01_len64 | 3 | -5.73 +- 2.23 | +11.66 +- 22.17 | -1.33 +- 5.70 | +2.33 +- 5.58 | +3.47 +- 2.69 |
| lr0.01_len256 | 16 | -5.34 +- 0.75 | -0.16 +- 15.84 | -2.81 +- 4.21 | +0.50 +- 2.69 | +7.56 +- 16.55 |

- The weight-level effect is exactly where it should be and is well resolved: a Lamarckian newborn
  starts 3.2 +- 0.8 closer (pooled) — 5.3 +- 0.8 at the strongest setting — to its parent's learned
  parameters than a Darwinian newborn does. So the mechanism transmits learned weights, and by lr 1e-2
  it transmits a quantity comparable to the mutation.
- **No behavioural or survivorship difference is resolved even at that setting.** With 16 seeds at
  lr 1e-2 / 256 ticks, Lamarckian minus Darwinian is -0.16 +- 15.8 on final within-generation
  divergence, -2.8 +- 4.2 deaths, +0.5 +- 2.7 agents alive and +7.6 +- 16.6 food per generation.
  The one apparent survivorship difference at 8 seeds (-7.6 +- 2.9 deaths) did not survive doubling
  the seeds, so it was noise: it is reported here rather than dropped.
- Cultural control at the strongest setting has the largest drift (ratio 1.27) because every newborn
  is a fresh draw that then learns, and its within-generation divergence stays at the init scale
  (56 -> 48) instead of collapsing to ~22 under weight inheritance.

What this does and does not establish: at these sample sizes the design can resolve a drift/mutation
ratio crossing 1, a weight-level signature of 3-5 L2 units, and nothing smaller in fitness or
survivorship. A Lamarckian advantage, if it exists, needs either a much stronger selection pressure
(the population here turns over a handful of agents per generation) or a pre-registered test with
more worlds, not a further re-reading of these runs. No regime advantage is claimed.

## Composed checkpoint (`learning/evolution/compose.py`)

`compose(training_state, coordinator_state, extra)` joins the PPO half (params, optimizer state,
recurrent memory, policy ids, agent ids, counters, RNG) and the evolutionary half (genomes, lineages,
families, pending inheritance, RNG, tick) into one `HybridState` pytree. `save_all` writes it with
Orbax plus a JSON sidecar of the training config and the static evolutionary config; `load_all`
restores against a template and the result is bit-identical on CPU (`tree_allclose`). `compose`
rejects mismatched world or slot counts, so a hybrid cannot silently restore halves that do not belong
to the same population.
