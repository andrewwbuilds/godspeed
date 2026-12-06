# World simulation architecture (Engineer 1)

This document records the design of `simulation/`, the main technical decisions
and the alternatives we considered. Integration details for the other
workstreams are in [integration.md](integration.md). Open issues are in
[limitations.md](limitations.md).

## Goals and non-goals

The simulation defines **primitive physical and biological laws only**. It
contains no professions, trading systems, recipes, technology trees, social
structures or symbol meanings. Any functional advantage of a behaviour comes
from simulated physics, for example:

| Behaviour that *could* emerge | Physics it relies on |
| --- | --- |
| Tool use | Harvest yield scales with `hardness x sharpness` of the held object relative to the target material. Tools wear down. |
| Rafts and bridges | Objects whose effective density (`material.density x geometry.buoyancy`) is below 1 float, and a floating object makes deep water walkable. |
| Shelter | Objects next to an agent insulate it in proportion to `coverage x thermal_resistance x (1 - conductivity)`. This reduces thermal exposure and hazard damage. |
| Cooperative hauling | Pushing forces on a rigid group (objects joined by `ATTACH`) add up. A group moves only when the net force exceeds `sum(mass x friction)`. |
| Food sharing and trade | `TRANSFER` moves one unit to an adjacent agent. Nothing rewards or structures exchange. |
| Persistent information | `WRITE`/`READ` store a small integer on a tile. Its value can only be read by an adjacent agent. |

## Reference systems reviewed

* **JaxLife** (Lu et al., 2024, [arXiv:2409.00853](https://arxiv.org/abs/2409.00853)):
  a fully JAX terrain grid with energy, drifting Perlin weather, agents with
  continuous positions, asexual reproduction with weight perturbation,
  messages to the nearest agents, and programmable "robots". We adopted:
  fully jitted fixed-capacity state, local observation of the nearest K
  entities, explicit energetic costs on every action, and terrain dynamics
  that relax towards a base state. We deliberately differ: grid-discrete
  positions (deterministic collisions), explicit materials and joints instead
  of programmable robots, and a factorised discrete action space shared with
  the learning engine. JaxLife does not document conflict resolution, so we
  specify ours (see below).
* **Neural MMO 2.0** (Suarez et al., NeurIPS 2023 Datasets & Benchmarks):
  procedurally generated tile maps, food and water foraging, event logs, about
  3,000 agent steps per CPU core per second (reported). Its professions,
  markets and item tiers are exactly the hard-coded civilisation mechanics
  GODSEED must avoid, so we only borrow the survival needs (food plus water),
  tile-based perception and the event-log idea.
* **JaxMARL / Craftax-style environments**: functional `reset`/`step` with
  explicit keys, `vmap` over environments, and `lax.scan` rollouts. Our API
  follows that convention so the learning engine can use the same patterns.

## Core decisions

| Decision | Choice | Alternatives considered | Rationale |
| --- | --- | --- | --- |
| Space | Discrete grid, one agent and at most one object per tile | Continuous positions (JaxLife) | Exact collision rules, cheap O(1) occupancy lookup, deterministic resolution, simple masks. |
| Data layout | Structure of arrays in `NamedTuple` PyTrees | Flax `struct.dataclass`, chex | No extra dependency for `contracts/`, and works natively with vmap, jit and Orbax. |
| Capacity | Fixed `max_agents` / `max_objects` with alive masks | Dynamic arrays | No recompilation when the population changes. |
| Neighbour search | Scatter into occupancy grids, then fixed-window gather (11x11) and `top_k` | Pairwise distances, spatial hashing | O(A * V^2) instead of O(A^2). The grid is already the hash. |
| Conflict resolution | A fresh random priority permutation each tick, from the world RNG | Slot order, fixed agent ids | Slot order would let array position decide outcomes (an exploitable ordering). A random per-tick permutation is fair and reproducible from the seed. |
| Divisible resources | Split in proportion to demand | First come, first served | Order-free, and never over-allocates. |
| Rigid groups | Joints on the grid edges between adjacent objects. Connected components via bounded label propagation. | General rigid-body physics | Bounded cost (`max_attachment_group` iterations). Group size is capped exactly because each group can join at most one merge per tick. |
| Directions | Relative to the agent's orientation | Absolute compass | Egocentric control, so policies generalise across rotations. |
| Targets | `target_id` indexes the actor's own observed agent list | Global ids | Makes remote manipulation and identity leakage impossible by construction. |
| Inheritance | The simulation copies parent *physical traits* as a placeholder. The learning engine overrides them via `apply_inheritance`. | Mutation inside the simulation | Engineer 2 owns genetics. The simulation owns eligibility, placement, energetics and the birth event. |
| RNG | Legacy `uint32[2]` keys, folded with the tick | Typed keys | Easy to serialise into checkpoints. |

## Tick semantics

One call to `env.step` advances tick `t` to `t+1`:

1. Scheduled interventions for tick t. *(Applied at the end of step t-1, so the
   state passed to `observe` already includes them.)*
2. Environmental dynamics for tick t: hazard lifetimes and spawns, vegetation
   and wood regrowth, and object weathering.
3. Observations: `observe(state)`, done by the caller.
4. Action submission: `step(state, actions, rng)`.
5. TURN, then MOVE, resolved simultaneously. Then PUSH for objects and rigid
   groups.
6. CONSUME, PICK_UP/harvest, TRANSFER, DROP/form, MODIFY, ATTACH/DETACH, and
   WRITE/READ, as sub-phases in that order. Agents act simultaneously inside a
   sub-phase.
7. Biology: metabolism plus action costs, hydration, body temperature,
   damage and recovery, ageing.
8. Deaths (inventory, held object and carcass go to the tile), then births.
   A slot freed in this tick is never refilled in the same tick.
9. Communication: symbols emitted at tick t become observable at t+1 and only
   then. Senders that die in tick t are silenced.
10. Events: a fixed-capacity buffer (see `simulation/events.py`).
11. `tick := t+1`, then steps 1-2 for the new tick.

Training, interactive play and replay share this one transition function, so
observation timing is the same everywhere.

### Movement resolution details

* Movers that contest the same tile: the highest priority wins.
* A move into a tile occupied by an agent that is not leaving fails.
* Head-on swaps (A to B's tile and B to A's tile) both fail: agents cannot
  pass through each other.
* Chains (A follows B into B's vacated tile) and longer rotations succeed.
* All of this is computed as a monotone fixed point with `lax.while_loop`.

### Push resolution details

* The force on a group is the sum over pushing agents of
  `push_force x strength`, split by direction. The dominant axis wins.
* Resistance is `sum(mass x friction)`. Objects on water use `water_friction`.
* A group moves only if every destination tile is in bounds, free of agents
  and of objects outside the group, and accepts the object (non-floating
  objects cannot enter deep water). Groups with an agent standing on them
  (rafts) are not pushed. Two moving groups that would collide are both
  cancelled.

## Biology (explicit rules)

See the module docstring in `simulation/biology.py`. In short:

* Metabolism is `base x mass^0.75 / metabolic_efficiency`. Resting halves it.
* Thermoregulation costs energy in proportion to the body's deviation from
  comfort.
* Body temperature moves towards the ambient temperature at a rate scaled by
  `1 - insulation_eff`. Shelter raises `insulation_eff`.
* Damage comes from starvation, dehydration, thermal exposure beyond
  tolerance, and hazards (reduced by shelter).
* Recovery happens when well fed and hydrated, and is faster while resting.
* Death occurs at health 0 or at `base_lifespan x lifespan_scale`.

Physical traits are `[body_mass, strength, metabolic_efficiency, insulation,
lifespan_scale]`, bounded by `trait_min` / `trait_max` in `WorldConfig`. These
bounds are the coordination point with Engineer 2's genome.

## World generation

`simulation/worldgen.py`, a pure function of `(config, rng)`:

1. Elevation from fBm value noise with an island falloff.
2. Rivers from steepest-descent walks.
3. Moisture from noise plus blurred water proximity.
4. Temperature from latitude and an elevation lapse rate.
5. Terrain classes, then fertility by resource mode.
6. Initial stocks of vegetation, wood, stone and ore.

Resource modes:

* `clustered`: natural fertility x patch noise.
* `homogeneous`: constant on habitable land. This is the control condition.
* `seasonal`: growth phase varies east to west, so peaks travel across the map.
* `adversarial`: fertility concentrated in harsh, cold or high regions.

Ecological dynamics (`ecology.py`) are separate from generation.

## Performance design

* Everything inside `step` is jit-compiled with static config.
* There are no Python loops over agents. The only Python loops are over small
  static ranges: item kinds (5), hazard slots (4), and birth placement rounds
  (4).
* All per-agent queries are window gathers on occupancy grids.
* Batched worlds use `vmap` (`env.batch_*`). Rollouts use `lax.scan`
  (`env.make_rollout`).
* Measured numbers are in [benchmarks.md](benchmarks.md). Only measured
  values are reported there.
