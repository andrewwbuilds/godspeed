# Known limitations and open issues

## Physics and biology

* **Grid physics only.** Objects occupy whole tiles, rigid groups translate by
  one tile at a time and never rotate, and there is no momentum. Advanced
  rigid-body or programmable-matter physics remain extension goals.
* **Material transformation is coarse.** MODIFY reshapes into one of four
  geometries or breaks an object back into bulk material. There is no heat,
  fire, smelting or composite material yet. Each object is made of one
  material.
* **Bridges are single floating tiles.** Raft walkability doesn't depend on
  how a group is anchored, and objects don't drift with currents.
* **Water tiles are an infinite drinking source** (documented exception to
  conservation). Vegetation and wood regrowth, and carcass food, are the other
  explicit sources. Minerals are strictly conserved (tested).
* **Interventions that turn land into deep water** under a standing agent
  leave it there. It can still walk out, because movement only checks the
  target tile.
* **Hazards** are circular "storms" only (health damage plus object wear).
  There are no fire, flood or disease dynamics yet.
* **Inheritance placeholder.** Offspring copy their parent's physical traits
  until Engineer 2's `inherit` result is applied with `apply_inheritance`.
  Mutation is deliberately not implemented here.

## Interfaces

* `target_id` is used only by TRANSFER. Object actions address tiles by
  direction (one object per tile), which keeps addressing unambiguous.
* Some MODIFY parameter codes overlap: `1..3` mean a material when forming on
  an empty tile and a geometry when reshaping an object. The tile contents
  decide which applies, and the masks reflect it.
* Events from interventions or hazards that fire at the start of tick t+1 are
  reported in step t's buffer, with `payload[3] = applied_tick`.

## Determinism

* Same seed, same backend and same JAX version give bit-identical
  trajectories, and restored checkpoints continue identically (tested).
* `vmap`-batched execution matches single-world execution exactly on integer
  state and to float32 rounding (~1e-7) on float state. Long batched runs can
  therefore diverge from unbatched runs at threshold crossings.
* Cross-device (CPU vs GPU) bitwise equality is **not** guaranteed.

## Performance

* Per-tick cost is dominated by full-map arrays (the observation feature
  stack, the hazard field computed several times, temperature, regrowth), not
  by agents. Planned optimisations:
  1. Gather only the layers each window needs, instead of stacking a full
     H x W x 22 feature map.
  2. Compute the hazard field and temperature once per tick and cache them in
     the state.
  3. Run regrowth every N ticks with a scaled rate.
* GPU throughput has not been measured (no paid resources used).
