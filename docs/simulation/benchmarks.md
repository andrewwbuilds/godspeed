# Simulation benchmarks

All numbers below were **measured** by
`python benchmarks/simulation/bench_step.py --steps 100 --repeats 3`. The raw
output is in `benchmarks/simulation/results/cpu_4core.json`.

* Hardware: 4-core x86_64 cloud VM, CPU backend only, JAX 0.12.1, Python 3.13.
* What a tick includes: `observe` (11x11 windows, nearest-K entities,
  signals, conditional masks) + the random development policy + `step`, all
  inside one jitted `lax.scan`.
* Agent transitions = living agents x ticks. Slot transitions = capacity x
  ticks (the work actually done, since dead slots are masked rather than
  skipped).

| World | Max agents | Worlds | Compile (s) | World ticks/s | Mean living | Agent transitions/s | State per world |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32x32 | 64 | 1 | 7.4 | 1,627 | 20 | 32,600 | 78 KB |
| 64x64 | 64 | 1 | 7.1 | 949 | 25 | 23,500 | 282 KB |
| 128x128 | 64 | 1 | 7.1 | 584 | 23 | 13,500 | 1.1 MB |
| 128x128 | 256 | 1 | 7.2 | 350 | 89 | 31,000 | 1.1 MB |
| 256x256 | 256 | 1 | 7.7 | 225 | 91 | 20,400 | 4.5 MB |
| 64x64 | 64 | 8 | 9.1 | 2,011 | 22 | 43,600 | 282 KB |
| 64x64 | 64 | 32 | 9.2 | 2,736 | 22 | 61,100 | 282 KB |
| 128x128 | 256 | 8 | 8.6 | 594 | 90 | 53,600 | 1.1 MB |

## Observations

* Compilation takes about 7-9 s per configuration and doesn't depend on the
  population, because population changes never trigger recompilation.
* Cost is dominated by **full-map work per tick**, not by agents. Going from
  64 to 256 agent slots on a 128x128 map costs only about 1.7x. The full-map
  terms are the observation feature stack, the occupancy grids, the hazard
  field, temperature and regrowth. This is the first optimisation target
  (see limitations.md).
* Batching worlds with `vmap` improves throughput on CPU: 32 worlds give
  about 2.9x the world ticks/s of one world.
* **GPU numbers have not been measured.** We haven't used any paid GPU
  resources. The code is fully jitted and vectorised, but we make no GPU
  throughput claims until someone runs `bench_step.py` on a GPU.
