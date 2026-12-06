"""M0 transition fixtures (SYNTHETIC): deterministic slot-lifecycle trajectories.

Each fixture runs the mock gridworld with NOOP actions under a configuration whose deaths and
births are fully determined by the config (no food, exact binary-fraction energies), so the
learning side can test GAE cuts, bootstrapping and recurrent-state resets against known flags.
These trajectories are SYNTHETIC test data, not simulation results.

- death_gap_birth: death -> slot empty for >= 1 tick -> birth into the reused slot.
- death_then_birth_next_tick: death at t -> birth into the same slot at t + 1 (reading B).
- same_tick_death_birth: death and birth in one slot in one step, terminated & born (reading A).
- truncation_autoreset: time limit with auto-reset, truncated & born in the same step.
- all_dead: every agent dies and nothing is born; world extinct, ``world_done`` true.
- reproduction: parent energy threshold -> offspring in a free slot with ``parent_id`` set.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from contracts.types import noop_action
from mocks.gridworld import MockGridWorld
from mocks.tasks import FIXTURE_DECAY, make_config

FIXTURES = (
    "death_gap_birth",
    "death_then_birth_next_tick",
    "same_tick_death_birth",
    "truncation_autoreset",
    "all_dead",
    "reproduction",
)


def fixture_config(name: str):
    base = make_config("slot_reuse_fixture")
    if name == "death_gap_birth":
        return base
    if name == "death_then_birth_next_tick":
        return dataclasses.replace(base, birth_interval=1, initial_agents=6)
    if name == "same_tick_death_birth":
        return dataclasses.replace(base, birth_interval=1, initial_agents=6, rebirth_same_tick=True)
    if name == "truncation_autoreset":
        return dataclasses.replace(base, max_steps=12, birth_interval=0)
    if name == "all_dead":
        return dataclasses.replace(base, birth_interval=0, max_steps=64)
    if name == "reproduction":
        return dataclasses.replace(
            base,
            initial_agents=1,
            num_slots=3,
            initial_energy_schedule=(FIXTURE_DECAY * 60, 0.0, 0.0),
            birth_interval=0,
            reproduction=True,
            reproduce_threshold=FIXTURE_DECAY * 56,
            reproduce_cost=FIXTURE_DECAY * 40,
            offspring_energy=FIXTURE_DECAY * 20,
        )
    raise KeyError(name)


def run_fixture(name: str, steps: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    """Run a fixture; returns numpy arrays with leading time axis ``[steps + 1, A]``.

    Index 0 is the reset output. Keys: StepInfo fields plus ``parent_id`` and ``world_done``.
    """
    env = MockGridWorld(fixture_config(name))
    A = env.cfg.num_slots
    noop = noop_action((A,), env.cfg.contract)
    autoreset = name == "truncation_autoreset"

    @jax.jit
    def run(key):
        k0, key = jax.random.split(key)
        state, _, info0 = env.reset(k0)

        def body(state, k):
            if autoreset:
                state, _, info, _ = env.step_autoreset(state, noop, k)
            else:
                state, _, info = env.step(state, noop, k)
            return state, (info, state.parent_id, env.world_done(state))

        _, (infos, parents, done) = jax.lax.scan(body, state, jax.random.split(key, steps))
        first = jax.tree.map(lambda x: x[None], info0)
        stacked = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), first, infos)
        parents = jnp.concatenate([state.parent_id[None], parents])
        done = jnp.concatenate([jnp.zeros(1, bool), done])
        return stacked, parents, done

    info, parents, done = run(jax.random.key(seed))
    out = {k: np.asarray(getattr(info, k)) for k in info.__dataclass_fields__}
    out["parent_id"] = np.asarray(parents)
    out["world_done"] = np.asarray(done)
    return out
