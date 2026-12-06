"""Property-based tests: arbitrary (even invalid) action arrays never break
physical invariants."""

import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from simulation import env
from simulation.config import WorldConfig
from simulation.types import AgentAction
from tests.simulation.helpers import check_invariants

CFG = WorldConfig(height=16, width=16, max_agents=12, initial_agents=10, max_objects=24,
                  initial_object_fraction=0.5, num_rivers=1, hazard_spawn_prob=0.05,
                  hazard_duration=5)
STATE = env.reset(CFG, jax.random.PRNGKey(0))
A = CFG.max_agents

ints = st.lists(st.integers(-3, 20), min_size=A, max_size=A)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(ints, ints, ints, ints, ints), min_size=1, max_size=4),
       st.integers(0, 2**31 - 1))
def test_arbitrary_actions_preserve_invariants(steps, seed):
    s = STATE
    # Give agents material to exercise manipulation paths.
    s = s._replace(agents=s.agents._replace(inventory=s.agents.inventory + 1.5))
    key = jax.random.PRNGKey(seed)
    for at, tg, di, pa, sy in steps:
        key, k = jax.random.split(key)
        a = AgentAction(*(jnp.asarray(x, jnp.int32) for x in (at, tg, di, pa, sy)))
        s, tr, ev, births = env.step(CFG, s, a, k)
        check_invariants(CFG, s)
        assert not np.asarray(tr.died & tr.born).any()
