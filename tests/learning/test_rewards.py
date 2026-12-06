import jax.numpy as jnp
import numpy as np

from contracts import empty_step_info
from learning.config import RewardConfig
from learning.rewards import compute_reward


def _info(term, delta):
    info = empty_step_info((len(term),))
    return info.replace(terminated=jnp.array(term), energy_delta=jnp.array(delta, jnp.float32))


def test_survival_reward():
    cfg = RewardConfig(survival_utility=0.01, energy_clip=0.1, death_penalty=1.0)
    info = _info([False, False, True, False], [0.05, 0.5, -0.2, 0.3])
    valid = jnp.array([True, True, True, False])
    r = compute_reward(cfg, info, valid, jnp.full(4, 0.5), 0.99)
    np.testing.assert_allclose(r, [0.01 + 0.05, 0.01 + 0.1, -0.1 - 1.0, 0.0], rtol=1e-6)


def test_alternatives_are_finite_and_documented_shapes():
    info = _info([False, True], [0.1, -0.3])
    valid = jnp.array([True, True])
    prev = jnp.array([0.5, 0.3])
    for kind in ("alive_only", "potential_shaped", "homeostatic"):
        r = compute_reward(RewardConfig(kind=kind), info, valid, prev, 0.99)
        assert r.shape == (2,) and bool(jnp.all(jnp.isfinite(r)))
    r = compute_reward(
        RewardConfig(kind="potential_shaped", energy_scale=1.0), info, valid, prev, 0.9
    )
    np.testing.assert_allclose(r, [0.01 + 0.9 * 0.6 - 0.5, -1.0 - 0.3], rtol=1e-5)
    h = compute_reward(
        RewardConfig(kind="homeostatic", homeostatic_setpoint=0.5),
        _info([False], [0.3]),
        jnp.array([True]),
        jnp.array([0.5]),
        0.99,
    )
    np.testing.assert_allclose(h, [0.01 - 0.3], rtol=1e-5)  # overeating past setpoint costs
