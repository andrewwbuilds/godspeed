import jax
import jax.numpy as jnp
import numpy as np
from standins import gru_carry, gru_init, make_config

from learning.evolution.coordinator import CoordinatorState, EvolutionCoordinator, load_coordinator
from learning.evolution.population import BirthRequests, PopulationConfig

A = 8


def build(regime="darwinian"):
    pc = PopulationConfig(
        num_slots=A, max_lineages=A, max_families=A, lineage_capacity=64, world_id=1
    )
    inh = make_config(regime, gru_init)
    return EvolutionCoordinator(pc, inh), inh


def requests(parents, slots, size=A):
    p = np.zeros(size, np.int32)
    s = np.zeros(size, np.int32)
    v = np.zeros(size, bool)
    p[: len(parents)] = parents
    s[: len(slots)] = slots
    v[: len(parents)] = True
    return BirthRequests(jnp.asarray(p), jnp.asarray(s), jnp.asarray(v))


def test_coordinator_queues_and_materialises_births():
    coord, _ = build("lamarckian")
    state = coord.init(jax.random.PRNGKey(0), gru_init, gru_carry(), num_founders=3)
    assert int(state.population.alive.sum()) == 3
    state, overflow = coord.enqueue(state, requests([0, 1], [4, 5]))
    assert int(overflow) == 0 and int(state.pending.valid.sum()) == 2
    state, offspring = coord.materialise(state)
    assert int(state.pending.valid.sum()) == 0
    assert int(state.population.alive.sum()) == 5
    np.testing.assert_array_equal(offspring.record.agent_id[:2], [3, 4])
    assert int(state.population.counters.next_agent_id) == 5


def test_coordinator_checkpoint_round_trip_and_resume(tmp_path):
    coord, inh = build("lamarckian")
    state = coord.init(
        jax.random.PRNGKey(0),
        gru_init,
        gru_carry(),
        num_founders=3,
        extra={
            "ppo": {"params": gru_init(jax.random.PRNGKey(5)), "step": jnp.asarray(7, jnp.int32)}
        },
    )
    state, _ = coord.step_births(state, requests([0, 1], [4, 5]))
    state = coord.advance_tick(state, 3)
    coord.save(str(tmp_path / "ckpt"), state)

    template = jax.tree_util.tree_map(jnp.zeros_like, state)
    restored = coord.restore(str(tmp_path / "ckpt"), template)
    assert jax.tree_util.tree_structure(state) == jax.tree_util.tree_structure(restored)
    for a, b in zip(
        jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(restored), strict=False
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert int(restored.tick) == 3 and int(restored.extra["ppo"]["step"]) == 7

    coord2, static = load_coordinator(str(tmp_path / "ckpt"), gru_init)
    assert static["regime"] == "lamarckian"
    assert coord2.population_config == coord.population_config
    assert coord2.inheritance_config.neural_mutation == inh.neural_mutation
    for a, b in zip(
        jax.tree_util.tree_leaves(coord2.inheritance_config.trait_mutation),
        jax.tree_util.tree_leaves(inh.trait_mutation),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    nxt_a, off_a = coord.step_births(coord.advance_tick(state, 1), requests([4, 5], [6, 7]))
    nxt_b, off_b = coord2.step_births(coord2.advance_tick(restored, 1), requests([4, 5], [6, 7]))
    for a, b in zip(
        jax.tree_util.tree_leaves((nxt_a, off_a)),
        jax.tree_util.tree_leaves((nxt_b, off_b)),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_coordinator_is_jit_compatible():
    coord, _ = build("darwinian")
    state = coord.init(jax.random.PRNGKey(0), gru_init, gru_carry(), num_founders=3)
    req = requests([0], [4])
    step = jax.jit(lambda s, r: coord.step_births(s, r)[0])
    out = step(state, req)
    assert isinstance(out, CoordinatorState)
    assert int(out.population.lineage.size) == 4
