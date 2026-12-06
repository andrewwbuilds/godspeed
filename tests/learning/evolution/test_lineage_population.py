import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from standins import gru_carry, gru_init, make_config, mlp_init

from contracts.schemas import BIRTH_EVENT_SCHEMA, validate_table
from learning.evolution import (
    DEFAULT_TRAIT_TABLE,
    BirthRequests,
    PendingBirths,
    PopulationConfig,
    allocate_ids,
    enqueue_births,
    flush_births,
    init_population,
    kill,
    reproduce,
    table_to_arrow,
    traits_in_bounds,
    validate_regime_family,
    write_lineage_parquet,
)
from learning.evolution.lineage import BIRTH_EVENT_FIELDS, SCHEMA_VERSION, read_lineage_parquet

A = 12


def setup(
    regime="darwinian", family_mode="independent", init_fn=gru_init, carry=None, founders=4, **pc
):
    cfg = PopulationConfig(
        num_slots=A,
        max_lineages=A,
        max_families=pc.pop("max_families", A),
        family_mode=family_mode,
        lineage_capacity=pc.pop("lineage_capacity", 256),
        **pc,
    )
    pop = init_population(
        jax.random.PRNGKey(0),
        cfg,
        init_fn,
        gru_carry() if carry is None else carry,
        num_founders=founders,
    )
    return cfg, pop, make_config(regime, init_fn)


def requests(parents, slots, size=A):
    p = np.zeros(size, np.int32)
    s = np.zeros(size, np.int32)
    v = np.zeros(size, bool)
    p[: len(parents)] = parents
    s[: len(slots)] = slots
    v[: len(parents)] = True
    return BirthRequests(jnp.asarray(p), jnp.asarray(s), jnp.asarray(v))


def test_allocate_ids_unique_and_masked():
    ids, nxt = allocate_ids(jnp.int32(10), jnp.array([True, False, True, True]))
    np.testing.assert_array_equal(ids, [10, -1, 11, 12])
    assert int(nxt) == 13


def test_founders_initial_state():
    cfg, pop, _ = setup()
    np.testing.assert_array_equal(pop.alive, np.arange(A) < 4)
    np.testing.assert_array_equal(pop.agent_id[:4], np.arange(4))
    assert (np.asarray(pop.agent_id[4:]) == -1).all()
    assert int(pop.lineage.size) == 4
    assert int(pop.tracker.alive_count.sum()) == 4


def test_reproduce_ids_unique_over_many_generations():
    cfg, pop, inh = setup()
    step = jax.jit(lambda p, r, t, k: reproduce(p, r, t, inh, cfg, k))
    rng = jax.random.PRNGKey(1)
    for t in range(1, 30):
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        alive = np.asarray(pop.alive)
        free = np.flatnonzero(~alive)
        living = np.flatnonzero(alive)
        n = min(len(free), 3)
        parents = np.asarray(jax.random.choice(k1, living, (n,)))
        pop, _ = step(pop, requests(parents, free[:n]), t, k2)
        died = jax.random.uniform(k3, (A,)) < 0.25
        died = died & pop.alive & (pop.alive.sum() > 2)
        pop, _ = kill(pop, died, t)
    tbl = table_to_arrow(pop.lineage, DEFAULT_TRAIT_TABLE.names)
    ids = tbl.column("offspring_id").to_numpy()
    assert len(ids) == len(set(ids)) == int(pop.counters.next_agent_id)
    gids = tbl.column("offspring_genome_id").to_numpy()
    assert len(set(gids)) == len(gids)
    known = set(ids.tolist())
    parents = tbl.column("parent_id").to_numpy()
    assert all(p in known for p in parents if p >= 0)
    by_id = {int(i): int(g) for i, g in zip(ids, tbl.column("generation").to_numpy(), strict=True)}
    for i, p in zip(ids, parents, strict=True):
        if p >= 0:
            assert by_id[int(i)] == by_id[int(p)] + 1
    lin = dict(zip(ids.tolist(), tbl.column("lineage_id").to_numpy().tolist(), strict=True))
    for i, p in zip(ids, parents, strict=True):
        if p >= 0:
            assert lin[int(i)] == lin[int(p)]
    alive_ids = np.asarray(pop.agent_id)[np.asarray(pop.alive)]
    assert len(set(alive_ids.tolist())) == len(alive_ids)
    assert bool(traits_in_bounds(pop.genomes.traits[pop.alive]).all())


def test_lineage_extinction_detected():
    cfg, pop, inh = setup()
    pop, _ = reproduce(pop, requests([2, 2], [5, 6]), 1, inh, cfg, jax.random.PRNGKey(1))
    assert int(pop.tracker.alive_count[2]) == 3
    pop, ext = kill(pop, jnp.zeros(A, bool).at[jnp.array([2, 5])].set(True), 3)
    assert not bool(ext.any())
    pop, ext = kill(pop, jnp.zeros(A, bool).at[6].set(True), 4)
    np.testing.assert_array_equal(np.flatnonzero(np.asarray(ext)), [2])
    assert int(pop.tracker.extinct_tick[2]) == 4
    assert int((pop.tracker.alive_count > 0).sum()) == 3
    pop, ext = kill(pop, jnp.zeros(A, bool), 5)
    assert not bool(ext.any())
    assert int(pop.tracker.extinct_tick[2]) == 4
    assert int(pop.tracker.extinct_tick[7]) == -1


def test_darwinian_population_ignores_learned_params_lamarckian_uses_them():
    for regime in ("darwinian", "lamarckian"):
        cfg, pop, inh = setup(regime, init_fn=mlp_init, carry=jnp.zeros((2,)))
        inh = make_config(regime, mlp_init, sigma=0.0)
        learned = jax.tree_util.tree_map(lambda x: x + 5.0, pop.policy_params)
        pop = pop.replace(policy_params=learned)
        new, off = reproduce(pop, requests([1], [7]), 1, inh, cfg, jax.random.PRNGKey(0))
        src = pop.genomes.neural if regime == "darwinian" else learned
        for o, s, b in zip(
            jax.tree_util.tree_leaves(new.policy_params),
            jax.tree_util.tree_leaves(src),
            jax.tree_util.tree_leaves(new.genomes.neural),
            strict=True,
        ):
            np.testing.assert_array_equal(o[7], s[1])
            np.testing.assert_array_equal(b[7], s[1])
        assert int(new.family_id[7]) == 7 and int(new.generation[7]) == 1


def test_family_modes_on_reproduce():
    cfg, pop, inh = setup(family_mode="shared", regime="lamarckian", max_families=2)
    assert (np.asarray(pop.family_id[:4]) == 0).all()
    new, _ = reproduce(pop, requests([1], [7]), 1, inh, cfg, jax.random.PRNGKey(0))
    assert int(new.family_id[7]) == 0
    jax.tree_util.tree_map(
        lambda a, b: np.testing.assert_array_equal(a, b), new.policy_params, pop.policy_params
    )

    cfg, pop, inh = setup(
        family_mode="per_lineage", regime="darwinian", max_families=6, family_threshold=0.0
    )
    np.testing.assert_array_equal(pop.family_id[:4], np.arange(4))
    new, off = reproduce(pop, requests([1, 2, 3], [7, 8, 9]), 1, inh, cfg, jax.random.PRNGKey(0))
    np.testing.assert_array_equal(new.family_id[7:10], [4, 5, 3])
    assert int(new.counters.next_family_id) == 6
    k = "params"
    np.testing.assert_array_equal(
        new.policy_params[k]["Dense_0"]["kernel"][4], new.genomes.neural[k]["Dense_0"]["kernel"][7]
    )

    cfg, pop, inh = setup(family_mode="per_lineage", max_families=6, family_threshold=math.inf)
    new, _ = reproduce(pop, requests([1, 2], [7, 8]), 1, inh, cfg, jax.random.PRNGKey(0))
    np.testing.assert_array_equal(new.family_id[7:9], [1, 2])


def test_cultural_control_requires_independent_families():
    validate_regime_family("cultural_control", "independent")
    for mode in ("shared", "per_lineage"):
        with pytest.raises(ValueError):
            validate_regime_family("cultural_control", mode)
    validate_regime_family("lamarckian", "shared")


def test_lineage_parquet_matches_birth_event_schema(tmp_path):
    cfg, pop, inh = setup(world_id=3)
    pop, off = reproduce(pop, requests([0, 3], [6, 9]), 8, inh, cfg, jax.random.PRNGKey(0))
    path = tmp_path / "lineage.parquet"
    write_lineage_parquet(pop.lineage, path, DEFAULT_TRAIT_TABLE.names)
    t = read_lineage_parquet(path)
    validate_table("BirthEvent", t)
    assert t.column_names[:7] == [f.name for f in BIRTH_EVENT_SCHEMA]
    for f in BIRTH_EVENT_FIELDS:
        assert t.schema.field(f).type == BIRTH_EVENT_SCHEMA.field(f).type
    founders = [r for r in t.to_pylist() if r["regime"] == "founder"]
    assert len(founders) == 4 and all(r["parent_id"] is None for r in founders)
    rows = t.to_pylist()
    assert len(rows) == 6
    births = [r for r in rows if r["regime"] != "founder"]
    assert [(r["parent_id"], r["offspring_slot"], r["tick"], r["world_id"]) for r in births] == [
        (0, 6, 8, 3),
        (3, 9, 8, 3),
    ]
    assert [r["offspring_id"] for r in births] == [4, 5]
    assert all(r["schema_version"] == SCHEMA_VERSION for r in rows)
    np.testing.assert_allclose(births[0]["trait_movement_cost"], float(pop.genomes.traits[6, 1]))


def test_lineage_table_overflow_is_counted():
    cfg, pop, inh = setup(lineage_capacity=5)
    pop, _ = reproduce(pop, requests([0, 1, 2], [6, 7, 8]), 1, inh, cfg, jax.random.PRNGKey(0))
    assert int(pop.lineage.size) == 5 and int(pop.lineage.dropped) == 2
    assert int(pop.alive.sum()) == 7


def test_sim_assigned_agent_ids_pass_through():
    cfg, pop, inh = setup()
    req = requests([0, 1], [6, 7])
    sim_ids = jnp.zeros(A, jnp.int32).at[:2].set(jnp.array([40, 41]))
    pop, off = reproduce(
        pop, req.replace(offspring_agent_id=sim_ids), 1, inh, cfg, jax.random.PRNGKey(0)
    )
    np.testing.assert_array_equal(pop.agent_id[6:8], [40, 41])
    assert int(pop.counters.next_agent_id) == 42


def test_pending_births_queue():
    cfg, pop, inh = setup()
    q = PendingBirths.empty(4)
    q, over = enqueue_births(q, requests([0, 1], [6, 7], size=3), 2)
    assert int(over) == 0 and int(q.valid.sum()) == 2
    q, over = enqueue_births(q, requests([2, 3, 0], [8, 9, 10], size=3), 3)
    assert int(over) == 1 and int(q.valid.sum()) == 4
    np.testing.assert_array_equal(q.offspring_slot, [6, 7, 8, 9])
    np.testing.assert_array_equal(q.tick, [2, 2, 3, 3])
    pop, q, off = flush_births(pop, q, inh, cfg, jax.random.PRNGKey(0))
    assert int(q.valid.sum()) == 0
    assert np.asarray(pop.alive[6:10]).all()
    np.testing.assert_array_equal(pop.birth_tick[6:10], [2, 2, 3, 3])


def test_population_ops_vmap_over_worlds():
    w = 3
    cfg = PopulationConfig(num_slots=A, max_lineages=A, max_families=A, lineage_capacity=64)
    inh = make_config("darwinian", gru_init)
    keys = jax.random.split(jax.random.PRNGKey(0), w)
    pops = jax.vmap(lambda k: init_population(k, cfg, gru_init, gru_carry(), num_founders=4))(keys)
    reqs = jax.tree_util.tree_map(lambda x: jnp.stack([x] * w), requests([0, 1], [6, 7]))
    step = jax.vmap(lambda p, r, k: reproduce(p, r, 1, inh, cfg, k)[0])
    new = step(pops, reqs, jax.random.split(jax.random.PRNGKey(1), w))
    assert new.alive.shape == (w, A) and int(new.alive.sum()) == 3 * 6
    np.testing.assert_array_equal(new.agent_id[:, 6:8], [[4, 5]] * 3)
    t = new.genomes.traits[:, 6]
    assert not np.allclose(t[0], t[1])
    single = reproduce(
        jax.tree_util.tree_map(lambda x: x[1], pops),
        requests([0, 1], [6, 7]),
        1,
        inh,
        cfg,
        jax.random.split(jax.random.PRNGKey(1), w)[1],
    )[0]
    np.testing.assert_allclose(single.genomes.traits, new.genomes.traits[1], rtol=1e-6)
    killed, ext = jax.vmap(kill, in_axes=(0, 0, None))(new, new.alive & (jnp.arange(A) < 1), 2)
    assert ext.shape == (w, A) and int(killed.alive.sum()) == 3 * 5
