import jax
import numpy as np
from standins import make_config

from learning.evolution.selection import (
    SelectionConfig,
    bias_init,
    bias_policy,
    build_env,
    final_report,
    initial_world,
    population_config,
    rollout_metrics,
    run_worlds,
    step_world,
)
from learning.evolution.stats import t_sf_two_sided, welch_ttest

TRAIT = "metabolic_efficiency"


def make_world(ticks_cfg=None, traits_active=True):
    cfg = SelectionConfig(traits_active=traits_active, **(ticks_cfg or {}))
    pc = population_config(cfg)
    env = build_env(cfg.num_slots, cfg.initial_agents, food=22, spawn_attempts=2, spawn_prob=0.1)
    inh = make_config("darwinian", bias_init, sigma=0.01)
    return cfg, pc, env, inh


def test_bias_policy_actions_are_valid():
    from contracts.validation import action_is_valid

    cfg, pc, env, inh = make_world()
    ws = initial_world(jax.random.PRNGKey(0), env, cfg, pc, bias_init)
    action = jax.vmap(bias_policy)(
        ws.pop.policy_params, ws.obs, jax.random.split(jax.random.PRNGKey(1), cfg.num_slots)
    )
    assert bool(action_is_valid(action, ws.obs.action_mask).all())


def test_step_keeps_population_and_env_in_sync():
    cfg, pc, env, inh = make_world()
    ws = initial_world(jax.random.PRNGKey(0), env, cfg, pc, bias_init)
    for i in range(20):
        ws, _ = step_world(ws, jax.random.PRNGKey(i + 100), env, cfg, pc, inh)
        np.testing.assert_array_equal(np.asarray(ws.pop.alive), np.asarray(ws.env.alive))
        np.testing.assert_array_equal(np.asarray(ws.env.agent_id), np.asarray(ws.pop.agent_id))
        alive = np.asarray(ws.pop.alive)
        ids = np.asarray(ws.pop.agent_id)[alive]
        assert len(set(ids.tolist())) == len(ids), "agent ids must be unique among living slots"
        e = np.asarray(ws.energy)
        assert (e[alive] >= 0).all() and (e[alive] <= cfg.max_energy + 1e-6).all()
        assert (e[~alive] == 0).all()
        assert int(ws.tick) == i + 1


def test_trait_increases_energy_gain():
    cfg, pc, env, inh = make_world()
    ws = initial_world(jax.random.PRNGKey(3), env, cfg, pc, bias_init)
    idx = 0
    lo = ws.pop.genomes.traits.at[..., idx].set(0.5)
    hi = ws.pop.genomes.traits.at[..., idx].set(1.5)
    ws_lo = ws.replace(pop=ws.pop.replace(genomes=ws.pop.genomes.replace(traits=lo)))
    ws_hi = ws.replace(pop=ws.pop.replace(genomes=ws.pop.genomes.replace(traits=hi)))
    keys = jax.random.split(jax.random.PRNGKey(11), 40)
    lo_tot = hi_tot = 0.0
    for k in keys:
        ws_lo, _ = step_world(ws_lo, k, env, cfg, pc, inh)
        ws_hi, _ = step_world(ws_hi, k, env, cfg, pc, inh)
        lo_tot += float(ws_lo.energy.sum())
        hi_tot += float(ws_hi.energy.sum())
    assert hi_tot > lo_tot


def test_control_arm_ignores_traits():
    cfg, pc, env, inh = make_world(traits_active=False)
    ws = initial_world(jax.random.PRNGKey(3), env, cfg, pc, bias_init)
    lo = ws.pop.genomes.traits.at[..., 0].set(0.5)
    hi = ws.pop.genomes.traits.at[..., 0].set(1.5)
    ws_lo = ws.replace(pop=ws.pop.replace(genomes=ws.pop.genomes.replace(traits=lo)))
    ws_hi = ws.replace(pop=ws.pop.replace(genomes=ws.pop.genomes.replace(traits=hi)))
    k = jax.random.PRNGKey(11)
    a_lo, t_lo = step_world(ws_lo, k, env, cfg, pc, inh)
    a_hi, t_hi = step_world(ws_hi, k, env, cfg, pc, inh)
    np.testing.assert_allclose(np.asarray(a_lo.energy), np.asarray(a_hi.energy))
    assert float(t_lo.births) == float(t_hi.births)


def test_extinction_when_energy_is_too_expensive():
    cfg, pc, env, inh = make_world({"energy_decay": 0.5, "initial_agents": 4})
    ws = initial_world(jax.random.PRNGKey(0), env, cfg, pc, bias_init)
    for i in range(6):
        ws, _ = step_world(ws, jax.random.PRNGKey(i), env, cfg, pc, inh)
    assert int(ws.pop.alive.sum()) == 0
    assert int(np.asarray(final_report(ws, cfg)["alive"]).sum()) == 0


def test_births_create_new_ids_and_lineage_records():
    cfg, pc, env, inh = make_world({"energy_decay": 0.002, "reproduce_threshold": 0.65})
    ws = initial_world(jax.random.PRNGKey(0), env, cfg, pc, bias_init)
    before = int(ws.pop.lineage.size)
    total = 0
    for i in range(400):
        ws, _ = step_world(ws, jax.random.PRNGKey(i), env, cfg, pc, inh)
        total += int(ws.pop.lineage.size) - before
        before = int(ws.pop.lineage.size)
    assert total > 0
    alive = np.asarray(ws.pop.alive)
    rec_ids = np.asarray(ws.pop.lineage.columns["agent_id"])[: int(ws.pop.lineage.size)]
    assert len(set(rec_ids.tolist())) == rec_ids.size
    assert set(np.asarray(ws.pop.agent_id)[alive].tolist()) <= set(rec_ids.tolist())


def test_run_worlds_is_deterministic_and_worldwise():
    cfg, pc, env, inh = make_world()
    a_ws, a_tr = run_worlds(2, 60, 5, env, cfg, pc, inh, record_every=20)
    b_ws, b_tr = run_worlds(2, 60, 5, env, cfg, pc, inh, record_every=20)
    np.testing.assert_array_equal(np.asarray(a_ws.energy), np.asarray(b_ws.energy))
    np.testing.assert_array_equal(np.asarray(a_tr.births), np.asarray(b_tr.births))
    c_ws, c_tr = run_worlds(2, 60, 6, env, cfg, pc, inh, record_every=20)
    assert not np.array_equal(np.asarray(a_tr.births), np.asarray(c_tr.births))
    m = rollout_metrics(a_ws, a_tr, 60)
    assert np.asarray(m["alive_frac"]).shape == (2,)
    assert (np.asarray(m["alive_frac"]) >= 0).all() and (np.asarray(m["alive_frac"]) <= 1).all()


def test_welch_ttest_matches_t_table():
    # Student t, df = 9, two-sided 0.05 critical value 2.262
    assert abs(t_sf_two_sided(2.262157, 9) - 0.05) < 1e-4
    res = welch_ttest([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert res["t"] == 0.0 and res["p"] == 1.0
    res = welch_ttest([1.0, 1.1, 0.9, 1.05], [2.0, 2.1, 1.9, 2.05])
    assert res["t"] < 0 and res["p"] < 1e-3
