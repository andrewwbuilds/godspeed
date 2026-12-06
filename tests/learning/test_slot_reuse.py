import jax
import numpy as np

import contracts as c
from mocks import make_env
from mocks.tasks import FIXTURE_DECAY


def reference_fixture(cfg, ticks):
    """Pure-Python model of the fixture rules (energies in units of FIXTURE_DECAY)."""
    A = cfg.num_slots
    units = [round(e / FIXTURE_DECAY) for e in cfg.initial_energy_schedule]
    alive = [i < cfg.initial_agents for i in range(A)]
    e = [units[i] if alive[i] else 0 for i in range(A)]
    ids = [i if alive[i] else -1 for i in range(A)]
    nxt = cfg.initial_agents
    birth_units = round(cfg.birth_energy / FIXTURE_DECAY)
    out = []
    for t in range(1, ticks + 1):
        alive0 = list(alive)
        term, born = [False] * A, [False] * A
        for i in range(A):
            if alive0[i]:
                e[i] -= 1
                if e[i] <= 0:
                    term[i], alive[i], ids[i], e[i] = True, False, -1, 0
        if t % cfg.birth_interval == 0:
            empties = [i for i in range(A) if not alive0[i]]
            if empties:
                i = empties[0]
                born[i], alive[i], ids[i], e[i] = True, True, nxt, birth_units
                nxt += 1
        out.append((list(term), list(born), list(ids), list(alive)))
    return out


def run_fixture(ticks):
    env = make_env("slot_reuse_fixture")
    s, o, i = env.reset(jax.random.key(0))
    step = jax.jit(env.step)
    act_key = jax.random.key(1)
    from agents.baselines import random_policy

    infos = [i]
    for t in range(ticks):
        a = random_policy(jax.random.fold_in(act_key, t), o)
        s, o, i = step(s, a, jax.random.key(t))
        c.check_observation(o, env.cfg.contract)
        c.check_step_info(i)
        infos.append(i)
    stack = jax.tree.map(lambda *x: np.stack([np.asarray(v) for v in x]), *infos)
    return env, stack


def test_fixture_matches_reference_schedule_regardless_of_actions():
    env, info = run_fixture(63)
    ref = reference_fixture(env.cfg, 63)
    for t, (term, born, ids, alive) in enumerate(ref, start=1):
        assert info.terminated[t].tolist() == term, t
        assert info.born[t].tolist() == born, t
        assert info.agent_id[t].tolist() == ids, t
        assert info.alive[t].tolist() == alive, t
    assert info.terminated.sum() >= 6 and info.born[1:].sum() >= 8


def test_slot_reuse_semantics():
    env, info = run_fixture(63)
    alive, born, term, aid = info.alive, info.born, info.terminated, info.agent_id
    # a slot is reused: some slot sees >1 distinct agent ids
    distinct = [len(set(aid[:, s][aid[:, s] >= 0].tolist())) for s in range(aid.shape[1])]
    assert max(distinct) >= 3
    # agent ids are never reused, across slots and time
    births = [(t, s, aid[t, s]) for t, s in zip(*np.nonzero(born), strict=True)]
    new_ids = [x[2] for x in births]
    assert len(new_ids) == len(set(new_ids))
    assert new_ids == sorted(new_ids)
    for t in range(1, len(aid)):
        prev, cur = alive[t - 1], alive[t]
        # born only into slots empty at the start of the tick (mock rule)
        assert not np.any(born[t] & prev)
        # terminated only for agents alive at t-1, and they are gone now
        assert not np.any(term[t] & ~prev)
        assert not np.any(term[t] & cur)
        # id persists while alive and not born
        keep = prev & cur & ~born[t]
        np.testing.assert_array_equal(aid[t][keep], aid[t - 1][keep])
        # age resets on birth
        assert np.all(info.age[t][born[t]] == 0)
    # energy_delta of a dying agent clamps its energy to 0
    t, s = np.argwhere(term)[0]
    assert np.isclose(info.energy_delta[t, s], -FIXTURE_DECAY)
    assert info.energy[t, s] == 0.0
