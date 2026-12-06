import numpy as np

from learning.gae import compute_gae

G, LAM = 0.9, 0.8


def ref_gae(r, v, nv, valid, term, trunc, nvalid, nreset, boot):
    """Plain-Python reference, one slot."""
    T = len(r)
    adv = np.zeros(T)
    nxt = 0.0
    for t in reversed(range(T)):
        if not valid[t]:
            adv[t], nxt = 0.0, 0.0
            continue
        cont = (not term[t]) and (not trunc[t]) and nvalid[t] and (not nreset[t])
        if cont:
            target = nv[t]
        elif trunc[t] and not term[t]:
            target = boot[t]
        else:
            target = 0.0
        delta = r[t] + G * target - v[t]
        adv[t] = delta + (G * LAM * nxt if cont else 0.0)
        nxt = adv[t]
    return adv


def run(r, v, last_v, valid, term, trunc, reset, last_valid, last_reset, boot):
    r, v, boot = (np.asarray(x, np.float32) for x in (r, v, boot))
    valid, term, trunc, reset = (np.asarray(x, bool) for x in (valid, term, trunc, reset))
    nv = np.append(v[1:], last_v).astype(np.float32)
    nvalid = np.append(valid[1:], last_valid)
    nreset = np.append(reset[1:], last_reset)
    adv, ret = compute_gae(r, v, nv, valid, term, trunc, nvalid, nreset, boot, G, LAM)
    ref = ref_gae(r, v, nv, valid, term, trunc, nvalid, nreset, boot)
    return np.asarray(adv), np.asarray(ret), ref


def test_plain_bootstrap_from_last_value():
    adv, ret, ref = run(
        [1, 0, 2],
        [0.5, 0.2, 0.1],
        3.0,
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
        True,
        False,
        [0, 0, 0],
    )
    d2 = 2 + G * 3.0 - 0.1
    d1 = 0 + G * 0.1 - 0.2
    d0 = 1 + G * 0.2 - 0.5
    hand = [d0 + G * LAM * (d1 + G * LAM * d2), d1 + G * LAM * d2, d2]
    np.testing.assert_allclose(adv, hand, rtol=1e-5)
    np.testing.assert_allclose(adv, ref, rtol=1e-5)
    np.testing.assert_allclose(ret, np.array(hand) + [0.5, 0.2, 0.1], rtol=1e-5)


def test_death_no_bootstrap_and_slot_reuse_cuts_trace():
    # t0, t1: agent X; X dies on transition t1. t2: slot empty. t3, t4: newborn Y.
    r = [0.1, -1.0, 0.0, 0.2, 0.3]
    v = [1.0, 0.8, 9.0, 0.5, 0.4]
    valid = [1, 1, 0, 1, 1]
    term = [0, 1, 0, 0, 0]
    reset = [1, 0, 0, 1, 0]
    adv, _, ref = run(r, v, 0.7, valid, term, [0] * 5, reset, True, False, [0] * 5)
    d1 = -1.0 - 0.8  # no bootstrap at death (V of the empty slot / newborn is never used)
    d0 = 0.1 + G * 0.8 - 1.0
    np.testing.assert_allclose(adv[1], d1, rtol=1e-6)
    np.testing.assert_allclose(adv[0], d0 + G * LAM * d1, rtol=1e-6)
    assert adv[2] == 0.0
    d4 = 0.3 + G * 0.7 - 0.4
    d3 = 0.2 + G * 0.4 - 0.5
    np.testing.assert_allclose(adv[4], d4, rtol=1e-6)
    np.testing.assert_allclose(adv[3], d3 + G * LAM * d4, rtol=1e-6)
    np.testing.assert_allclose(adv, ref, rtol=1e-5)


def test_death_and_immediate_rebirth_same_tick():
    # Agent dies on transition t0 and a newborn appears in the same slot at t1.
    r = [-1.0, 0.5]
    v = [0.3, 5.0]
    adv, _, ref = run(r, v, 0.0, [1, 1], [1, 0], [0, 0], [1, 1], False, False, [0, 0])
    np.testing.assert_allclose(adv[0], -1.0 - 0.3, rtol=1e-6)  # 5.0 never leaks into X
    np.testing.assert_allclose(adv, ref, rtol=1e-5)


def test_truncation_bootstraps_from_final_obs_value_and_cuts():
    # truncation at t1 with V(final obs)=2.0; world reset; new episode at t2.
    r = [0.1, 0.1, 0.1]
    v = [0.5, 0.6, 0.7]
    boot = [0.0, 2.0, 0.0]
    adv, _, ref = run(r, v, 1.5, [1, 1, 1], [0, 0, 0], [0, 1, 0], [1, 0, 1], True, False, boot)
    d1 = 0.1 + G * 2.0 - 0.6
    d0 = 0.1 + G * 0.6 - 0.5
    d2 = 0.1 + G * 1.5 - 0.7
    np.testing.assert_allclose(adv, [d0 + G * LAM * d1, d1, d2], rtol=1e-5)
    np.testing.assert_allclose(adv, ref, rtol=1e-5)


def test_random_against_reference():
    rng = np.random.default_rng(0)
    for _ in range(20):
        T = 12
        valid = rng.random(T) < 0.8
        term = (rng.random(T) < 0.15) & valid
        trunc = (rng.random(T) < 0.1) & valid & ~term
        reset = rng.random(T) < 0.2
        adv, _, ref = run(
            rng.normal(size=T),
            rng.normal(size=T),
            rng.normal(),
            valid,
            term,
            trunc,
            reset,
            bool(rng.random() < 0.8),
            bool(rng.random() < 0.2),
            rng.normal(size=T),
        )
        np.testing.assert_allclose(adv, ref, rtol=1e-4, atol=1e-5)
