import jax.numpy as jnp
import numpy as np
import pytest

from contracts import StepInfo
from learning.config import RewardConfig
from learning.gae import compute_gae
from learning.rewards import compute_reward
from mocks.fixtures import FIXTURES, run_fixture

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


# ---- Criterion 1.3: M0 fixtures (SYNTHETIC trajectories from mocks/fixtures.py) -------------


U, DP, GM, V = 0.1, 1.0, 0.95, 0.5


def _closed_form(alive, born, term, trunc):
    """Hand-derived advantages for alive_only reward, constant V and lambda = 1:
    a life segment of n transitions ending in death has return
    G_k = U (1 - g^(m-1)) / (1 - g) - DP g^(m-1), with m = n - k transitions left; one ending
    in truncation or at the rollout end has G_k = U (1 - g^m) / (1 - g) + g^m V."""
    T, A = term.shape
    adv = np.zeros((T, A))
    segments = []
    for a in range(A):
        t = 0
        while t < T:
            if not alive[t, a]:
                t += 1
                continue
            e = t
            while True:
                if term[e, a]:
                    kind = "death"
                    break
                if trunc[e, a]:
                    kind = "trunc"
                    break
                if e + 1 == T:
                    kind = "open"
                    break
                if born[e + 1, a] or not alive[e + 1, a]:
                    kind = "vanish"
                    break
                e += 1
            n = e - t + 1
            for k in range(n):
                m = n - k
                if kind in ("death", "vanish"):
                    g = U * (1 - GM ** (m - 1)) / (1 - GM) - (
                        DP * GM ** (m - 1) if kind == "death" else 0.0
                    )
                else:
                    g = U * (1 - GM**m) / (1 - GM) + GM**m * V
                adv[t + k, a] = g - V
            segments.append((a, t, n, kind))
            t = e + 1
    return adv, segments


@pytest.mark.parametrize("name", FIXTURES)
def test_gae_on_m0_fixtures_matches_hand_computed_returns(name):
    f = run_fixture(name, steps=40)
    alive, born = f["alive"][:-1], f["born"][:-1]
    term, trunc = f["terminated"][1:] & alive, f["truncated"][1:] & alive & ~f["terminated"][1:]
    nxt = StepInfo(**{k: jnp.asarray(f[k][1:]) for k in StepInfo.__dataclass_fields__})
    rewards = compute_reward(
        RewardConfig(kind="alive_only", survival_utility=U, death_penalty=DP),
        nxt,
        jnp.asarray(alive),
        jnp.asarray(f["energy"][:-1]),
        GM,
    )
    values = np.where(alive, V, 0.0).astype(np.float32)
    nv = np.append(values[1:], np.where(f["alive"][-1:], V, 0.0), axis=0).astype(np.float32)
    adv, ret = compute_gae(
        rewards,
        values,
        nv,
        alive,
        term,
        trunc,
        f["alive"][1:],
        f["born"][1:],
        np.full_like(values, V),
        GM,
        1.0,
    )
    expected, segments = _closed_form(alive, born, term, trunc)
    np.testing.assert_allclose(np.asarray(adv), expected, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ret), np.where(alive, expected + V, 0.0), atol=1e-5)
    kinds = {k for *_, k in segments}
    assert "vanish" not in kinds
    if name == "death_gap_birth":
        first = {a: n for a, t, n, k in segments if t == 0}
        assert first[0] == 8 and first[1] == 16  # slot i lives exactly 8 (i + 1) ticks
        assert any(t > 0 for a, t, n, k in segments if a == 0)  # slot 0 reused after a gap
    if name == "same_tick_death_birth":
        assert bool(np.any(term & f["born"][1:]))
    if name == "truncation_autoreset":
        assert "trunc" in kinds and bool(np.any(trunc & f["born"][1:]))
    if name == "all_dead":
        assert not f["alive"][-1].any()
