"""SYNTHETIC probe: discrete MI estimators vs analytic bias, permutation-null calibration, timing.

SYNTHETIC: all outputs are synthetic.
Reproduce from the repo root:
  uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py bias
  uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py null
  uv run -q --with numpy --with scipy python docs/analytics/probes/mi_estimators_probe.py timing
Seed: 20261206 for every section.
"""
import sys
import time

import numpy as np
from scipy.special import xlogy
from scipy.stats import binom


def H_counts(c, N):
    # plug-in entropy (nats) of count array(s) along last axis
    return np.log(N) - xlogy(c, c).sum(-1) / N


def mi_plugin(x, y, kx, ky):
    N = x.size
    j = np.bincount(x * ky + y, minlength=kx * ky).astype(float)
    jj = j.reshape(kx, ky)
    cx = jj.sum(1)
    cy = jj.sum(0)
    return H_counts(cx, N) + H_counts(cy, N) - H_counts(j, N), j, cx, cy


def mi_mm(x, y, kx, ky):
    mi, j, cx, cy = mi_plugin(x, y, kx, ky)
    N = x.size

    def nz(c):
        return (c > 0).sum()

    return mi + ((nz(cx) - 1) + (nz(cy) - 1) - (nz(j) - 1)) / (2 * N)


def H_cs(c):
    c = c[c > 0]
    n = c.sum()
    f1 = (c == 1).sum()
    if f1 == n:
        f1 = n - 1
    C = 1 - f1 / n
    p = C * c / n
    return -(p * np.log(p) / (1 - (1 - p) ** n)).sum()


def mi_cs(x, y, kx, ky):
    _, j, cx, cy = mi_plugin(x, y, kx, ky)
    return H_cs(cx) + H_cs(cy) - H_cs(j)


def mi_jk(x, y, kx, ky):
    mi, j, cx, cy = mi_plugin(x, y, kx, ky)
    N = x.size
    jj = j.reshape(kx, ky)

    def Hloo(c, n):  # entropy after removing one sample from a cell with count n
        S = xlogy(c, c).sum()
        return np.log(N - 1) - (S - xlogy(n, n) + xlogy(n - 1, n - 1)) / (N - 1)

    ix, iy = np.nonzero(jj)
    w = jj[ix, iy]
    mi_loo = Hloo(cx, cx[ix]) + Hloo(cy, cy[iy]) - Hloo(j, w)
    return N * mi - (N - 1) / N * (w * mi_loo).sum()


def perm_null(x, y, kx, ky, B, rng, mode="iid"):
    N = x.size
    if mode == "iid":
        idx = rng.permuted(np.broadcast_to(np.arange(N), (B, N)), axis=1)
    else:  # circular shift, shift in [N//10, N - N//10]
        s = rng.integers(N // 10, N - N // 10, size=B)
        idx = (np.arange(N)[None, :] + s[:, None]) % N
    xp = x[idx]
    codes = xp * ky + y[None, :] + (np.arange(B) * kx * ky)[:, None]
    j = np.bincount(codes.ravel(), minlength=B * kx * ky).reshape(B, kx * ky).astype(float)
    jj = j.reshape(B, kx, ky)
    return H_counts(jj.sum(2), N) + H_counts(jj.sum(1), N) - H_counts(j, N)


def markov(n, k, stay, rng):
    # symbol chain: keep previous value with prob `stay`, else draw uniform
    keep = rng.random(n) < stay
    draw = rng.integers(0, k, n)
    idx = np.where(keep, 0, np.arange(n))
    idx = np.maximum.accumulate(idx)
    return draw[idx]


if __name__ == "__main__":
    part = sys.argv[1]
    seed = 20261206
    rng = np.random.default_rng(seed)
    kx, ky = 17, 9
    if part == "bias":
        print(f"SYNTHETIC | seed={seed} | independent uniform x in 0..{kx-1}, "
              f"y in 0..{ky-1}; 500 reps per N; MI in nats")
        print("N, true, analytic_bias=(kx-1)(ky-1)/2N, plugin, miller_madow, jackknife, "
              "chao_shen, shuffle_sub(B=200)")
        for N in (100, 300, 1000, 5000):
            R = 500
            res = np.zeros((R, 5))
            for r in range(R):
                x = rng.integers(0, kx, N)
                y = rng.integers(0, ky, N)
                mi = mi_plugin(x, y, kx, ky)[0]
                null = perm_null(x, y, kx, ky, 200, rng)
                res[r] = [mi, mi_mm(x, y, kx, ky), mi_jk(x, y, kx, ky),
                          mi_cs(x, y, kx, ky), mi - null.mean()]
            m = res.mean(0)
            s = res.std(0)
            print(f"{N}, 0, {(kx-1)*(ky-1)/(2*N):.4f}, "
                  + ", ".join(f"{a:.4f}+-{b:.4f}" for a, b in zip(m, s, strict=True)))
        # known positive: y = x mod 9 with prob 0.5 else uniform
        print("known-positive: y = x mod 9 w.p. q else uniform; x uniform 0..16")
        for q in (0.5,):
            Nb = 2_000_000
            x = rng.integers(0, kx, Nb)
            y = np.where(rng.random(Nb) < q, x % ky, rng.integers(0, ky, Nb))
            Itrue = mi_plugin(x, y, kx, ky)[0]
            print(f"q={q} reference MI (plug-in, N=2e6) = {Itrue:.4f}")
            for N in (100, 300, 1000, 5000):
                res = np.zeros((300, 5))
                for r in range(300):
                    x = rng.integers(0, kx, N)
                    y = np.where(rng.random(N) < q, x % ky, rng.integers(0, ky, N))
                    mi = mi_plugin(x, y, kx, ky)[0]
                    null = perm_null(x, y, kx, ky, 200, rng)
                    res[r] = [mi, mi_mm(x, y, kx, ky), mi_jk(x, y, kx, ky),
                              mi_cs(x, y, kx, ky), mi - null.mean()]
                print(f"{N}: "
                      + ", ".join(f"{a:.4f}+-{b:.4f}"
                                  for a, b in zip(res.mean(0), res.std(0), strict=True)))
    if part == "null":
        print(f"SYNTHETIC | seed={seed} | false-positive rate of 'statistic > 95th pct of null "
              f"(B=1000)' under independence; 400 runs per cell; N=2000 ticks")
        N, R, B = 2000, 400, 1000
        for stay in (0.0, 0.9, 0.98):
            fp = {"iid": 0, "circ": 0}
            for _ in range(R):
                x = markov(N, kx, stay, rng)
                y = markov(N, ky, stay, rng)
                mi = mi_plugin(x, y, kx, ky)[0]
                for mode in fp:
                    null = perm_null(x, y, kx, ky, B, rng, mode)
                    fp[mode] += mi > np.quantile(null, 0.95)
            print(f"persistence stay={stay}: FPR iid-time-permutation={fp['iid']/R:.3f}, "
                  f"circular-shift={fp['circ']/R:.3f}")
        print("P(>=7 of 10 runs exceed own 95th pct | all null, p=0.05) =",
              f"{binom.sf(6, 10, 0.05):.2e}")
        print("P(>=1 of 10 runs exceed | p=0.05) =", f"{binom.sf(0, 10, 0.05):.3f}")
    if part == "timing":
        for N in (10_000, 100_000):
            x = rng.integers(0, kx, N)
            y = rng.integers(0, ky, N)
            t = time.perf_counter()
            tot = 0
            for _chunk in range(10):
                tot += perm_null(x, y, kx, ky, 100, rng).size
            dt = time.perf_counter() - t
            print(f"N={N}: 1000 iid permutations of plug-in MI (17x9) in {dt:.2f} s "
                  f"(single process, chunks of 100)")
