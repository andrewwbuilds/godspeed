"""SYNTHETIC probe: type-I calibration of the circular track-shift null on independent
4-patch membership chains (no social term).

Confirms the shift null keeps its nominal 5% size on independent worlds, so a p < 0.05
under `spatial` can be read as evidence of a social term and not of the null itself.

SYNTHETIC: all outputs are synthetic.
Reproduce from the repo root:
  uv run --python 3.11 --with numpy python docs/analytics/probes/shift_calibration_probe.py
Seed: per-world RNG seed 100 + w (w = 0..19); shift-null RNG seed w*1000 + k.
"""
import numpy as np


def st(h):
    # strongest-partner mean co-location and total co-location count
    T, N = h.shape
    W = np.zeros((N, N))
    for t in range(T):
        W += (h[t][:, None] == h[t][None, :])
    np.fill_diagonal(W, 0)
    return W.max(1).mean(), W.sum() / 2


def pvals(h, B=100, seed=0):
    s, tot = st(h)
    ns = []
    nt = []
    for k in range(B):
        r = np.random.default_rng(seed * 1000 + k)
        sh = r.integers(0, h.shape[0], h.shape[1])
        shifted = np.stack([np.roll(h[:, i], sh[i]) for i in range(h.shape[1])], 1)
        a, b = st(shifted)
        ns.append(a)
        nt.append(b)

    def p(obs, null):
        return (1 + np.sum(np.array(null) >= obs)) / (1 + B)

    return p(s, ns), p(tot, nt)


def main():
    for T, rate in ((300, 0.01), (3000, 0.01)):
        ps = []
        for w in range(20):
            rng = np.random.default_rng(100 + w)
            N = 200
            h = np.empty((T, N), int)
            cur = rng.integers(0, 4, N)
            for t in range(T):
                m = rng.random(N) < rate
                cur[m] = rng.integers(0, 4, m.sum())
                h[t] = cur
            ps.append(pvals(h, B=100 if T == 300 else 40, seed=w))
        ps = np.array(ps)
        print(f"T={T} switch rate={rate} (mean sojourn {1/rate:.0f} ticks), 20 worlds: "
              f"share p<0.05 strongest-partner S={np.mean(ps[:,0]<0.05):.2f}, "
              f"total co-location={np.mean(ps[:,1]<0.05):.2f}", flush=True)


if __name__ == "__main__":
    main()
