"""SYNTHETIC probe: conditional MI I(m; y | o) and decoder probe, redundant vs complementary.

Compares plug-in CMI against stratified and global permutation nulls in three synthetic worlds
(redundant, complementary, random message), then the leave-one-run-out logistic-regression
decoder gain.

SYNTHETIC: all outputs are synthetic.
Reproduce from the repo root:
  uv run -q --with numpy --with scipy --with scikit-learn python docs/analytics/probes/cmi_probe.py
Seed: 20261207.
"""
import numpy as np
from scipy.special import xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import LeaveOneGroupOut


def H(c, N):
    return np.log(N) - xlogy(c, c).sum(-1) / N


def cmi(m, y, o, km, ky, ko, B=0, rng=None, mode="strata"):
    # plug-in I(m;y|o) = sum_o p(o) I(m;y|o=o); optionally B permutation nulls
    N = m.size

    def stat(mm):  # mm: (b, N)
        b = mm.shape[0]
        code = ((o[None] * km + mm) * ky + y[None]) + (np.arange(b) * ko * km * ky)[:, None]
        j = np.bincount(code.ravel(), minlength=b * ko * km * ky)
        j = j.reshape(b, ko, km, ky).astype(float)
        n_o = j.sum((2, 3))
        n_om = j.sum(3)
        n_oy = j.sum(2)
        # I = H(m,o)+H(y,o)-H(m,y,o)-H(o)
        return (H(n_om.reshape(b, -1), N) + H(n_oy.reshape(b, -1), N)
                - H(j.reshape(b, -1), N) - H(n_o, N))

    obs = stat(m[None])[0]
    if not B:
        return obs
    if mode == "global":
        idx = rng.permuted(np.broadcast_to(np.arange(N), (B, N)), axis=1)
    else:  # permute m within strata of o
        idx = np.empty((B, N), np.int64)
        for v in np.unique(o):
            pos = np.flatnonzero(o == v)
            perm = rng.permuted(np.broadcast_to(np.arange(pos.size), (B, pos.size)), axis=1)
            idx[:, pos] = pos[perm]
    return obs, stat(m[idx])


def world(N, see_prob, rng, eps=0.2):
    d = rng.integers(0, 8, N)  # true patch direction
    # speaker symbol, 16 symbols
    m = np.where(rng.random(N) < 1 - eps, d * 2, rng.integers(0, 16, N))
    seen = rng.random(N) < see_prob
    o = np.where(seen, d, 8)  # receiver's own view: direction or 'unseen'(8)
    target = np.where(seen, d, np.where(m % 2 == 0, m // 2, rng.integers(0, 8, N)))
    # receiver move direction
    y = np.where(rng.random(N) < 0.8, target, rng.integers(0, 8, N))
    return m, y, o


if __name__ == "__main__":
    seed = 20261207
    rng = np.random.default_rng(seed)
    print(f"SYNTHETIC | seed={seed} | m: 16 symbols, y: 8 directions, o: 9 states; "
          "N=3000 per run; B=1000; nats")
    for name, sp in (("redundant (receiver always sees d)", 1.0),
                     ("complementary (receiver sees d w.p. 0.5)", 0.5),
                     ("no message content (m random)", None)):
        rows = []
        for _run in range(10):
            if sp is None:
                m, y, o = world(3000, 0.5, rng)
                m = rng.integers(0, 16, m.size)
            else:
                m, y, o = world(3000, sp, rng)
            Imy = cmi(m, y, np.zeros_like(o), 16, 8, 1)
            obs, nul_s = cmi(m, y, o, 16, 8, 9, B=1000, rng=rng, mode="strata")
            _, nul_g = cmi(m, y, o, 16, 8, 9, B=1000, rng=rng, mode="global")
            rows.append((Imy, obs, obs - nul_s.mean(), obs > np.quantile(nul_s, .95),
                         obs > np.quantile(nul_g, .95), nul_s.mean(), nul_g.mean()))
        r = np.array(rows, float)
        print(f"{name}: mean I(m;y)={r[:,0].mean():.4f}, "
              f"mean plug-in I(m;y|o)={r[:,1].mean():.4f}, "
              f"shuffle-subtracted={r[:,2].mean():.4f}, "
              f"runs>95pct strata-null={int(r[:,3].sum())}/10, "
              f"runs>95pct global-null={int(r[:,4].sum())}/10, "
              f"null means strata={r[:,5].mean():.4f} global={r[:,6].mean():.4f}")
    # decoder probe with leave-one-run-out CV
    print("probe: multinomial logistic regression, one-hot features, leave-one-run-out over "
          "10 runs, gain = logloss(o) - logloss(o,m) in nats/sample")
    for name, sp in (("redundant", 1.0), ("complementary", 0.5), ("random m", None)):
        X_o, X_om, Y, G = [], [], [], []
        for run in range(10):
            m, y, o = world(3000, 0.5 if sp is None else sp, rng)
            if sp is None:
                m = rng.integers(0, 16, m.size)
            X_o.append(np.eye(9)[o])
            X_om.append(np.hstack([np.eye(9)[o], np.eye(16)[m]]))
            Y.append(y)
            G.append(np.full(y.size, run))
        X_o, X_om, Y, G = map(np.concatenate, (X_o, X_om, Y, G))
        gains = []
        for tr, te in LeaveOneGroupOut().split(X_o, Y, G):
            a = LogisticRegression(max_iter=2000).fit(X_o[tr], Y[tr])
            b = LogisticRegression(max_iter=2000).fit(X_om[tr], Y[tr])
            gains.append(log_loss(Y[te], a.predict_proba(X_o[te]), labels=range(8))
                         - log_loss(Y[te], b.predict_proba(X_om[te]), labels=range(8)))
        g = np.array(gains)
        print(f"{name}: held-out gain mean={g.mean():.4f} min={g.min():.4f} max={g.max():.4f} "
              "(10 folds)")
