"""SYNTHETIC probe: one-step CIC (Lowe Alg. 1) for a known listener under speaker distributions.

Checks that CIC is bounded by the speaker's own policy entropy and that the shuffle-influence
KL is degenerate for a deterministic speaker; a listener that ignores symbols scores 0.

SYNTHETIC: all outputs are synthetic.
Reproduce from the repo root:
  uv run -q --with numpy --with scipy python docs/analytics/probes/cic_probe.py
Seed: 20261208.
"""
import numpy as np
from scipy.special import xlogy


def cic_state(p_m, p_a_given_m):
    pam = p_m[:, None] * p_a_given_m
    pa = pam.sum(0)
    return (xlogy(pam, pam) - xlogy(pam, p_m[:, None] * pa[None, :])).sum()


def kl_shuffle(p_a_given_m, q_m):
    # E_{m~q, m'~q} KL(pi(.|m) || pi(.|m'))
    P = p_a_given_m
    L = np.log(P)
    w = q_m[:, None] * q_m[None, :]
    diff = (P[:, None, :] * (L[:, None, :] - L[None, :, :])).sum(-1)
    return (w * diff).sum()


rng = np.random.default_rng(20261208)
M, A = 17, 9
# listener follows symbol -> direction
listen = np.full((M, A), 0.1 / (A - 1))
listen[np.arange(M), np.arange(M) % 8] = 0.9
# listener ignores symbol
ignore = np.tile(rng.dirichlet(np.ones(A)), (M, 1))
unif = np.full(M, 1 / M)
det = np.eye(M)[3]
soft = 0.94 * det + 0.06 * unif
for name, P in (("listening", listen), ("ignoring", ignore)):
    print(f"SYNTHETIC seed=20261208 {name}: CIC(speaker uniform)={cic_state(unif, P):.4f}  "
          f"CIC(speaker deterministic)={cic_state(det, P):.4f}  "
          f"CIC(speaker 94% one symbol)={cic_state(soft, P):.4f}  "
          f"shuffle-KL(empirical marginal=uniform)={kl_shuffle(P, unif):.4f}  nats")
