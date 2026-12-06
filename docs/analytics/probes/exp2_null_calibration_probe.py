"""SYNTHETIC: calibration of candidate null constructs for the Experiment 2 signalling statistics.

Every printed number is synthetic fixture output (two independent Markov chains, so every run is
null by construction); nothing here is a GODSEED result. It computes (a) the empirical
false-positive rate of each null construct at the evaluation shape (32 episodes x 128 ticks,
B=1000, 300 runs per cell) for persistence 0.9 and 0.98, and (b) the observed/null bias
decomposition for a contiguous N=4096 series.

Command (repo root):
    uv run -q --with numpy --with scipy python docs/analytics/probes/exp2_null_calibration_probe.py
Seed: 20261211. Runtime: about 3 minutes on 2 vCPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mi_estimators_probe import H_counts, markov, mi_plugin, perm_null  # noqa: E402

KX, KY = 17, 9
E, T, B, R = 32, 128, 1000, 300
N = E * T


def mi_batch(xp: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Plug-in MI (nats) of each permuted message batch against the same outcome series."""
    codes = xp * KY + y[None, :] + (np.arange(xp.shape[0]) * KX * KY)[:, None]
    j = (
        np.bincount(codes.ravel(), minlength=xp.shape[0] * KX * KY)
        .reshape(xp.shape[0], KX, KY)
        .astype(float)
    )
    return H_counts(j.sum(2), N) + H_counts(j.sum(1), N) - H_counts(j.reshape(xp.shape[0], -1), N)


def shift_episode(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    s = rng.integers(T // 10, T - T // 10, size=(B, E))
    idx = (np.arange(T)[None, None, :] + s[:, :, None]) % T
    return np.take_along_axis(x.reshape(1, E, T).repeat(B, 0), idx, axis=2).reshape(B, N)


def shift_run(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    s = rng.integers(N // 10, N - N // 10, size=B)
    return x[(np.arange(N)[None, :] + s[:, None]) % N]


def block_perm(rng: np.random.Generator, x: np.ndarray, length: int) -> np.ndarray:
    nb = N // length
    order = rng.permuted(np.broadcast_to(np.arange(nb), (B, nb)), axis=1)
    return x[: nb * length].reshape(nb, length)[order].reshape(B, N)


def block_boot(rng: np.random.Generator, x: np.ndarray, length: int) -> np.ndarray:
    nb = N // length
    starts = rng.integers(0, nb, size=(B, nb))
    return x[: nb * length].reshape(nb, length)[starts].reshape(B, nb * length)


def episode_perm(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    perm = rng.permuted(np.broadcast_to(np.arange(E), (B, E)), axis=1)
    return x.reshape(E, T)[perm].reshape(B, N)


def iid_perm(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    return x[rng.permuted(np.broadcast_to(np.arange(N), (B, N)), axis=1)]


def calibration() -> None:
    rng = np.random.default_rng(20261211)
    nulls = {
        "iid-time": lambda r, x: iid_perm(r, x),
        "shift-episode": shift_episode,
        "shift-run": shift_run,
        "block32-order": lambda r, x: block_perm(r, x, 32),
        "block32-boot": lambda r, x: block_boot(r, x, 32),
        "block128-order": lambda r, x: block_perm(r, x, T),
        "episode": episode_perm,
    }
    for stay in (0.9, 0.98):
        fp = dict.fromkeys(nulls, 0)
        for _ in range(R):
            x = np.array([markov(T, KX, stay, rng) for _ in range(E)])
            y = np.array([markov(T, KY, stay, rng) for _ in range(E)])
            obs = mi_plugin(x.ravel(), y.ravel(), KX, KY)[0]
            for k, f in nulls.items():
                fp[k] += obs > np.quantile(mi_batch(f(rng, x.ravel()), y.ravel()), 0.95)
        print(
            f"SYNTHETIC | seed=20261211 | E={E} episodes x T={T}, B={B}, R={R}, "
            f"persistence stay={stay}, mean run length={1 / (1 - stay):.0f} ticks"
        )
        print("  " + ", ".join(f"FPR {k}={v / R:.3f}" for k, v in fp.items()))


def decomposition() -> None:
    rng = np.random.default_rng(20261211)
    obs, nm, nq = [], [], []
    for _ in range(200):
        x = markov(N, KX, 0.9, rng)
        y = markov(N, KY, 0.9, rng)
        obs.append(mi_plugin(x, y, KX, KY)[0])
        null = perm_null(x, y, KX, KY, B, rng, "iid")
        nm.append(null.mean())
        nq.append(np.quantile(null, 0.95))
    print(f"SYNTHETIC | seed=20261211 | decomposition, stay=0.9, contiguous N={N}, R=200, B={B}")
    print(
        f"  observed MI mean={np.mean(obs):.4f} sd={np.std(obs):.4f}; "
        f"iid-null mean={np.mean(nm):.4f}, q95 mean={np.mean(nq):.4f}; "
        f"share obs>q95={np.mean(np.array(obs) > np.array(nq)):.3f}"
    )
    bias = (KX - 1) * (KY - 1) / (2 * N)
    print(
        f"  analytic plug-in bias (r-1)(c-1)/2N with r=17,c=9 = {bias:.4f} nats; "
        f"x10 (mean run length) = {10 * bias:.4f} nats"
    )


if __name__ == "__main__":
    modes = set(sys.argv[1:]) or {"calibration", "decomposition"}
    if "calibration" in modes:
        calibration()
    if "decomposition" in modes:
        decomposition()
