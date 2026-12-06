"""SYNTHETIC (closed form): power figures quoted by the Experiment 2 amendment.

No random sampling: every number is an analytic or exhaustive computation (statsmodels MDE,
exhaustive Fisher exact over all 121 2x2 tables, scipy binomial tails). Nothing here is a
GODSEED result; these are properties of the test procedures at CPU n=10 runs per arm.

Command (repo root):
    uv run -q --with numpy --with scipy --with statsmodels \
        python docs/analytics/probes/exp2_power_probe.py
No seed (deterministic).
"""

from __future__ import annotations

from scipy.stats import binom, fisher_exact
from statsmodels.stats.power import TTestIndPower


def min_detectable_effect() -> None:
    power = TTestIndPower()
    for alpha in (0.05, 0.01):
        row = {n: round(power.solve_power(nobs1=n, alpha=alpha, power=0.8), 3) for n in (5, 10, 20)}
        print(f"MDE two-sample t, alpha={alpha}, power=0.8: {row}")


def fisher_power() -> None:
    p0, n = 0.05, 10
    for p1 in (0.3, 0.4, 0.5, 0.7, 0.9):
        pw = sum(
            binom.pmf(x, n, p1) * binom.pmf(y, n, p0)
            for x in range(n + 1)
            for y in range(n + 1)
            if fisher_exact([[x, n - x], [y, n - y]]).pvalue < 0.05
        )
        print(
            f"share of informative runs, 10 vs 10, baseline {p0}: "
            f"true share {p1} -> power {pw:.4f}"
        )


def run_share_tails() -> None:
    for p in (0.05, 0.3, 0.5, 0.7, 0.9):
        print(f"P(>=7 of 10 | p={p}) = {binom.sf(6, 10, p):.4g}")
    for b in (1000, 10000):
        print(f"permutation p-value floor at B={b}: {1 / (b + 1):.6g}")


if __name__ == "__main__":
    min_detectable_effect()
    fisher_power()
    run_share_tails()
