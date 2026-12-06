"""Calibration harness: run a detector over many independent SYNTHETIC fixtures and count how
often it reports DETECTED. On null variants that rate is the false positive rate (should be
<= alpha); on planted variants it is the power."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

from emergence.evidence import Outcome
from emergence.stats import clopper_pearson


def resolve(path: str):
    mod, _, attr = path.partition(":")
    return getattr(importlib.import_module(mod), attr)


@dataclass(frozen=True)
class CalibrationCase:
    name: str
    fixture: str  # "mocks.analytics_fixtures.<module>:generate"
    variant: str  # "planted" or "null:<which>"
    detector: str  # "emergence.<module>:detect_<x>"
    expect_detect: bool
    fixture_params: dict[str, Any] = field(default_factory=dict)
    detector_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CalibrationResult:
    case: CalibrationCase
    n: int
    detected: int
    alpha: float

    @property
    def rate(self) -> float:
        return self.detected / self.n if self.n else float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return clopper_pearson(self.detected, self.n)

    def as_row(self) -> dict[str, Any]:
        lo, hi = self.ci
        return {
            "case": self.case.name,
            "variant": self.case.variant,
            "metric": "power" if self.case.expect_detect else "FPR",
            "n_fixtures": self.n,
            "detected": self.detected,
            "rate": self.rate,
            "ci95_low": lo,
            "ci95_high": hi,
            "alpha": self.alpha,
        }


def run_case(
    case: CalibrationCase, n_reps: int, seed0: int = 0, alpha: float = 0.05
) -> CalibrationResult:
    gen = resolve(case.fixture)
    det = resolve(case.detector)
    k = 0
    for r in range(n_reps):
        bundle = gen(case.variant, seed=seed0 + r, **case.fixture_params)
        f = det(bundle.store(), alpha=alpha, seed=seed0 + r, **case.detector_params)
        k += int(f is not None and f.outcome is Outcome.DETECTED)
    return CalibrationResult(case, n_reps, k, alpha)
