"""Heritable biological trait table.

PROVISIONAL, TO COORDINATE WITH ENGINEER 1. The simulation (Engineer 1) is the
authority on what each trait physically does; this table only fixes the names,
units, bounds and defaults the learning side mutates and inherits. Every trait
is stored in its natural unit (below), never pre-normalised, so the simulation
can read it directly.
"""

from __future__ import annotations

import dataclasses

import numpy as np

GAUSSIAN = "gaussian"
LOGNORMAL = "lognormal"
CAUCHY = "cauchy"
REFLECT = "reflect"
CLIP = "clip"


@dataclasses.dataclass(frozen=True)
class TraitSpec:
    name: str
    low: float
    high: float
    default: float
    units: str
    description: str
    distribution: str = GAUSSIAN
    scale: float = 0.05
    rate: float = 1.0
    boundary: str = REFLECT

    def __post_init__(self):
        if not self.low < self.high:
            raise ValueError(f"{self.name}: low must be < high")
        if not self.low <= self.default <= self.high:
            raise ValueError(f"{self.name}: default outside bounds")
        if self.distribution not in (GAUSSIAN, LOGNORMAL, CAUCHY):
            raise ValueError(f"{self.name}: unknown distribution {self.distribution}")
        if self.distribution == LOGNORMAL and self.low <= 0:
            raise ValueError(f"{self.name}: log-normal mutation needs low > 0")
        if self.boundary not in (REFLECT, CLIP):
            raise ValueError(f"{self.name}: unknown boundary {self.boundary}")
        if self.scale < 0 or not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"{self.name}: scale must be >= 0 and rate in [0, 1]")


# PROVISIONAL, TO COORDINATE WITH ENGINEER 1.
PROVISIONAL_TRAIT_SPECS: tuple[TraitSpec, ...] = (
    TraitSpec(
        "metabolic_efficiency",
        0.5,
        1.5,
        1.0,
        "dimensionless multiplier",
        "Multiplies the energy the agent extracts from one unit of consumed food.",
    ),
    TraitSpec(
        "movement_cost",
        0.5,
        2.0,
        1.0,
        "dimensionless multiplier",
        "Multiplies the simulation's base energy cost of moving one cell.",
    ),
    TraitSpec(
        "thermal_tolerance",
        2.0,
        20.0,
        8.0,
        "temperature units (sim), half-width",
        "Half-width of the temperature band around the comfort point with no health loss.",
    ),
    TraitSpec(
        "perception_radius",
        1.0,
        5.0,
        4.0,
        "grid cells",
        "Radius of entities the agent can perceive; capped at 5 by the 11x11 egocentric grid.",
    ),
    TraitSpec(
        "reproductive_investment",
        0.1,
        0.9,
        0.5,
        "fraction of parent energy",
        "Share of the parent's energy transferred to the offspring at birth.",
    ),
    TraitSpec(
        "learning_rate_multiplier",
        0.1,
        10.0,
        1.0,
        "dimensionless multiplier",
        "Multiplies the base optimiser learning rate of the agent's policy (Baldwinian knob).",
        distribution=LOGNORMAL,
        scale=0.1,
    ),
)


@dataclasses.dataclass(frozen=True)
class TraitTable:
    specs: tuple[TraitSpec, ...] = PROVISIONAL_TRAIT_SPECS

    def __post_init__(self):
        names = [s.name for s in self.specs]
        if len(set(names)) != len(names):
            raise ValueError("duplicate trait names")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.specs)

    @property
    def num_traits(self) -> int:
        return len(self.specs)

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def low(self) -> np.ndarray:
        return np.array([s.low for s in self.specs], np.float32)

    @property
    def high(self) -> np.ndarray:
        return np.array([s.high for s in self.specs], np.float32)

    @property
    def default(self) -> np.ndarray:
        return np.array([s.default for s in self.specs], np.float32)

    def replace_spec(self, name: str, **changes) -> TraitTable:
        return TraitTable(
            tuple(dataclasses.replace(s, **changes) if s.name == name else s for s in self.specs)
        )


DEFAULT_TRAIT_TABLE = TraitTable()
