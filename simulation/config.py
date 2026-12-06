"""Static world configuration.

``WorldConfig`` is a frozen, hashable dataclass. It is passed to compiled
functions as a *static* argument, so every array shape in the simulation is
fixed by the config and changing population size never triggers recompilation.
All physical/biological constants live here so that every environmental rule is
explicit, documented and testable.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

from simulation import spec

RESOURCE_MODES = ("clustered", "homogeneous", "seasonal", "adversarial")


@dataclass(frozen=True)
class MaterialTable:
    """Physical properties per ``MaterialId`` (index 0 = NONE placeholder).

    density            relative to water (=1.0); < 1 floats.
    hardness           in [0, 1]; drives tool effectiveness and wear.
    friction           sliding friction coefficient on land.
    strength           structural strength; scales maximum durability.
    thermal_resistance in [0, 1]; insulation provided to adjacent agents.
    conductivity       in [0, 1]; reduces effective insulation.
    """

    density: tuple[float, ...] = (1.0, 0.6, 2.6, 4.0)
    hardness: tuple[float, ...] = (0.0, 0.3, 0.6, 0.8)
    friction: tuple[float, ...] = (0.0, 0.5, 0.7, 0.8)
    strength: tuple[float, ...] = (0.0, 0.6, 1.0, 1.2)
    thermal_resistance: tuple[float, ...] = (0.0, 0.7, 0.5, 0.2)
    conductivity: tuple[float, ...] = (0.0, 0.1, 0.3, 0.8)


@dataclass(frozen=True)
class GeometryTable:
    """Per-``Geometry`` physical modifiers (BLOCK, ROD, PLATE, WEDGE).

    sharpness  concentrates applied force (tool effect when held).
    coverage   fraction of a tile face covered (shelter effect).
    buoyancy   multiplier on effective density when on water (< 1 floats better).
    """

    sharpness: tuple[float, ...] = (0.1, 0.5, 0.2, 1.0)
    coverage: tuple[float, ...] = (0.8, 0.3, 1.0, 0.5)
    buoyancy: tuple[float, ...] = (1.0, 1.0, 0.7, 1.0)


@dataclass(frozen=True)
class WorldConfig:
    # --- identity / shape -------------------------------------------------
    world_id: int = 0
    height: int = 128
    width: int = 128
    max_agents: int = 256
    initial_agents: int = 64
    max_objects: int = 512
    max_ticks: int = 100_000
    max_pending_interventions: int = 16
    max_hazards: int = 4

    # --- perception -------------------------------------------------------
    view_radius: int = spec.VIEW_RADIUS
    night_view_radius: int = 2
    max_nearby_agents: int = spec.MAX_NEARBY_AGENTS
    max_nearby_objects: int = spec.MAX_NEARBY_OBJECTS
    max_received_signals: int = spec.MAX_RECEIVED_SIGNALS
    signal_range: int = 5  # Chebyshev tiles

    # --- world generation -------------------------------------------------
    resource_mode: str = "clustered"
    sea_level: float = 0.35
    mountain_level: float = 0.72
    snow_level: float = 0.86
    num_rivers: int = 6
    river_length: int = 96
    noise_octaves: int = 5
    noise_base_cells: int = 4
    island_falloff: float = 0.35
    initial_object_fraction: float = 0.0  # loose material objects at reset

    # --- time -------------------------------------------------------------
    day_length: int = 100
    year_length: int = 2000

    # --- climate ----------------------------------------------------------
    equator_temperature: float = 28.0
    pole_temperature: float = -2.0
    lapse_rate: float = 20.0  # degrees lost from sea level to elevation 1.0
    seasonal_amplitude: float = 8.0
    diurnal_amplitude: float = 5.0

    # --- ecology ----------------------------------------------------------
    vegetation_capacity: float = 10.0
    vegetation_growth_rate: float = 0.01
    vegetation_seed_rate: float = 0.002  # regrowth from zero (seed bank)
    wood_capacity: float = 20.0
    wood_growth_rate: float = 0.002
    stone_deposit: float = 50.0
    ore_deposit: float = 30.0
    seasonal_growth_amplitude: float = 0.6
    hazard_spawn_prob: float = 0.002
    hazard_max_radius: int = 8
    hazard_duration: int = 60
    hazard_damage: float = 0.5  # health per tick at intensity 1, unsheltered
    hazard_object_wear: float = 0.02
    enable_regrowth: bool = True

    # --- biology ----------------------------------------------------------
    max_energy: float = 100.0
    max_hydration: float = 100.0
    max_health: float = 100.0
    initial_energy: float = 60.0
    initial_hydration: float = 60.0
    base_metabolism: float = 0.15
    base_dehydration: float = 0.2
    heat_dehydration: float = 0.02  # extra per degree above comfort
    rest_metabolism_factor: float = 0.5
    # Energy charged for *attempting* each ActionType (index = ActionType):
    # NO_OP MOVE TURN REST CONSUME PICK_UP DROP TRANSFER PUSH ATTACH DETACH
    # MODIFY REPRODUCE WRITE READ
    action_costs: tuple[float, ...] = (
        0.0, 0.15, 0.04, 0.0, 0.05, 0.2, 0.1, 0.1, 0.4, 0.3, 0.3, 0.3, 0.2, 0.1, 0.05,
    )
    slope_cost: float = 1.0  # extra per unit of positive elevation change (on success)
    shallow_water_cost: float = 0.1  # extra for wading (on success)
    signal_cost: float = 0.05
    carry_cost: float = 0.02  # per unit of carried mass when moving
    food_energy: float = 8.0
    water_hydration: float = 10.0
    bite_size: float = 1.0
    drink_size: float = 1.0
    comfort_temperature: float = 20.0
    body_temperature_rate: float = 0.1
    metabolic_heat: float = 0.5
    thermal_tolerance: float = 15.0
    starvation_damage: float = 1.0
    dehydration_damage: float = 1.5
    exposure_damage: float = 0.08  # per degree beyond tolerance
    recovery_rate: float = 0.2
    rest_recovery_bonus: float = 0.4
    recovery_threshold: float = 0.3  # fraction of max energy / hydration
    base_lifespan: int = 3000
    maturity_age: int = 200
    carcass_food: float = 2.0  # food units left per unit body mass

    # --- reproduction (physical side only) --------------------------------
    reproduction_energy_threshold: float = 70.0
    reproduction_cost: float = 40.0
    offspring_energy_fraction: float = 0.75  # of the cost, given to offspring
    offspring_hydration: float = 40.0
    reproduction_cooldown: int = 100

    # --- inventory & materials ---------------------------------------------
    carry_capacity: float = 10.0  # mass units at strength 1
    harvest_amount: float = 1.0
    transfer_amount: float = 1.0
    drop_amount: float = 1.0
    form_amount: float = 2.0  # material mass consumed by MODIFY form
    tool_gain: float = 2.0
    hand_hardness: float = 0.1
    tool_wear: float = 0.01
    push_force: float = 2.0  # per unit strength
    water_friction: float = 0.1
    durability_per_strength: float = 1.0
    max_attachment_group: int = 16
    materials: MaterialTable = field(default_factory=MaterialTable)
    geometries: GeometryTable = field(default_factory=GeometryTable)

    # --- physical trait bounds (shared with Engineer 2's genome) ----------
    # traits = [body_mass, strength, metabolic_efficiency, insulation, lifespan_scale]
    trait_min: tuple[float, ...] = (0.5, 0.5, 0.5, 0.0, 0.5)
    trait_max: tuple[float, ...] = (2.0, 2.0, 1.5, 0.9, 1.5)
    trait_default: tuple[float, ...] = (1.0, 1.0, 1.0, 0.3, 1.0)

    def __post_init__(self) -> None:
        if self.resource_mode not in RESOURCE_MODES:
            raise ValueError(f"resource_mode must be one of {RESOURCE_MODES}")
        if not (1 <= self.initial_agents <= self.max_agents):
            raise ValueError("initial_agents must be in [1, max_agents]")
        if self.height < 2 * self.view_radius + 1 or self.width < 2 * self.view_radius + 1:
            raise ValueError("world must be at least as large as the view window")
        if not (0 <= self.night_view_radius <= self.view_radius):
            raise ValueError("night_view_radius must be in [0, view_radius]")
        if self.signal_range > self.view_radius:
            raise ValueError("signal_range must not exceed view_radius")
        n = len(self.trait_default)
        if len(self.trait_min) != n or len(self.trait_max) != n:
            raise ValueError("trait bound tuples must have equal length")
        if any(lo > hi for lo, hi in zip(self.trait_min, self.trait_max, strict=True)):
            raise ValueError("trait_min must be <= trait_max")
        if len(self.materials.density) != spec.NUM_MATERIALS:
            raise ValueError("material table must have NUM_MATERIALS entries")
        if len(self.action_costs) != spec.NUM_ACTION_TYPES:
            raise ValueError("action_costs must have one entry per ActionType")
        if self.offspring_energy_fraction > 1.0:
            raise ValueError("offspring cannot receive more energy than the parent pays")

    # ------------------------------------------------------------------
    @property
    def view_size(self) -> int:
        return 2 * self.view_radius + 1

    @property
    def num_traits(self) -> int:
        return len(self.trait_default)

    def replace(self, **kwargs: Any) -> WorldConfig:
        return dataclasses.replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WorldConfig:
        d = dict(d)
        if "materials" in d and isinstance(d["materials"], dict):
            d["materials"] = MaterialTable(**{k: tuple(v) for k, v in d["materials"].items()})
        if "geometries" in d and isinstance(d["geometries"], dict):
            d["geometries"] = GeometryTable(**{k: tuple(v) for k, v in d["geometries"].items()})
        for k in ("trait_min", "trait_max", "trait_default", "action_costs"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> WorldConfig:
        return cls.from_dict(json.loads(s))


class Trait:
    """Indices into the physical trait vector."""

    BODY_MASS = 0
    STRENGTH = 1
    METABOLIC_EFFICIENCY = 2  # >1 means cheaper metabolism
    INSULATION = 3
    LIFESPAN_SCALE = 4


def load_config(path: str) -> WorldConfig:
    """Load a config from a JSON or YAML file (YAML requires PyYAML)."""
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        import yaml

        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    return WorldConfig.from_dict(data)
