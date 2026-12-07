"""Static configuration for the mock gridworld. Hashable, so it can be closed over under jit."""

from __future__ import annotations

import dataclasses

from contracts.config import ContractConfig


@dataclasses.dataclass(frozen=True)
class MockEnvConfig:
    contract: ContractConfig = ContractConfig()
    task: str = "custom"

    height: int = 16
    width: int = 16
    num_slots: int = 8
    initial_agents: int = 8
    max_steps: int = 256

    max_energy: float = 1.0
    initial_energy: float = 0.6
    initial_energy_schedule: tuple[float, ...] | None = None
    energy_decay: float = 0.01
    move_cost: float = 0.0
    food_energy: float = 0.25
    food_delay: int = 0

    initial_food: int = 16
    max_food: int = 16
    food_spawn_attempts: int = 2
    food_spawn_prob: float = 0.5
    food_visible_prob: float = 1.0

    wall_density: float = 0.0

    enable_inventory_actions: bool = False
    enable_attack: bool = False
    inventory_capacity: int = 3
    interact_range: int = 1
    attack_damage: float = 0.2
    attack_cost: float = 0.02

    comm_enabled: bool = False
    comm_range: int = 5
    comm_cost: float = 0.005

    info_roles: bool = False
    speaker_can_move: bool = False
    patch_radius: int = 0
    patch_rival: bool = True
    patch_duration: int = 0
    oracle_messages: bool = False
    patch_feed: bool = False

    cue_memory: bool = False
    cue_delay: int = 16
    cue_wrong_site_penalty: float = 0.0
    cue_every_tick: bool = False
    cue_num_sites: int = 2
    cue_site_margin: int = 0
    cue_switch_tick: int = 0

    reproduction: bool = False
    reproduce_threshold: float = 0.9
    reproduce_cost: float = 0.5
    offspring_energy: float = 0.4
    rebirth_same_tick: bool = False

    birth_interval: int = 0
    birth_energy: float = 0.6

    def __post_init__(self) -> None:
        if not 0 <= self.initial_agents <= self.num_slots:
            raise ValueError("initial_agents must be in [0, num_slots]")
        if self.initial_energy_schedule is not None and (
            len(self.initial_energy_schedule) != self.num_slots
        ):
            raise ValueError("initial_energy_schedule needs one entry per slot")
        free_cells = self.height * self.width
        if self.wall_density == 0.0 and self.num_slots + self.initial_food > free_cells:
            raise ValueError("grid too small for agents + initial food")
        if self.reproduction and self.reproduce_threshold <= self.reproduce_cost:
            raise ValueError("reproduce_threshold must exceed reproduce_cost")
        if self.cue_memory and (self.height < 2 or self.width < 3):
            raise ValueError("cue_memory needs at least a 2 x 3 grid")
        if self.cue_memory and self.cue_num_sites < 2:
            raise ValueError("cue_memory needs at least 2 candidate sites")
        if self.cue_memory and self.cue_num_sites > self.width - 2 * self.cue_site_margin:
            raise ValueError("cue_num_sites does not fit inside cue_site_margin")
        if self.info_roles and self.cue_memory:
            raise ValueError("info_roles and cue_memory are separate tasks")
        if self.patch_feed and not (self.info_roles and not self.patch_rival):
            raise ValueError("patch_feed is defined for the non-rival information-sharing task")
        if self.inventory_capacity < 1:
            raise ValueError("inventory_capacity must be >= 1")

    @property
    def pending_len(self) -> int:
        return max(self.food_delay, 1)
