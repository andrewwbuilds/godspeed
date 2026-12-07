"""Named task presets for the mock gridworld (see mocks/README.md for what each tests)."""

from __future__ import annotations

import dataclasses

from mocks.config import MockEnvConfig
from mocks.gridworld import MockGridWorld

FIXTURE_DECAY = 1.0 / 64.0


def _fixture_schedule(num_slots: int) -> tuple[float, ...]:
    """Slot i starts with energy for exactly 8 * (i + 1) ticks (exact binary fractions)."""
    return tuple(FIXTURE_DECAY * 8 * (i + 1) for i in range(num_slots))


TASKS: dict[str, MockEnvConfig] = {
    "food_collection": MockEnvConfig(
        task="food_collection",
        height=16,
        width=16,
        initial_food=24,
        max_food=24,
        food_spawn_attempts=2,
        food_spawn_prob=0.5,
    ),
    "obstacle_navigation": MockEnvConfig(
        task="obstacle_navigation",
        height=16,
        width=16,
        wall_density=0.25,
        initial_food=10,
        max_food=10,
        food_spawn_attempts=1,
        food_spawn_prob=0.5,
    ),
    "partial_observability": MockEnvConfig(
        task="partial_observability",
        height=16,
        width=16,
        initial_food=12,
        max_food=12,
        food_spawn_attempts=1,
        food_spawn_prob=0.2,
        food_visible_prob=0.2,
    ),
    "delayed_reward": MockEnvConfig(
        task="delayed_reward",
        height=16,
        width=16,
        initial_energy=0.8,
        energy_decay=0.005,
        food_delay=10,
        initial_food=24,
        max_food=24,
    ),
    # M4 hard (AND-28). The delay (100 ticks) exceeds 1/(1-gamma) for gamma <= 0.99, so the
    # discounted value of eating spans 0.37 (0.99) to 0.91 (0.999), and energy is tight enough
    # that a competent forager still dies before the horizon (heuristic baseline: mean lifespan
    # 154.2 of 256 ticks, censoring 0.13), so lifespan can rank discount factors at all.
    "delayed_reward_hard": MockEnvConfig(
        task="delayed_reward",
        height=16,
        width=16,
        initial_energy=0.8,
        energy_decay=0.007,
        food_delay=100,
        food_energy=0.25,
        initial_food=4,
        max_food=12,
        food_spawn_attempts=1,
        food_spawn_prob=0.15,
    ),
    "multi_agent": MockEnvConfig(
        task="multi_agent",
        height=10,
        width=10,
        initial_food=4,
        max_food=4,
        food_spawn_attempts=1,
        food_spawn_prob=0.3,
        enable_inventory_actions=True,
        enable_attack=True,
        comm_enabled=True,
    ),
    "information_sharing": MockEnvConfig(
        task="information_sharing",
        height=11,
        width=11,
        num_slots=4,
        initial_agents=4,
        max_steps=128,
        initial_energy=0.8,
        energy_decay=0.004,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        info_roles=True,
        patch_radius=1,
        patch_rival=False,
        patch_duration=32,
        comm_enabled=True,
        comm_range=10,
        comm_cost=0.005,
    ),
    "information_sharing_rival": MockEnvConfig(
        task="information_sharing_rival",
        height=11,
        width=11,
        num_slots=4,
        initial_agents=4,
        max_steps=128,
        initial_energy=0.8,
        energy_decay=0.004,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        info_roles=True,
        patch_radius=0,
        patch_rival=True,
        patch_duration=32,
        comm_enabled=True,
        comm_range=10,
        comm_cost=0.005,
    ),
    # M2 cue-memory. Food is NECESSARY (idling kills the agent 12 ticks after the reveal, which
    # is before the horizon) and REACHABLE (4 diagonal moves from the start cell to either site,
    # so 8 ticks of margin). One successful CONSUME at the real site carries the agent past the
    # horizon. The values follow from cue_delay and are recomputed by make_config for any D.
    "information_sharing_survival": MockEnvConfig(
        task="information_sharing_survival",
        height=11,
        width=11,
        num_slots=4,
        initial_agents=4,
        max_steps=128,
        max_energy=3.2,
        initial_energy=0.6,
        initial_energy_schedule=(3.0, 0.6, 3.0, 0.6),
        energy_decay=0.015,
        food_energy=0.4,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        info_roles=True,
        patch_radius=1,
        patch_rival=False,
        patch_duration=16,
        patch_feed=True,
        comm_enabled=True,
        comm_range=10,
        comm_cost=0.002,
    ),
    "information_sharing_survival_rival": MockEnvConfig(
        task="information_sharing_survival_rival",
        height=11,
        width=11,
        num_slots=4,
        initial_agents=4,
        max_steps=128,
        initial_energy=0.5,
        energy_decay=0.02,
        food_energy=0.4,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        info_roles=True,
        patch_radius=0,
        patch_rival=True,
        patch_duration=32,
        comm_enabled=True,
        comm_range=10,
        comm_cost=0.002,
    ),
    "information_sharing_survival_inherit": MockEnvConfig(
        task="information_sharing_survival_inherit",
        height=11,
        width=11,
        num_slots=4,
        initial_agents=4,
        max_steps=128,
        max_energy=3.2,
        initial_energy=0.6,
        initial_energy_schedule=(3.0, 0.6, 3.0, 0.6),
        energy_decay=0.015,
        food_energy=0.4,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
        info_roles=True,
        patch_radius=1,
        patch_rival=False,
        patch_duration=16,
        patch_feed=True,
        comm_enabled=True,
        comm_range=10,
        comm_cost=0.002,
        # Reproduction on, so that blood relatives exist and the KIN REWARD (INDUCTIVE BIAS) of
        # Experiment 2b has something to weight. Every other knob matches
        # ``information_sharing_survival`` so the three reward structures share one environment.
        reproduction=True,
        reproduce_threshold=2.2,
        reproduce_cost=0.6,
        offspring_energy=0.6,
    ),
    "cue_memory": MockEnvConfig(
        task="cue_memory",
        height=5,
        width=9,
        num_slots=1,
        initial_agents=1,
        cue_memory=True,
        cue_delay=16,
        max_steps=32,
        initial_energy=0.5,
        energy_decay=0.5 / 31,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
    ),
    # M2 memory-requirement gate (AND-27 follow-up). Same geometry, cue and horizon as
    # `cue_memory`, which stays frozen so the ladder numbers remain reproducible, but standing on
    # the wrong site drains energy (10x the per-tick decay), so a wrong guess costs the agent its
    # life instead of merely wasting the trip. Both sites are equidistant from the start cell
    # (4 diagonal moves) and equally cued, and only the cued site ever yields food, so a policy
    # without the cue is capped at 0.5 by symmetry; the penalty makes that ceiling costly to sit
    # at rather than free.
    "cue_memory_gated": MockEnvConfig(
        task="cue_memory",
        height=5,
        width=9,
        num_slots=1,
        initial_agents=1,
        cue_memory=True,
        cue_delay=16,
        max_steps=32,
        initial_energy=0.5,
        energy_decay=0.5 / 31,
        cue_wrong_site_penalty=0.05,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
    ),
    # AND-27 learnability diagnosis (a): the cue stays lit for the whole episode, so the approach is
    # solvable without memory. MOVE is still masked for `cue_delay` ticks, so only the memory
    # requirement is removed, not the timing. If a memoryless arm learns this and not `cue_memory`,
    # credit assignment across the delay is the bottleneck rather than the approach itself.
    "cue_memory_visible": MockEnvConfig(
        task="cue_memory",
        height=5,
        width=9,
        num_slots=1,
        initial_agents=1,
        cue_memory=True,
        cue_delay=16,
        cue_every_tick=True,
        max_steps=32,
        initial_energy=0.5,
        energy_decay=0.5 / 31,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
    ),
    # M2 cue-switch. The memory-requirement gate that a blind commitment cannot pass: three
    # candidate sites, a cue at tick 0 marking the first site (where the food is), and a second,
    # different site cued at `cue_switch_tick` when the food relocates there. Movement unlocks 2
    # ticks in, so the agent can start walking towards the first cue and has to redirect when the
    # cue changes. Analytic ceilings on the episode set: a policy that follows the latest cue
    # succeeds in every episode; one that commits to a fixed site succeeds only in the 1/3 of
    # episodes whose second site is that site; one that remembers only the first cue is wrong in
    # every episode (the second site is never the first one). Consuming at a non-current site also
    # costs the trial, so a stale or blind guess cannot be salvaged.
    "cue_memory_switch": MockEnvConfig(
        task="cue_memory",
        height=5,
        width=11,
        num_slots=1,
        initial_agents=1,
        cue_memory=True,
        cue_num_sites=3,
        cue_site_margin=1,
        cue_delay=2,
        cue_switch_tick=15,
        max_steps=30,
        initial_energy=0.5,
        energy_decay=0.5 / 29,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
    ),
    "reproduction": MockEnvConfig(
        task="reproduction",
        height=16,
        width=16,
        num_slots=32,
        initial_agents=8,
        initial_food=40,
        max_food=40,
        food_spawn_attempts=4,
        food_spawn_prob=0.5,
        reproduction=True,
        reproduce_threshold=0.9,
        reproduce_cost=0.5,
        offspring_energy=0.4,
    ),
    "slot_reuse_fixture": MockEnvConfig(
        task="slot_reuse_fixture",
        height=8,
        width=8,
        num_slots=6,
        initial_agents=4,
        max_steps=64,
        energy_decay=FIXTURE_DECAY,
        initial_energy_schedule=_fixture_schedule(6),
        birth_energy=FIXTURE_DECAY * 12,
        birth_interval=5,
        initial_food=0,
        max_food=0,
        food_spawn_attempts=0,
    ),
}


PLAN_TASKS: dict[str, tuple[str, ...]] = {
    "M0": ("slot_reuse_fixture", "mocks.fixtures"),
    "M1": ("food_collection", "partial_observability", "multi_agent"),
    "M2": ("cue_memory", "cue_memory_gated", "cue_memory_visible", "cue_memory_switch"),
    "M3": ("obstacle_navigation",),
    "M4": ("delayed_reward", "delayed_reward_hard"),
    "M5": (
        "information_sharing",
        "information_sharing_rival",
        "information_sharing_survival",
        "information_sharing_survival_rival",
        "information_sharing_survival_inherit",
    ),
    "M6": ("reproduction",),
}


def make_config(task: str, **overrides) -> MockEnvConfig:
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    cfg = TASKS[task]
    if cfg.cue_memory and cfg.cue_switch_tick == 0:
        # horizon = reveal delay + 16 ticks. Starvation at cue_delay + 15, i.e. one tick before the
        # horizon at every D, so no food still means death while the agent stays alive for the
        # whole post-reveal window (15 ticks to make the 4 moves and eat). The earlier
        # cue_delay + 12 budget starved agents at D=64 with only 12 post-reveal ticks and made
        # the delay untestable (every arm measured 0.000 success).
        delay = overrides.get("cue_delay", cfg.cue_delay)
        energy0 = overrides.get("initial_energy", cfg.initial_energy)
        overrides.setdefault("max_steps", delay + 16)
        overrides.setdefault("energy_decay", energy0 / (delay + 15))
    if "num_slots" in overrides and task == "slot_reuse_fixture":
        overrides.setdefault("initial_energy_schedule", _fixture_schedule(overrides["num_slots"]))
    return dataclasses.replace(cfg, **overrides)


def make_env(task: str, **overrides) -> MockGridWorld:
    return MockGridWorld(make_config(task, **overrides))
