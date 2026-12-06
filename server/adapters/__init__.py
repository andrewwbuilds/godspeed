"""Simulation and policy adapter registry."""

from __future__ import annotations

from typing import Any

from server.adapters.base import PolicyAdapter, SimulationAdapter
from server.adapters.engine1 import UNAVAILABLE_REASON as ENGINE1_REASON
from server.adapters.fixture import (
    OBS_FORMAT as FIXTURE_FORMAT,
)
from server.adapters.fixture import (
    FixtureHeuristicPolicy,
    FixtureParams,
    FixtureRandomPolicy,
    FixtureSimulation,
)
from server.adapters.learning import learning_api_available
from server.adapters.mock_jax import OBS_FORMAT as MOCK_FORMAT


class AdapterUnavailable(Exception):
    """Requested adapter or policy exists as a slot but cannot be used yet."""


SIM_ADAPTERS = ("fixture", "mock_jax", "engine1")


def mock_jax_available() -> tuple[bool, str]:
    try:
        import mocks
        from agents import baselines
    except Exception as exc:  # noqa: BLE001
        return False, f"mocks/agents.baselines not importable ({type(exc).__name__}: {exc})"
    if not hasattr(mocks, "make_env") or not hasattr(baselines, "random_policy"):
        return False, "Engineer 2's JAX mock env has not landed on this branch yet"
    return True, "Engineer 2's pure-JAX mock gridworld (mocks/), SYNTHETIC"


def adapter_status() -> dict[str, dict[str, Any]]:
    mj_ok, mj_reason = mock_jax_available()
    lp_ok, lp_reason = learning_api_available()
    return {
        "fixture": {"available": True, "mock": True, "reason": "deterministic NumPy fixture"},
        "mock_jax": {"available": mj_ok, "mock": True, "reason": mj_reason},
        "engine1": {"available": False, "mock": False, "reason": ENGINE1_REASON},
        "trained_policy": {"available": lp_ok, "mock": False, "reason": lp_reason},
    }


def create_simulation(
    adapter: str, height: int, width: int, population: int, task: str | None = None
) -> SimulationAdapter:
    if adapter != "mock_jax" and task is not None:
        raise ValueError("task applies only to adapter='mock_jax'")
    if adapter == "fixture":
        return FixtureSimulation(FixtureParams(height=height, width=width, population=population))
    if adapter == "mock_jax" and mock_jax_available()[0]:
        from server.adapters.mock_jax import MockJaxSimulation

        return MockJaxSimulation(task or "food_collection", height, width, population)
    status = adapter_status().get(adapter)
    if status is None:
        raise AdapterUnavailable(f"unknown adapter {adapter!r}")
    raise AdapterUnavailable(status["reason"])


def create_policy(policy: str, observation_format: str) -> PolicyAdapter:
    if policy in ("random", "heuristic") and observation_format == MOCK_FORMAT:
        from server.adapters.mock_jax import MockHeuristicPolicy, MockRandomPolicy

        cls = MockRandomPolicy if policy == "random" else MockHeuristicPolicy
        return cls(f"agents.baselines.{policy}_policy")
    if policy in ("random", "heuristic"):
        if observation_format != FIXTURE_FORMAT:
            raise AdapterUnavailable(
                f"no baseline {policy!r} for observation format {observation_format!r}"
            )
        cls = FixtureRandomPolicy if policy == "random" else FixtureHeuristicPolicy
        return cls(f"fixture-{policy}")
    if policy.startswith("checkpoint:"):
        raise AdapterUnavailable(learning_api_available()[1])
    raise AdapterUnavailable(f"unknown policy {policy!r}")
