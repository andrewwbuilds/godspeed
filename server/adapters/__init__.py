"""Simulation and policy adapter registry."""

from __future__ import annotations

from typing import Any

from server.adapters import policy_checkpoint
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


def adapter_status(settings: Any = None) -> dict[str, dict[str, Any]]:
    mj_ok, mj_reason = mock_jax_available()
    lp_ok, lp_reason = policy_checkpoint.available()
    out: dict[str, dict[str, Any]] = {
        "fixture": {"available": True, "mock": True, "reason": "deterministic NumPy fixture"},
        "mock_jax": {"available": mj_ok, "mock": True, "reason": mj_reason},
        "engine1": {"available": False, "mock": False, "reason": ENGINE1_REASON},
        "trained_policy": {"available": lp_ok, "mock": False, "reason": lp_reason},
    }
    if settings is not None:
        out["trained_policy"]["checkpoints"] = policy_checkpoint.registry_summary(settings)
    return out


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


def create_policy(policy: str, observation_format: str, settings: Any = None) -> PolicyAdapter:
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
    if policy.startswith(policy_checkpoint.PREFIX):
        if settings is None:
            raise AdapterUnavailable("trained policies need the server settings")
        try:
            return policy_checkpoint.PolicyCheckpoint(
                policy[len(policy_checkpoint.PREFIX):], observation_format, settings
            )
        except policy_checkpoint.CheckpointError as exc:
            raise AdapterUnavailable(str(exc)) from exc
        except ImportError as exc:
            raise AdapterUnavailable(f"learning/ is not importable ({exc})") from exc
    raise AdapterUnavailable(f"unknown policy {policy!r}")
