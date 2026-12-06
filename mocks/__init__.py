"""Mock multi-agent gridworld for learning development (NOT a production simulation).

Shared with Engineers 1 and 3. Emits the contract Observation/StepInfo and consumes
AgentAction. No reward functions live here: rewards are learning-side (learning/rewards.py).
"""

from mocks.config import MockEnvConfig
from mocks.gridworld import EnvState, MockGridWorld
from mocks.tasks import TASKS, make_config, make_env

__all__ = ["TASKS", "EnvState", "MockEnvConfig", "MockGridWorld", "make_config", "make_env"]
