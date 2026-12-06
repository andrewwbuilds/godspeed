"""Neural controllers for GODSEED agents.

``agents.network.ActorCritic`` is the modular recurrent actor-critic; ``agents.config`` holds
its configuration. ``agents.baselines`` holds the random and HEURISTIC baselines (Foundation /
mock workstream) and is not part of the learned controller.
"""

from agents.config import AgentConfig
from agents.network import ActorCritic, PolicyOutput, param_count, zeros_memory

__all__ = ["ActorCritic", "AgentConfig", "PolicyOutput", "param_count", "zeros_memory"]
