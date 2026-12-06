"""Reference baselines. These are NOT learned agents.

- ``random_policy``: uniform-random over valid actions (masked). Lower reference.
- ``heuristic_policy``: HEURISTIC BASELINE with privileged information (reads the true mock-env
  food map, including food hidden from the agent). Upper reference for food collection only.
  It hardcodes a foraging strategy and must never be used as, or mixed into, a learned policy.
"""

from agents.baselines.heuristic import heuristic_policy
from agents.baselines.random_policy import masked_uniform, random_policy

__all__ = ["heuristic_policy", "masked_uniform", "random_policy"]
