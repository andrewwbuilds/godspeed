"""Parameter counts of the actor-critic per configuration (one policy).

    python benchmarks/learning/param_counts.py
"""

from __future__ import annotations

import jax

from agents.config import SMALL, AgentConfig
from agents.network import param_count
from learning.policy import init_single

CONFIGS = {
    **{f"default, GRU {h}": AgentConfig(hidden_size=h) for h in (32, 64, 128, 256)},
    "default, feedforward core 128": AgentConfig(recurrent=False),
    "default, DeepSets entity encoder": AgentConfig(entity_encoder="deepsets"),
    "default, centralized critic": AgentConfig(critic="centralized"),
    "SMALL (GRU 64)": SMALL,
    "SMALL feedforward": SMALL.replace(recurrent=False),
}


def main() -> None:
    print("| config | params |\n|---|---|")
    for name, cfg in CONFIGS.items():
        n = param_count(jax.eval_shape(lambda c=cfg: init_single(c, jax.random.PRNGKey(0))))
        print(f"| {name} | {n:,} |")


if __name__ == "__main__":
    main()
