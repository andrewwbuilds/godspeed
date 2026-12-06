"""Recurrent Independent PPO and the learning engine API.

Entry point for orchestration is :mod:`learning.api`. Module map:

* ``learning.api``: initialize_policy, act, update, save/restore_training_state, freeze,
  OnlineLearner, train_offline, comm_ablation, policy assignment, memory reset, inherit call site
* ``learning.rollout``: jitted recurrent rollout over [W worlds, A slots]
* ``learning.gae``: GAE with death / truncation / slot-reuse semantics
* ``learning.ppo``: recurrent PPO update (sequences, clipping, NaN guards, monitoring)
* ``learning.policy``: shared / family / independent parameter-sharing modes
* ``learning.rewards``: reward variants computed from the simulation's primitives
* ``learning.checkpoint``: Orbax checkpoints of the full training state
* ``learning.config``: TrainConfig / PPOConfig / RewardConfig
* ``learning.train``: end-to-end training loop and evaluation
* ``learning.comm``: communication-channel ablations
"""

__all__ = [
    "api",
    "checkpoint",
    "comm",
    "config",
    "gae",
    "policy",
    "ppo",
    "rewards",
    "rollout",
    "train",
    "types",
]
