"""Learning test: recurrent IPPO beats the random baseline on mock food collection.

Measured over 3 independent training seeds (vmapped), each evaluated on fresh worlds; the
random baseline (agents.baselines.random_policy) is measured on the same evaluation keys.
CPU budget: about 1-2 minutes on a 4-vCPU machine.
"""

import jax
import numpy as np
from test_ppo import TINY

from agents.baselines import random_policy
from learning.config import PPOConfig, TrainConfig
from learning.train import evaluate, make_train
from mocks import make_env

SEEDS = 3
TICKS = 128
W = 8


def _random_food_per_slot(env, key):
    @jax.jit
    def run(key):
        s, o, _ = env.reset_batch(key, W)

        def body(c, k):
            s, o = c
            ka, ks = jax.random.split(k)
            s, o, i = env.step_batch(s, random_policy(ka, o), ks)
            return (s, o), i.food_consumed.sum(-1)

        _, food = jax.lax.scan(body, (s, o), jax.random.split(key, TICKS))
        return food.sum(0) / env.cfg.num_slots

    return np.asarray(run(key))


def test_recurrent_ippo_beats_random_on_food_collection():
    env = make_env("food_collection", max_steps=TICKS)
    cfg = TrainConfig(
        agent=TINY,
        ppo=PPOConfig(
            num_worlds=W,
            num_slots=env.cfg.num_slots,
            rollout_len=64,
            seq_len=16,
            num_minibatches=4,
            num_epochs=4,
            lr=1e-3,
        ),
    )
    train = jax.jit(jax.vmap(make_train(cfg, env, 20)))
    states, _, metrics = train(jax.random.split(jax.random.PRNGKey(0), SEEDS))
    assert int(np.asarray(metrics["nan_skips"]).max()) == 0

    learned, rand = [], []
    for s in range(SEEDS):
        st = jax.tree.map(lambda x, s=s: x[s], states)
        key = jax.random.PRNGKey(1000 + s)
        stats = evaluate(st, env, key, TICKS)
        learned.append(float(np.asarray(stats["food"]).sum(0).mean()) / env.cfg.num_slots)
        rand.append(_random_food_per_slot(env, key))
    rand = np.concatenate(rand)
    threshold = rand.mean() + 3 * rand.std(ddof=1)
    print(f"learned food/slot per seed {learned}; random {rand.mean():.2f} ± {rand.std():.2f}")
    assert all(x > threshold for x in learned), (learned, threshold)
    assert np.mean(learned) > 2.0 * rand.mean()
