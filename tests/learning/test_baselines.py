import numpy as np

from agents.baselines.evaluate import rollout_metrics, summarize
from mocks import make_env


def test_heuristic_beats_random_on_food_collection():
    env = make_env("food_collection")
    r = rollout_metrics(env, "random", num_worlds=8, steps=128, seed=0)
    h = rollout_metrics(env, "heuristic", num_worlds=8, steps=128, seed=0)
    rs, hs = summarize(r["food_per_agent"]), summarize(h["food_per_agent"])
    print(f"food_per_agent random={rs} heuristic={hs}")
    assert hs["mean"] > 4 * rs["mean"]
    assert np.min(h["food_per_agent"]) > np.max(r["food_per_agent"])
    assert np.mean(h["mean_alive_frac"]) > np.mean(r["mean_alive_frac"])
