"""Lifespan and censoring probe for docs/analytics/exp1_analysis_plan.md (P2, §3 item 2, §6).

Runs `food_collection` (32 slots, 32 initial agents, `max_steps = 64`) for 4 worlds under
`agents.baselines.random_policy`, then prints the death and censor counts, the mean
min(T, tau) lifespan, the mean lifespan over deaths only, and the Kaplan-Meier restricted
mean survival time to tau = 64 against the mean of min(T, 64).

All output is SYNTHETIC mock-env output, not a GODSEED result.

Seeds: `jax.random.key(0)` for `reset_batch`, `jax.random.key(1)` for the action and step stream.
Command (from the repo root):
    uv run -q --with jax --with numpy --with scipy --with pyarrow \
        python docs/analytics/probes/exp1_lifespan_probe.py
"""

import jax
import numpy as np

from agents.baselines import random_policy
from mocks import make_env

env = make_env("food_collection", num_slots=32, initial_agents=32, max_steps=64)
T = 64
st, obs, info = env.reset_batch(jax.random.key(0), num_worlds=4)
key = jax.random.key(1)
ids = np.asarray(info.agent_id)
alive = np.asarray(info.alive)
shape = ids.shape
lifespan = np.where(alive, 1, 0).astype(np.int32)
cens = np.zeros(shape, bool)
event = np.zeros(shape, bool)
for _ in range(T):
    key, k = jax.random.split(key)
    act = random_policy(k, obs)
    st, obs, info = env.step_batch(st, act, jax.random.split(key, 4)[0])
    al = np.asarray(info.alive)
    term = np.asarray(info.terminated)
    tr = np.asarray(info.truncated)
    born = np.asarray(info.born)
    cont = al & ~born
    lifespan = lifespan + cont
    event = event | term
    cens = cens | tr
print("worlds x slots", shape, "ticks", T)
print(
    "deaths(terminated)",
    int(event.sum()),
    "censored_at_horizon",
    int(cens.sum()),
    "alive_end",
    int(np.asarray(info.alive).sum()),
)
print(
    "mean truncated lifespan (min(T,tau) over tracked agents)",
    round(float(lifespan[alive | event | ~alive].mean()), 3),
)
print("mean lifespan among deaths", round(float(lifespan[event].mean()), 3))


def km_rmst(t, c, tau):
    t = np.asarray(t, float)
    c = np.asarray(c, bool)
    order = np.argsort(t)
    t, c = t[order], c[order]
    times, surv = [0.0], [1.0]
    s = 1.0
    n = len(t)
    i = 0
    while i < len(t):
        tt = t[i]
        d = 0
        cnt = 0
        while i < len(t) and t[i] == tt:
            d += int(not c[i])
            cnt += 1
            i += 1
        if d and tt <= tau:
            s *= 1.0 - d / n
            times.append(tt)
            surv.append(s)
        n -= cnt
    times = np.asarray(times)
    surv = np.asarray(surv)
    return float(np.sum(np.diff(times) * surv[:-1]) + max(0.0, tau - times[-1]) * surv[-1])


flat_t = lifespan[alive | event].ravel().astype(float)
flat_c = cens[alive | event].ravel()
print(
    "n_agent_episodes",
    flat_t.size,
    "events",
    int((~flat_c).sum()),
    "censored",
    int(flat_c.sum()),
)
print(
    "km_rmst_tau64",
    round(km_rmst(flat_t, flat_c, 64), 6),
    "truncated_mean",
    round(float(flat_t.mean()), 6),
)
print("mean_over_events_only", round(float(flat_t[~flat_c].mean()), 3))
