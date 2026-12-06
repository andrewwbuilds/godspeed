"""Validation runs for the evolution-only optimisers.

    python -m learning.evolution.validate toy --seeds 0 1 2 3 4
    python -m learning.evolution.validate mock_food --seeds 0 1 2

mock_food: see learning/evolution/mock_food.py.

toy: evolve a small MLP (the same pytree shape a policy would have) to
regress y = sin(3x) on x in [-1, 1]; fitness = -MSE. Baseline: random search
over fresh random initialisations with the same number of fitness evaluations.
Prints one JSON line per (method, seed) and a summary; numbers in docs come
from this command.
"""

from __future__ import annotations

import argparse
import json
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from learning.evolution.optimizers import OpenES, TruncationGA, evolve


class ToyMLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.tanh(nn.Dense(32)(x))
        x = nn.tanh(nn.Dense(32)(x))
        return nn.Dense(1)(x)


def toy_task():
    model = ToyMLP()
    xs = jnp.linspace(-1.0, 1.0, 64)[:, None]
    ys = jnp.sin(3.0 * xs)

    def init_fn(rng):
        return model.init(rng, xs[:1])

    def fitness_fn(batched_params, rng):
        pred = jax.vmap(lambda p: model.apply(p, xs))(batched_params)
        return -jnp.mean((pred - ys[None]) ** 2, axis=(1, 2))

    return init_fn, fitness_fn


def random_search(init_fn, fitness_fn, rng, num_generations, pop_size):
    def step(best, key):
        k_init, k_eval = jax.random.split(key)
        params = jax.vmap(init_fn)(jax.random.split(k_init, pop_size))
        fit = fitness_fn(params, k_eval)
        return jnp.maximum(best, fit.max()), fit.max()

    best, hist = jax.jit(
        lambda k: jax.lax.scan(step, jnp.asarray(-jnp.inf), jax.random.split(k, num_generations))
    )(rng)
    return best, hist


def run_toy(seeds, generations, pop_size):
    init_fn, fitness_fn = toy_task()
    rows = []
    for seed in seeds:
        k_init, k_run = jax.random.split(jax.random.PRNGKey(seed))
        params0 = init_fn(k_init)
        initial = float(fitness_fn(jax.tree_util.tree_map(lambda x: x[None], params0), k_run)[0])
        strategies = {
            "openes": OpenES(params0, pop_size=pop_size, sigma=0.05, learning_rate=0.03),
            "truncation_ga": TruncationGA(
                params0, pop_size=pop_size, num_elites=max(2, pop_size // 8), sigma=0.03
            ),
        }
        for name, strat in strategies.items():
            t0 = time.time()
            state, hist = evolve(strat, fitness_fn, params0, k_run, generations)
            final_params = strat.params(state)
            final = float(
                fitness_fn(jax.tree_util.tree_map(lambda x: x[None], final_params), k_run)[0]
            )
            jax.block_until_ready(final)
            rows.append(
                dict(
                    task="toy_sin_regression",
                    method=name,
                    seed=seed,
                    generations=generations,
                    pop_size=pop_size,
                    evaluations=generations * pop_size,
                    initial_mse=-initial,
                    final_mse=-final,
                    best_seen_mse=-float(state.best_fitness),
                    wall_s=round(time.time() - t0, 2),
                )
            )
        t0 = time.time()
        best, _ = random_search(init_fn, fitness_fn, k_run, generations, pop_size)
        rows.append(
            dict(
                task="toy_sin_regression",
                method="random_search",
                seed=seed,
                generations=generations,
                pop_size=pop_size,
                evaluations=generations * pop_size,
                initial_mse=-initial,
                final_mse=-float(best),
                best_seen_mse=-float(best),
                wall_s=round(time.time() - t0, 2),
            )
        )
    return rows


def summarise(rows, key="final_mse"):
    out = {}
    for m in sorted({r["method"] for r in rows}):
        v = np.array([r[key] for r in rows if r["method"] == m])
        out[m] = dict(
            n=len(v),
            mean=float(v.mean()),
            std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            min=float(v.min()),
            max=float(v.max()),
        )
    return out


def mock_food_markdown(rows, command):
    methods = ["random_baseline", "untrained_init", "openes", "truncation_ga"]
    labels = {
        "random_baseline": "random policy (masked uniform, BASELINE)",
        "untrained_init": "ForagerMLP at random init (no evolution)",
        "openes": "ForagerMLP evolved with OpenES",
        "truncation_ga": "ForagerMLP evolved with TruncationGA",
    }
    lines = [
        f"Measured with `{command}`.",
        "",
        "Task food_collection (mocks M1); metric food units eaten per slot over 256 ticks on fresh",
        "evaluation worlds (seed 1000 + run seed). A run (seed) is the experimental unit; within a",
        "run, the per-run value is the mean over evaluation worlds.",
        "",
        "| policy | per-run food/slot | mean ± sd over runs | n runs |",
        "|---|---|---|---|",
    ]
    for m in methods:
        vals = [r["food_per_slot"]["mean"] for r in rows if r["method"] == m]
        if not vals:
            continue
        v = np.asarray(vals)
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        per = ", ".join(f"{x:.2f}" for x in v)
        lines.append(f"| {labels[m]} | {per} | {v.mean():.2f} ± {sd:.2f} | {len(v)} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["toy", "mock_food"])
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--generations", type=int, default=None)
    p.add_argument("--pop-size", type=int, default=64)
    p.add_argument("--train-worlds", type=int, default=2)
    p.add_argument("--train-steps", type=int, default=256)
    p.add_argument("--es-sigma", type=float, default=0.02)
    p.add_argument("--es-lr", type=float, default=0.01)
    p.add_argument("--ga-sigma", type=float, default=0.02)
    p.add_argument("--methods", nargs="+", default=["openes", "truncation_ga"])
    p.add_argument("--out", default=None, help="JSON path (mock_food also writes a .md next to it)")
    a = p.parse_args(argv)
    if a.task == "toy":
        seeds = a.seeds or [0, 1, 2, 3, 4]
        rows = run_toy(seeds, a.generations or 300, a.pop_size)
        for r in rows:
            print(json.dumps(r))
        summary = summarise(rows)
        print(json.dumps({"summary": summary, "metric": "final_mse (lower is better)"}, indent=2))
        if a.out:
            with open(a.out, "w") as fh:
                json.dump({"args": vars(a), "rows": rows, "summary": summary}, fh, indent=2)
        return

    from learning.evolution.mock_food import run_mock_food

    seeds = a.seeds or [0, 1, 2]
    generations = a.generations or 200
    command = (
        f"python -m learning.evolution.validate mock_food --seeds {' '.join(map(str, seeds))} "
        f"--generations {generations} --pop-size {a.pop_size} --train-worlds {a.train_worlds} "
        f"--train-steps {a.train_steps} --es-sigma {a.es_sigma} --es-lr {a.es_lr} "
        f"--ga-sigma {a.ga_sigma} --methods {' '.join(a.methods)}"
    )
    rows = run_mock_food(
        seeds,
        generations=generations,
        pop_size=a.pop_size,
        train_worlds=a.train_worlds,
        train_steps=a.train_steps,
        es_sigma=a.es_sigma,
        es_lr=a.es_lr,
        ga_sigma=a.ga_sigma,
        methods=tuple(a.methods),
    )
    for r in rows:
        print(json.dumps(r), flush=True)
    md = mock_food_markdown(rows, command)
    print(md)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(
                {
                    "command": command,
                    "data_label": "MEASURED on mocks/ gridworld, not on the production simulation",
                    "rows": rows,
                },
                fh,
                indent=2,
            )
        with open(a.out.rsplit(".", 1)[0] + ".md", "w") as fh:
            fh.write(md)


if __name__ == "__main__":
    main()
