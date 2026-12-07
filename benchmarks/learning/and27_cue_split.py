"""Is the cue load-bearing? Split each run's episode success by the site the cue marked.

A policy that uses the cue succeeds on episodes cued to either site (1.0 / 1.0). A policy that
ignores the cue and commits to one site succeeds on exactly the episodes whose cue happened to
match it (1.0 / 0.0), which is the 0.5 blind ceiling in expectation. The split therefore separates
memory from a committed habit using only the exported eval parquets: the cued site is recovered by
replaying `env.reset` with the episode's recorded `env_seed`.

    python -m benchmarks.learning.and27_cue_split --arm c_ff_ppo --tag AND27-diag-d2-u240 \
        --preset cue_memory --delay 2
"""

from __future__ import annotations

import argparse
import glob
import json

import jax
import numpy as np
import pyarrow.parquet as pq

from mocks import make_env


def cued_sites(env, seeds, which: str = "first") -> dict[int, int]:
    """The site each episode's cue names. ``second`` is the post-switch site (cue_memory_switch)."""
    out = {}
    for seed in seeds:
        k_reset, _ = jax.random.split(jax.random.PRNGKey(int(seed)))
        state, _, _ = env.reset(k_reset)
        site = state.cue_site if which == "first" else state.cue_site2
        out[int(seed)] = int(site)
    return out


def split_run(path: str, env, distribution: str = "train", which: str = "first") -> dict:
    table = pq.read_table(path).to_pandas()
    episodes = (
        table.groupby(["episode_index", "env_seed"])["food_consumed"].sum().reset_index()
    )
    sites = cued_sites(env, episodes["env_seed"].unique(), which)
    episodes["cue"] = [sites[s] for s in episodes["env_seed"]]
    ate = episodes["food_consumed"] > 0
    levels = sorted(episodes["cue"].unique())
    per_cue = {int(c): float(ate[episodes["cue"] == c].mean()) for c in levels}
    counts = {int(c): int((episodes["cue"] == c).sum()) for c in levels}
    # a policy that commits to one site scores high on the episodes cued to that site and ~0 on
    # every other one; a cue-following policy scores high on all of them
    spread = max(per_cue.values()) - min(per_cue.values())
    committed = spread > 0.6
    return {
        "distribution": distribution,
        "success": float(ate.mean()),
        "success_by_cue": per_cue,
        "episodes_by_cue": counts,
        "committed_to_one_site": committed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="c_ff_ppo")
    ap.add_argument("--tag", required=True, nargs="+", help="run-id tags to score")
    ap.add_argument("--preset", default="cue_memory")
    ap.add_argument("--delay", type=int, default=16)
    ap.add_argument("--distribution", default="train", choices=["train", "held_out"])
    ap.add_argument("--which", default="first", choices=["first", "second"])
    ap.add_argument("--root", default="benchmarks/learning/results/exp1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    env = make_env(args.preset, cue_delay=args.delay)
    result = {"meta": vars(args), "tags": {}}
    for tag in args.tag:
        pattern = (
            f"{args.root}/runs/arm={args.arm}/run_id=*{tag}*"
            f"/eval_episode_{args.distribution}.parquet"
        )
        runs = {}
        for path in sorted(glob.glob(pattern)):
            run_id = path.split("run_id=")[1].split("/")[0]
            seed = run_id.split("-s")[1].split("-")[0]
            runs[seed] = split_run(path, env, args.distribution, args.which)
        if not runs:
            print(f"{tag}: no runs")
            continue
        committed = [r["committed_to_one_site"] for r in runs.values()]
        overall = float(np.mean([r["success"] for r in runs.values()]))
        by_cue = {
            c: float(np.mean([r["success_by_cue"][c] for r in runs.values()]))
            for c in sorted({c for r in runs.values() for c in r["success_by_cue"]})
        }
        split = " ".join(f"cue{c} {v:.3f}" for c, v in by_cue.items())
        print(
            f"{tag:26s} runs={len(runs)} success {overall:.3f} | {split} | "
            f"committed in {sum(committed)}/{len(runs)} runs",
            flush=True,
        )
        result["tags"][tag] = {
            "runs": runs,
            "mean_success": overall,
            "mean_success_by_cue": by_cue,
            "committed_runs": sum(committed),
        }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
