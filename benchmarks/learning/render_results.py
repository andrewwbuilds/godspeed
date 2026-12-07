"""Render benchmarks/learning/results_cpu.json into a markdown table.

python benchmarks/learning/render_results.py benchmarks/learning/results_cpu.json
"""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Render a bench_engine results JSON into markdown.")
    ap.add_argument(
        "path",
        nargs="?",
        default="benchmarks/learning/results_cpu.json",
        help="bench results written by bench_engine.py (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    with open(args.path) as fh:
        d = json.load(fh)
    m = d["meta"]
    print(
        f"Measured on {m['cpu_count']} vCPU (`{m['machine']}`), JAX {m['jax']} "
        f"backend `{m['backend']}`; GPU numbers are **not measured** (no GPU on the dev "
        f"machine). Command: `{m['command']}`\n"
    )
    print(
        "| A slots | GRU | params | inference agent-steps/s | rollout "
        "agent-transitions/s | PPO update s | train-step s | train "
        "agent-transitions/s | compile (act / rollout / update) s | peak RSS MB |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in d["rows"]:
        print(
            f"| {r['slots']} | {r['hidden']} | {r['params']:,} | "
            f"{r['inference_agent_steps_per_s']:,.0f} | "
            f"{r['rollout_agent_transitions_per_s']:,.0f} | {r['update_s']:.1f} | "
            f"{r['train_step_s']:.1f} | {r['train_agent_transitions_per_s']:,.0f} | "
            f"{r['compile_act_s']:.1f} / {r['compile_rollout_s']:.1f} / "
            f"{r['compile_update_s']:.1f} | {r['peak_rss_mb']:,.0f} |"
        )
    print(
        "\nW = 16 worlds, rollout length 64 ticks, 4 epochs x 4 minibatches, "
        "`mocks.food_collection`. Each row is a fresh process (compile times and peak RSS "
        "are per process)."
    )


if __name__ == "__main__":
    main()
