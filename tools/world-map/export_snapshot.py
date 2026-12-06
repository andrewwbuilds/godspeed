"""Export the engine's initial First Basin snapshot for the offline map."""

import argparse
import json
import sys
from pathlib import Path

import jax

MAP_DIR = Path(__file__).resolve().parent
REPO = MAP_DIR.parents[1]
sys.path.insert(0, str(REPO))

from simulation import env  # noqa: E402
from simulation.config import load_config  # noqa: E402
from simulation.snapshot import snapshot_to_dict  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MAP_DIR / "dist" / "snapshot.json")
    args = parser.parse_args()
    config = load_config(str(REPO / "configs/worlds/first_basin.yaml"))
    seed = 36
    # Match the reset key used by `python -m simulation.run --seed 36`.
    _, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    state = env.reset(config, reset_key)
    snapshot = snapshot_to_dict(env.get_snapshot(config, state))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"seed": seed, "seaLevel": config.sea_level, "snapshot": snapshot},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
