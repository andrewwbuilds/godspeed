"""Migrate Experiment-1 run ids to the budget-tagged scheme (AND-30).

Old ids: ``<arm>-<task>-s<seed>-g<gamma>[-<tag>]``. New ids append ``-b<agent_step_budget>``
after the gamma field, so a cell's identity includes the budget it was trained with and no
shard can silently replace another's data.

    python -m experiments.exp1_migrate_run_ids --root benchmarks/learning/results/exp1 [--apply]

Renames each partition directory and rewrites the ``run_id`` column of every Parquet file in it
(and the manifest). Without ``--apply`` it prints the plan and changes nothing. ``run_id`` is the
join key, so the tables' numbers are unchanged: only the id string moves. Verify with
``python -m experiments.exp1_tables --root ...`` before and after.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

OLD = re.compile(r"^(?P<head>.+?-s\d+-g[0-9.]+)(?P<tail>(?:-[A-Za-z0-9.]+)?)$")


def new_run_id(run_id: str, budget: int) -> str:
    if re.search(r"-b\d+$", run_id):
        return run_id
    return f"{run_id}-b{budget}"


def plan(root: str) -> list[tuple[str, str, int]]:
    out = []
    for manifest_path in sorted(
        glob.glob(os.path.join(root, "runs", "arm=*", "run_id=*", "run_manifest.parquet"))
    ):
        run_dir = os.path.dirname(manifest_path)
        run_id = os.path.basename(run_dir).split("run_id=", 1)[1]
        budget = int(pq.read_table(manifest_path).to_pylist()[0]["agent_step_budget"])
        out.append((run_dir, new_run_id(run_id, budget), budget))
    return out


def rewrite_ids(run_dir: str, old_id: str, new_id: str) -> int:
    changed = 0
    for path in sorted(glob.glob(os.path.join(run_dir, "*.parquet"))):
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            if row.get("run_id") == old_id:
                row["run_id"] = new_id
                if isinstance(row.get("agent_episode_id"), str):
                    row["agent_episode_id"] = row["agent_episode_id"].replace(old_id, new_id, 1)
        new_table = pa.Table.from_pylist(rows, schema=table.schema)
        new_table = new_table.replace_schema_metadata(table.schema.metadata)
        pq.write_table(new_table, path)
        changed += 1
    return changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="benchmarks/learning/results/exp1")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    moves = plan(args.root)
    renamed = 0
    for run_dir, new_id, budget in moves:
        old_id = os.path.basename(run_dir).split("run_id=", 1)[1]
        target = os.path.join(os.path.dirname(run_dir), f"run_id={new_id}")
        print(f"{old_id} -> {new_id} (budget {budget})")
        if target == run_dir:
            continue
        renamed += 1
        if not args.apply:
            continue
        if os.path.exists(target):
            raise SystemExit(f"refusing to overwrite existing {target}")
        shutil.move(run_dir, target)
        rewrite_ids(target, old_id, new_id)
    print(f"{'applied' if args.apply else 'dry run'}: {renamed} of {len(moves)} runs renamed")


if __name__ == "__main__":
    main()
