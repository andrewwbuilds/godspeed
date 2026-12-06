"""Branch metadata tree and checkpoint manifests (orchestration only).

A checkpoint is a directory written by its owners: ``simulation/`` by the simulation adapter,
``policy/`` by the policy/learning adapter, ``orchestrator.json`` by the server (pending
interventions, telemetry and run configuration). ``manifest.json`` lists every file with its
sha256, the tick, RNG descriptors, versions and the history reference into the event store.
A render snapshot is never a checkpoint.

A branch is one timeline: the root branch of a world starts at initialization; a restore in
place or a fork starts a new branch whose parent is the checkpoint it was restored from.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from server.adapters.base import hash_files
from server.errors import conflict, not_found, unprocessable


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    tmp.replace(path)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class Registry:
    def __init__(self, data_dir: Path):
        self.branch_dir = data_dir / "branches"
        self.ckpt_dir = data_dir / "checkpoints"
        self.tomb_dir = self.branch_dir / "deleted"
        for d in (self.branch_dir, self.ckpt_dir, self.tomb_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.branches: dict[str, dict[str, Any]] = {}
        self.checkpoints: dict[str, dict[str, Any]] = {}
        for p in self.branch_dir.glob("*.json"):
            rec = json.loads(p.read_text())
            self.branches[rec["branch_id"]] = rec
        for p in self.ckpt_dir.glob("*/manifest.json"):
            m = json.loads(p.read_text())
            self.checkpoints[m["checkpoint_id"]] = m
        for p in self.ckpt_dir.glob("*.tmp"):
            shutil.rmtree(p, ignore_errors=True)

    # branches

    def new_branch(self, **fields: Any) -> dict[str, Any]:
        rec = {
            "branch_id": new_id("br"), "created_at": time.time(), "checkpoints": [],
            "interventions": [], "parent_deleted": False, **fields,
        }
        with self.lock:
            self.branches[rec["branch_id"]] = rec
            self._save(rec)
        return dict(rec)

    def _save(self, rec: dict[str, Any]) -> None:
        _write_json(self.branch_dir / f"{rec['branch_id']}.json", rec)

    def branch(self, branch_id: str) -> dict[str, Any]:
        with self.lock:
            rec = self.branches.get(branch_id)
            if rec is None:
                raise not_found("branch", branch_id)
            return dict(rec)

    def children(self, branch_id: str) -> list[str]:
        with self.lock:
            return sorted(b for b, r in self.branches.items()
                          if r.get("parent_branch_id") == branch_id)

    def record_intervention(self, branch_id: str, rec: dict[str, Any]) -> None:
        with self.lock:
            b = self.branches.get(branch_id)
            if b is not None:
                b["interventions"].append(rec)
                self._save(b)

    def ancestry(self, branch_id: str) -> list[tuple[int, str, int | None]]:
        """Segments (world_id, branch_id, max_tick) from this branch back to the root."""
        out: list[tuple[int, str, int | None]] = []
        with self.lock:
            cur, bound = self.branches.get(branch_id), None
            seen = set()
            while cur is not None and cur["branch_id"] not in seen:
                seen.add(cur["branch_id"])
                out.append((cur["world_id"], cur["branch_id"], bound))
                bound = cur.get("fork_tick")
                parent = cur.get("parent_branch_id")
                cur = self.branches.get(parent) if parent else None
        return out

    def delete_branch(self, branch_id: str, force: bool, live: set[str],
                      events_root: Path) -> list[str]:
        with self.lock:
            rec = self.branch(branch_id)
            if branch_id in live:
                raise conflict("branch_live", f"branch {branch_id} is the live timeline of world "
                               f"{rec['world_id']}; delete or restore that world first")
            kids = self.children(branch_id)
            if kids and not force:
                raise conflict("branch_has_children",
                               f"branch {branch_id} has {len(kids)} child branch(es); pass "
                               "force=true to delete it anyway (children are kept and marked "
                               "parent_deleted)", {"children": kids})
            for k in kids:
                self.branches[k]["parent_deleted"] = True
                self._save(self.branches[k])
            for ck in rec["checkpoints"]:
                self.checkpoints.pop(ck, None)
                shutil.rmtree(self.ckpt_dir / ck, ignore_errors=True)
            shutil.rmtree(events_root / f"world={rec['world_id']}" / f"branch={branch_id}",
                          ignore_errors=True)
            rec["deleted_at"] = time.time()
            _write_json(self.tomb_dir / f"{branch_id}.json", rec)
            (self.branch_dir / f"{branch_id}.json").unlink(missing_ok=True)
            del self.branches[branch_id]
            return kids

    # checkpoints

    def checkpoint_tmp_dir(self, checkpoint_id: str) -> Path:
        d = self.ckpt_dir / f"{checkpoint_id}.tmp"
        d.mkdir(parents=True)
        return d

    def commit_checkpoint(self, tmp: Path, manifest: dict[str, Any]) -> dict[str, Any]:
        ck = manifest["checkpoint_id"]
        manifest["files"] = hash_files(tmp)
        manifest["size_bytes"] = sum(p.stat().st_size for p in tmp.rglob("*") if p.is_file())
        _write_json(tmp / "manifest.json", manifest)
        final = self.ckpt_dir / ck
        tmp.replace(final)
        with self.lock:
            self.checkpoints[ck] = manifest
            b = self.branches.get(manifest["branch_id"])
            if b is not None:
                b["checkpoints"].append(ck)
                self._save(b)
        return manifest

    def checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        with self.lock:
            m = self.checkpoints.get(checkpoint_id)
            if m is None:
                raise not_found("checkpoint", checkpoint_id)
            return m

    def checkpoint_path(self, checkpoint_id: str) -> Path:
        return self.ckpt_dir / checkpoint_id

    def verify(self, checkpoint_id: str) -> dict[str, Any]:
        m = self.checkpoint(checkpoint_id)
        d = self.checkpoint_path(checkpoint_id)
        actual = {k: v for k, v in hash_files(d).items() if k != "manifest.json"}
        if actual != m["files"]:
            missing = sorted(set(m["files"]) - set(actual))
            changed = sorted(k for k in m["files"] if k in actual and actual[k] != m["files"][k])
            raise unprocessable("checkpoint_corrupt", f"checkpoint {checkpoint_id} failed "
                                "integrity verification", {"missing": missing, "changed": changed})
        return m

    def world_checkpoints(self, world_id: int) -> list[dict[str, Any]]:
        with self.lock:
            return sorted((m for m in self.checkpoints.values() if m["world_id"] == world_id),
                          key=lambda m: m["created_at"])
