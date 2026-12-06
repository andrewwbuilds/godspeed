"""Shared helpers for the server benchmarks: CLI, machine info, result files, in-process server.

Every benchmark here drives the NumPy fixture world (server/adapters/fixture.py). Its data is
SYNTHETIC and every result file says so.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shlex
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA_LABEL = "SYNTHETIC"
DATA_NOTE = ("All numbers come from the server's NumPy fixture world (adapter=fixture), which is "
             "SYNTHETIC orchestration test data, not the GODSEED simulation.")


def parser(name: str, doc: str | None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="world / RNG seed (default 0)")
    p.add_argument("--quick", action="store_true", help="short smoke run (not for reporting)")
    p.add_argument("--out", type=Path, default=HERE / "results" / f"{name}.json",
                   help="result JSON path (default benchmarks/server/results/<name>.json)")
    return p


def _meminfo_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 2)
    except OSError:
        pass
    return None


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {}
    for pkg in ("numpy", "orjson", "msgpack", "fastapi", "uvicorn", "websockets", "httpx",
                "pyarrow", "duckdb", "pydantic", "starlette"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine_info() -> dict[str, Any]:
    return {
        "cpu_count": os.cpu_count(),
        "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu_model": _cpu_model(),
        "mem_total_gb": _meminfo_gb(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_impl": platform.python_implementation(),
        "gpu": None,
        "packages": _versions(),
    }


def pct(values: Sequence[float], q: float) -> float:
    v = sorted(values)
    if len(v) == 1:
        return float(v[0])
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return float(v[lo] + (v[hi] - v[lo]) * (k - lo))


def summarize(values: Iterable[float]) -> dict[str, float | int | None]:
    v = sorted(float(x) for x in values)
    if not v:
        return {"n": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "p95": pct(v, 95), "min": v[0], "max": v[-1]}


def _json_default(v: Any) -> Any:
    import numpy as np

    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v))


def write_result(args: argparse.Namespace, name: str, config: dict[str, Any], raw: Any,
                 summary: Any, started: float, notes: Sequence[str] = ()) -> Path:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "benchmark": name,
        "data_label": DATA_LABEL,
        "mock": True,
        "data_note": DATA_NOTE,
        "measured": True,
        "quick": bool(args.quick),
        "seed": args.seed,
        "command": " ".join(shlex.quote(a) for a in ["python", *sys.argv]),
        "git_sha": git_sha(),
        "started_utc": dt.datetime.fromtimestamp(started, dt.UTC).isoformat(),
        "wall_seconds": round(time.time() - started, 2),
        "machine": machine_info(),
        "config": config,
        "notes": list(notes),
        "summary": summary,
        "raw": raw,
    }
    out.write_text(json.dumps(doc, indent=1, default=_json_default) + "\n")
    print(f"wrote {out}")
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


class ServerThread:
    """A real uvicorn server for create_app(Settings) on 127.0.0.1, run in a background thread."""

    def __init__(self, data_dir: Path | None = None, **settings: Any):
        import uvicorn

        from server.app import create_app
        from server.settings import Settings

        self._tmp = None
        if data_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="godspeed-bench-")
            data_dir = Path(self._tmp.name)
        self.data_dir = Path(data_dir)
        self.app = create_app(Settings(data_dir=self.data_dir, **settings))
        self.port = free_port()
        self.config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port,
                                     log_level="warning", lifespan="on")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, name="uvicorn", daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ws_base(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    @property
    def manager(self):
        return self.app.state.manager

    def describe(self) -> dict[str, Any]:
        return {"server": "uvicorn.Server in a background thread of the benchmark process",
                "ws_impl": self.config.ws, "http_impl": self.config.http,
                "loop": self.config.loop,
                "ws_per_message_deflate": self.config.ws_per_message_deflate,
                "host": "127.0.0.1"}

    def __enter__(self) -> ServerThread:
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            if time.monotonic() > deadline or not self.thread.is_alive():
                raise RuntimeError("uvicorn did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=60)
        if self._tmp is not None:
            self._tmp.cleanup()


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=_json_default)
