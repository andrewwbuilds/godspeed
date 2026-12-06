"""Check that every command cited in a reproducibility doc really exists and runs.

The doc lists one command per results table inside fenced code blocks, optionally preceded by a
``#`` comment line naming the table it produces:

    ```bash
    # Table: exp1 ladder, cue_memory, GRU d16
    python -m experiments.exp1_tables --root benchmarks/learning/results/exp1 --task cue_memory
    ```

For each `python -m a.b.c ...` line the checker verifies that the module is importable from the
repository root and that `python -m a.b.c --help` exits 0; for each `python path/to/x.py ...`
line it verifies that the file exists and that `python path/to/x.py --help` exits 0. Anything
that cannot be found or that fails `--help` is reported as MISSING and makes the run exit 1, so
CI fails when the doc cites a command that does not exist.

    python -m benchmarks.learning.check_reproducibility
    python -m benchmarks.learning.check_reproducibility --no-run --verbose
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_RE = re.compile(r"`(python\s[^`]+)`")
MODULE_RE = re.compile(r"^python\s+-m\s+(?P<target>[A-Za-z_][\w.]*)(?P<args>.*)$")
SCRIPT_RE = re.compile(r"^python\s+(?P<target>[\w./~-]+\.py)(?P<args>.*)$")


@dataclass(frozen=True)
class Command:
    """One command line cited by the doc."""

    line: int
    text: str
    table: str
    kind: str
    target: str


@dataclass(frozen=True)
class Result:
    """The outcome of checking one command."""

    command: Command
    ok: bool
    reason: str = ""
    seconds: float = 0.0


def _fenced_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Return the (1-based line number, text) of the lines inside fenced code blocks."""
    inside = False
    kept: list[tuple[int, str]] = []
    for number, raw in enumerate(lines, start=1):
        if FENCE_RE.match(raw):
            inside = not inside
            continue
        if inside:
            kept.append((number, raw))
    return kept


def _make_command(lines: list[tuple[int, str]], table: str) -> Command | None:
    """Join one possibly backslash-continued command and classify its target."""
    text = " ".join(part.strip().rstrip("\\").strip() for _, part in lines).strip()
    if text.startswith("$ "):
        text = text[2:].lstrip()
    module = MODULE_RE.match(text)
    if module is not None:
        return Command(lines[0][0], text, table, "module", module.group("target"))
    script = SCRIPT_RE.match(text)
    if script is not None:
        return Command(lines[0][0], text, table, "script", script.group("target"))
    return None


def _inline_commands(lines: list[str]) -> list[tuple[int, str]]:
    """Return the (1-based line number, command) of inline ``python ...`` code spans."""
    found: list[tuple[int, str]] = []
    for number, raw in enumerate(lines, start=1):
        for match in INLINE_RE.finditer(raw):
            found.append((number, match.group(1).strip()))
    return found


def parse_doc(path: Path) -> list[Command]:
    """Extract the runnable commands from fenced code blocks and inline code spans of ``path``."""
    commands: list[Command] = []
    pending: list[tuple[int, str]] = []
    table = ""

    def flush() -> None:
        nonlocal pending, table
        if pending:
            command = _make_command(pending, table)
            if command is not None:
                commands.append(command)
            pending = []
            table = ""

    for number, raw in _fenced_lines(path.read_text(encoding="utf-8").splitlines()):
        stripped = raw.strip()
        if pending:
            pending.append((number, stripped))
            if not stripped.endswith("\\"):
                flush()
            continue
        if not stripped:
            continue
        if stripped.startswith("#"):
            table = stripped.lstrip("#").strip()
            continue
        if stripped.startswith("python "):
            pending = [(number, stripped)]
            if not stripped.endswith("\\"):
                flush()
    flush()
    seen = {command.text for command in commands}
    for number, text in _inline_commands(path.read_text(encoding="utf-8").splitlines()):
        if text in seen:
            continue
        command = _make_command([(number, text)], "")
        if command is not None:
            commands.append(command)
            seen.add(text)
    return commands


def _ensure_repo_root_on_path() -> None:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _module_importable(target: str) -> bool:
    _ensure_repo_root_on_path()
    try:
        return importlib.util.find_spec(target) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _run_help(argv: list[str], timeout: float) -> tuple[bool, str]:
    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    try:
        proc = subprocess.run(
            argv,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"--help timed out after {timeout:g}s"
    except OSError as exc:
        return False, f"--help could not start: {exc}"
    if proc.returncode == 0:
        return True, ""
    stderr = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
    last = stderr[-1] if stderr else "(empty stderr)"
    return False, f"--help failed with exit code {proc.returncode}: {last}"


def check_command(command: Command, *, run: bool, timeout: float) -> Result:
    """Verify one command: importability/existence, then `--help` when ``run`` is set."""
    started = time.monotonic()
    if command.kind == "module":
        if not _module_importable(command.target):
            return Result(command, False, f"module not importable: {command.target}")
        argv = [sys.executable, "-m", command.target]
    else:
        script = REPO_ROOT / command.target
        if not script.is_file():
            return Result(command, False, f"file absent: {command.target}")
        argv = [sys.executable, str(script)]
    if not run:
        return Result(command, True, "", time.monotonic() - started)
    ok, reason = _run_help([*argv, "--help"], timeout)
    return Result(command, ok, reason, time.monotonic() - started)


def _describe(result: Result) -> str:
    label = f"[{result.command.table}] " if result.command.table else ""
    status = "OK" if result.ok else "MISSING"
    return f"{status:<8}{label}{result.command.text}"


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_reproducibility",
        description="Check that every command cited by a doc exists and runs.",
    )
    parser.add_argument(
        "--doc",
        default="docs/learning/reproducibility.md",
        help="markdown doc with one command per results table (default: %(default)s)",
    )
    parser.add_argument(
        "--no-run",
        action="store_true",
        help="skip the --help subprocess and only check existence/importability",
    )
    parser.add_argument("--verbose", action="store_true", help="print per-command timings")
    parser.add_argument(
        "--jobs", type=int, default=4, help="parallel checks (default: %(default)s)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="per-command --help timeout in seconds (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    doc = Path(args.doc)
    if not doc.is_absolute():
        doc = REPO_ROOT / doc
    if not doc.is_file():
        print(f"ERROR doc not found: {doc}", file=sys.stderr)
        return 2

    commands = parse_doc(doc)
    if not commands:
        print(f"ERROR no 'python ...' commands found in fenced blocks of {doc}", file=sys.stderr)
        return 2

    run = not args.no_run
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(
            pool.map(
                lambda command: check_command(command, run=run, timeout=args.timeout),
                commands,
            )
        )

    for result in results:
        print(_describe(result))
        if not result.ok:
            print(f"        {result.reason}")
        elif args.verbose:
            suffix = "" if run else " (existence only, --no-run)"
            print(f"        L{result.command.line} {result.seconds:.1f}s{suffix}")

    missing = [result for result in results if not result.ok]
    mode = "" if run else " (existence only, --no-run)"
    print(
        f"\n{len(results) - len(missing)}/{len(results)} commands OK in "
        f"{doc.relative_to(REPO_ROOT) if doc.is_relative_to(REPO_ROOT) else doc}{mode}"
    )
    if missing:
        print(f"{len(missing)} missing:")
        for result in missing:
            print(f"  L{result.command.line}: {result.command.text}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
