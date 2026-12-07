"""Verify that every command in the top-level docs names something that exists in the tree.

The docs a new engineer reads first (README.md, docs/README.md, docs/game/running_locally.md) are
full of commands. A command that names a module, a script or a package script that no longer exists
is worse than no command at all, and nothing else in CI would catch it. This checker extracts the
fenced commands and asserts the target is present:

- ``python -m a.b.c`` / ``uv run python -m a.b.c``  -> module importable from the repo root
- ``python path/to/x.py``                            -> file exists
- ``uvicorn a.b:attr``                               -> module importable and the attribute exists
- ``pnpm run <script>`` / ``pnpm <script>``          -> the script exists in client/package.json
- ``<anything>`` in a shell, curl and throwaway lines are ignored

It does not execute the commands (many start servers or train); existence and importability are the
part that rots silently. Use ``--run`` to additionally ask each Python target for ``--help``, which
catches a script whose argument parser was renamed.

    python -m benchmarks.check_docs_commands
    python -m benchmarks.check_docs_commands --run --jobs 4
    python -m benchmarks.check_docs_commands --docs README.md docs/game/running_locally.md

Exit codes: 0 all good, 1 at least one command missing, 2 no commands found (a broken doc).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = (
    "README.md",
    "docs/README.md",
    "docs/game/running_locally.md",
    "docs/game/server.md",
    "docs/game/integration.md",
    "docs/game/client.md",
    "docs/analytics/README.md",
    "docs/learning/README.md",
)
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_RE = re.compile(r"`([^`]*python[^`]*)`")
_PY = r"(?:uv run (?:--[^\s]+ )*)?(?:[\w./-]*/)?python(?:3(?:\.\d+)?)?"
MODULE_RE = re.compile(rf"(?:^|\s){_PY} -m ([A-Za-z_][\w.]*)")
SCRIPT_RE = re.compile(rf"(?:^|\s){_PY} ((?:\./)?[\w./-]+\.py)\b")
UVICORN_RE = re.compile(r"^\s*uvicorn ([\w.]+):([\w]+)")
PNPM_RE = re.compile(r"(?:^|[&;|]\s*)pnpm (?:run )?([\w:-]+)")


@dataclass
class Check:
    doc: str
    line: int
    text: str
    kind: str
    target: str
    ok: bool = False
    reason: str = ""


def _inline_commands(path: Path) -> list[tuple[int, str]]:
    """Yield (line number, command text) for inline code spans that hold a command."""
    out: list[tuple[int, str]] = []
    inside = False
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FENCE_RE.match(raw):
            inside = not inside
            continue
        if inside:
            continue
        for match in INLINE_RE.finditer(raw):
            out.append((number, match.group(1).strip()))
    return out


def _fenced_commands(path: Path) -> list[tuple[int, str]]:
    """Yield (line number, command text) for each logical command inside fenced blocks."""
    inside = False
    out: list[tuple[int, str]] = []
    buffer: list[str] = []
    start = 0
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FENCE_RE.match(raw):
            inside = not inside
            if not inside:
                buffer = []
            continue
        if not inside:
            continue
        text = raw.strip()
        if buffer:
            buffer.append(text.rstrip("\\").strip())
            if not text.endswith("\\"):
                out.append((start, " ".join(buffer)))
                buffer = []
            continue
        if not text or text.startswith("#"):
            continue
        start = number
        buffer = [text.rstrip("\\").strip()]
        if not text.endswith("\\"):
            out.append((start, buffer[0]))
            buffer = []
    return out


def classify(doc: str, line: int, text: str) -> list[Check]:
    checks: list[Check] = []
    for regex, kind in ((MODULE_RE, "module"), (SCRIPT_RE, "script")):
        for match in regex.finditer(text):
            checks.append(Check(doc, line, text, kind, match.group(1)))
    uvicorn = UVICORN_RE.match(text)
    if uvicorn:
        checks.append(Check(doc, line, text, "asgi", f"{uvicorn.group(1)}:{uvicorn.group(2)}"))
    pnpm = PNPM_RE.match(text)
    if pnpm and pnpm.group(1) not in {"install", "exec", "dlx", "add", "i"}:
        checks.append(Check(doc, line, text, "pnpm", pnpm.group(1)))
    return checks


def _module_importable(name: str) -> bool:
    for candidate in {name}:
        try:
            if importlib.util.find_spec(candidate) is not None:
                return True
        except (ImportError, ValueError):
            return False
    return False


def _asgi_target(spec: str) -> tuple[bool, str]:
    module, _, attr = spec.partition(":")
    if not _module_importable(module):
        return False, f"module not importable: {module}"
    sys.path.insert(0, str(REPO_ROOT))
    try:
        mod = __import__(module, fromlist=["_"])
    except Exception as exc:  # noqa: BLE001 - report, never crash the checker
        return False, f"import failed: {type(exc).__name__}: {exc}"
    if not hasattr(mod, attr):
        return False, f"attribute {attr!r} missing from {module}"
    return True, ""


def _pnpm_script(name: str) -> tuple[bool, str]:
    package = REPO_ROOT / "client" / "package.json"
    if not package.exists():
        return False, "client/package.json absent"
    scripts = json.loads(package.read_text(encoding="utf-8")).get("scripts", {})
    if name in scripts:
        return True, ""
    if name.startswith("test:"):  # pnpm test:x is a documented script alias
        return (True, "") if name in scripts else (False, f"script {name!r} not in package.json")
    return False, f"script {name!r} not in package.json"


def _help_ok(check: Check, timeout: float) -> tuple[bool, str]:
    if check.kind == "module":
        argv = [sys.executable, "-m", check.target, "--help"]
    elif check.kind == "script":
        argv = [sys.executable, check.target, "--help"]
    else:
        return True, ""
    try:
        proc = subprocess.run(
            argv, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return False, f"--help timed out after {timeout:.0f}s"
    if proc.returncode == 0:
        return True, ""
    tail = (proc.stderr or proc.stdout).strip().splitlines()
    return False, f"--help exited {proc.returncode}: {tail[-1] if tail else 'no output'}"


def run_check(check: Check) -> Check:
    if check.kind == "module":
        check.ok = _module_importable(check.target)
        check.reason = "" if check.ok else f"module not importable: {check.target}"
    elif check.kind == "script":
        check.ok = (REPO_ROOT / check.target).exists()
        check.reason = "" if check.ok else f"file absent: {check.target}"
    elif check.kind == "asgi":
        check.ok, check.reason = _asgi_target(check.target)
    elif check.kind == "pnpm":
        check.ok, check.reason = _pnpm_script(check.target)
    return check


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", nargs="*", default=list(DEFAULT_DOCS))
    parser.add_argument("--run", action="store_true", help="also require --help to exit 0")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(REPO_ROOT))
    checks: list[Check] = []
    missing_docs: list[str] = []
    for doc in args.docs:
        path = REPO_ROOT / doc
        if not path.exists():
            missing_docs.append(doc)
            continue
        for line, text in _fenced_commands(path) + _inline_commands(path):
            checks.extend(classify(doc, line, text))

    if missing_docs:
        print(f"ERROR missing doc(s): {', '.join(missing_docs)}", file=sys.stderr)
        return 2
    if not checks:
        print(f"ERROR no commands found in {', '.join(args.docs)}", file=sys.stderr)
        return 2

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        checks = list(pool.map(run_check, checks))
        if args.run:
            runnable = [c for c in checks if c.ok and c.kind in {"module", "script"}]
            for check, (ok, reason) in zip(
                runnable,
                pool.map(lambda c: _help_ok(c, args.timeout), runnable),
                strict=False,
            ):
                check.ok, check.reason = ok, reason

    per_doc: dict[str, int] = {}
    failures: list[Check] = []
    for check in checks:
        per_doc[check.doc] = per_doc.get(check.doc, 0) + 1
        if not check.ok:
            failures.append(check)
        elif args.verbose:
            print(f"OK      {check.kind:7s} {check.target}  ({check.doc}:{check.line})")

    for failure in failures:
        print(f"MISSING {failure.kind:7s} {failure.target}  ({failure.doc}:{failure.line})")
        print(f"        {failure.reason}")
    counts = ", ".join(f"{doc}: {n}" for doc, n in per_doc.items())
    print(f"{len(checks) - len(failures)}/{len(checks)} commands OK ({counts})")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
