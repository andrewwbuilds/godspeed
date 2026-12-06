"""The analytics engine is read-only with respect to agents: it must not import policy,
learning, experiment or simulation code, so nothing it computes can reach rewards or policies."""

import ast
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
FORBIDDEN = ("agents", "learning", "experiments", "simulation")


def _imports(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text())
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module)
    return mods


def test_emergence_imports_nothing_from_learning_or_agents():
    files = sorted((ROOT / "emergence").rglob("*.py"))
    assert files
    for f in files:
        for m in _imports(f):
            top = m.split(".")[0]
            assert top not in FORBIDDEN, f"{f.relative_to(ROOT)} imports {m}"
            assert top != "mocks", f"{f.relative_to(ROOT)} imports test fixtures ({m})"


def test_fixtures_import_nothing_from_learning_or_agents():
    for f in sorted((ROOT / "mocks" / "analytics_fixtures").rglob("*.py")):
        for m in _imports(f):
            assert m.split(".")[0] not in FORBIDDEN, f"{f.relative_to(ROOT)} imports {m}"


def test_importing_emergence_does_not_load_agent_code():
    code = (
        "import sys, emergence, emergence.api;"
        f"bad=[m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r}];"
        "print(bad); sys.exit(1 if bad else 0)"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_emergence_never_writes_parquet():
    for f in sorted((ROOT / "emergence").rglob("*.py")):
        src = f.read_text()
        for needle in ("write_table(", "write_parquet(", "sink_parquet(", ".to_parquet("):
            assert needle not in src, f"{f.relative_to(ROOT)} writes data via {needle}"
