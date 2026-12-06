"""Every command cited in docs/learning/reproducibility.md must exist and run.

The doc may land after this test, so it is skipped while absent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "docs" / "learning" / "reproducibility.md"
CHECKER = REPO_ROOT / "benchmarks" / "learning" / "check_reproducibility.py"

# Generous enough for jax imports, short enough to keep the test well under a minute.
COMMAND_TIMEOUT_S = 45.0


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_reproducibility", CHECKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    if not CHECKER.is_file():
        pytest.skip("benchmarks/learning/check_reproducibility.py not present")
    return _load_checker()


def test_reproducibility_doc_commands(
    checker: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    if not DOC.is_file():
        pytest.skip("docs/learning/reproducibility.md not present")

    code = checker.main(["--doc", str(DOC), "--jobs", "4", "--timeout", str(COMMAND_TIMEOUT_S)])
    captured = capsys.readouterr()
    assert code == 0, (
        f"check_reproducibility exited {code} for {DOC.relative_to(REPO_ROOT)}:\n"
        f"{captured.out}{captured.err}"
    )
