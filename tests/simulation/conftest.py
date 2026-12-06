"""Make the repository root importable when running ``pytest tests/simulation``
without an installed package (the root pyproject is owned by another workstream)."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("JAX_PLATFORMS", "cpu")
