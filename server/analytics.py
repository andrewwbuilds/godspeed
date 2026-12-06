"""Delegation to the emergence analytics engine (owned by the analytics thread).

The server calls ``emergence.api.analyze(kind, source) -> dict`` when it exists, in a worker
thread. ``source`` describes the event-store files of one world timeline. Until the analytics
engine provides that function, every analytics endpoint answers ``status="unavailable"``;
the server never computes or fabricates analytics itself.
"""

from __future__ import annotations

import importlib
from typing import Any

KINDS = ("analytics", "genealogy", "communications", "communities", "technologies")


def analyze(kind: str, source: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    try:
        api = importlib.import_module("emergence.api")
    except ModuleNotFoundError:
        return "unavailable", None, "emergence analytics engine not installed on this branch"
    fn = getattr(api, "analyze", None)
    if fn is None:
        return "unavailable", None, "emergence.api has no analyze(kind, source)"
    try:
        result = fn(kind, source)
    except NotImplementedError as exc:
        return "unavailable", None, str(exc) or f"{kind} analysis not implemented"
    except Exception as exc:  # noqa: BLE001
        return "error", None, f"{type(exc).__name__}: {exc}"
    if isinstance(result, dict) and result.get("status") == "unavailable":
        return "unavailable", result, result.get("reason")
    return "ok", result, None
