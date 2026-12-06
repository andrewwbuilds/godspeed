"""Policy adapter boundary for Engineer 2's learning API (frozen inference by default).

Engineer 2 owns neural parameters, recurrent memory, optimizer state and genetics. The server
only needs: load a checkpointed policy by reference, ``act`` on a batch of
``contracts.Observation`` (with recurrent carry kept inside the adapter and reset where
``StepInfo.born``), optionally continue learning, and serialize/restore its own state into a
checkpoint sub-directory. Until that API is available on eng3/game, requesting a trained policy
(``policy="checkpoint:<ref>"``) fails with ``adapter_unavailable``.
"""

from __future__ import annotations

import importlib


def learning_api_available() -> tuple[bool, str]:
    try:
        api = importlib.import_module("learning.api")
    except Exception as exc:  # noqa: BLE001
        return False, f"learning.api is not importable ({type(exc).__name__})"
    for name in ("load_policy",):
        if not hasattr(api, name):
            return False, f"learning.api has no {name}()"
    return False, "learning.api found but the server adapter is not wired yet"
