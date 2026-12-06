"""Server-facing entry point (GODS-6 calls this; see docs/analytics/api.md).

    analyze(kind, source) -> dict

``kind``: ``analytics | genealogy | communications | communities | technologies``.
``source``: ``{data_dir, world_id, branch_id, tables, data_label}`` (+ optional ``params``).
The return value is always a JSON-serializable dict with a ``status`` of ``ok``,
``unavailable`` (the data needed are absent) or ``error`` (bad request); it never raises for
data problems. Calls are CPU-bound and can take seconds on large stores: run them in a worker
thread/process, never on the async event loop.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Mapping
from typing import Any

from emergence.evidence import SCHEMA as FINDING_SCHEMA
from emergence.evidence import EvidenceLevel
from emergence.store import EventStore, StoreError

API_SCHEMA = "godspeed.emergence.api/0.1.0"
KINDS = ("analytics", "genealogy", "communications", "communities", "technologies")
EVIDENCE_LEGEND = {
    EvidenceLevel.OBSERVED_EVENT.value: "directly logged physical event",
    EvidenceLevel.STATISTICAL_PATTERN.value: "pattern that beat a stated null model; not causal",
    EvidenceLevel.EXPERIMENTALLY_VALIDATED.value: "pattern confirmed by a controlled intervention",
    EvidenceLevel.SPECULATIVE.value: "interpretation without evidence; never shown as a result",
}
_SUMMARY_MODULE = {
    "communications": "emergence.communication",
    "communities": "emergence.social",
    "technologies": "emergence.technology",
    "genealogy": "emergence.genealogy",
}


def _clean(x: Any) -> Any:
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and callable(x.item):
        return _clean(x.item())
    return x


def _envelope(kind: str, source: Mapping[str, Any], status: str, **body: Any) -> dict[str, Any]:
    out = {
        "schema": API_SCHEMA,
        "finding_schema": FINDING_SCHEMA,
        "kind": kind,
        "status": status,
        "world_id": source.get("world_id") if isinstance(source, Mapping) else None,
        "branch_id": source.get("branch_id") if isinstance(source, Mapping) else None,
        "evidence_legend": EVIDENCE_LEGEND,
        **body,
    }
    out = _clean(out)
    json.dumps(out, allow_nan=False)
    return out


def analyze(kind: str, source: Mapping[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    if kind not in KINDS:
        return _envelope(
            kind,
            source or {},
            "error",
            error={"code": "unknown_kind", "message": f"kind must be one of {KINDS}"},
        )
    if not isinstance(source, Mapping) or "data_dir" not in source:
        return _envelope(
            kind, {}, "error", error={"code": "bad_source", "message": "source needs data_dir"}
        )
    params = dict(source.get("params") or {})
    try:
        store = EventStore.from_source(source)
        if not store.has("events") and not store.has("births"):
            return _envelope(kind, source, "unavailable", reason="no event tables found for source")
        label = store.data_label().value
        if kind == "analytics":
            from emergence import civilization, pipeline

            res = pipeline.run(
                store, **{k: params[k] for k in ("alpha", "n_perm", "seed") if k in params}
            )
            dash = civilization.dashboard(store, res.findings, weights=params.get("weights"))
            body = {"result": {"pipeline": res.to_dict(), "civilization": dash}}
        else:
            mod = importlib.import_module(_SUMMARY_MODULE[kind])
            fn = getattr(mod, "summary", None)
            if fn is None:
                return _envelope(
                    kind, source, "unavailable", reason=f"{mod.__name__}.summary missing"
                )
            result = fn(store, **params)
            if isinstance(result, Mapping) and result.get("status") == "unavailable":
                return _envelope(
                    kind, source, "unavailable", data_label=label, reason=result.get("reason")
                )
            body = {"result": result}
    except ModuleNotFoundError as e:
        return _envelope(kind, source, "unavailable", reason=f"analysis module missing: {e.name}")
    except StoreError as e:
        return _envelope(kind, source, "error", error={"code": "store", "message": str(e)})
    except TypeError as e:
        return _envelope(kind, source, "error", error={"code": "bad_params", "message": str(e)})
    except Exception as e:  # noqa: BLE001 - the endpoint must answer, never raise
        code = getattr(e, "__class__", type(e)).__name__
        if code == "AnalysisTooLarge":
            return _envelope(kind, source, "unavailable", reason=str(e))
        return _envelope(
            kind, source, "error", error={"code": "analysis_failed", "message": f"{code}: {e}"}
        )
    return _envelope(
        kind, source, "ok", data_label=label, elapsed_s=time.perf_counter() - t0, **body
    )
