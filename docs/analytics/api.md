# Analytics API (server integration)

The server (GODS-6) calls one pure function per request:

```python
from emergence.api import analyze

result: dict = analyze(kind, source)
```

| argument | value |
|---|---|
| `kind` | `"analytics"`, `"genealogy"`, `"communications"`, `"communities"` or `"technologies"` |
| `source` | `{"data_dir": str, "world_id": int \| None, "branch_id": str \| None, "tables": {name: glob} \| None, "data_label": "REAL" \| "SYNTHETIC" \| None, "params": {...}?}` |

Suggested routing:

| endpoint | call |
|---|---|
| `GET /worlds/{id}/analytics` | `analyze("analytics", source)` |
| `GET /worlds/{id}/genealogy` | `analyze("genealogy", source)` |
| `GET /worlds/{id}/communications` | `analyze("communications", source)` |
| `GET /worlds/{id}/communities` | `analyze("communities", source)` |
| `GET /worlds/{id}/technologies` | `analyze("technologies", source)` |

`source` addresses the server's event store layout,
`<data_dir>/events/world=<int>/branch=<str>/<table>/part-*.parquet` with tables `events`,
`births`, `interventions`, `snapshots`, columns exactly `contracts/schemas.py` plus `branch_id`,
`experiment_id`, `data_label`, `mock`, `source`, and run metadata in Parquet key-value metadata and
`<data_dir>/branches/<branch_id>.json`. `world_id = None` or `branch_id = None` means all.
`tables` overrides the glob per table (relative globs resolve against `data_dir`). The engine only
reads; it never writes into `data_dir`.

`params` (optional extension) is passed as keyword arguments to the analysis: for every kind
`seed`, `alpha`, `n_perm`; for `analytics` also `weights` (civilization index weights). Unknown
parameters return `status: "error"`, `error.code: "bad_params"`.

## Threading

Calls are synchronous and CPU-bound (Polars/NumPy release the GIL for most of the work). Run them
in a worker thread or process pool (`await asyncio.to_thread(analyze, kind, source)` or a
`ProcessPoolExecutor`), never on the event loop. Measured latency is in
[benchmarks.md](benchmarks.md); results are deterministic for a given store and `seed`, so the
server can cache by `(kind, source, max tick)`.

## Response envelope

Every call returns a strict-JSON dict (no `NaN`; non-finite numbers are `null`) and never raises
for data problems:

```json
{
  "schema": "godspeed.emergence.api/0.1.0",
  "finding_schema": "godspeed.emergence.finding/0.1.0",
  "kind": "communications",
  "status": "ok | unavailable | error",
  "world_id": 3, "branch_id": "main",
  "data_label": "REAL | SYNTHETIC | MOCK | UNLABELED",
  "evidence_legend": {"observed_event": "...", "statistical_pattern": "...",
                      "experimentally_validated": "...", "speculative": "..."},
  "elapsed_s": 0.41,
  "result": { ... kind-specific ... },
  "reason": "only when unavailable",
  "error": {"code": "unknown_kind | bad_source | bad_params | store", "message": "..."}
}
```

- `unavailable`: no event tables for this source, or the events a domain needs are absent (for
  example no `emit` events). The UI shows the panel as unavailable, never as zero.
- `error` with `code: "store"`: e.g. REAL data mixed with SYNTHETIC/MOCK data behind one handle.

`data_label` must be shown next to every number. A `SYNTHETIC` or `MOCK` result is never a
simulation result.

## Kind-specific `result`

All kinds include `findings`: a list of `Finding.to_dict()` records (schema in
[evidence_model.md](evidence_model.md)). The UI should render `claim` with its
`evidence_level`, `outcome`, `data_label`, effect size + CI, `n_units`, and `limitations`, and must
not restate a claim in stronger words.

**`analytics`**

```text
result.pipeline       {data_label, findings[], validation_requests[], stage_seconds{}, skipped{},
                       multiple_comparisons}
result.civilization   {label: "gameplay index, not a scientific definition", data_label,
                       dimensions[10]: {name, definition, status: available|unavailable, value,
                                        ci95, per_world, evidence_level, source, reason},
                       composite: {label, weights, coverage, missing[], value, ci95, note}}
```

`validation_requests` are `InterventionSpec` dicts (kind, control, metric, n_runs_per_arm, seed,
finding_id): the controlled experiments that could promote each detected candidate. Executing them
is the simulation/learning side's job; results come back through
`emergence.interventions.evaluate` / `validate`.

**`communications`**: `symbols` (per-world frequencies and entropy), `conditional`
(p(symbol | context), modal symbol per context), `sender_receiver_graph` (edges with counts),
`response_latency` (vs baseline), `temporal` (bigram MI under the circular-shift **and** the
Exp 2 i.i.d. null, with an `autocorrelation_sensitive` flag), `cue` (speaker entropy ceiling,
listening MI, one-step CIC, CIC given the receiver's own context, undersampling gate),
`cross_population` (JSD and convention agreement between worlds), `findings` (sequential
dependence, symbol-context association, information beyond the receiver's own observation,
candidate signaling protocol).

`cue` is the only place CIC appears, and it is never shown without `speaker_entropy_bits`:
one-step CIC from logged events equals listening MI and is bounded above by speaker entropy, so a
population that always uses one symbol scores ~0 while listening perfectly.
`requires_policy_reevaluation: true` marks the counterfactual CIC over all 17 symbols, which the
learning harness computes on frozen policies.

**`communities`**, **`technologies`**, **`genealogy`**: see the module docstrings of
`emergence/social.py`, `emergence/technology.py` and `emergence/genealogy.py`; the shapes are
listed in [README.md](README.md#modules).

## Event vocabulary

`SimulationEvent.event_type` and payload keys are Engineer 1's to define. Until they are final,
analytics reads the names in `emergence/vocab.py` (`emit`/`receive` with `symbol`, `give` with
`item`/`amount`, `attach`/`detach`/`use`, `action`, `context`, `death`, `policy_assign`, ...).
Mapping a real simulation is a `Vocabulary(...)` config change, not code.

## Python use without the server

```python
from emergence.store import EventStore
from emergence import communication, pipeline

store = EventStore.open("/data", world_id=None, branch_id="main")
finding = communication.detect_candidate_signaling_protocol(store, seed=0)
print(finding.to_json())
result = pipeline.run(store)
```
