import { useMemo, useState } from 'react';
import { ApiError, createApi, describeApiError } from '../api/api';
import {
  branchLabel,
  buildIntervention,
  describeIntervention,
  draftFor,
  type InterventionDraft,
} from '../api/control';
import type { InterventionRecord, InterventionSpecOut } from '../api/generated/types';
import { useWorldControl } from '../api/useWorldControl';
import { useUi } from '../state/store';

function statusTag(r: InterventionRecord): string {
  if (r.status === 'applied') return 'applied';
  if (r.status === 'failed') return 'failed';
  return 'pending';
}

function RegionFields({
  draft,
  bounds,
  onChange,
  spec,
}: {
  draft: InterventionDraft;
  bounds: { height: number; width: number };
  onChange: (patch: Partial<InterventionDraft>) => void;
  spec: InterventionSpecOut;
}) {
  const selection = useUi((s) => s.selection);
  const pickRegion = (): void => {
    if (selection?.kind !== 'region') return;
    const r0 = Math.max(0, Math.floor(Math.min(selection.r0, selection.r1)));
    const c0 = Math.max(0, Math.floor(Math.min(selection.c0, selection.c1)));
    const r1 = Math.min(bounds.height, Math.max(r0 + 1, Math.ceil(Math.max(selection.r0, selection.r1))));
    const c1 = Math.min(bounds.width, Math.max(c0 + 1, Math.ceil(Math.max(selection.c0, selection.c1))));
    onChange({ region: { r0: String(r0), c0: String(c0), r1: String(r1), c1: String(c1) }, wholeWorld: false });
  };
  if (spec.region === 'none') return <p className="fineprint">This intervention applies to the whole world.</p>;
  return (
    <div className="region-editor">
      <div className="form-grid">
        {(['r0', 'c0', 'r1', 'c1'] as const).map((k) => (
          <label className="form-row" key={k}>
            <span className="label">{{ r0: 'row0', c0: 'col0', r1: 'row1', c1: 'col1' }[k]}</span>
            <input
              type="number"
              data-testid={`region-${k}`}
              min={0}
              max={k === 'r0' || k === 'r1' ? bounds.height : bounds.width}
              value={draft.region[k]}
              disabled={draft.wholeWorld}
              onChange={(e) => onChange({ region: { ...draft.region, [k]: e.target.value } })}
            />
          </label>
        ))}
      </div>
      <div className="filter-row">
        {spec.region === 'optional' && (
          <label className="check">
            <input
              type="checkbox"
              data-testid="region-whole-world"
              checked={draft.wholeWorld}
              onChange={(e) => onChange({ wholeWorld: e.target.checked })}
            />
            whole world
          </label>
        )}
        <button
          type="button"
          className="btn btn-small"
          data-testid="region-from-selection"
          disabled={selection?.kind !== 'region'}
          title={selection?.kind === 'region' ? 'Use the region selected in the world view (shift-drag)' : 'Shift-drag a rectangle in the world view first'}
          onClick={pickRegion}
        >
          use selected region
        </button>
        <span className="fineprint">
          half-open (row0, col0, row1, col1) · world {bounds.height}×{bounds.width}
        </span>
      </div>
    </div>
  );
}

export function InterventionPanel() {
  const open = useUi((s) => s.interventionsOpen);
  const set = useUi((s) => s.set);
  const world = useUi((s) => s.world);
  const tick = useUi((s) => s.tick);
  const branchId = useUi((s) => s.world?.branchId ?? null);
  const { data, refresh } = useWorldControl(world?.id ?? null, { enabled: open, pollMs: 2000, branchId });
  const specs = data.capabilities?.interventions ?? [];
  const [chosen, setChosen] = useState('');
  const spec = useMemo(
    () => specs.find((s) => s.intervention_type === chosen) ?? specs[0] ?? null,
    [specs, chosen],
  );
  const [draft, setDraft] = useState<InterventionDraft | null>(null);
  const [scheduledMode, setScheduledMode] = useState<'next' | 'at'>('next');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const activeDraft = useMemo(() => {
    if (!spec) return null;
    if (draft && draft.interventionType === spec.intervention_type) return draft;
    return draftFor(spec, data.bounds);
  }, [spec, draft, data.bounds.height, data.bounds.width]);

  const patch = (p: Partial<InterventionDraft>): void => {
    if (activeDraft) setDraft({ ...activeDraft, ...p });
  };

  if (!open) return null;

  const built = spec && activeDraft ? buildIntervention(spec, activeDraft, data.bounds) : null;
  const records = [...data.interventions].sort((a, b) => b.submitted_at - a.submitted_at);
  const pending = records.filter((r) => r.status === 'pending');
  const history = records.filter((r) => r.status !== 'pending');

  const submit = async (): Promise<void> => {
    if (!world || !spec || !activeDraft) return;
    const effective: InterventionDraft =
      scheduledMode === 'at' && activeDraft.scheduledTick.trim() === ''
        ? { ...activeDraft, scheduledTick: String(tick + 10) }
        : activeDraft;
    const request = buildIntervention(spec, effective, data.bounds);
    if (!request.ok) {
      setError(request.error);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await createApi().intervene(world.id, {
        ...request.request,
        scheduled_tick: scheduledMode === 'at' ? request.request.scheduled_tick : null,
      });
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? describeApiError(e) : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <aside className="panel intervention-panel" aria-label="Interventions" data-testid="intervention-panel">
      <div className="panel-head">
        <span className="panel-title">Interventions</span>
        <span className="panel-sub">
          {data.capabilities ? `${data.capabilities.adapter}${data.capabilities.mock ? ' · MOCK' : ''}` : 'reading capabilities…'}
        </span>
        <button type="button" className="btn btn-small" data-testid="close-interventions" onClick={() => set({ interventionsOpen: false })}>
          close
        </button>
      </div>
      <div className="data-panel-body intervention-body">
        {data.error && <p className="alert" role="alert">{data.error}</p>}
        {!data.capabilities && !data.error && <p className="na">GET /worlds/{world?.id ?? '…'}/capabilities…</p>}
        {data.capabilities && specs.length === 0 && (
          <p className="na">This adapter advertises no interventions; nothing is offered.</p>
        )}

        {specs.length > 0 && spec && activeDraft && (
          <>
            <div className="spec-list" role="radiogroup" aria-label="Advertised interventions" data-testid="intervention-specs">
              {specs.map((s) => (
                <label key={s.intervention_type} className={s.intervention_type === spec.intervention_type ? 'spec-row active' : 'spec-row'}>
                  <input
                    type="radio"
                    name="intervention-type"
                    data-testid={`spec-${s.intervention_type}`}
                    checked={s.intervention_type === spec.intervention_type}
                    onChange={() => {
                      setChosen(s.intervention_type);
                      setDraft(draftFor(s, data.bounds));
                      setError(null);
                    }}
                  />
                  <span className="spec-name">{s.intervention_type}</span>
                  <span className="spec-desc">{s.description}</span>
                  <span className="chip">{s.region === 'required' ? 'region required' : s.region === 'none' ? 'whole world' : 'region optional'}</span>
                </label>
              ))}
            </div>

            <RegionFields draft={activeDraft} bounds={data.bounds} onChange={patch} spec={spec} />

            {Object.entries(spec.parameters).map(([name, p]) => {
              const id = `param-${name}`;
              if (p.kind === 'enum') {
                return (
                  <label className="form-row" key={name}>
                    <span className="label">{name}</span>
                    <select
                      data-testid={id}
                      value={activeDraft.params[name] ?? ''}
                      onChange={(e) => patch({ params: { ...activeDraft.params, [name]: e.target.value } })}
                    >
                      {(p.choices ?? []).map((c) => (
                        <option key={String(c)} value={String(c)}>
                          {String(c)}
                        </option>
                      ))}
                    </select>
                    <span className="fineprint">{p.description}</span>
                  </label>
                );
              }
              return (
                <label className="form-row" key={name}>
                  <span className="label">{name}</span>
                  <input
                    data-testid={id}
                    type="number"
                    step={p.kind === 'integer' ? 1 : 'any'}
                    min={p.minimum ?? undefined}
                    max={p.maximum ?? undefined}
                    value={activeDraft.params[name] ?? ''}
                    onChange={(e) => patch({ params: { ...activeDraft.params, [name]: e.target.value } })}
                  />
                  <span className="fineprint">
                    {p.description}
                    {p.minimum != null || p.maximum != null ? ` (${p.minimum ?? '−∞'}…${p.maximum ?? '∞'})` : ''}
                  </span>
                </label>
              );
            })}

            <div className="filter-row">
              <label className="form-row">
                <span className="label">apply</span>
                <select data-testid="schedule-mode" value={scheduledMode} onChange={(e) => setScheduledMode(e.target.value as 'next' | 'at')}>
                  <option value="next">next tick boundary</option>
                  <option value="at">at a chosen tick</option>
                </select>
              </label>
              {scheduledMode === 'at' && (
                <label className="form-row">
                  <span className="label">tick</span>
                  <input
                    data-testid="scheduled-tick"
                    type="number"
                    min={tick + 1}
                    value={activeDraft.scheduledTick || String(tick + 10)}
                    onChange={(e) => patch({ scheduledTick: e.target.value })}
                  />
                </label>
              )}
            </div>

            {built && !built.ok && <p className="fineprint warn">{built.error}</p>}
            {error && (
              <p className="alert" role="alert" data-testid="intervention-error">
                {error}
              </p>
            )}
            <button
              type="button"
              className="btn btn-primary"
              data-testid="schedule-intervention"
              disabled={busy}
              onClick={() => void submit()}
            >
              {busy ? 'scheduling…' : 'Schedule intervention'}
            </button>
            <p className="fineprint">
              POST /worlds/{world?.id}/interventions — the server validates against the adapter’s capability spec and applies the change at
              a tick boundary; the world view follows from the stream’s terrain and resource deltas.
            </p>
          </>
        )}

        <div className="intervention-lists">
          <div>
            <h3 className="label">pending · {pending.length}</h3>
            <ul className="pending-list" data-testid="pending-interventions">
              {pending.length === 0 && <li className="na">No pending interventions.</li>}
              {pending.map((r) => (
                <li key={r.intervention_id} data-testid="intervention-row" className="pending-row">
                  <span className="chip pending">pending</span>
                  <span>{describeIntervention(r)}</span>
                  <span className="fineprint num">
                    requested {r.requested_tick == null ? `next boundary (now t${tick})` : `t${r.requested_tick}`}
                  </span>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <h3 className="label">recorded · {history.length}</h3>
            <ul className="pending-list" data-testid="applied-interventions">
              {history.length === 0 && <li className="na">No interventions recorded yet.</li>}
              {history.map((r) => (
                <li key={r.intervention_id} data-testid="intervention-row" className={`pending-row ${r.status}`}>
                  <span className={`chip ${statusTag(r)}`}>{statusTag(r)}</span>
                  <span>{describeIntervention(r)}</span>
                  <span className="fineprint num">applied t{r.applied_tick ?? '—'}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
        {data.branches.length > 1 && (
          <p className="fineprint">
            Timeline: {branchLabel(data.branches[0]!)} and {data.branches.length - 1} fork(s). Open Branches to compare or fork.
          </p>
        )}
      </div>
    </aside>
  );
}
