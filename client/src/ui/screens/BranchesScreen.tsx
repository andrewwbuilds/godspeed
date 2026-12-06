import { useCallback, useEffect, useMemo, useState } from 'react';
import { ApiError, createApi, describeApiError } from '../../api/api';
import { branchLabel, branchTree, buildIntervention, defaultParams, describeIntervention, draftFor, originLabel, policyModeLabel } from '../../api/control';
import type { InterventionRequest, InterventionSpecOut } from '../../api/generated/types';
import { branchMetrics, type BranchMetrics } from '../../api/branchMetrics';
import type { BranchInfo, ForkRequest } from '../../api/generated/types';
import { useWorldControl } from '../../api/useWorldControl';
import { useUi } from '../../state/store';
import { DescriptiveBadge } from '../EvidenceBadge';
import { Empty, ErrorState, Loading, Panel, Unavailable, formatNumber } from '../Panel';
import { ScreenShell } from '../ScreenShell';
import { SnapshotView } from '../SnapshotView';
import { Sparkline } from '../Sparkline';

interface BranchState {
  tick: number | null;
  state: string | null;
  population: number | null;
}

function PolicyBadge({ mode }: { mode: string }) {
  return (
    <span className={`chip policy-${mode}`} data-testid={`policy-mode-${mode}`}>
      {policyModeLabel(mode)}
    </span>
  );
}

function BranchRow({
  branch,
  depth,
  checkpoints,
  state,
  onAction,
  onDelete,
  busy,
}: {
  branch: BranchInfo;
  depth: number;
  checkpoints: { checkpoint_id: string; label: string | null; tick: number }[];
  state: BranchState | undefined;
  onAction: (branch: BranchInfo, action: 'start' | 'pause' | 'step') => void;
  onDelete: (branch: BranchInfo) => void;
  busy: boolean;
}) {
  const types = branch.interventions.map((iv) => String(iv.intervention_type ?? ''));
  return (
    <li className="branch-row-item" data-testid="branch-node" style={{ marginLeft: depth * 18 }}>
      <div className="branch-row">
        <span className="branch-name" data-testid="branch-name">
          {branchLabel(branch)}
        </span>
        <span className="chip">{branch.branch_id.slice(0, 10)}</span>
        <PolicyBadge mode={branch.policy_mode} />
        <span className="fineprint" data-testid="branch-origin">
          fork t{formatNumber(branch.fork_tick)} from {originLabel(branch, checkpoints)}
        </span>
        <span className="fineprint num" data-testid="branch-now">
          now t{state?.tick != null ? formatNumber(state.tick) : '—'} · {state?.state ?? (branch.live ? 'live' : 'idle')} · pop{' '}
          {state?.population != null ? formatNumber(state.population) : '—'}
        </span>
        <span className="fineprint" data-testid="branch-interventions">
          {types.length === 0 ? 'no interventions since fork' : `${types.length} intervention(s): ${types.join(', ')}`}
        </span>
        <span className="branch-actions">
          <button type="button" className="btn btn-small" disabled={busy} onClick={() => onAction(branch, 'start')}>
            run
          </button>
          <button type="button" className="btn btn-small" disabled={busy} onClick={() => onAction(branch, 'pause')}>
            pause
          </button>
          <button type="button" className="btn btn-small" disabled={busy} onClick={() => onAction(branch, 'step')}>
            step
          </button>
          <button type="button" className="btn btn-small btn-ghost" data-testid="branch-delete" onClick={() => onDelete(branch)}>
            delete
          </button>
        </span>
      </div>
      {branch.interventions.length > 0 && (
        <ul className="branch-ivs" data-testid="branch-iv-list">
          {branch.interventions.map((iv, i) => (
            <li key={i} className="fineprint">
              {describeIntervention({
                intervention_type: String(iv.intervention_type ?? ''),
                parameters: (iv.parameters as Record<string, unknown>) ?? {},
                region: Array.isArray(iv.region) ? (iv.region as unknown[]) : null,
              })}{' '}
              · applied t{String(iv.applied_tick ?? '—')}
            </li>
          ))}
        </ul>
      )}
      {branch.parent_deleted && <p className="fineprint warn">origin branch deleted; this branch is kept</p>}
    </li>
  );
}

function DimValue({ m, name }: { m: BranchMetrics; name: string }) {
  const d = m.dimensions.find((x) => x.name === name);
  if (!d) return <span className="na">unavailable</span>;
  if (d.status !== 'available' || d.value == null) {
    return (
      <span className="na" title={d.reason ?? undefined}>
        unavailable
      </span>
    );
  }
  return <span className="num">{d.value.toFixed(2)}</span>;
}

export function BranchesScreen() {
  const worldId = useUi((s) => s.world?.id ?? null);
  const currentBranch = useUi((s) => s.world?.branchId ?? null);
  const { data, refresh } = useWorldControl(worldId, { pollMs: 2500, branchId: currentBranch });
  const [states, setStates] = useState<Record<number, BranchState>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [checkpointId, setCheckpointId] = useState('');
  const [forkName, setForkName] = useState('');
  const [policyMode, setPolicyMode] = useState<'' | 'frozen' | 'continued_learning'>('');
  const [cmpA, setCmpA] = useState('');
  const [cmpB, setCmpB] = useState('');
  const [metrics, setMetrics] = useState<BranchMetrics[] | null>(null);
  const [cmpBusy, setCmpBusy] = useState(false);

  const [forkIvs, setForkIvs] = useState<Record<string, Record<string, string>>>({});
  const [confirmBranch, setConfirmBranch] = useState<BranchInfo | null>(null);
  const [confirmText, setConfirmText] = useState('');
  const [force, setForce] = useState(false);

  useEffect(() => {
    if (!checkpointId && data.checkpoints.length > 0) setCheckpointId(data.checkpoints[data.checkpoints.length - 1]!.checkpoint_id);
  }, [data.checkpoints, checkpointId]);

  useEffect(() => {
    if (!cmpA && currentBranch) setCmpA(currentBranch);
    if (!cmpB && data.branches.length > 1) {
      const other = data.branches.find((b) => b.branch_id !== (cmpA || currentBranch));
      if (other) setCmpB(other.branch_id);
    }
  }, [data.branches, currentBranch, cmpA, cmpB]);

  const loadStates = useCallback(async () => {
    if (data.branches.length === 0) return;
    const api = createApi();
    const out: Record<number, BranchState> = {};
    await Promise.all(
      data.branches.map(async (b) => {
        try {
          const w = await api.getWorld(b.world_id);
          out[b.world_id] = { tick: w.tick, state: w.state, population: w.population };
        } catch {
          out[b.world_id] = { tick: null, state: null, population: null };
        }
      }),
    );
    setStates(out);
  }, [data.branches]);

  useEffect(() => {
    void loadStates();
    const id = window.setInterval(() => void loadStates(), 3000);
    return () => window.clearInterval(id);
  }, [loadStates]);

  const tree = useMemo(() => branchTree(data.branches), [data.branches]);
  const learningSupported = data.capabilities?.policy ? data.capabilities.policy.supports_learning : null;

  const fork = async (): Promise<void> => {
    if (worldId == null || !checkpointId) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const startingInterventions: InterventionRequest[] = [];
      for (const spec of data.capabilities?.interventions ?? []) {
        const params = forkIvs[spec.intervention_type];
        if (!params) continue;
        const draft = { ...draftFor(spec, data.bounds), wholeWorld: spec.region !== 'required', params };
        const built = buildIntervention(spec, draft, data.bounds);
        if (!built.ok) throw new Error(`${spec.intervention_type}: ${built.error}`);
        startingInterventions.push(built.request);
      }
      const body: ForkRequest = {
        checkpoint_id: checkpointId,
        name: forkName.trim() || null,
        branch_name: forkName.trim() || null,
        policy_mode: policyMode === '' ? null : policyMode,
        interventions: startingInterventions,
      };
      const child = await createApi().fork(worldId, body);
      setNotice(`forked ${child.name ?? 'branch'} as world #${child.world_id} (branch ${child.branch_id}); press run to try it`);
      setForkName('');
      setPolicyMode('');
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? describeApiError(e) : String(e));
    } finally {
      setBusy(false);
    }
  };

  const act = async (b: BranchInfo, action: 'start' | 'pause' | 'step'): Promise<void> => {
    setBusy(true);
    setError(null);
    try {
      const api = createApi();
      if (action === 'start') await api.startWorld(b.world_id);
      else if (action === 'pause') await api.pauseWorld(b.world_id);
      else await api.stepWorld(b.world_id, { ticks: 1 });
      await loadStates();
    } catch (e) {
      setError(`${branchLabel(b)}: ${describeApiError(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const compare = async (): Promise<void> => {
    if (worldId == null || !cmpA) return;
    setCmpBusy(true);
    setError(null);
    try {
      const ids = [cmpA, cmpB].filter(Boolean);
      const picked = ids
        .map((id) => data.branches.find((b) => b.branch_id === id))
        .filter((b): b is BranchInfo => b != null);
      setMetrics(await Promise.all(picked.map((b) => branchMetrics(b))));
    } catch (e) {
      setError(describeApiError(e));
    } finally {
      setCmpBusy(false);
    }
  };

  const confirmDelete = async (): Promise<void> => {
    if (!confirmBranch) return;
    setBusy(true);
    setError(null);
    try {
      const res = await createApi().deleteBranch(confirmBranch.branch_id, { force });
      const orphans = res.orphaned_children?.length ?? 0;
      setNotice(`deleted branch ${branchLabel(confirmBranch)}${orphans > 0 ? `; kept ${orphans} child branch(es) as orphans` : ''}`);
      setConfirmBranch(null);
      setConfirmText('');
      setForce(false);
      await refresh();
    } catch (e) {
      setError(e instanceof ApiError ? describeApiError(e) : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (worldId == null) {
    return (
      <ScreenShell title="Branches" subtitle="fork, compare and delete worlds from checkpoints" kinds={[]}>
        {() => null}
      </ScreenShell>
    );
  }

  const dimNames = [...new Set((metrics ?? []).flatMap((m) => m.dimensions.map((d) => d.name)))];

  return (
    <ScreenShell title="Branches" subtitle="fork from checkpoints, run each branch, compare metrics, delete behind a confirmation" kinds={[]}>
      {() => (
        <>
          {error && <ErrorState message={error} />}
          {notice && (
            <p className="notice" role="status" data-testid="branches-notice">
              {notice}
            </p>
          )}

          <Panel title="Fork from a checkpoint" subtitle={`${data.checkpoints.length} checkpoint(s) on this timeline`} testId="fork-panel" className="span-2">
            {data.checkpoints.length === 0 ? (
              <Unavailable reason="no checkpoints yet — create one from the Timeline screen (POST /worlds/{id}/checkpoints)" />
            ) : (
              <>
                <div className="checkpoint-pick" role="radiogroup" aria-label="Origin checkpoint">
                  {data.checkpoints.map((c) => (
                    <label key={c.checkpoint_id} className={checkpointId === c.checkpoint_id ? 'spec-row active' : 'spec-row'}>
                      <input
                        type="radio"
                        name="checkpoint"
                        data-testid={`checkpoint-${c.checkpoint_id}`}
                        checked={checkpointId === c.checkpoint_id}
                        onChange={() => setCheckpointId(c.checkpoint_id)}
                      />
                      <span className="spec-name">{c.label ?? c.checkpoint_id.slice(0, 12)}</span>
                      <span className="fineprint num">t{c.tick}</span>
                      <PolicyBadge mode={c.policy_mode} />
                    </label>
                  ))}
                </div>
                <div className="filter-row">
                  <label className="form-row">
                    <span className="label">branch name</span>
                    <input data-testid="fork-name" type="text" value={forkName} placeholder="e.g. low food" onChange={(e) => setForkName(e.target.value)} />
                  </label>
                  <label className="form-row">
                    <span className="label">policy at fork</span>
                    <select data-testid="fork-policy-mode" value={policyMode} onChange={(e) => setPolicyMode(e.target.value as typeof policyMode)}>
                      <option value="">inherit from checkpoint</option>
                      <option value="frozen">frozen policy</option>
                      <option value="continued_learning" disabled={learningSupported === false}>
                        continued learning{learningSupported === false ? ' (policy does not support learning)' : ''}
                      </option>
                    </select>
                  </label>
                  <button type="button" className="btn btn-primary" data-testid="fork-branch" disabled={busy || !checkpointId} onClick={() => void fork()}>
                    {busy ? 'forking…' : 'Fork branch'}
                  </button>
                </div>
                {(data.capabilities?.interventions.length ?? 0) > 0 && (
                  <div className="fork-ivs" data-testid="fork-interventions">
                    <span className="label">interventions applied at fork (optional)</span>
                    {(data.capabilities?.interventions ?? []).map((spec: InterventionSpecOut) => {
                      const on = forkIvs[spec.intervention_type];
                      return (
                        <div key={spec.intervention_type} className="fork-iv" data-testid={`fork-iv-${spec.intervention_type}`}>
                          <label className="check">
                            <input
                              type="checkbox"
                              checked={on != null}
                              onChange={(e) =>
                                setForkIvs((prev) => {
                                  const next = { ...prev };
                                  if (e.target.checked) next[spec.intervention_type] = defaultParams(spec);
                                  else delete next[spec.intervention_type];
                                  return next;
                                })
                              }
                            />
                            {spec.intervention_type}
                          </label>
                          {on &&
                            Object.entries(spec.parameters).map(([name, p]) =>
                              p.kind === 'enum' ? (
                                <select
                                  key={name}
                                  aria-label={`${spec.intervention_type} ${name}`}
                                  data-testid={`fork-param-${spec.intervention_type}-${name}`}
                                  value={on[name] ?? ''}
                                  onChange={(e) => setForkIvs((prev) => ({ ...prev, [spec.intervention_type]: { ...on, [name]: e.target.value } }))}
                                >
                                  {(p.choices ?? []).map((c) => (
                                    <option key={String(c)} value={String(c)}>
                                      {String(c)}
                                    </option>
                                  ))}
                                </select>
                              ) : (
                                <input
                                  key={name}
                                  aria-label={`${spec.intervention_type} ${name}`}
                                  data-testid={`fork-param-${spec.intervention_type}-${name}`}
                                  type="number"
                                  step={p.kind === 'integer' ? 1 : 'any'}
                                  min={p.minimum ?? undefined}
                                  max={p.maximum ?? undefined}
                                  value={on[name] ?? ''}
                                  onChange={(e) => setForkIvs((prev) => ({ ...prev, [spec.intervention_type]: { ...on, [name]: e.target.value } }))}
                                />
                              ),
                            )}
                        </div>
                      );
                    })}
                  </div>
                )}
                <p className="fineprint">
                  POST /worlds/{worldId}/fork — the server restores the checkpoint into a new world; the checkpoint is never modified, and a
                  render snapshot is never used in its place.
                  {learningSupported === false &&
                    ' Continued learning is disabled because this adapter runs a fixed baseline policy; the server would reject it (policy_mode_unsupported).'}
                </p>
              </>
            )}
          </Panel>

          <Panel
            title="Branch tree"
            subtitle="each branch keeps its origin checkpoint, policy mode and interventions since fork"
            testId="branch-tree"
            className="span-2"
            actions={<DescriptiveBadge label="observed metadata" />}
          >
            {data.branches.length === 0 ? (
              <Empty>No branches.</Empty>
            ) : (
              <ul className="branch-tree" data-testid="branch-list">
                {tree.map(({ branch, depth }) => (
                  <BranchRow
                    key={branch.branch_id}
                    branch={branch}
                    depth={depth}
                    checkpoints={data.checkpoints}
                    state={states[branch.world_id]}
                    onAction={(b, a) => void act(b, a)}
                    onDelete={(b) => {
                      setConfirmBranch(b);
                      setConfirmText('');
                      setForce(false);
                    }}
                    busy={busy}
                  />
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Compare branches" subtitle="live gauges, stored-snapshot dynamics and the analytics payload, side by side" testId="branch-compare" className="span-2">
            <div className="filter-row">
              <label className="form-row">
                <span className="label">branch A</span>
                <select data-testid="cmp-a" value={cmpA} onChange={(e) => setCmpA(e.target.value)}>
                  <option value="">—</option>
                  {data.branches.map((b) => (
                    <option key={b.branch_id} value={b.branch_id}>
                      {branchLabel(b)}
                    </option>
                  ))}
                </select>
              </label>
              <label className="form-row">
                <span className="label">branch B</span>
                <select data-testid="cmp-b" value={cmpB} onChange={(e) => setCmpB(e.target.value)}>
                  <option value="">none</option>
                  {data.branches.map((b) => (
                    <option key={b.branch_id} value={b.branch_id}>
                      {branchLabel(b)}
                    </option>
                  ))}
                </select>
              </label>
              <button type="button" className="btn btn-small" data-testid="compare" disabled={cmpBusy || !cmpA} onClick={() => void compare()}>
                {cmpBusy ? 'measuring…' : 'Compare'}
              </button>
            </div>
            {cmpBusy && <Loading label="reading worlds, stored snapshots, analytics and genealogy per branch…" />}
            {metrics && metrics.length > 0 && (
              <>
                <div className="compare-grid">
                  {metrics.map((m) => (
                    <div key={m.branch.branch_id} className="compare-col" data-testid={`compare-col-${m.branch.branch_id}`}>
                      <h3>
                        {branchLabel(m.branch)} <PolicyBadge mode={m.branch.policy_mode} />
                      </h3>
                      <SnapshotView snapshot={m.latest} height={180} testId="compare-snapshot" label={`latest stored snapshot of ${branchLabel(m.branch)}`} />
                      <dl className="kv">
                        <dt>tick</dt>
                        <dd className="num">{m.worldTick ?? '—'}</dd>
                        <dt>population</dt>
                        <dd className="num">{m.population == null ? <span className="na">unavailable</span> : formatNumber(m.population)}</dd>
                        <dt>living lineages</dt>
                        <dd className="num">{m.livingLineages == null ? <span className="na">unavailable</span> : formatNumber(m.livingLineages)}</dd>
                        <dt>lineage shares (latest snapshot)</dt>
                        <dd>
                          {m.lineages == null ? (
                            <span className="na">unavailable</span>
                          ) : (
                            <span className="fineprint">
                              {m.lineages.slice(0, 4).map((l) => `L${l.lineage} ${(l.share * 100).toFixed(0)}%`).join(' · ')}
                            </span>
                          )}
                        </dd>
                        <dt>resource x̄ / cell</dt>
                        <dd className="num">{m.resourceNow == null ? <span className="na">unavailable</span> : m.resourceNow.toFixed(2)}</dd>
                        <dt>resource over time</dt>
                        <dd>
                          <Sparkline points={m.resourceSeries} label={`resource mean per cell, ${branchLabel(m.branch)}`} />
                        </dd>
                        <dt>population over time</dt>
                        <dd>
                          <Sparkline points={m.populationSeries} color="var(--signal)" label={`population, ${branchLabel(m.branch)}`} />
                        </dd>
                        <dt>analytics composite</dt>
                        <dd className="num">
                          {m.analyticsStatus !== 'ok' ? (
                            <span className="na" title={m.analyticsReason ?? undefined}>
                              unavailable
                            </span>
                          ) : m.composite == null ? (
                            <span className="na">unavailable</span>
                          ) : (
                            `${m.composite.toFixed(3)}${m.coverage != null ? ` (coverage ${(m.coverage * 100).toFixed(0)}%)` : ''}`
                          )}
                        </dd>
                        <dt>stored snapshots</dt>
                        <dd className="num">{m.snapshotCount}</dd>
                      </dl>
                      {m.reasons.length > 0 && (
                        <ul className="fineprint">
                          {m.reasons.map((r) => (
                            <li key={r}>{r}</li>
                          ))}
                        </ul>
                      )}
                      <p className="fineprint num">
                        {`latency: world ${m.latencyMs.world.toFixed(0)} ms · snapshots ${m.latencyMs.snapshots.toFixed(0)} ms · analytics ${m.latencyMs.analytics.toFixed(0)} ms · genealogy ${m.latencyMs.genealogy.toFixed(0)} ms`}
                      </p>
                    </div>
                  ))}
                </div>

                <div className="table-scroll" data-testid="compare-table">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>metric</th>
                        {metrics.map((m) => (
                          <th key={m.branch.branch_id}>{branchLabel(m.branch)}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>policy mode</td>
                        {metrics.map((m) => (
                          <td key={m.branch.branch_id}>{policyModeLabel(m.branch.policy_mode)}</td>
                        ))}
                      </tr>
                      <tr>
                        <td>interventions since fork</td>
                        {metrics.map((m) => (
                          <td key={m.branch.branch_id} className="num">
                            {m.branch.interventions.length}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td>population</td>
                        {metrics.map((m) => (
                          <td key={m.branch.branch_id} className="num">
                            {m.population == null ? <span className="na">unavailable</span> : formatNumber(m.population)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td>living lineages</td>
                        {metrics.map((m) => (
                          <td key={m.branch.branch_id} className="num">
                            {m.livingLineages == null ? <span className="na">unavailable</span> : formatNumber(m.livingLineages)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td>resource x̄ / cell</td>
                        {metrics.map((m) => (
                          <td key={m.branch.branch_id} className="num">
                            {m.resourceNow == null ? <span className="na">unavailable</span> : m.resourceNow.toFixed(2)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td>analytics composite ({metrics[0]?.compositeLabel || 'civilization'})</td>
                        {metrics.map((m) => (
                          <td key={m.branch.branch_id} className="num">
                            {m.analyticsStatus !== 'ok' || m.composite == null ? (
                              <span className="na" title={m.analyticsReason ?? undefined}>
                                unavailable
                              </span>
                            ) : (
                              m.composite.toFixed(3)
                            )}
                          </td>
                        ))}
                      </tr>
                      {dimNames.map((name) => (
                        <tr key={name}>
                          <td>{name.replace(/_/g, ' ')}</td>
                          {metrics.map((m) => (
                            <td key={m.branch.branch_id} className="num">
                              <DimValue m={m} name={name} />
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            {!metrics && !cmpBusy && (
              <p className="fineprint">
                Metrics come from GET /worlds/&#123;id&#125;/analytics, /genealogy and the stored snapshot table, each read per branch. Anything the
                server cannot compute is shown as unavailable, never as zero.
              </p>
            )}
          </Panel>

          {confirmBranch && (
            <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Confirm branch deletion" data-testid="delete-confirm">
              <div className="panel modal">
                <div className="panel-head">
                  <span className="panel-title">Delete branch</span>
                </div>
                <div className="data-panel-body">
                  <p>
                    Deleting <strong>{branchLabel(confirmBranch)}</strong> ({confirmBranch.branch_id}) removes its checkpoints and its branch rows from
                    the event store. This cannot be undone.
                  </p>
                  {confirmBranch.children.length > 0 && (
                    <p className="warn">
                      It has {confirmBranch.children.length} child branch(es); they are kept and marked as orphans, and their ancestry link to
                      this branch ends.
                    </p>
                  )}
                  <label className="form-row">
                    <span className="label">type the branch name to confirm</span>
                    <input data-testid="delete-confirm-text" value={confirmText} onChange={(e) => setConfirmText(e.target.value)} />
                  </label>
                  {confirmBranch.children.length > 0 && (
                    <label className="check">
                      <input data-testid="delete-force" type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
                      delete anyway and orphan the child branch(es)
                    </label>
                  )}
                  {confirmBranch.live && (
                    <p className="fineprint warn">This branch is the live timeline of a world; pause/close that world first — the server will refuse otherwise.</p>
                  )}
                  <div className="filter-row">
                    <button
                      type="button"
                      className="btn btn-danger"
                      data-testid="delete-confirm-go"
                      disabled={busy || confirmText.trim() !== branchLabel(confirmBranch).trim()}
                      onClick={() => void confirmDelete()}
                    >
                      Delete branch
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      data-testid="delete-cancel"
                      onClick={() => {
                        setConfirmBranch(null);
                        setConfirmText('');
                      }}
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </ScreenShell>
  );
}
