import { useCallback, useEffect, useMemo, useState } from 'react';
import { createApi, describeApiError } from '../../api/api';
import { fetchAnalytics, type AnalyticsPayload, type CivilizationDimension } from '../../api/analytics';
import type { BranchInfo, CheckpointInfo, EventsPage } from '../../api/generated/types';
import { useUi } from '../../state/store';
import { DescriptiveBadge } from '../EvidenceBadge';
import { Empty, ErrorState, Loading, Panel, Unavailable, formatNumber } from '../Panel';
import { ScreenShell } from '../ScreenShell';

const PAGE = 100;

function payloadPreview(payload: unknown): string {
  try {
    const s = JSON.stringify(payload);
    return s === '{}' ? '' : s.length > 70 ? `${s.slice(0, 70)}…` : s;
  } catch {
    return '';
  }
}

function BranchTree({ branches }: { branches: BranchInfo[] }) {
  const byParent = new Map<string | null, BranchInfo[]>();
  for (const b of branches) {
    const k = b.parent_branch_id ?? null;
    const list = byParent.get(k) ?? [];
    list.push(b);
    byParent.set(k, list);
  }
  const render = (parent: string | null, depth: number): React.ReactNode => {
    const kids = (byParent.get(parent) ?? []).sort((a, b) => a.fork_tick - b.fork_tick);
    if (kids.length === 0) return null;
    return (
      <ul className={`branch-tree depth-${depth}`}>
        {kids.map((b) => (
          <li key={b.branch_id} data-testid="branch-node">
            <div className="branch-row">
              <span className="branch-name">{b.name ?? b.branch_id}</span>
              <span className="fineprint">
                fork tick {formatNumber(b.fork_tick)} · seed {b.seed} · {b.policy_mode} · {b.live ? 'live' : 'idle'}
              </span>
              <span className="chip">{b.branch_id.slice(0, 14)}</span>
            </div>
            {render(b.branch_id, depth + 1)}
          </li>
        ))}
      </ul>
    );
  };
  return <div className="branch-tree-host">{render(null, 0) ?? <Empty>No branches.</Empty>}</div>;
}

interface CompareRow {
  branch: string;
  label: string;
  value: number | null;
  status: string;
  dims: CivilizationDimension[];
  worlds: number;
}

export function TimelineScreen() {
  const worldId = useUi((s) => s.world?.id ?? null);
  const branchId = useUi((s) => s.world?.branchId ?? null);
  const [events, setEvents] = useState<EventsPage | null>(null);
  const [offset, setOffset] = useState(0);
  const [type, setType] = useState('');
  const [agent, setAgent] = useState('');
  const [fromTick, setFromTick] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [branches, setBranches] = useState<BranchInfo[]>([]);
  const [busyCk, setBusyCk] = useState(false);
  const [compare, setCompare] = useState<CompareRow[]>([]);
  const [cmpA, setCmpA] = useState('');
  const [cmpB, setCmpB] = useState('');
  const [cmpBusy, setCmpBusy] = useState(false);

  const loadEvents = useCallback(async () => {
    if (worldId == null) return;
    setLoading(true);
    setError(null);
    try {
      const page = await createApi().events(worldId, {
        limit: PAGE,
        offset,
        event_type: type ? [type] : undefined,
        agent_id: agent.trim() !== '' ? Number(agent) : undefined,
        tick_from: fromTick.trim() !== '' ? Number(fromTick) : undefined,
      });
      setEvents(page);
    } catch (e) {
      setError(describeApiError(e));
    } finally {
      setLoading(false);
    }
  }, [worldId, offset, type, agent, fromTick]);

  const loadMeta = useCallback(async () => {
    if (worldId == null) return;
    try {
      const api = createApi();
      const [ck, br] = await Promise.all([api.listCheckpoints(worldId), api.listBranches({ world_id: worldId })]);
      setCheckpoints(ck);
      setBranches(br);
      if (!cmpA && br[0]) setCmpA(br[0].branch_id);
      if (!cmpB && br[1]) setCmpB(br[1].branch_id);
    } catch (e) {
      setError(describeApiError(e));
    }
  }, [worldId, cmpA, cmpB]);

  useEffect(() => {
    void loadEvents();
  }, [loadEvents]);
  useEffect(() => {
    void loadMeta();
  }, [loadMeta]);

  const createCheckpoint = async (): Promise<void> => {
    if (worldId == null) return;
    setBusyCk(true);
    try {
      await createApi().createCheckpoint(worldId, { label: `timeline ${new Date().toISOString().slice(11, 19)}` });
      await loadMeta();
    } catch (e) {
      setError(describeApiError(e));
    } finally {
      setBusyCk(false);
    }
  };

  const runCompare = async (): Promise<void> => {
    if (worldId == null || !cmpA) return;
    setCmpBusy(true);
    setCompare([]);
    try {
      const api = createApi();
      const ids = [cmpA, cmpB].filter(Boolean);
      const rows: CompareRow[] = [];
      for (const b of ids) {
        // A fork lives in its own world, so read it there; cross-world branch reads are rejected.
        const forkWorld = branches.find((x) => x.branch_id === b)?.world_id ?? worldId;
        const res = await fetchAnalytics<AnalyticsPayload>(api, forkWorld, 'analytics', b);
        const civ = res.payload?.civilization;
        if (res.status !== 'ok' || !civ) {
          rows.push({ branch: b, label: res.reason ?? 'unavailable', value: null, status: res.status, dims: [], worlds: 0 });
          continue;
        }
        const dims = civ.dimensions ?? [];
        rows.push({
          branch: b,
          label: civ.composite?.label ?? '',
          value: civ.composite?.value ?? null,
          status: 'ok',
          dims,
          worlds: Math.max(0, ...dims.map((d) => (d.per_world ? Object.keys(d.per_world).length : 0))),
        });
      }
      setCompare(rows);
    } catch (e) {
      setError(describeApiError(e));
    } finally {
      setCmpBusy(false);
    }
  };

  const eventTypes = useMemo(() => {
    const set = new Set<string>(['consume', 'emit', 'birth', 'death', 'attach', 'detach', 'give', 'attack', 'intervention_applied']);
    for (const r of events?.rows ?? []) set.add(r.event_type);
    return [...set];
  }, [events]);

  if (worldId == null) {
    return (
      <ScreenShell title="Timeline" subtitle="events, checkpoints and branch comparison" kinds={['analytics']}>
        {() => null}
      </ScreenShell>
    );
  }

  const total = events?.total ?? 0;
  return (
    <ScreenShell title="Timeline" subtitle="recorded events, checkpoints, and a branch tree with metric comparison" kinds={[]}>
      {() => (
        <>
          <Panel
            title="Events"
            subtitle={`${formatNumber(total)} rows · branch ${branchId ?? '—'}`}
            testId="event-browser"
            className="span-2"
            actions={<DescriptiveBadge label="append-only log" />}
          >
            <div className="filter-row">
              <label className="form-row">
                <span className="label">type</span>
                <select
                  data-testid="events-type"
                  value={type}
                  onChange={(e) => {
                    setType(e.target.value);
                    setOffset(0);
                  }}
                >
                  <option value="">all types</option>
                  {eventTypes.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </label>
              <label className="form-row">
                <span className="label">agent</span>
                <input
                  data-testid="events-agent"
                  type="number"
                  placeholder="id"
                  value={agent}
                  onChange={(e) => {
                    setAgent(e.target.value);
                    setOffset(0);
                  }}
                />
              </label>
              <label className="form-row">
                <span className="label">from tick</span>
                <input
                  data-testid="events-from"
                  type="number"
                  placeholder="0"
                  value={fromTick}
                  onChange={(e) => {
                    setFromTick(e.target.value);
                    setOffset(0);
                  }}
                />
              </label>
              <button type="button" className="btn btn-small" onClick={() => void loadEvents()}>
                Refresh
              </button>
            </div>
            {error && <ErrorState message={error} onRetry={() => void loadEvents()} />}
            {loading && !events && <Loading />}
            {events && events.rows.length === 0 && <Empty>No events match.</Empty>}
            {events && events.rows.length > 0 && (
              <div className="table-scroll tall">
                <table className="data-table events">
                  <thead>
                    <tr>
                      <th>tick</th>
                      <th>type</th>
                      <th>agent</th>
                      <th>target</th>
                      <th>at</th>
                      <th>payload</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.rows.map((r, i) => (
                      <tr key={`${r.tick}-${r.agent_id}-${i}`}>
                        <td className="num">{formatNumber(r.tick)}</td>
                        <td>{r.event_type}</td>
                        <td className="num">{r.agent_id ?? '—'}</td>
                        <td className="num">{r.target_id ?? '—'}</td>
                        <td className="num">{r.location ? r.location.join(',') : '—'}</td>
                        <td className="mono-sm">{payloadPreview(r.payload)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="pager">
              <button type="button" className="btn btn-small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                ← prev
              </button>
              <span className="num">
                {formatNumber(Math.min(offset + 1, total))}–{formatNumber(Math.min(offset + PAGE, total))} of {formatNumber(total)}
              </span>
              <button type="button" className="btn btn-small" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>
                next →
              </button>
            </div>
          </Panel>

          <Panel
            title="Checkpoints"
            subtitle={`${checkpoints.length} on this world`}
            testId="checkpoints"
            actions={
              <button type="button" className="btn btn-small" data-testid="create-checkpoint" disabled={busyCk} onClick={() => void createCheckpoint()}>
                {busyCk ? 'saving…' : 'Create checkpoint'}
              </button>
            }
          >
            {checkpoints.length === 0 ? (
              <Empty>No checkpoints yet. A checkpoint is a full simulation state; a render snapshot never is.</Empty>
            ) : (
              <ul className="ck-list">
                {checkpoints.map((c) => (
                  <li key={c.checkpoint_id}>
                    <span className="num">tick {formatNumber(c.tick)}</span> · {c.label ?? 'unlabeled'} · {c.policy_mode} ·{' '}
                    <span className="fineprint">{c.checkpoint_id.slice(0, 12)}…</span>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="Branch tree" subtitle="forks keep their origin checkpoint" testId="branch-tree" className="span-2">
            <BranchTree branches={branches} />
          </Panel>

          <Panel title="Branch comparison" subtitle="composite and dimensions computed per branch" testId="branch-compare" className="span-2">
            <div className="filter-row">
              <label className="form-row">
                <span className="label">branch A</span>
                <select data-testid="cmp-a" value={cmpA} onChange={(e) => setCmpA(e.target.value)}>
                  {branches.map((b) => (
                    <option key={b.branch_id} value={b.branch_id}>
                      {b.name ?? b.branch_id}
                    </option>
                  ))}
                </select>
              </label>
              <label className="form-row">
                <span className="label">branch B</span>
                <select data-testid="cmp-b" value={cmpB} onChange={(e) => setCmpB(e.target.value)}>
                  <option value="">none</option>
                  {branches.map((b) => (
                    <option key={b.branch_id} value={b.branch_id}>
                      {b.name ?? b.branch_id}
                    </option>
                  ))}
                </select>
              </label>
              <button type="button" className="btn btn-small" data-testid="compare" disabled={cmpBusy || !cmpA} onClick={() => void runCompare()}>
                {cmpBusy ? 'computing…' : 'Compare'}
              </button>
            </div>
            {compare.length === 0 ? (
              <p className="fineprint">Pick branches and compare. Both are computed by GET /worlds/&#123;id&#125;/analytics?branch_id=…; nothing is carried over from the other branch.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>branch</th>
                      <th>composite</th>
                      <th>worlds</th>
                      {compare[0]!.dims.map((d) => (
                        <th key={d.name}>{d.name.replace(/_/g, ' ').slice(0, 14)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {compare.map((r) => (
                      <tr key={r.branch}>
                        <td>{r.branch}</td>
                        <td className="num">{r.value == null ? <span className="na">unavailable</span> : r.value.toFixed(3)}</td>
                        <td className="num">{r.status === 'ok' ? r.worlds : <span className="na">—</span>}</td>
                        {compare[0]!.dims.map((d) => {
                          const mine = r.dims.find((x) => x.name === d.name);
                          return (
                            <td key={d.name} className="num">
                              {mine?.value == null ? <span className="na">unavailable</span> : mine.value.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {compare.some((r) => r.status !== 'ok') && (
              <Unavailable reason={compare.find((r) => r.status !== 'ok')?.label ?? 'a branch could not be analysed'} />
            )}
          </Panel>
        </>
      )}
    </ScreenShell>
  );
}
