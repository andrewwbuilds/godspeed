import { useCallback, useEffect, useMemo, useState } from 'react';
import { branchLabel } from '../../api/control';
import type { BranchInfo } from '../../api/generated/types';
import { eventsAtTick, fetchBranchReplay, snapshotAt, tickRange, type BranchReplay } from '../../api/replay';
import { useWorldControl } from '../../api/useWorldControl';
import { useUi } from '../../state/store';
import { Empty, Loading, Panel, Unavailable, formatNumber } from '../Panel';
import { ScreenShell } from '../ScreenShell';
import { SnapshotView } from '../SnapshotView';

function useReplay(branch: BranchInfo | null): { replay: BranchReplay | null; loading: boolean } {
  const [replay, setReplay] = useState<BranchReplay | null>(null);
  const [loading, setLoading] = useState(false);
  const worldId = branch?.world_id ?? null;
  const branchId = branch?.branch_id ?? null;
  const load = useCallback(async () => {
    if (worldId == null || !branchId) {
      setReplay(null);
      return;
    }
    // A fork's branch lives in its own world; the segments API rejects cross-world reads.
    setLoading(true);
    setReplay(await fetchBranchReplay(worldId, branchId));
    setLoading(false);
  }, [worldId, branchId]);
  useEffect(() => {
    void load();
  }, [load]);
  return { replay, loading };
}

/** Event density over the stored ticks, drawn as bars behind the scrubber. */
function EventBars({ counts, max, height = 22 }: { counts: Array<[number, number]>; max: number; height?: number }) {
  if (counts.length === 0) return null;
  const t0 = counts[0]![0];
  const t1 = counts[counts.length - 1]![0];
  const span = Math.max(1, t1 - t0);
  return (
    <svg className="event-bars" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true" style={{ height }}>
      {counts.map(([t, n]) => {
        const x = ((t - t0) / span) * 100;
        const h = max > 0 ? Math.max(0.6, (n / max) * 10) : 0.6;
        return <rect key={t} x={x} y={10 - h} width={100 / Math.max(1, counts.length)} height={h} />;
      })}
    </svg>
  );
}

function Scrubber({
  range,
  tick,
  checkpoints,
  counts,
  max,
  onChange,
  testId,
  disabled,
}: {
  range: [number, number] | null;
  tick: number;
  checkpoints: { tick: number; label: string | null; checkpoint_id: string }[];
  counts: Array<[number, number]>;
  max: number;
  onChange: (t: number) => void;
  testId: string;
  disabled?: boolean;
}) {
  return (
    <div className="replay-scrubber">
      <EventBars counts={counts} max={max} />
      <input
        type="range"
        aria-label="Replay tick"
        data-testid={testId}
        min={range?.[0] ?? 0}
        max={range?.[1] ?? 0}
        step={1}
        value={tick}
        disabled={disabled || !range || range[0] === range[1]}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <div className="checkpoint-marks" aria-hidden="true">
        {range &&
          checkpoints
            .filter((c) => c.tick >= range[0] && c.tick <= range[1])
            .map((c) => (
              <span
                key={c.checkpoint_id}
                className="checkpoint-mark"
                title={`checkpoint ${c.label ?? c.checkpoint_id.slice(0, 10)} @ t${c.tick}`}
                style={{ left: `${((c.tick - range[0]) / Math.max(1, range[1] - range[0])) * 100}%` }}
              />
            ))}
      </div>
    </div>
  );
}

function BranchPane({
  branch,
  replay,
  tick,
  onTick,
  range,
  counts,
  max,
  disabled,
  testId,
}: {
  branch: BranchInfo;
  replay: BranchReplay | null;
  tick: number;
  onTick: (t: number) => void;
  range: [number, number] | null;
  counts: Array<[number, number]>;
  max: number;
  disabled?: boolean;
  testId: string;
}) {
  const snap = replay ? snapshotAt(replay.snapshots, tick) : null;
  return (
    <div className="replay-pane" data-testid={testId}>
      <h3>
        {branchLabel(branch)} <span className="chip">{branch.branch_id.slice(0, 10)}</span>
      </h3>
      <SnapshotView snapshot={snap} height={300} testId={`${testId}-snapshot`} label={`replayed snapshot of ${branchLabel(branch)} at tick ${tick}`} />
      <Scrubber
        range={range}
        tick={tick}
        checkpoints={replay?.checkpoints.filter((c) => c.branch_id === branch.branch_id) ?? []}
        counts={counts}
        max={max}
        onChange={onTick}
        testId={`${testId}-scrubber`}
        disabled={disabled}
      />
      <p className="fineprint num" data-testid={`${testId}-readout`}>
        {snap
          ? `t${snap.tick} · population ${formatNumber(snap.population)} · ${replay?.snapshots.length ?? 0} stored snapshots · ${replay?.events.length ?? 0} events`
          : 'no stored snapshot at this tick'}
      </p>
      {replay && replay.snapshots.length === 0 && (
        <Unavailable reason="this branch stored no render snapshots — a world must be created with telemetry.snapshot_every > 0 for replay; snapshots are render views, never checkpoints" />
      )}
    </div>
  );
}

export function ReplayScreen() {
  const worldId = useUi((s) => s.world?.id ?? null);
  const currentBranch = useUi((s) => s.world?.branchId ?? null);
  const { data } = useWorldControl(worldId, { pollMs: 5000, branchId: currentBranch });
  const [branchA, setBranchA] = useState('');
  const [branchB, setBranchB] = useState('');
  const [mode, setMode] = useState<'same' | 'independent'>('same');
  const [tickA, setTickA] = useState<number | null>(null);
  const [tickB, setTickB] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!branchA && currentBranch) setBranchA(currentBranch);
  }, [currentBranch, branchA]);

  const a = data.branches.find((b) => b.branch_id === branchA) ?? null;
  const b = data.branches.find((x) => x.branch_id === branchB) ?? null;
  const rpA = useReplay(a);
  const rpB = useReplay(b);

  const rangeA = useMemo(() => (rpA.replay ? tickRange(rpA.replay.snapshots) : null), [rpA.replay]);
  const rangeB = useMemo(() => (rpB.replay ? tickRange(rpB.replay.snapshots) : null), [rpB.replay]);

  useEffect(() => {
    if (rangeA && (tickA == null || tickA < rangeA[0] || tickA > rangeA[1])) setTickA(rangeA[1]);
  }, [rangeA, tickA]);
  useEffect(() => {
    if (rangeB && (tickB == null || tickB < rangeB[0] || tickB > rangeB[1])) setTickB(rangeB[1]);
  }, [rangeB, tickB]);
  const tA = tickA ?? rangeA?.[1] ?? 0;
  const tB = tickB ?? rangeB?.[1] ?? 0;

  const countsA = useMemo(() => {
    const m = new Map<number, number>();
    for (const e of rpA.replay?.events ?? []) m.set(e.tick, (m.get(e.tick) ?? 0) + 1);
    return [...m.entries()].sort((x, y) => x[0] - y[0]);
  }, [rpA.replay]);
  const countsB = useMemo(() => {
    const m = new Map<number, number>();
    for (const e of rpB.replay?.events ?? []) m.set(e.tick, (m.get(e.tick) ?? 0) + 1);
    return [...m.entries()].sort((x, y) => x[0] - y[0]);
  }, [rpB.replay]);
  const maxA = Math.max(1, ...countsA.map((c) => c[1]));
  const maxB = Math.max(1, ...countsB.map((c) => c[1]));

  const setBoth = (t: number): void => {
    setTickA(t);
    if (mode === 'same') setTickB(t);
  };

  useEffect(() => {
    if (!playing || !rangeA) return;
    const step = Math.max(1, Math.round((rangeA[1] - rangeA[0]) / 120));
    const id = window.setInterval(() => {
      setTickA((prev) => {
        const next = (prev ?? rangeA[0]) + step;
        if (next >= rangeA[1]) {
          setPlaying(false);
          return rangeA[1];
        }
        if (mode === 'same') setTickB(next);
        return next;
      });
    }, 120);
    return () => window.clearInterval(id);
  }, [playing, rangeA, mode]);

  const eventsHere = rpA.replay ? eventsAtTick(rpA.replay.events, tA) : [];

  if (worldId == null) {
    return (
      <ScreenShell title="Replay" subtitle="scrub stored events and snapshots, one branch or two side by side" kinds={[]}>
        {() => null}
      </ScreenShell>
    );
  }

  return (
    <ScreenShell title="Replay" subtitle="stored events and render snapshots, one branch or two side by side; snapshots are render views, never checkpoints" kinds={[]}>
      {() => (
        <>
          <Panel title="Branches to replay" subtitle="stored snapshots are written every telemetry.snapshot_every ticks" testId="replay-controls" className="span-2">
            <div className="filter-row">
              <label className="form-row">
                <span className="label">branch A</span>
                <select data-testid="replay-branch-a" value={branchA} onChange={(e) => setBranchA(e.target.value)}>
                  <option value="">—</option>
                  {data.branches.map((x) => (
                    <option key={x.branch_id} value={x.branch_id}>
                      {branchLabel(x)}
                    </option>
                  ))}
                </select>
              </label>
              <label className="form-row">
                <span className="label">branch B</span>
                <select data-testid="replay-branch-b" value={branchB} onChange={(e) => setBranchB(e.target.value)}>
                  <option value="">none</option>
                  {data.branches.map((x) => (
                    <option key={x.branch_id} value={x.branch_id}>
                      {branchLabel(x)}
                    </option>
                  ))}
                </select>
              </label>
              <label className="form-row">
                <span className="label">ticks</span>
                <select data-testid="replay-mode" value={mode} onChange={(e) => setMode(e.target.value as 'same' | 'independent')}>
                  <option value="same">same tick</option>
                  <option value="independent">independent ticks</option>
                </select>
              </label>
              <button type="button" className="btn btn-small" data-testid="replay-play" aria-pressed={playing} onClick={() => setPlaying((p) => !p)}>
                {playing ? '❚❚ pause' : '▶ play'}
              </button>
              <span className="fineprint num">
                A {formatNumber(tA)}
                {b ? ` · B ${mode === 'same' ? formatNumber(tA) : formatNumber(tB)}` : ''}
              </span>
            </div>
            {!a && <Empty>Pick a branch with stored snapshots.</Empty>}
            {(rpA.loading || rpB.loading) && <Loading label="reading stored snapshots and events…" />}
          </Panel>

          {a && (
            <div className={b ? 'replay-grid two' : 'replay-grid'}>
              <div className="panel data-panel">
                <div className="data-panel-body">
                  <BranchPane
                    branch={a}
                    replay={rpA.replay}
                    tick={tA}
                    onTick={setBoth}
                    range={rangeA}
                    counts={countsA}
                    max={maxA}
                    testId="replay-a"
                  />
                </div>
              </div>
              {b && (
                <div className="panel data-panel">
                  <div className="data-panel-body">
                    <BranchPane
                      branch={b}
                      replay={rpB.replay}
                      tick={mode === 'same' ? tA : tB}
                      onTick={(t) => {
                        if (mode === 'same') setBoth(t);
                        else setTickB(t);
                      }}
                      range={mode === 'same' ? (rangeA ?? rangeB) : rangeB}
                      counts={countsB}
                      max={maxB}
                      disabled={mode === 'same' && !rangeA}
                      testId="replay-b"
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          <Panel title={`Events at t${formatNumber(tA)}`} subtitle={`${eventsHere.length} event(s) in branch ${a ? branchLabel(a) : '—'}`} testId="replay-events" className="span-2">
            {eventsHere.length === 0 ? (
              <Empty>No events stored at this tick.</Empty>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>tick</th>
                      <th>type</th>
                      <th>agent</th>
                      <th>target</th>
                      <th>payload</th>
                    </tr>
                  </thead>
                  <tbody>
                    {eventsHere.slice(0, 200).map((e, i) => (
                      <tr key={i}>
                        <td className="num">{e.tick}</td>
                        <td>{e.event_type}</td>
                        <td className="num">{e.agent_id ?? '—'}</td>
                        <td className="num">{e.target_id ?? '—'}</td>
                        <td className="fineprint">{JSON.stringify(e.payload).slice(0, 90)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </>
      )}
    </ScreenShell>
  );
}
