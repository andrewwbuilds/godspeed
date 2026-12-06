import { useMemo } from 'react';
import { useWorldControl } from '../api/useWorldControl';
import { useUi } from '../state/store';
import { useApp } from './context';

/**
 * Timeline scrubber for the live buffer, annotated with the server's checkpoint ticks and the
 * pending/applied intervention ticks. Scrubbing stays client-side; replay across stored
 * snapshots lives on the Replay screen.
 */
export function Timeline() {
  const { session } = useApp();
  const range = useUi((s) => s.bufferedRange);
  const reviewTick = useUi((s) => s.reviewTick);
  const version = useUi((s) => s.dataVersion);
  const worldId = useUi((s) => s.world?.id ?? null);
  const sessionKind = useUi((s) => s.sessionKind);
  const set = useUi((s) => s.set);
  const branchId = useUi((s) => s.world?.branchId ?? null);
  const { data } = useWorldControl(worldId, { enabled: sessionKind === 'server' && worldId != null, pollMs: 2500, branchId });

  const spark = useMemo(() => {
    if (!range) return '';
    const [a, b] = range;
    const span = Math.max(1, b - a);
    const bins = Math.max(2, Math.min(120, span + 1));
    const counts = new Array<number>(bins).fill(0);
    for (const [t, n] of session.model.eventCountsByTick) {
      if (t < a || t > b) continue;
      const i = Math.min(bins - 1, Math.floor(((t - a) / span) * bins));
      counts[i] = counts[i]! + n;
    }
    const max = Math.max(1, ...counts);
    return counts.map((c, i) => `${i === 0 ? 'M' : 'L'}${(i / (bins - 1)) * 100},${20 - (c / max) * 18}`).join(' ');
  }, [session, range, version]);

  const posOf = (t: number | null | undefined): number | null => {
    if (!range || t == null) return null;
    const [a, b] = range;
    if (b <= a || t < a || t > b) return null;
    return ((t - a) / (b - a)) * 100;
  };

  const live = reviewTick === null;
  const pending = data.interventions.filter((r) => r.status === 'pending');
  const applied = data.interventions.filter((r) => r.status === 'applied');
  const marks = [
    ...data.checkpoints.slice(-4).map((c) => ({ key: `ck-${c.checkpoint_id}`, at: c.tick, kind: 'ck', title: `checkpoint ${c.label ?? c.checkpoint_id.slice(0, 8)} @ t${c.tick}` })),
    ...applied.slice(-12).map((r) => ({ key: `iv-${r.intervention_id}`, at: r.applied_tick ?? 0, kind: 'iv', title: `${r.intervention_type} applied @ t${r.applied_tick}` })),
    ...pending.map((r) => ({
      key: `pd-${r.intervention_id}`,
      at: r.requested_tick ?? (range ? range[1] : null),
      kind: 'pending',
      title: `${r.intervention_type} pending for t${r.requested_tick ?? 'next boundary'}`,
    })),
  ];
  return (
    <footer className="timeline panel" aria-label="Timeline" data-testid="timeline">
      <button
        type="button"
        className={live ? 'btn btn-live on' : 'btn btn-live'}
        data-testid="btn-live"
        aria-pressed={live}
        onClick={() => set({ reviewTick: null })}
      >
        ● LIVE
      </button>
      <div className="scrubber">
        <svg className="spark" viewBox="0 0 100 20" preserveAspectRatio="none" aria-hidden="true">
          <path d={spark} />
        </svg>
        <input
          type="range"
          aria-label="Review tick"
          data-testid="scrubber"
          min={range?.[0] ?? 0}
          max={range?.[1] ?? 0}
          value={reviewTick ?? range?.[1] ?? 0}
          disabled={!range || range[0] === range[1]}
          onChange={(e) => {
            const t = Number(e.target.value);
            set({ reviewTick: range && t >= range[1] ? null : t });
          }}
        />
        <div className="timeline-marks" aria-hidden="true" data-testid="timeline-marks">
          {marks.map((m) => {
            const left = posOf(m.at);
            if (left == null) return null;
            return <span key={m.key} className={`timeline-mark ${m.kind}`} style={{ left: `${left}%` }} title={m.title} />;
          })}
        </div>
      </div>
      <div className="timeline-meta">
        <span className="num">{range ? `buffer t${range[0]}–t${range[1]}` : 'no frames'}</span>
        <span className="na" data-testid="timeline-meta">
          {data.checkpoints.length} checkpoint(s) · {pending.length} pending · {data.branches.length} branch(es)
        </span>
      </div>
    </footer>
  );
}
