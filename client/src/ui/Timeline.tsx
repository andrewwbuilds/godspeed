import { useMemo } from 'react';
import { useUi } from '../state/store';
import { useApp } from './context';

/**
 * Timeline scrubber skeleton. Scrubs only the client's in-memory tick buffer; checkpoints,
 * branches and server-side replay arrive with the server's replay API.
 */
export function Timeline() {
  const { session } = useApp();
  const range = useUi((s) => s.bufferedRange);
  const reviewTick = useUi((s) => s.reviewTick);
  const version = useUi((s) => s.dataVersion);
  const set = useUi((s) => s.set);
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
  const live = reviewTick === null;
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
      </div>
      <div className="timeline-meta">
        <span className="num">{range ? `buffer t${range[0]}–t${range[1]}` : 'no frames'}</span>
        <span className="na">checkpoints · branches: none yet</span>
      </div>
    </footer>
  );
}
