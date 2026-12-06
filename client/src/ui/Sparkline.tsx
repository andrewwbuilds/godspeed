import type { SeriesPoint } from '../api/replay';

/** Minimal SVG line for a metric series. Renders nothing when there are no points. */
export function Sparkline({
  points,
  width = 120,
  height = 28,
  color = 'var(--accent)',
  label,
}: {
  points: SeriesPoint[];
  width?: number;
  height?: number;
  color?: string;
  label?: string;
}) {
  const values = points.filter((p): p is { tick: number; value: number } => p.value != null);
  if (values.length < 2) return <span className="na">no series</span>;
  const t0 = values[0]!.tick;
  const t1 = values[values.length - 1]!.tick;
  const span = Math.max(1, t1 - t0);
  const lo = Math.min(...values.map((p) => p.value));
  const hi = Math.max(...values.map((p) => p.value));
  const range = hi - lo || 1;
  const path = values
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${((p.tick - t0) / span) * width},${height - ((p.value - lo) / range) * (height - 2) - 1}`)
    .join(' ');
  return (
    <svg className="sparkline" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label ?? 'series'}>
      <path d={path} fill="none" stroke={color} strokeWidth={1.4} />
    </svg>
  );
}
