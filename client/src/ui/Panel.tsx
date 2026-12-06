import type { ReactNode } from 'react';
import type { KindEntry } from '../api/analyticsStore';

export function Panel({
  title,
  subtitle,
  actions,
  children,
  className = '',
  testId,
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  testId?: string;
}) {
  return (
    <section className={`panel data-panel ${className}`} data-testid={testId}>
      <div className="panel-head">
        <div className="panel-title-group">
          <span className="panel-title">{title}</span>
          {subtitle && <span className="panel-sub">{subtitle}</span>}
        </div>
        {actions && <div className="panel-actions">{actions}</div>}
      </div>
      <div className="data-panel-body">{children}</div>
    </section>
  );
}

/** Never renders a zero for a missing metric: unavailable is its own state. */
export function Unavailable({ reason, testId = 'unavailable' }: { reason?: string | null; testId?: string }) {
  return (
    <div className="unavailable" data-testid={testId}>
      <span className="unavailable-tag">unavailable</span>
      <span className="unavailable-reason">{reason ?? 'the server returned no data and no reason'}</span>
    </div>
  );
}

export function Empty({ children = 'No rows.' }: { children?: ReactNode }) {
  return <p className="na data-empty">{children}</p>;
}

export function Loading({ label = 'computing…' }: { label?: string }) {
  return <p className="na data-loading">{label}</p>;
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="data-error" role="alert">
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="btn btn-small" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

/**
 * Renders the common states of one analytics domain: loading, error (with the server message),
 * unavailable (with the server's reason) and ok. `children` only ever sees the ok payload.
 */
export function DataState<T>({
  entry,
  onRetry,
  children,
  loadingLabel,
}: {
  entry: KindEntry;
  onRetry?: () => void;
  children: (payload: T) => ReactNode;
  loadingLabel?: string;
}) {
  if (entry.state === 'loading' && entry.payload === null) return <Loading label={loadingLabel} />;
  if (entry.state === 'error') return <ErrorState message={entry.error ?? 'analytics failed'} onRetry={onRetry} />;
  if (entry.state === 'unavailable') return <Unavailable reason={entry.reason} />;
  if (entry.payload == null) return <Loading label={loadingLabel} />;
  return <>{children(entry.payload as T)}</>;
}

export function formatNumber(n: number | null | undefined, digits = 0): string {
  if (n == null || !Number.isFinite(n)) return '—';
  return n.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function formatPercent(n: number | null | undefined, digits = 0): string {
  if (n == null || !Number.isFinite(n)) return '—';
  return `${(n * 100).toFixed(digits)}%`;
}

export function formatBits(n: number | null | undefined): string {
  if (n == null || !Number.isFinite(n)) return '—';
  return `${n.toFixed(3)} bits`;
}

export function formatP(p: number | null | undefined): string {
  if (p == null || !Number.isFinite(p)) return '—';
  if (p < 0.001) return p.toExponential(1);
  return p.toFixed(3);
}

export function shortId(id: string, n = 8): string {
  return id.length > n ? `${id.slice(0, n)}…` : id;
}
