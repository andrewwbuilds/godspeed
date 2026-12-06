import type { ReactNode } from 'react';
import type { AnalyticsKind } from '../api/analytics';
import { refreshKinds, useAnalyticsData, type KindEntry } from '../api/analyticsStore';
import { useUi } from '../state/store';
import { useApp } from './context';
import { EvidenceLegend } from './EvidenceIcon';
import { ProvenanceStrip } from './ProvenanceStrip';

export type Entries = Record<AnalyticsKind, KindEntry>;

function lastComputed(entries: Entries): string {
  const stamps = Object.values(entries)
    .map((e) => e.fetchedAt)
    .filter((t): t is number => typeof t === 'number');
  if (stamps.length === 0) return 'not computed yet';
  const newest = new Date(Math.max(...stamps));
  return `computed ${newest.toLocaleTimeString('en-US', { hour12: false })}`;
}

export function ScreenShell({
  title,
  subtitle,
  kinds,
  children,
  onDisconnect,
  pollMs = 20_000,
}: {
  title: string;
  subtitle?: ReactNode;
  kinds: AnalyticsKind[];
  children: (entries: Entries) => ReactNode;
  onDisconnect?: () => void;
  pollMs?: number;
}) {
  const app = useApp();
  const closeSession = onDisconnect ?? app.disconnect;
  const sessionKind = useUi((s) => s.sessionKind);
  const world = useUi((s) => s.world);
  const { entries, worldId } = useAnalyticsData(kinds, { pollMs });
  const attached = sessionKind === 'server' && worldId !== null;

  return (
    <main className="analytics-screen" data-testid={`analytics-${title.toLowerCase().replace(/[^a-z]+/g, '-')}`}>
      <header className="screen-head">
        <div className="screen-head-text">
          <h1>{title}</h1>
          {subtitle && <p className="screen-sub">{subtitle}</p>}
        </div>
        <div className="screen-head-actions">
          <span className="fineprint" data-testid="analytics-updated">
            {attached ? lastComputed(entries) : 'no server world'}
          </span>
          <button
            type="button"
            className="btn btn-small"
            data-testid="analytics-refresh"
            disabled={!attached}
            onClick={() => refreshKinds(kinds)}
          >
            Recompute
          </button>
        </div>
      </header>
      <ProvenanceStrip />

      {!attached ? (
        <section className="panel data-panel standalone-note" data-testid="no-server-world">
          <div className="data-panel-body">
            <p>
              <strong>These screens read the simulation server’s analytics endpoints.</strong> The current session is the
              local in-browser fixture, which has no event store, so nothing can be computed from it. Create or attach a
              world (the adapters are MOCK and the data is labelled SYNTHETIC) to populate this screen.
            </p>
            <p className="fineprint">GET /worlds/&#123;id&#125;/analytics|genealogy|communications|communities|technologies</p>
            {closeSession && (
              <button type="button" className="btn" data-testid="open-connect" onClick={closeSession}>
                Open the connection screen
              </button>
            )}
          </div>
        </section>
      ) : (
        <div className="screen-body">{children(entries)}</div>
      )}

      <footer className="screen-foot">
        <span className="label">evidence levels</span>
        <EvidenceLegend />
        <span className="fineprint">
          {world?.mock || !world ? 'Synthetic data: hypotheses about mechanism can be formed here but nothing shown is a published result.' : ''}
        </span>
      </footer>
    </main>
  );
}
