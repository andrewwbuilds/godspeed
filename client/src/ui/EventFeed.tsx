import { useMemo, useState } from 'react';
import { useUi } from '../state/store';
import { useApp } from './context';
import { EvidenceIcon } from './EvidenceIcon';

const FILTERS = ['all', 'birth', 'death', 'emit', 'give', 'attack', 'consume', 'pickup'] as const;

const GLYPH: Record<string, string> = {
  birth: '✦',
  death: '✕',
  emit: '◌',
  give: '⇢',
  attack: '⚡',
  consume: '•',
  pickup: '▴',
};

export function EventFeed() {
  const { session, renderer } = useApp();
  const version = useUi((s) => s.dataVersion);
  const select = useUi((s) => s.select);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>('all');
  const events = useMemo(
    () => session.model.events.recent(60, filter === 'all' ? undefined : (e) => e.type === filter),
    [session, version, filter],
  );
  return (
    <section className="feed panel" aria-label="Event feed" data-testid="event-feed">
      <div className="panel-head">
        <span className="panel-title">
          Events <EvidenceIcon level="observed" />
        </span>
        <select aria-label="Filter events" value={filter} onChange={(e) => setFilter(e.target.value as (typeof FILTERS)[number])}>
          {FILTERS.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
      </div>
      <ol className="feed-list">
        {events.length === 0 ? <li className="na">No events yet</li> : null}
        {events.map((e) => (
          <li key={e.n} className={`feed-row feed-${e.type}`}>
            <span className="num tick">t{e.tick}</span>
            <span className="glyph" aria-hidden="true">
              {GLYPH[e.type] ?? '·'}
            </span>
            <span className="etype">{e.type}</span>
            {e.agentId !== null ? (
              <button
                type="button"
                className="agent-link"
                onClick={() => {
                  select({ kind: 'agent', id: e.agentId! });
                  if (e.row !== null && e.col !== null) renderer.current?.centerOn(e.col, e.row);
                }}
              >
                #{e.agentId}
              </button>
            ) : null}
            {e.type === 'emit' ? <span className="num dim">sym {String(e.payload.symbol)}</span> : null}
            {e.type === 'death' ? <span className="dim">{String(e.payload.cause ?? '')}</span> : null}
            {e.targetId !== null && e.type !== 'birth' ? <span className="dim">→ #{e.targetId}</span> : null}
            {e.type === 'birth' && e.targetId !== null ? <span className="dim">of #{e.targetId}</span> : null}
          </li>
        ))}
      </ol>
    </section>
  );
}
