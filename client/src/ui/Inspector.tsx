import { useMemo } from 'react';
import { hex, lineageColor } from '../render/palette';
import { useUi } from '../state/store';
import type { AgentDetail, RegionDetail } from '../world/WorldModel';
import { useApp } from './context';
import { EvidenceIcon } from './EvidenceIcon';

function Bar({ label, value }: { label: string; value: number | null }) {
  return (
    <div className="bar-row">
      <span className="label">{label}</span>
      {value === null ? (
        <span className="na">not reported</span>
      ) : (
        <>
          <span className="bar" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={1} aria-valuenow={Number(value.toFixed(3))}>
            <span className="bar-fill" style={{ width: `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%` }} />
          </span>
          <span className="num">{value.toFixed(2)}</span>
        </>
      )}
    </div>
  );
}

function AgentLink({ id }: { id: number }) {
  const select = useUi((s) => s.select);
  return (
    <button type="button" className="agent-link" onClick={() => select({ kind: 'agent', id })}>
      #{id}
    </button>
  );
}

function compressActions(list: AgentDetail['recentActions']): { action: string; n: number; from: number; to: number }[] {
  const out: { action: string; n: number; from: number; to: number }[] = [];
  for (const a of list) {
    const last = out[out.length - 1];
    if (last && last.action === a.action) {
      last.n++;
      last.from = a.tick;
    } else out.push({ action: a.action, n: 1, from: a.tick, to: a.tick });
  }
  return out;
}

function AgentPanel({ d }: { d: AgentDetail }) {
  const { renderer } = useApp();
  const follow = useUi((s) => s.follow);
  const set = useUi((s) => s.set);
  const focus = useUi((s) => s.overlays.lineageFocus);
  const setOverlay = useUi((s) => s.setOverlay);
  const parent = d.parent;
  return (
    <div className="inspector-body" data-testid="inspector-agent">
      <div className="insp-title">
        <span className="swatch" style={{ background: d.lineage !== null ? hex(lineageColor(d.lineage)) : '#888' }} aria-hidden="true" />
        <h2>
          Agent <span className="num" data-testid="inspector-agent-id">#{d.id}</span>
        </h2>
        <span className={d.alive ? 'pill pill-alive' : 'pill pill-dead'}>{d.alive ? 'alive' : 'not present'}</span>
      </div>
      <div className="insp-actions">
        <button type="button" className="btn btn-small" aria-pressed={follow} data-testid="btn-follow" onClick={() => set({ follow: !follow })} disabled={!d.alive}>
          {follow ? 'Following' : 'Follow (F)'}
        </button>
        <button
          type="button"
          className="btn btn-small"
          disabled={!d.alive}
          onClick={() => {
            if (d.row !== null && d.col !== null) renderer.current?.centerOn(d.col, d.row);
          }}
        >
          Center
        </button>
        <button type="button" className="btn btn-small" aria-pressed={focus} onClick={() => setOverlay('lineageFocus', !focus)} disabled={d.lineage === null}>
          Isolate lineage (L)
        </button>
      </div>
      <section>
        <h3>Identity</h3>
        <dl className="kv">
          <dt>persistent id</dt>
          <dd className="num">{d.id}</dd>
          <dt>age</dt>
          <dd className="num">{d.age !== null ? `${d.age} ticks` : 'not reported'}</dd>
          <dt>lineage</dt>
          <dd className="num">{d.lineage !== null ? `L${d.lineage}` : 'unknown'}</dd>
          <dt>parent</dt>
          <dd>{parent === undefined ? <span className="na">birth not observed</span> : parent === null ? <span className="na">none (founder)</span> : <AgentLink id={parent} />}</dd>
          <dt>children</dt>
          <dd>
            {d.children.length === 0 ? (
              <span className="na">none observed</span>
            ) : (
              <span className="links">
                {d.children.slice(0, 12).map((c) => (
                  <AgentLink key={c} id={c} />
                ))}
                {d.children.length > 12 ? <span className="na"> +{d.children.length - 12}</span> : null}
              </span>
            )}
          </dd>
          <dt>descendants</dt>
          <dd className="num">{d.descendants} observed</dd>
          <dt>position</dt>
          <dd className="num" data-testid="inspector-position">
            {d.row !== null && d.col !== null ? `r ${d.row.toFixed(2)} · c ${d.col.toFixed(2)}` : '—'}
          </dd>
          {d.death ? (
            <>
              <dt>died</dt>
              <dd className="num">
                tick {d.death.tick} · {d.death.cause}
              </dd>
            </>
          ) : null}
        </dl>
      </section>
      <section>
        <h3>Physiology</h3>
        <Bar label="energy" value={d.energy} />
        <Bar label="hydration" value={d.hydration} />
        <Bar label="health" value={d.health} />
      </section>
      <section>
        <h3>Inventory</h3>
        {d.inventory.length === 0 ? (
          <p className="na">not reported</p>
        ) : (
          <ul className="inventory">
            {d.inventory.map((it) => (
              <li key={it.name}>
                <span>{it.name}</span>
                <span className="num">{it.amount}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
      <section>
        <h3>
          Recent actions <EvidenceIcon level="observed" />
        </h3>
        {d.recentActions.length === 0 ? (
          <p className="na">none in buffer</p>
        ) : (
          <ol className="actions">
            {compressActions(d.recentActions)
              .slice(0, 8)
              .map((a) => (
                <li key={`${a.to}-${a.action}`}>
                  <span className="num tick">t{a.to}</span>
                  <span className="act">{a.action}</span>
                  {a.n > 1 ? <span className="num dim">×{a.n}</span> : null}
                </li>
              ))}
          </ol>
        )}
      </section>
      <section>
        <h3>
          Communication <EvidenceIcon level="observed" />
        </h3>
        <p className="fineprint">Symbol indices are arbitrary tokens. No meaning is implied or inferred here.</p>
        {d.communication.length === 0 ? (
          <p className="na">no emissions observed</p>
        ) : (
          <ol className="events-mini">
            {d.communication.slice(0, 10).map((e) => (
              <li key={e.n}>
                <span className="num tick">t{e.tick}</span> emitted symbol <span className="num sym">#{String(e.payload.symbol ?? '?')}</span>
              </li>
            ))}
          </ol>
        )}
      </section>
      <section>
        <h3>
          Interactions <EvidenceIcon level="observed" />
        </h3>
        {d.interactions.length === 0 ? (
          <p className="na">none observed</p>
        ) : (
          <ol className="events-mini">
            {d.interactions.slice(0, 10).map((e) => {
              const outgoing = e.agentId === d.id;
              const other = outgoing ? e.targetId : e.agentId;
              return (
                <li key={e.n}>
                  <span className="num tick">t{e.tick}</span> {e.type} {outgoing ? '→' : '←'} {other !== null ? <AgentLink id={other} /> : '—'}
                </li>
              );
            })}
          </ol>
        )}
      </section>
    </div>
  );
}

function RegionPanel({ d }: { d: RegionDetail }) {
  return (
    <div className="inspector-body" data-testid="inspector-region">
      <div className="insp-title">
        <h2>Region</h2>
      </div>
      <dl className="kv">
        <dt>bounds</dt>
        <dd className="num">
          r {d.r0}–{d.r1} · c {d.c0}–{d.c1}
        </dd>
        <dt>cells</dt>
        <dd className="num">{d.cells}</dd>
        <dt>agents</dt>
        <dd className="num" data-testid="region-agents">
          {d.agents}
        </dd>
      </dl>
      <section>
        <h3>Terrain</h3>
        <ul className="inventory">
          {d.terrain.slice(0, 6).map((t) => (
            <li key={t.name}>
              <span>{t.name}</span>
              <span className="num">{(t.fraction * 100).toFixed(0)}%</span>
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3>Mean resources</h3>
        <ul className="inventory">
          {d.resources.map((r) => (
            <li key={r.name}>
              <span>{r.name}</span>
              <span className="num">{r.mean.toFixed(3)}</span>
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3>Lineages present</h3>
        <ul className="inventory">
          {d.lineages.slice(0, 8).map((l) => (
            <li key={l.lineage}>
              <span>
                <span className="swatch swatch-inline" style={{ background: hex(lineageColor(l.lineage)) }} aria-hidden="true" />L{l.lineage}
              </span>
              <span className="num">{l.count}</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

export function Inspector() {
  const { session } = useApp();
  const selection = useUi((s) => s.selection);
  const version = useUi((s) => s.dataVersion);
  const reviewTick = useUi((s) => s.reviewTick);
  const select = useUi((s) => s.select);
  const content = useMemo(() => {
    const m = session.model;
    if (!selection) return null;
    if (selection.kind === 'agent') return <AgentPanel d={m.agentDetail(selection.id, reviewTick)} />;
    if (selection.kind === 'region') {
      const d = m.regionDetail(selection.r0, selection.c0, selection.r1, selection.c1, reviewTick);
      return d ? <RegionPanel d={d} /> : null;
    }
    const o = m.objects;
    if (!o) return null;
    const k = Array.prototype.indexOf.call(o.ids, selection.id) as number;
    if (k < 0) return null;
    return (
      <div className="inspector-body" data-testid="inspector-object">
        <div className="insp-title">
          <h2>
            Object <span className="num">#{selection.id}</span>
          </h2>
        </div>
        <dl className="kv">
          <dt>kind</dt>
          <dd>{o.kindNames[o.kind[k]!] ?? `kind ${o.kind[k]}`}</dd>
          <dt>position</dt>
          <dd className="num">
            r {o.row[k]!.toFixed(1)} · c {o.col[k]!.toFixed(1)}
          </dd>
        </dl>
      </div>
    );
  }, [session, selection, version, reviewTick]);
  return (
    <aside className="inspector panel" aria-label="Inspector" data-testid="inspector">
      <div className="panel-head">
        <span className="panel-title">Inspector</span>
        {selection ? (
          <button type="button" className="btn btn-ghost" onClick={() => select(null)} aria-label="Clear selection">
            ✕
          </button>
        ) : null}
      </div>
      {content ?? (
        <div className="inspector-empty">
          <p>Click an agent or object to inspect it. Shift-drag to select a region.</p>
          <p className="fineprint">Only permitted observable state is shown. Policy parameters and training internals are never exposed here.</p>
        </div>
      )}
    </aside>
  );
}
