import { useMemo } from 'react';
import type { CommunicationPayload, Finding, StatTest } from '../../api/analytics';
import { DescriptiveBadge, EvidenceBadge, NotDetectedBadge } from '../EvidenceBadge';
import { DataState, Empty, Panel, Unavailable, formatBits, formatNumber, formatP } from '../Panel';
import { ScreenShell, type Entries } from '../ScreenShell';

function aggregateFrequencies(p: CommunicationPayload): Array<{ symbol: string; count: number }> {
  const totals = new Map<string, number>();
  for (const w of Object.values(p.symbols?.per_world ?? {})) {
    for (const [s, c] of Object.entries(w.frequencies ?? {})) totals.set(s, (totals.get(s) ?? 0) + c);
  }
  return [...totals.entries()].map(([symbol, count]) => ({ symbol, count })).sort((a, b) => a.symbol.localeCompare(b.symbol, undefined, { numeric: true }));
}

function MinullPlot({ tests, worlds }: { tests: Array<{ label: string; observed: number | null; nullMean: number | null; p: number | null; nUnits: number | null }>; worlds: number }) {
  const values = tests.flatMap((t) => [t.observed ?? 0, t.nullMean ?? 0]);
  const max = Math.max(0.001, ...values) * 1.1;
  const rowH = 34;
  const H = tests.length * rowH + 22;
  return (
    <svg className="mi-null" viewBox={`0 0 320 ${H}`} role="img" aria-label="Observed mutual information against the null mean">
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <g key={f}>
          <line x1={80 + f * 220} y1={4} x2={80 + f * 220} y2={H - 18} className="grid" />
          <text x={80 + f * 220} y={H - 6} className="tick" textAnchor="middle">
            {(f * max).toFixed(1)}
          </text>
        </g>
      ))}
      {tests.map((t, i) => {
        const y = 16 + i * rowH;
        return (
          <g key={t.label} data-testid="mi-row">
            <text x={0} y={y + 4} className="lbl">
              {t.label}
            </text>
            <line x1={80} y1={y} x2={80 + ((t.nullMean ?? 0) / max) * 220} y2={y} className="null-line" />
            <circle cx={80 + ((t.nullMean ?? 0) / max) * 220} cy={y} r={3.2} className="null-dot">
              <title>null mean {formatBits(t.nullMean)}</title>
            </circle>
            <circle cx={80 + ((t.observed ?? 0) / max) * 220} cy={y} r={4.6} className="obs-dot">
              <title>observed {formatBits(t.observed)} · p={formatP(t.p)}</title>
            </circle>
            <text x={304} y={y + 4} className="tick" textAnchor="end">
              p={formatP(t.p)}
            </text>
          </g>
        );
      })}
      <text x={80} y={H - 18} className="tick">
        0
      </text>
      <text x={300} y={H - 18} className="tick" textAnchor="end">
        {max.toFixed(1)} bits
      </text>
      <text x={0} y={H - 18} className="tick">
        {worlds} world(s)
      </text>
    </svg>
  );
}

function TestLine({ t }: { t: StatTest }) {
  return (
    <p className="fineprint">
      {t.test} · {t.statistic_name}: {t.statistic == null ? '—' : t.statistic.toFixed(3)} · null: {t.null_model} ·{' '}
      p={formatP(t.p_value)} · n={t.n_units} {t.unit}
      {t.effect_size?.value != null ? ` · z=${t.effect_size.value.toFixed(2)}` : ''}
    </p>
  );
}

function TemporalCard({ f, title }: { f?: Finding; title: string }) {
  if (!f) return <Unavailable reason={`no ${title} result in payload`} />;
  return (
    <div className="finding-card" data-testid="temporal-finding">
      <div className="finding-head">
        <span className="label">{title}</span>
        <EvidenceBadge level={f.evidence_level} nUnits={f.tests?.[0]?.n_units ?? null} unit={f.tests?.[0]?.unit ?? null} />
        <NotDetectedBadge outcome={f.outcome} />
      </div>
      <p className="finding-claim">{f.claim}</p>
      {(f.tests ?? []).map((t, i) => (
        <TestLine key={i} t={t} />
      ))}
      {(f.limitations ?? []).map((l, i) => (
        <p key={i} className="fineprint limitation">
          limit: {l}
        </p>
      ))}
    </div>
  );
}

function CommunicationBody({ entries }: { entries: Entries }) {
  const p = entries.communications.payload as CommunicationPayload;
  const freqs = useMemo(() => aggregateFrequencies(p), [p]);
  const total = freqs.reduce((a, f) => a + f.count, 0);
  const maxF = Math.max(1, ...freqs.map((f) => f.count));
  const perWorld = p.symbols?.per_world ?? {};
  const miMetrics =
    ((p.temporal?.circular_null?.metrics as { per_world?: Array<{ world_id: number; bigram_mi_bits?: number; null_mean_bits?: number }> } | undefined)?.per_world) ?? [];
  const circTest = p.temporal?.circular_null?.tests?.[0];
  const miTests = miMetrics.map((m) => ({
    label: `world ${m.world_id}`,
    observed: m.bigram_mi_bits ?? null,
    nullMean: m.null_mean_bits ?? null,
    p: circTest?.p_value ?? null,
    nUnits: circTest?.n_units ?? null,
  }));
  const findings = p.findings ?? [];
  const hasProtocol = findings.some((f) => /protocol/i.test(f.kind ?? '') || /protocol/i.test(f.claim ?? ''));
  return (
    <>
      <Panel
        title="candidate signaling protocol"
        subtitle="status derived from the payload only"
        testId="comm-protocol"
        className="span-2"
      >
        <div className="protocol-banner">
          <span className={`protocol-state ${hasProtocol ? 'candidate' : 'none'}`}>{hasProtocol ? 'candidate' : 'not established'}</span>
          <p>
            {hasProtocol
              ? 'The analytics engine returned a candidate-protocol finding. That is a statistical candidate, not evidence of meaning; only a controlled channel intervention can promote it.'
              : 'No candidate-protocol finding was returned. Symbols being non-random or temporally dependent is not communication; the payload does not support the label.'}
          </p>
        </div>
        {findings.length === 0 ? (
          <Unavailable reason="no communication findings in this payload" />
        ) : (
          <ul className="finding-list">
            {findings.map((f) => (
              <li key={f.id ?? f.claim} className="finding-card">
                <div className="finding-head">
                  <EvidenceBadge level={f.evidence_level} nUnits={f.tests?.[0]?.n_units ?? null} unit={f.tests?.[0]?.unit ?? null} />
                  <span className="fineprint">{f.kind}</span>
                  <NotDetectedBadge outcome={f.outcome} />
                </div>
                <p className="finding-claim">{f.claim}</p>
                {(f.tests ?? []).slice(0, 2).map((t, i) => (
                  <TestLine key={i} t={t} />
                ))}
              </li>
            ))}
          </ul>
        )}
        <p className="fineprint">
          cue: {p.cue?.status ?? 'unavailable'} · {p.cue?.cic_note ?? 'no cue estimate in payload'}
          {p.cue?.requires_policy_reevaluation ? ' · requires policy re-evaluation' : ''}
        </p>
      </Panel>

      <Panel
        title="Symbol frequencies"
        subtitle={`${formatNumber(p.symbols?.n_messages)} messages · ${formatNumber(Object.keys(perWorld).length)} world(s)`}
        testId="symbol-frequencies"
        actions={<DescriptiveBadge label="recorded emits" />}
      >
        {freqs.length === 0 ? (
          <Empty>No emission events.</Empty>
        ) : (
          <>
            <ul className="bar-list symbols">
              {freqs.map((f) => (
                <li key={f.symbol}>
                  <span className="bar-label">#{f.symbol}</span>
                  <span className="bar-track">
                    <span className="bar-fill" style={{ width: `${(f.count / maxF) * 100}%` }} />
                  </span>
                  <span className="num bar-value">{((f.count / total) * 100).toFixed(2)}%</span>
                </li>
              ))}
            </ul>
            <table className="data-table">
              <thead>
                <tr>
                  <th>world</th>
                  <th>senders</th>
                  <th>entropy (MM)</th>
                  <th>entropy (plug-in)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(perWorld).map(([wid, w]) => (
                  <tr key={wid}>
                    <td>{wid}</td>
                    <td className="num">{formatNumber(w.n_senders)}</td>
                    <td className="num">{formatBits(w.entropy_bits_mm)}</td>
                    <td className="num">{formatBits(w.entropy_bits_plugin)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="fineprint">Uniform symbols across {freqs.length} symbols would give log2({freqs.length}) ≈ {(Math.log2(freqs.length)).toFixed(2)} bits. Entropy alone says nothing about meaning.</p>
          </>
        )}
      </Panel>

      <Panel title="MI vs null" subtitle="bigram mutual information against each null model" testId="mi-null-panel">
        {miTests.length === 0 ? (
          <Unavailable reason="no per-world MI metrics in payload" />
        ) : (
          <>
            <MinullPlot tests={miTests} worlds={miTests.length} />
            <p className="fineprint">Hollow dot = null mean, filled dot = observed I(sₜ; sₜ₊₁). Close values mean the “signal” is what the null model already produces.</p>
          </>
        )}
      </Panel>

      <Panel title="Sender → receiver graph" subtitle="addressed messages only" testId="sender-receiver">
        {(p.sender_receiver_graph?.n_edges ?? 0) === 0 ? (
          <Unavailable reason="0 edges: this store has broadcast emits and no addressed messages (a receiver is never recorded)" />
        ) : (
          <>
            <p className="num">
              {formatNumber(p.sender_receiver_graph?.n_edges)} edges between {formatNumber(new Set((p.sender_receiver_graph?.edges ?? []).map((e) => JSON.stringify(e))).size)} edges
            </p>
            <table className="data-table">
              <thead>
                <tr>
                  <th>source</th>
                  <th>target</th>
                  <th>weight</th>
                </tr>
              </thead>
              <tbody>
                {(p.sender_receiver_graph?.edges ?? []).slice(0, 50).map((e, i) => (
                  <tr key={i}>
                    <td className="num">{String((e as Record<string, unknown>).source ?? (e as Record<string, unknown>).src ?? '—')}</td>
                    <td className="num">{String((e as Record<string, unknown>).target ?? (e as Record<string, unknown>).dst ?? '—')}</td>
                    <td className="num">{String((e as Record<string, unknown>).weight ?? '—')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </Panel>

      <Panel title="Response latency" subtitle="receiver behaviour change after a message" testId="response-latency">
        {p.response_latency?.status === 'ok' ? (
          <p className="num">{JSON.stringify(p.response_latency)}</p>
        ) : (
          <Unavailable reason={p.response_latency?.reason ?? 'the payload returned no latency result (status ' + (p.response_latency?.status ?? 'missing') + ')'} />
        )}
      </Panel>

      <Panel title="Temporal dependence" subtitle="screening tests, not communication" testId="temporal-dependence">
        <TemporalCard f={p.temporal?.circular_null} title="circular null" />
        <TemporalCard f={p.temporal?.iid_null} title="i.i.d. null" />
        <p className="fineprint">autocorrelation-sensitive: {String(p.temporal?.autocorrelation_sensitive ?? '—')}</p>
      </Panel>

      <Panel title="Cross-population" subtitle="needs independent worlds" testId="cross-population">
        {p.cross_population?.status === 'ok' ? (
          <pre className="json-block">{JSON.stringify(p.cross_population, null, 1)}</pre>
        ) : (
          <Unavailable reason={p.cross_population?.reason ?? 'no cross-population comparison in payload'} />
        )}
      </Panel>
    </>
  );
}

export function CommunicationScreen() {
  return (
    <ScreenShell
      title="Communication"
      subtitle="symbol frequencies, entropy, mutual information against explicit nulls, and the exact status of any candidate signalling protocol"
      kinds={['communications']}
    >
      {(entries) =>
        entries.communications.state === 'ok' && entries.communications.payload ? (
          <CommunicationBody entries={entries} />
        ) : (
          <Panel title="Communication analysis" subtitle="what this screen needs" testId="comm-empty" className="span-2">
            <DataState<CommunicationPayload> entry={entries.communications}>{() => null}</DataState>
            <p className="fineprint">
              This screen plots symbol frequencies and entropy, observed mutual information against each null model, the
              sender→receiver graph, response latency and every communication finding with its evidence level. It shows
              nothing until the server’s analytics engine returns a payload for this branch.
            </p>
            <p className="fineprint">No zero is shown for a missing metric.</p>
          </Panel>
        )
      }
    </ScreenShell>
  );
}
