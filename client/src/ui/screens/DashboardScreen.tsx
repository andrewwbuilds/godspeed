import { useMemo } from 'react';
import type {
  AnalyticsPayload,
  AnalyticsKind,
  CommunitiesPayload,
  GenealogyPayload,
  CivilizationDimension,
  Finding,
} from '../../api/analytics';
import { useUi } from '../../state/store';
import { useApp } from '../context';
import { Chart } from '../charts/Chart';
import { DescriptiveBadge, EvidenceBadge, NotDetectedBadge } from '../EvidenceBadge';
import { DataState, Empty, Panel, Unavailable, formatNumber, formatPercent } from '../Panel';
import { ScreenShell, type Entries } from '../ScreenShell';

function downsample<T>(xs: number[], ys: T[], max: number): [number[], T[]] {
  if (xs.length <= max) return [xs, ys];
  const step = xs.length / max;
  const ox: number[] = [];
  const oy: T[] = [];
  for (let i = 0; i < max; i++) {
    const j = Math.min(xs.length - 1, Math.round(i * step));
    ox.push(xs[j]!);
    oy.push(ys[j]!);
  }
  return [ox, oy];
}

function DimensionRow({ d }: { d: CivilizationDimension }) {
  const available = d.status === 'available' && d.value != null;
  const worlds = d.per_world ? Object.keys(d.per_world).length : 0;
  const ci = d.ci95 && d.ci95[0] != null && d.ci95[1] != null ? `[${d.ci95[0]!.toFixed(2)}, ${d.ci95[1]!.toFixed(2)}]` : null;
  return (
    <li className="dim-row" data-testid="dimension" data-name={d.name}>
      <div className="dim-head">
        <span className="dim-name">{d.name.replace(/_/g, ' ')}</span>
        {available ? (
          <span className="num dim-value">{d.value!.toFixed(2)}</span>
        ) : (
          <span className="na dim-value" title={d.reason ?? 'unavailable'}>
            unavailable
          </span>
        )}
      </div>
      {available && (
        <div className="dim-meter" aria-hidden="true">
          <span style={{ width: `${Math.max(0, Math.min(1, d.value!)) * 100}%` }} />
        </div>
      )}
      <div className="dim-meta">
        {available ? (
          <>
            <EvidenceBadge level={d.evidence_level} nUnits={worlds || null} unit="worlds" />
            {ci && <span className="fineprint">{`CI95 ${ci}`}</span>}
            {d.source && <span className="fineprint">{d.source}</span>}
          </>
        ) : (
          <span className="fineprint">{d.reason ?? 'no backing analysis for this store'}</span>
        )}
      </div>
    </li>
  );
}

function FindingCard({ f }: { f: Finding }) {
  const test = f.tests?.[0];
  return (
    <li className="finding-card" data-testid="finding">
      <div className="finding-head">
        <EvidenceBadge level={f.evidence_level} nUnits={test?.n_units ?? null} unit={test?.unit ?? null} />
        <span className="fineprint">
          {f.domain}/{f.kind}
        </span>
        <NotDetectedBadge outcome={f.outcome} />
      </div>
      <p className="finding-claim">{f.claim}</p>
      {test && (
        <p className="fineprint">
          {test.test} · {test.statistic_name} p={test.p_value == null ? '—' : test.p_value.toFixed(3)} · null: {test.null_model}
        </p>
      )}
      {f.limitations && f.limitations.length > 0 && <p className="fineprint limitation">limit: {f.limitations[0]}</p>}
    </li>
  );
}

function CivilisationIndex({ payload }: { payload: AnalyticsPayload }) {
  const civ = payload.civilization;
  const composite = civ?.composite;
  if (!civ || !composite) return <Unavailable reason="analytics payload carries no civilization block" />;
  const dims = civ.dimensions ?? [];
  const missing = new Set(composite.missing ?? []);
  return (
    <div className="civ-index" data-testid="civilization-index">
      <div className="civ-headline">
        <div>
          <span className="civ-value num" data-testid="composite-value">
            {composite.value == null ? 'unavailable' : composite.value.toFixed(3)}
          </span>
          <span className="fineprint">
            {' '}
            composite over {formatPercent(composite.coverage ?? 0)} of dimensions
          </span>
        </div>
        <span className="gameplay-tag" data-testid="gameplay-index-label">
          {composite.label ?? 'gameplay index, not a scientific definition'}
        </span>
      </div>
      <p className="fineprint">{composite.note}</p>
      <div className="civ-weights">
        <span className="label">weights</span>
        <ul>
          {(Object.entries(composite.weights ?? {}) as Array<[string, number]>).map(([k, w]) => (
            <li key={k} className={missing.has(k) ? 'missing' : ''}>
              <span>{k.replace(/_/g, ' ')}</span>
              <span className="num">{w.toFixed(2)}</span>
            </li>
          ))}
        </ul>
      </div>
      <ul className="dim-list">
        {dims.map((d) => (
          <DimensionRow key={d.name} d={d} />
        ))}
      </ul>
    </div>
  );
}

function DashboardBody({ entries }: { entries: Entries }) {
  const series = useApp().session.series;
  useUi((s) => s.dataVersion);
  const [xs, pop] = useMemo(() => {
    const [x, y] = downsample(series.tick, series.population, 600);
    return [x, y];
  }, [series.tick.length, series.population.length, useUi.getState().dataVersion]);
  const [rx, res] = useMemo(() => {
    const idx: number[] = [];
    const vals: Array<number | null> = [];
    for (let i = 0; i < series.tick.length; i++) {
      if (series.resource[i] != null) {
        idx.push(series.tick[i]!);
        vals.push(series.resource[i]!);
      }
    }
    return downsample(idx, vals, 600);
  }, [series.tick.length, series.resource.length, useUi.getState().dataVersion]);

  const popSeries = useMemo(() => [{ label: 'population', data: pop as Array<number | null>, stroke: '#b6ff6a', width: 1.5 }], [pop]);
  const resSeries = useMemo(() => [{ label: 'mean food / cell', data: res, stroke: '#7fd3ff', width: 1.5 }], [res]);

  return (
    <>
      <Panel
        title="Population"
        subtitle="observed, live stream"
        testId="panel-population"
        actions={<DescriptiveBadge label="streamed ticks" />}
      >
        {xs.length === 0 ? (
          <Empty>No frames yet.</Empty>
        ) : (
          <>
            <Chart x={xs} series={popSeries} height={150} xLabel="tick" yFormat={(v) => formatNumber(v)} />
            <p className="fineprint">
              {formatNumber(xs[0])}–{formatNumber(xs[xs.length - 1])} · peak {formatNumber(Math.max(...pop))} · latest{' '}
              {formatNumber(pop[pop.length - 1] ?? 0)}. Sampled from the stream in this browser, not a server-side series.
            </p>
          </>
        )}
      </Panel>

      <Panel title="Resource dynamics" subtitle="first resource channel" testId="panel-resources">
        {rx.length === 0 ? (
          <Unavailable reason="this stream carries no resource grid" testId="resources-unavailable" />
        ) : (
          <>
            <Chart x={rx} series={resSeries} height={150} xLabel="tick" yFormat={(v) => v.toFixed(2)} />
            <p className="fineprint">Mean resource units per cell of channel 1, sampled from the stream.</p>
          </>
        )}
      </Panel>

      <Panel title="Lineage distribution" subtitle="recorded births and deaths" testId="panel-lineages">
        <DataState<GenealogyPayload> entry={entries.genealogy}>
          {(g) => {
            const rows = [...(g.lineages ?? [])].sort((a, b) => b.size - a.size).slice(0, 8);
            if (rows.length === 0) return <Unavailable reason="no lineages in the store" />;
            const max = Math.max(...rows.map((r) => r.size));
            return (
              <>
                <ul className="bar-list">
                  {rows.map((l) => (
                    <li key={`${l.world_id}-${l.root_id}`}>
                      <span className="bar-label">lineage {l.root_id}</span>
                      <span className="bar-track">
                        <span className="bar-fill" style={{ width: `${(l.size / max) * 100}%` }} />
                      </span>
                      <span className="num bar-value">
                        {l.size} · {l.living} living
                      </span>
                    </li>
                  ))}
                </ul>
                <p className="fineprint">
                  {formatNumber(g.lineages?.length)} lineages · {formatNumber(g.worlds?.reduce((a, w) => a + (w.n_extinct ?? 0), 0))} extinct ·{' '}
                  {formatNumber(g.n_agents)} agents over {formatNumber(g.worlds?.length)} world(s)
                </p>
              </>
            );
          }}
        </DataState>
      </Panel>

      <Panel title="Behavioural diversity" subtitle="civilization dimension" testId="panel-diversity">
        <DataState<AnalyticsPayload> entry={entries.analytics}>
          {(a) => {
            const d = a.civilization?.dimensions?.find((x) => x.name === 'behavioral_diversity');
            if (!d) return <Unavailable reason="payload has no behavioural_diversity dimension" />;
            return <ul className="dim-list">{<DimensionRow d={d} />}</ul>;
          }}
        </DataState>
      </Panel>

      <Panel title="Candidate communities" subtitle="interaction graph structure" testId="panel-communities">
        <DataState<CommunitiesPayload> entry={entries.communities}>
          {(c) => {
            const worlds = c.worlds ?? [];
            const findings = Object.entries(c.findings ?? {});
            return (
              <>
                {worlds.length === 0 ? (
                  <Unavailable reason="the server returned no world rows" />
                ) : (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>world</th>
                        <th>agents</th>
                        <th>interactions</th>
                        <th>communities</th>
                        <th>modularity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {worlds.map((w) => (
                        <tr key={w.world_id}>
                          <td>{w.world_id}</td>
                          <td className="num">{formatNumber(w.n_agents)}</td>
                          <td className="num">{formatNumber(w.n_interactions)}</td>
                          <td className="num">{formatNumber(w.n_communities)}</td>
                          <td className="num">{w.modularity == null ? '—' : w.modularity.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                <ul className="chip-list">
                  {findings.map(([k, v]) => (
                    <li key={k} className={v.status === 'ok' ? 'chip' : 'chip chip-na'}>
                      {k.replace(/_/g, ' ')} · {v.status ?? 'unavailable'}
                    </li>
                  ))}
                </ul>
                {c.wording && <p className="fineprint">{c.wording}</p>}
                <p className="fineprint">“Community” is graph clustering of logged interactions, never an alliance.</p>
              </>
            );
          }}
        </DataState>
      </Panel>

      <Panel title="Validated discoveries" subtitle="evidence-bearing findings only" testId="panel-discoveries" className="span-2">
        <DataState<AnalyticsPayload> entry={entries.analytics}>
          {(a) => {
            const findings = a.pipeline?.findings ?? [];
            const validated = findings.filter((f) => f.evidence_level === 'experimentally_validated');
            const byLevel = findings.reduce<Record<string, number>>((acc, f) => {
              const k = f.evidence_level ?? 'none';
              acc[k] = (acc[k] ?? 0) + 1;
              return acc;
            }, {});
            return (
              <>
                {validated.length === 0 ? (
                  <div className="empty-validated" data-testid="no-validated">
                    <strong>No experimentally validated discoveries.</strong>
                    <p className="fineprint">
                      A claim reaches this level only after a controlled intervention (removal / shuffle / substitution / delay
                      against a randomized control). Counts this run: {Object.entries(byLevel).map(([k, v]) => `${v} ${k.replace(/_/g, ' ')}`).join(' · ') || 'no findings'}.
                    </p>
                  </div>
                ) : (
                  <ul className="finding-list">
                    {validated.map((f) => (
                      <FindingCard key={f.id ?? f.claim} f={f} />
                    ))}
                  </ul>
                )}
                {a.pipeline?.multiple_comparisons && <p className="fineprint">correction: {a.pipeline.multiple_comparisons}</p>}
              </>
            );
          }}
        </DataState>
      </Panel>

      <Panel title="Civilization index" subtitle="optional composite for gameplay" testId="panel-civilization" className="span-2">
        <DataState<AnalyticsPayload> entry={entries.analytics}>
          {(a) => <CivilisationIndex payload={a} />}
        </DataState>
      </Panel>
    </>
  );
}

export function DashboardScreen() {
  const kinds: AnalyticsKind[] = ['analytics', 'genealogy', 'communities'];
  return (
    <ScreenShell
      title="Civilization"
      subtitle="population, resources, lineages, behavioural diversity, communities and evidence-bearing discoveries"
      kinds={kinds}
    >
      {(entries) => <DashboardBody entries={entries} />}
    </ScreenShell>
  );
}
