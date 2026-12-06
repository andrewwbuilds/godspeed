import type { AssemblyDesign, TechnologiesPayload } from '../../api/analytics';
import { DescriptiveBadge, EvidenceBadge, NotDetectedBadge } from '../EvidenceBadge';
import { DataState, Empty, Panel, Unavailable, formatNumber, formatP, shortId } from '../Panel';
import { ScreenShell } from '../ScreenShell';

function DesignRow({ d }: { d: AssemblyDesign }) {
  return (
    <tr data-testid="design-row">
      <td className="num" title={d.design_id}>
        {shortId(d.design_id, 10)}
      </td>
      <td className="num">{d.n_parts}</td>
      <td className="num">{d.n_types}</td>
      <td className="num">{d.n_edges}</td>
      <td className="num">{d.n_cycles}</td>
      <td className="num">{formatNumber(d.n_assemblies)}</td>
      <td className="num">{d.n_worlds}</td>
      <td className="num">{d.mean_lifetime == null ? '—' : d.mean_lifetime.toFixed(0)}</td>
      <td>{d.recurring ? <span className="chip">recurring</span> : <span className="chip chip-na">single</span>}</td>
    </tr>
  );
}

function TechnologyBody({ p }: { p: TechnologiesPayload }) {
  const designs = [...(p.designs ?? [])].sort((a, b) => Number(b.recurring) - Number(a.recurring) || b.n_assemblies - a.n_assemblies);
  const findings = p.findings ?? [];
  const recurring = designs.filter((d) => d.recurring);
  const crossWorld = designs.filter((d) => d.cross_world);
  const functional = findings.find((f) => /functional_association|functional_benefit|with_without/i.test(`${f.kind} ${f.claim}`));
  return (
    <>
      <Panel
        title="assemblies"
        subtitle={`${formatNumber(p.n_assemblies)} assemblies · ${designs.length} canonical designs`}
        testId="assembly-summary"
        className="span-2"
        actions={<DescriptiveBadge label="attach/detach events" />}
      >
        <div className="stat-row">
          <div>
            <span className="stat-value num">{formatNumber(p.n_assemblies)}</span>
            <span className="label">assemblies</span>
          </div>
          <div>
            <span className="stat-value num">{recurring.length}</span>
            <span className="label">recurring designs</span>
          </div>
          <div>
            <span className="stat-value num">{crossWorld.length}</span>
            <span className="label">cross-world designs</span>
          </div>
          <div>
            <span className="stat-value num">{designs.reduce((a, d) => a + d.n_cycles, 0)}</span>
            <span className="label">cycles</span>
          </div>
        </div>
        <p className="fineprint">
          A design id is a Weisfeiler–Lehman hash refined by an isomorphism check: two assemblies share an id only if their
          typed part graphs are isomorphic. Multi-component structure alone is <em>not</em> technology.
        </p>
      </Panel>

      <Panel title="Findings" subtitle="evidence exactly as the payload states it" testId="tech-findings" className="span-2">
        {findings.length === 0 ? (
          <Unavailable reason="no assembly findings returned" />
        ) : (
          <ul className="finding-list">
            {findings.map((f) => {
              const t = f.tests?.[0];
              return (
                <li key={f.id ?? f.claim} className="finding-card">
                  <div className="finding-head">
                    <EvidenceBadge level={f.evidence_level} nUnits={t?.n_units ?? null} unit={t?.unit ?? null} />
                    <span className="fineprint">{f.kind}</span>
                    <NotDetectedBadge outcome={f.outcome} />
                  </div>
                  <p className="finding-claim">{f.claim}</p>
                  {t && (
                    <p className="fineprint">
                      {t.test} · {t.statistic_name}: {t.statistic == null ? '—' : t.statistic.toFixed(2)} · null: {t.null_model} · p={formatP(t.p_value)}
                    </p>
                  )}
                  {(f.limitations ?? []).map((l, i) => (
                    <p key={i} className="fineprint limitation">
                      limit: {l}
                    </p>
                  ))}
                </li>
              );
            })}
          </ul>
        )}
        {functional ? (
          <div className="functional-banner ok">
            functional comparison supplied by the payload — see the finding above
          </div>
        ) : (
          <div className="functional-banner none" data-testid="functional-unavailable">
            <strong>Functional benefit: not measured.</strong> The payload contains no with/without comparison (assemblies with and
            without the design), so no functional advantage is claimed or shown. A yield difference would still be a
            “functional association”, not a validated tool.
          </div>
        )}
      </Panel>

      <Panel title="Canonical designs" subtitle="hash · structure · recurrence" testId="design-table" className="span-2">
        {designs.length === 0 ? (
          <Empty>No assemblies in this store.</Empty>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>design</th>
                  <th>parts</th>
                  <th>types</th>
                  <th>edges</th>
                  <th>cycles</th>
                  <th>instances</th>
                  <th>worlds</th>
                  <th>mean life</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {designs.slice(0, 100).map((d) => (
                  <DesignRow key={d.design_id} d={d} />
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="fineprint">Persistence is the mean lifetime of the built assembly in ticks; censored assemblies (still built at the end) are included in the fixture’s world summary.</p>
      </Panel>

      <Panel title="Per-world persistence" subtitle="assembly lifecycles" testId="tech-worlds">
        {(p.worlds ?? []).length === 0 ? (
          <Empty>No world rows.</Empty>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>world</th>
                <th>assemblies</th>
                <th>designs</th>
                <th>mean parts</th>
                <th>median life</th>
                <th>censored</th>
              </tr>
            </thead>
            <tbody>
              {(p.worlds ?? []).map((w) => (
                <tr key={w.world_id}>
                  <td>{w.world_id}</td>
                  <td className="num">{formatNumber(w.n_assemblies)}</td>
                  <td className="num">{formatNumber(w.n_designs)}</td>
                  <td className="num">{w.mean_parts == null ? '—' : w.mean_parts.toFixed(1)}</td>
                  <td className="num">{w.median_lifetime == null ? '—' : w.median_lifetime.toFixed(0)}</td>
                  <td className="num">{w.frac_censored == null ? '—' : `${(w.frac_censored * 100).toFixed(0)}%`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Panel>

      <Panel title="Duplicate designs" subtitle="identical canonical graphs in one world" testId="tech-duplicates">
        {(p.duplicates ?? []).length === 0 ? (
          <Empty>No duplicate designs.</Empty>
        ) : (
          <ul className="dup-list">
            {(p.duplicates ?? []).slice(0, 20).map((d) => (
              <li key={`${d.world_id}-${d.design_id}`}>
                <span className="num">{shortId(d.design_id, 10)}</span> · world {d.world_id} · {d.n} copies
                <span className="fineprint"> ids {d.assembly_ids.slice(0, 6).join(', ')}{d.assembly_ids.length > 6 ? '…' : ''}</span>
              </li>
            ))}
          </ul>
        )}
      </Panel>

      {p.unavailable && p.unavailable.length > 0 && (
        <Panel title="Not computed" subtitle="analyses the engine skipped" testId="tech-unavailable" className="span-2">
          <ul className="chip-list">
            {p.unavailable.map((u, i) => (
              <li key={i} className="chip chip-na">
                {u}
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </>
  );
}

export function TechnologyScreen() {
  return (
    <ScreenShell
      title="Technology"
      subtitle="recurring multi-part assemblies with canonical hashes and persistence; functional claims only with a measured comparison"
      kinds={['technologies']}
    >
      {(entries) =>
        entries.technologies.state === 'ok' && entries.technologies.payload ? (
          <TechnologyBody
            p={{
              ...(entries.technologies.payload as TechnologiesPayload),
              n_assemblies: (entries.technologies.payload as TechnologiesPayload).n_assemblies ?? 0,
              designs: (entries.technologies.payload as TechnologiesPayload).designs ?? [],
              worlds: (entries.technologies.payload as TechnologiesPayload).worlds ?? [],
              duplicates: (entries.technologies.payload as TechnologiesPayload).duplicates ?? [],
              findings: (entries.technologies.payload as TechnologiesPayload).findings ?? [],
            }}
          />
        ) : (
          <Panel title="Assemblies" subtitle="what this screen needs" testId="tech-empty" className="span-2">
            <DataState<TechnologiesPayload> entry={entries.technologies}>{() => null}</DataState>
            <p className="fineprint">
              This screen lists recurring multi-part assemblies with canonical design hashes, structural complexity,
              persistence and construction sequences. It claims a functional benefit only when the payload contains a
              with/without comparison. Adapters that never emit attach/detach events return unavailable here — that is
              the honest answer, not an empty table.
            </p>
          </Panel>
        )
      }
    </ScreenShell>
  );
}
