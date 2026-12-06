import { useEffect, useMemo, useState } from 'react';
import { createApi, describeApiError } from '../../api/api';
import { fetchAnalytics, type GenealogyPayload, type LineageRow } from '../../api/analytics';
import type { KindEntry } from '../../api/analyticsStore';
import type { BranchInfo, HistoryPage } from '../../api/generated/types';
import { useUi } from '../../state/store';
import { DescriptiveBadge, EvidenceBadge } from '../EvidenceBadge';
import { DataState, Empty, Panel, Unavailable, formatNumber } from '../Panel';
import { ScreenShell } from '../ScreenShell';

interface BirthRow {
  parent_id: number | null;
  offspring_id: number;
  tick: number;
  branch_id?: string;
}

interface Pedigree {
  parent: Map<number, number | null>;
  birthTick: Map<number, number>;
  children: Map<number, number[]>;
  generation: Map<number, number>;
  rows: number;
  total: number;
}

function buildPedigree(rows: BirthRow[], total: number): Pedigree {
  const parent = new Map<number, number | null>();
  const birthTick = new Map<number, number>();
  const children = new Map<number, number[]>();
  for (const r of rows) {
    parent.set(r.offspring_id, r.parent_id);
    birthTick.set(r.offspring_id, r.tick);
    if (r.parent_id != null) {
      if (!parent.has(r.parent_id)) parent.set(r.parent_id, null);
      const list = children.get(r.parent_id) ?? [];
      list.push(r.offspring_id);
      children.set(r.parent_id, list);
    }
  }
  const generation = new Map<number, number>();
  const depth = (id: number, guard = 0): number => {
    if (generation.has(id)) return generation.get(id)!;
    if (guard > 200) return 0;
    const p = parent.get(id);
    const g = p == null ? 0 : depth(p, guard + 1) + 1;
    generation.set(id, g);
    return g;
  };
  for (const id of parent.keys()) depth(id);
  return { parent, birthTick, children, generation, rows: rows.length, total };
}

function LineageTimeline({
  rows,
  endTick,
  selected,
  onSelect,
}: {
  rows: LineageRow[];
  endTick: number;
  selected: number | null;
  onSelect: (rootId: number) => void;
}) {
  const shown = [...rows].sort((a, b) => b.size - a.size).slice(0, 40);
  const span = Math.max(1, endTick, ...shown.map((r) => r.extinction_tick ?? endTick));
  const H = Math.max(80, shown.length * 11);
  return (
    <svg className="lineage-timeline" viewBox={`0 0 100 ${H}`} preserveAspectRatio="none" role="img" aria-label="Lineage lifespans">
      {shown.map((r, i) => {
        const x0 = (r.founding_tick / span) * 100;
        const x1 = ((r.extinction_tick ?? endTick) / span) * 100;
        return (
          <g key={`${r.world_id}-${r.root_id}`} onClick={() => onSelect(r.root_id)} className={selected === r.root_id ? 'sel' : ''}>
            <rect x={0} y={i * 11 + 1} width={100} height={1} className="lane" />
            <rect x={x0} y={i * 11 + 2} width={Math.max(0.4, x1 - x0)} height={7} rx={1} className={r.extinct ? 'bar extinct' : 'bar living'}>
              <title>
                lineage {r.root_id} · {r.size} agents · {r.living} living · gen {r.max_generation}
                {r.extinct ? ` · extinct at tick ${r.extinction_tick}` : ' · living at end'}
              </title>
            </rect>
          </g>
        );
      })}
      <line x1={100} y1={0} x2={100} y2={H} className="axis" />
    </svg>
  );
}

function AgentTree({
  root,
  ped,
  maxChildren,
}: {
  root: number;
  ped: Pedigree;
  maxChildren: number;
}) {
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const render = (id: number, depth: number): React.ReactNode => {
    const kids = ped.children.get(id) ?? [];
    const isOpen = expanded.has(id) || depth === 0;
    const shown = isOpen ? kids.slice(0, maxChildren) : [];
    return (
      <li key={id} data-testid={`node-${id}`}>
        <button
          type="button"
          className="tree-toggle"
          onClick={() =>
            setExpanded((prev) => {
              const next = new Set(prev);
              if (next.has(id)) next.delete(id);
              else next.add(id);
              return next;
            })
          }
          aria-expanded={isOpen}
        >
          <span className="tree-id">#{id}</span>
          <span className="fineprint">
            gen {ped.generation.get(id) ?? 0} · born {ped.birthTick.get(id) != null ? `tick ${ped.birthTick.get(id)}` : 'unknown'}
            {kids.length > 0 ? ` · ${kids.length} children` : ''}
          </span>
        </button>
        {shown.length > 0 && <ul>{shown.map((k) => render(k, depth + 1))}</ul>}
        {isOpen && kids.length > maxChildren && <p className="fineprint">…{kids.length - maxChildren} more children</p>}
      </li>
    );
  };
  return <ul className="agent-tree">{render(root, 0)}</ul>;
}

function GenealogyBody({
  g,
  births,
  branches,
  error,
  branch,
  onBranch,
}: {
  g: GenealogyPayload;
  births: HistoryPage | null;
  branches: BranchInfo[];
  error: string | null;
  branch: string | null;
  onBranch: (b: string | null) => void;
}) {
  const [lineage, setLineage] = useState<number | null>(null);
  const [agentId, setAgentId] = useState<string>('');
  const [minGen, setMinGen] = useState(0);
  const rows = (births?.rows ?? []) as unknown as BirthRow[];
  const ped = useMemo(() => buildPedigree(rows, births?.total ?? 0), [births]);
  const lineages = g?.lineages ?? [];

  const filtered = lineages.filter((l) => (lineage == null || l.root_id === lineage) && l.max_generation >= minGen);
  const focusId = agentId.trim() !== '' && Number.isFinite(Number(agentId)) ? Number(agentId) : filtered[0]?.root_id ?? lineages[0]?.root_id ?? null;

  return (
    <>
      <Panel
        title="Filters"
        subtitle="births recorded in the event store"
        testId="genealogy-filters"
        className="filters-panel span-2"
        actions={<DescriptiveBadge label={`${ped.rows}/${ped.total} births loaded`} />}
      >
        <div className="filter-row">
          <label className="form-row">
            <span className="label">lineage</span>
            <select data-testid="filter-lineage" value={lineage ?? ''} onChange={(e) => setLineage(e.target.value ? Number(e.target.value) : null)}>
              <option value="">all lineages</option>
              {lineages
                .slice()
                .sort((a, b) => b.size - a.size)
                .slice(0, 200)
                .map((l) => (
                  <option key={`${l.world_id}-${l.root_id}`} value={l.root_id}>
                    lineage {l.root_id} · {l.size} agents
                  </option>
                ))}
            </select>
          </label>
          <label className="form-row">
            <span className="label">agent</span>
            <input
              data-testid="filter-agent"
              type="number"
              placeholder="persistent id"
              value={agentId}
              onChange={(e) => setAgentId(e.target.value)}
            />
          </label>
          <label className="form-row">
            <span className="label">min generation</span>
            <input
              data-testid="filter-generation"
              type="number"
              min={0}
              value={minGen}
              onChange={(e) => setMinGen(Math.max(0, Number(e.target.value) || 0))}
            />
          </label>
          <label className="form-row">
            <span className="label">branch</span>
            <select data-testid="filter-branch" value={branch ?? ''} onChange={(e) => onBranch(e.target.value || null)}>
              <option value="">attached branch</option>
              {branches.map((b) => (
                <option key={b.branch_id} value={b.branch_id}>
                  {b.name ?? b.branch_id}
                </option>
              ))}
            </select>
          </label>
        </div>
        {error && <p className="data-error">{error}</p>}
      </Panel>

      <Panel title="Lineage lifespans" subtitle={`${lineages.length} lineages · ${formatNumber(g?.end_tick)} ticks`} testId="lineage-timeline-panel" className="span-2">
        {lineages.length === 0 ? (
          <Empty>No lineages recorded.</Empty>
        ) : (
          <>
            <LineageTimeline rows={lineages} endTick={g?.end_tick ?? 0} selected={lineage} onSelect={(r) => setLineage(r === lineage ? null : r)} />
            <p className="fineprint">Each bar runs from the lineage founder’s birth to its last logged death (or the end of the store). Bars are observed events, not inference. Click a bar to filter.</p>
          </>
        )}
      </Panel>

      <Panel title="Agent pedigree" subtitle={focusId != null ? `agent #${focusId}` : 'no agent'} testId="agent-pedigree">
        {focusId == null ? (
          <Empty>Pick a lineage or enter an agent id.</Empty>
        ) : !ped.parent.has(focusId) ? (
          <Unavailable reason={`agent ${focusId} has no birth row in the loaded ${ped.rows} births`} />
        ) : (
          <>
            <p className="fineprint">
              descendants shown from recorded birth rows; generation counted from founders in the loaded rows.
            </p>
            <AgentTree root={focusId} ped={ped} maxChildren={12} />
          </>
        )}
      </Panel>

      <Panel title="Lineage table" subtitle="founders, size, persistence" testId="lineage-table">
        {filtered.length === 0 ? (
          <Empty>No lineages match the filters.</Empty>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>root</th>
                  <th>size</th>
                  <th>living</th>
                  <th>gen</th>
                  <th>founded</th>
                  <th>extinct</th>
                  <th>persistence</th>
                </tr>
              </thead>
              <tbody>
                {filtered
                  .slice()
                  .sort((a, b) => b.size - a.size)
                  .slice(0, 200)
                  .map((l) => (
                    <tr key={`${l.world_id}-${l.root_id}`} className={lineage === l.root_id ? 'sel' : ''} onClick={() => setLineage(l.root_id)}>
                      <td className="num">{l.root_id}</td>
                      <td className="num">{formatNumber(l.size)}</td>
                      <td className="num">{formatNumber(l.living)}</td>
                      <td className="num">{l.max_generation}</td>
                      <td className="num">{formatNumber(l.founding_tick)}</td>
                      <td className="num">{l.extinct ? formatNumber(l.extinction_tick) : '—'}</td>
                      <td className="num">{formatNumber(l.persistence)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
        {g?.findings && g.findings.length > 0 && (
          <ul className="finding-list compact">
            {g.findings.slice(0, 4).map((f) => (
              <li key={f.id ?? f.claim} className="finding-card">
                <div className="finding-head">
                  <EvidenceBadge level={f.evidence_level} />
                  <span className="fineprint">{f.kind}</span>
                </div>
                <p className="finding-claim">{f.claim}</p>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </>
  );
}

export function GenealogyScreen() {
  const worldId = useUi((s) => s.world?.id ?? null);
  const [births, setBirths] = useState<HistoryPage | null>(null);
  const [branches, setBranches] = useState<BranchInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [branch, setBranch] = useState<string | null>(null);
  const [branchEntry, setBranchEntry] = useState<KindEntry | null>(null);

  useEffect(() => {
    if (worldId == null) return;
    let alive = true;
    const api = createApi();
    Promise.all([api.history(worldId, 'births', { limit: 5000 }), api.listBranches({ world_id: worldId })])
      .then(([b, br]) => {
        if (!alive) return;
        setBirths(b);
        setBranches(br);
        setError(null);
      })
      .catch((e) => alive && setError(describeApiError(e)));
    return () => {
      alive = false;
    };
  }, [worldId]);

  useEffect(() => {
    if (worldId == null || !branch) {
      setBranchEntry(null);
      return;
    }
    let alive = true;
    setBranchEntry({ state: 'loading', payload: null, reason: null, error: null, fetchedAt: null, elapsedS: null, dataLabel: '', mock: true });
    fetchAnalytics<GenealogyPayload>(createApi(), worldId, 'genealogy', branch)
      .then((res) => {
        if (!alive) return;
        setBranchEntry({
          state: res.status,
          payload: res.payload,
          reason: res.reason,
          error: res.status === 'error' ? res.reason : null,
          fetchedAt: res.fetchedAt,
          elapsedS: res.elapsedS,
          dataLabel: res.dataLabel,
          mock: res.mock,
        });
      })
      .catch((e) => alive && setBranchEntry({ state: 'error', payload: null, reason: null, error: describeApiError(e), fetchedAt: Date.now(), elapsedS: null, dataLabel: '', mock: true }));
    return () => {
      alive = false;
    };
  }, [worldId, branch]);

  return (
    <ScreenShell title="Genealogy" subtitle="lineages, extinctions, parent/child structure and generation filters" kinds={['genealogy']}>
      {(entries) => {
        const eff: KindEntry = branch && branchEntry ? branchEntry : entries.genealogy;
        return (
          <DataState<GenealogyPayload> entry={eff}>
            {(g) => (
              <GenealogyBody g={g} births={births} branches={branches} error={error} branch={branch} onBranch={setBranch} />
            )}
          </DataState>
        );
      }}
    </ScreenShell>
  );
}
