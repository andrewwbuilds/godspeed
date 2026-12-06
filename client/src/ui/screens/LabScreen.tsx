import { useCallback, useEffect, useState } from 'react';
import { apiBase, createApi, describeApiError } from '../../api/api';
import type { ExperimentCreate, ExperimentInfo, WorldCreate } from '../../api/generated/types';
import { useUi } from '../../state/store';
import { Empty, ErrorState, Loading, Panel, formatNumber } from '../Panel';
import { ScreenShell } from '../ScreenShell';

interface ArmDraft {
  name: string;
  population: string;
  task: string;
}

export function LabScreen() {
  const worldId = useUi((s) => s.world?.id ?? null);
  const world = useUi((s) => s.world);
  const [experiments, setExperiments] = useState<ExperimentInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [created, setCreated] = useState<ExperimentInfo | null>(null);
  const [name, setName] = useState('experiment');
  const [adapter, setAdapter] = useState(world?.adapter ?? 'mock_jax');
  const [task, setTask] = useState('');
  const [seeds, setSeeds] = useState('1,2,3');
  const [arms, setArms] = useState<ArmDraft[]>([
    { name: 'control', population: '64', task: '' },
    { name: 'treatment', population: '128', task: '' },
  ]);

  const load = useCallback(async () => {
    try {
      setExperiments(await createApi().listExperiments());
      setError(null);
    } catch (e) {
      setError(describeApiError(e));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const submit = async (): Promise<void> => {
    setBusy(true);
    setError(null);
    setCreated(null);
    try {
      const seedList = seeds
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n) && n >= 0);
      if (seedList.length === 0) throw new Error('Enter at least one integer seed.');
      const base: WorldCreate = {
        adapter: adapter as WorldCreate['adapter'],
        ...(task.trim() ? { task: task.trim() } : {}),
        seed: seedList[0]!,
      };
      const body: ExperimentCreate = {
        name: name.trim() || 'experiment',
        description: 'Created from the research laboratory screen',
        base,
        seeds: seedList,
        arms: arms
          .filter((a) => a.name.trim() !== '')
          .map((a) => ({
            name: a.name.trim(),
            overrides: {
              ...(a.population.trim() !== '' ? { population: Number(a.population) } : {}),
              ...(a.task.trim() !== '' ? { task: a.task.trim() } : {}),
            },
            interventions: [],
          })),
        initialize: false,
      };
      if (body.arms.length === 0) throw new Error('An experiment needs at least one arm.');
      const exp = await createApi().createExperiment(body);
      setCreated(exp);
      await load();
    } catch (e) {
      setError(describeApiError(e));
    } finally {
      setBusy(false);
    }
  };

  const exportHref = (table: string, format: string): string => {
    const q = new URLSearchParams({ table, format });
    return `${apiBase()}/worlds/${worldId}/export?${q.toString()}`;
  };

  return (
    <ScreenShell
      title="Research laboratory"
      subtitle="experiment configuration, independent-run arms, metric export"
      kinds={[]}
    >
      {() => (
        <>
          <Panel title="New experiment" subtitle="arms × seeds = independent worlds" testId="experiment-form" className="span-2">
            <div className="filter-row">
              <label className="form-row">
                <span className="label">name</span>
                <input data-testid="exp-name" value={name} onChange={(e) => setName(e.target.value)} />
              </label>
              <label className="form-row">
                <span className="label">adapter</span>
                <input data-testid="exp-adapter" value={adapter} onChange={(e) => setAdapter(e.target.value)} />
              </label>
              <label className="form-row">
                <span className="label">task</span>
                <input data-testid="exp-task" value={task} placeholder="adapter default" onChange={(e) => setTask(e.target.value)} />
              </label>
              <label className="form-row">
                <span className="label">seeds</span>
                <input data-testid="exp-seeds" value={seeds} onChange={(e) => setSeeds(e.target.value)} />
              </label>
            </div>
            <div className="arms">
              {arms.map((a, i) => (
                <div key={i} className="arm-row" data-testid="arm">
                  <label className="form-row">
                    <span className="label">arm {i + 1}</span>
                    <input
                      value={a.name}
                      onChange={(e) => setArms(arms.map((x, j) => (j === i ? { ...x, name: e.target.value } : x)))}
                    />
                  </label>
                  <label className="form-row">
                    <span className="label">population</span>
                    <input
                      type="number"
                      min={1}
                      value={a.population}
                      onChange={(e) => setArms(arms.map((x, j) => (j === i ? { ...x, population: e.target.value } : x)))}
                    />
                  </label>
                  <label className="form-row">
                    <span className="label">task override</span>
                    <input
                      value={a.task}
                      onChange={(e) => setArms(arms.map((x, j) => (j === i ? { ...x, task: e.target.value } : x)))}
                    />
                  </label>
                </div>
              ))}
            </div>
            <div className="filter-row">
              <button type="button" className="btn btn-small" onClick={() => setArms([...arms, { name: `arm ${arms.length + 1}`, population: '', task: '' }])}>
                Add arm
              </button>
              <button type="button" className="btn btn-primary" data-testid="create-experiment" disabled={busy} onClick={() => void submit()}>
                {busy ? 'creating…' : 'Create experiment'}
              </button>
            </div>
            <p className="fineprint">
              POST /experiments with a base WorldCreate, arm overrides and a seed list. The experimental unit is the
              independent world (arm × seed), never an individual agent.
            </p>
            {error && <ErrorState message={error} onRetry={() => void load()} />}
            {created && (
              <div className="created" data-testid="experiment-created">
                <strong>{created.experiment_id}</strong> · {created.arms.length} arms × {created.seeds.length} seeds ·{' '}
                {created.arms.reduce((n, a) => n + a.world_ids.length, 0)} worlds
                <span className="fineprint"> unit of analysis: {created.unit_of_analysis ?? 'independent world'}</span>
              </div>
            )}
          </Panel>

          <Panel title="Experiments" subtitle={experiments == null ? 'loading' : `${experiments.length} on this server`} testId="experiment-list" className="span-2">
            {experiments == null ? (
              <Loading />
            ) : experiments.length === 0 ? (
              <Empty>No experiments yet.</Empty>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>id</th>
                      <th>name</th>
                      <th>arms</th>
                      <th>seeds</th>
                      <th>worlds</th>
                      <th>created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {experiments.map((e) => (
                      <tr key={e.experiment_id}>
                        <td className="num">{e.experiment_id}</td>
                        <td>{e.name}</td>
                        <td>{e.arms.map((a) => a.name).join(', ')}</td>
                        <td className="num">{e.seeds.join(', ')}</td>
                        <td className="num">{formatNumber(e.arms.reduce((n, a) => n + a.world_ids.length, 0))}</td>
                        <td className="num">{new Date(e.created_at * 1000).toLocaleTimeString('en-US', { hour12: false })}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>

          <Panel title="Metric export" subtitle={worldId == null ? 'no world attached' : `world #${worldId} event store`} testId="export-panel" className="span-2">
            {worldId == null ? (
              <Empty>Attach a world to export its recorded tables.</Empty>
            ) : (
              <>
                <p className="fineprint">
                  Exports are produced by the server from the append-only store (GET /worlds/&#123;id&#125;/export). Downloading a
                  table does not compute anything client-side.
                </p>
                <div className="export-grid">
                  {['events', 'births', 'interventions', 'snapshots'].map((table) => (
                    <div key={table} className="export-row">
                      <span className="label">{table}</span>
                      {['csv', 'json', 'parquet'].map((fmt) => (
                        <a key={fmt} className="btn btn-small" data-testid={`export-${table}-${fmt}`} href={exportHref(table, fmt)} download>
                          {fmt}
                        </a>
                      ))}
                    </div>
                  ))}
                </div>
                <p className="fineprint">Parquet preserves dtypes for analysis; CSV/JSON are convenience formats. The server answers 404 when a table is empty.</p>
              </>
            )}
          </Panel>
        </>
      )}
    </ScreenShell>
  );
}
