import { useEffect, useMemo, useState } from 'react';
import type { AdaptersResponse, CapabilitiesOut, WorldCreate, WorldInfo } from '../api/generated/types';
import { createApi, describeApiError, streamUrlFor } from '../api/api';
import { toWorldSession } from '../api/worldSession';
import type { SessionConfig } from '../session';
import type { WorldSession } from '../state/store';

interface Props {
  onSynthetic: () => void;
  onServerWorld: (config: SessionConfig, world: WorldSession) => void;
}

type Phase = 'idle' | 'creating' | 'initializing' | 'starting' | 'connecting';

function tasksFor(caps: CapabilitiesOut | undefined): string[] {
  if (!caps) return [];
  const extra = caps as unknown as { tasks?: string[]; task?: string };
  if (Array.isArray(extra.tasks) && extra.tasks.length > 0) return extra.tasks;
  const m = /task '([a-z_]+)'/.exec(caps.notes ?? '');
  return m ? [m[1]!] : [];
}

function policiesFor(adapters: AdaptersResponse | null): { id: string; label: string }[] {
  const out = [
    { id: 'random', label: 'random (baseline)' },
    { id: 'heuristic', label: 'heuristic (privileged baseline)' },
  ];
  const ckpts = adapters?.adapters.trained_policy?.checkpoints ?? {};
  for (const [name, entry] of Object.entries(ckpts)) {
    if (!entry.present) continue;
    out.push({ id: `checkpoint:${name}`, label: `trained: ${name}` });
  }
  return out;
}

export function ConnectScreen({ onSynthetic, onServerWorld }: Props) {
  const api = useMemo(() => createApi(), []);
  const [adapters, setAdapters] = useState<AdaptersResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [worlds, setWorlds] = useState<WorldInfo[]>([]);
  const [adapter, setAdapter] = useState('mock_jax');
  const [task, setTask] = useState('');
  const [policy, setPolicy] = useState('random');
  const [population, setPopulation] = useState(64);
  const [size, setSize] = useState(32);
  const [seed, setSeed] = useState(1);
  const [rate, setRate] = useState<string>('0');
  const [keepSnapshots, setKeepSnapshots] = useState(false);
  const [snapshotEvery, setSnapshotEvery] = useState(25);
  const [name, setName] = useState('');
  const [phase, setPhase] = useState<Phase>('idle');
  const [error, setError] = useState<string | null>(null);

  const load = async (): Promise<void> => {
    setLoadError(null);
    try {
      const [a, w] = await Promise.all([api.adapters(), api.listWorlds()]);
      setAdapters(a);
      setWorlds([...w].sort((x, y) => y.world_id - x.world_id));
      const firstAvailable = Object.entries(a.adapters).find(([, s]) => s.available)?.[0];
      if (a.adapters[adapter]?.available !== true && firstAvailable) setAdapter(firstAvailable);
    } catch (e) {
      setLoadError(describeApiError(e));
    }
  };

  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const caps = adapters?.capabilities[adapter];
  const tasks = tasksFor(caps);
  const available = adapters?.adapters[adapter]?.available === true;

  useEffect(() => {
    if (tasks.length > 0 && !tasks.includes(task)) setTask(tasks[0]!);
    if (tasks.length === 0 && task !== '') setTask('');
  }, [tasks.join(','), task]);

  const start = async (): Promise<void> => {
    if (!adapters) return;
    setError(null);
    setPhase('creating');
    try {
      const body: WorldCreate = {
        adapter: adapter as WorldCreate['adapter'],
        ...(task ? { task } : {}),
        policy,
        population,
        height: size,
        width: size,
        seed,
        tick_rate_hz: Number(rate) === 0 ? null : Number(rate),
        ...(keepSnapshots ? { telemetry: { movement: 'aggregated' as const, movement_every: 10, snapshot_every: snapshotEvery, flush_rows: 50_000 } } : {}),
        name: name.trim() || null,
      };
      const created = await api.createWorld(body);
      setPhase('initializing');
      const ready = await api.initWorld(created.world_id, { wait: true });
      setPhase('starting');
      const running = await api.startWorld(ready.world_id);
      setPhase('connecting');
      const info = running.branch_id ? running : await api.getWorld(created.world_id);
      onServerWorld(
        {
          source: 'ws',
          url: streamUrlFor(info.world_id),
          worldId: info.world_id,
          seed: info.seed,
          map: size,
          agents: info.population ?? population,
          speed: 1,
          paused: info.state !== 'running',
          lod: 'auto',
        },
        toWorldSession(info),
      );
    } catch (e) {
      setError(describeApiError(e));
      setPhase('idle');
    }
  };

  const attach = (w: WorldInfo): void => {
    onServerWorld(
      {
        source: 'ws',
        url: streamUrlFor(w.world_id),
        worldId: w.world_id,
        seed: w.seed,
        map: 32,
        agents: w.population ?? 0,
        speed: 1,
        paused: w.state !== 'running',
        lod: 'auto',
      },
      toWorldSession(w),
    );
  };

  const busy = phase !== 'idle';
  return (
    <main className="connect-screen" data-testid="connect-screen">
      <div className="connect-grid">
        <section className="panel connect-panel">
          <div className="panel-head">
            <span className="panel-title">New world</span>
            <span className="fineprint">simulation server · adapters are MOCK until Engineer 1/2 land</span>
          </div>
          <div className="connect-body">
            {loadError && (
              <div className="alert" role="alert" data-testid="connect-error">
                <strong>Server unreachable.</strong> {loadError}
                <button type="button" className="btn btn-small" onClick={() => void load()}>
                  Retry
                </button>
              </div>
            )}
            {!adapters && !loadError && <p className="na">Reading GET /adapters and GET /capabilities…</p>}

            {adapters && (
              <>
                <label className="form-row">
                  <span className="label">adapter</span>
                  <select data-testid="adapter" value={adapter} disabled={busy} onChange={(e) => setAdapter(e.target.value)}>
                    {Object.entries(adapters.adapters).map(([id, s]) => (
                      <option key={id} value={id} disabled={!s.available}>
                        {id}
                        {s.mock ? ' · MOCK' : ''}
                        {s.available ? '' : ' · unavailable'}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="fineprint" data-testid="adapter-reason">
                  {adapters.adapters[adapter]?.reason}
                </p>

                <label className="form-row">
                  <span className="label">task</span>
                  <select data-testid="task" value={task} disabled={busy || tasks.length === 0} onChange={(e) => setTask(e.target.value)}>
                    {tasks.length === 0 && <option value="">(adapter default)</option>}
                    {tasks.map((t) => (
                      <option key={t} value={t}>
                        {t}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="fineprint">
                  {tasks.length <= 1
                    ? 'The server advertises only its default mock task in GET /capabilities; the picker shows exactly that.'
                    : 'Tasks advertised by GET /capabilities.'}
                </p>

                <label className="form-row">
                  <span className="label">policy</span>
                  <select data-testid="policy" value={policy} disabled={busy} onChange={(e) => setPolicy(e.target.value)}>
                    {policiesFor(adapters).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="form-grid">
                  <label className="form-row">
                    <span className="label">population</span>
                    <input
                      data-testid="population"
                      type="number"
                      min={1}
                      max={65536}
                      value={population}
                      disabled={busy}
                      onChange={(e) => setPopulation(Math.max(1, Math.min(65536, Number(e.target.value) || 1)))}
                    />
                  </label>
                  <label className="form-row">
                    <span className="label">map side</span>
                    <input
                      data-testid="map"
                      type="number"
                      min={8}
                      max={1024}
                      value={size}
                      disabled={busy}
                      onChange={(e) => setSize(Math.max(8, Math.min(1024, Number(e.target.value) || 8)))}
                    />
                  </label>
                  <label className="form-row">
                    <span className="label">seed</span>
                    <input
                      data-testid="seed"
                      type="number"
                      min={0}
                      value={seed}
                      disabled={busy}
                      onChange={(e) => setSeed(Math.max(0, Math.round(Number(e.target.value) || 0)))}
                    />
                  </label>
                  <label className="form-row">
                    <span className="label">ticks / s</span>
                    <select data-testid="rate" value={rate} disabled={busy} onChange={(e) => setRate(e.target.value)}>
                      <option value="0">as fast as possible</option>
                      <option value="1">1</option>
                      <option value="5">5</option>
                      <option value="10">10</option>
                      <option value="30">30</option>
                    </select>
                  </label>
                </div>
                <div className="filter-row">
                  <label className="check">
                    <input
                      data-testid="store-snapshots"
                      type="checkbox"
                      checked={keepSnapshots}
                      disabled={busy}
                      onChange={(e) => setKeepSnapshots(e.target.checked)}
                    />
                    store render snapshots
                  </label>
                  <label className="form-row">
                    <span className="label">every</span>
                    <input
                      data-testid="snapshot-every"
                      type="number"
                      min={1}
                      max={100000}
                      value={snapshotEvery}
                      disabled={busy || !keepSnapshots}
                      onChange={(e) => setSnapshotEvery(Math.max(1, Math.round(Number(e.target.value) || 1)))}
                    />
                    <span className="fineprint">ticks · enables Replay (snapshots are render views, not checkpoints)</span>
                  </label>
                </div>
                <label className="form-row">
                  <span className="label">name</span>
                  <input data-testid="name" type="text" value={name} maxLength={200} placeholder="optional" disabled={busy} onChange={(e) => setName(e.target.value)} />
                </label>

                {error && (
                  <div className="alert" role="alert" data-testid="start-error">
                    {error}
                  </div>
                )}

                <button
                  type="button"
                  className="btn btn-primary"
                  data-testid="create-world"
                  disabled={busy || !available}
                  onClick={() => void start()}
                >
                  {phase === 'idle' ? 'Create, initialise and start' : `${phase}…`}
                </button>
                {phase !== 'idle' && <p className="fineprint">POST /worlds → POST /init → POST /start → WS stream</p>}
              </>
            )}

            <hr className="hair" />
            <button type="button" className="btn btn-ghost" data-testid="local-fixture" onClick={onSynthetic}>
              Use the local synthetic fixture instead (no server)
            </button>
          </div>
        </section>

        <section className="panel connect-panel">
          <div className="panel-head">
            <span className="panel-title">Existing worlds</span>
            <button type="button" className="btn btn-small" onClick={() => void load()}>
              Refresh
            </button>
          </div>
          <div className="connect-body">
            {worlds.length === 0 && <p className="na">No worlds on this server yet.</p>}
            <ul className="world-list" data-testid="world-list">
              {worlds.map((w) => (
                <li key={w.world_id}>
                  <div>
                    <strong>#{w.world_id}</strong> {w.name ?? 'unnamed'} · {w.adapter}
                    {w.mock ? ' · MOCK' : ''}
                  </div>
                  <div className="fineprint">
                    {w.state} · tick {w.tick.toLocaleString('en-US')} · pop {w.population ?? '—'} · seed {w.seed} · {w.branch_id || 'no branch'}
                  </div>
                  <button type="button" className="btn btn-small" data-testid={`attach-${w.world_id}`} onClick={() => attach(w)}>
                    Attach
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </section>
      </div>
    </main>
  );
}
