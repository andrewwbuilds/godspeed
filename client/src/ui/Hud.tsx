import { useUi } from '../state/store';
import { useApp } from './context';

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];

function fmt(n: number): string {
  return n.toLocaleString('en-US');
}

export function Hud() {
  const { session } = useApp();
  const status = useUi((s) => s.status);
  const tick = useUi((s) => s.tick);
  const population = useUi((s) => s.population);
  const stats = useUi((s) => s.stats);
  const connection = useUi((s) => s.connection);
  const reviewTick = useUi((s) => s.reviewTick);
  const paused = status?.paused ?? false;
  const speed = status?.speed ?? 1;
  const sessionKind = useUi((s) => s.sessionKind);
  const interventionsOpen = useUi((s) => s.interventionsOpen);
  const set = useUi((s) => s.set);
  return (
    <header className="hud panel" aria-label="Simulation controls">
      <div className="hud-brand">
        <span className="brand-mark" aria-hidden="true" />
        <span className="brand-name">GODSEED</span>
      </div>
      <div className="hud-controls" role="group" aria-label="Playback">
        <button
          type="button"
          className="btn"
          data-testid="btn-pause"
          aria-pressed={paused}
          onClick={() => session.send({ type: paused ? 'resume' : 'pause' })}
          title={paused ? 'Resume (Space)' : 'Pause (Space)'}
        >
          {paused ? '▶ Resume' : '❚❚ Pause'}
        </button>
        <button type="button" className="btn" data-testid="btn-step" disabled={!paused} onClick={() => session.send({ type: 'step' })} title="Step one tick (.)">
          ▸| Step
        </button>
        <label className="speed">
          <span className="label">speed</span>
          <select data-testid="speed" value={speed} onChange={(e) => session.send({ type: 'set_speed', speed: Number(e.target.value) })}>
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className={interventionsOpen ? 'btn btn-primary' : 'btn'}
          data-testid="btn-intervene"
          aria-pressed={interventionsOpen}
          disabled={sessionKind !== 'server'}
          title={sessionKind === 'server' ? 'Schedule an environmental intervention (server-validated)' : 'Interventions need a server world; the local fixture has no authoritative backend'}
          onClick={() => set({ interventionsOpen: !interventionsOpen })}
        >
          ⚡ Intervene
        </button>
      </div>
      <dl className="hud-readouts">
        <div>
          <dt>tick</dt>
          <dd data-testid="hud-tick">{fmt(reviewTick ?? tick)}</dd>
        </div>
        <div>
          <dt>population</dt>
          <dd data-testid="hud-population">{fmt(population)}</dd>
        </div>
        <div>
          <dt>state</dt>
          <dd data-testid="hud-state">{reviewTick !== null ? 'review' : status?.runState ?? '—'}</dd>
        </div>
        <div>
          <dt>render</dt>
          <dd title="Median frame rate and 95th-percentile frame time in this browser">
            <span data-testid="hud-fps">{stats.fps.toFixed(0)}</span> fps · p95 {stats.frameMsP95.toFixed(1)} ms
          </dd>
        </div>
        <div>
          <dt>lod</dt>
          <dd data-testid="hud-lod">
            {stats.lod} · {fmt(stats.visible)}
          </dd>
        </div>
        <div>
          <dt>link</dt>
          <dd data-testid="hud-connection" className={`conn conn-${connection.state}`}>
            {connection.state}
            {connection.attempts > 0 ? ` (${connection.attempts})` : ''}
          </dd>
        </div>
      </dl>
    </header>
  );
}
