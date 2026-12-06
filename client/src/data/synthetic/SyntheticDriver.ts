import { freezeFrame, type ControlCommand, type MutableAgentFrame, type SessionStatus, type SourceMessage } from '../../domain/types';
import { SyntheticWorld, type SyntheticConfig } from './SyntheticWorld';

export const SYNTHETIC_BASE_TICK_RATE = 8;
const RESOURCE_EVERY = 8;

export interface DriverConfig extends SyntheticConfig {
  speed?: number;
  paused?: boolean;
}

/**
 * Clocked wrapper around SyntheticWorld. Runs inside a Web Worker in the app, or inline in
 * tests. The tick clock is independent of any render loop.
 */
export class SyntheticDriver {
  readonly world: SyntheticWorld;
  private seq = 0;
  private speed: number;
  private paused: boolean;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private stopped = false;

  constructor(
    private readonly cfg: DriverConfig,
    private readonly emit: (msg: SourceMessage) => void,
  ) {
    this.world = new SyntheticWorld(cfg);
    this.speed = cfg.speed ?? 1;
    this.paused = cfg.paused ?? false;
  }

  status(): SessionStatus {
    const c = this.cfg;
    return {
      tick: this.world.tick,
      paused: this.paused,
      speed: this.speed,
      baseTickRate: SYNTHETIC_BASE_TICK_RATE,
      dataLabel: 'SYNTHETIC',
      mock: true,
      sessionName: `Synthetic fixture · seed ${c.seed} · ${c.width}×${c.height} · target ${c.targetPopulation}`,
      runState: this.paused ? 'paused' : 'running',
    };
  }

  start(): void {
    this.emit({
      kind: 'snapshot',
      seq: ++this.seq,
      world: this.world.world,
      frame: this.world.buildFrame(),
      resources: this.world.resourceField(),
      objects: this.world.objects,
      status: this.status(),
    });
    this.schedule();
  }

  stop(): void {
    this.stopped = true;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
  }

  command(cmd: ControlCommand): void {
    switch (cmd.type) {
      case 'pause':
        this.paused = true;
        break;
      case 'resume':
        this.paused = false;
        break;
      case 'step':
        if (this.paused) this.tickOnce();
        break;
      case 'set_speed':
        this.speed = Math.min(64, Math.max(0.0625, cmd.speed));
        break;
    }
    this.emit({ kind: 'status', seq: ++this.seq, status: this.status() });
    this.schedule();
  }

  tickOnce(): void {
    const out = this.world.step();
    const resources = this.world.tick % RESOURCE_EVERY === 0 ? this.world.resourceField() : null;
    this.emit({ kind: 'frame', seq: ++this.seq, frame: out.frame, resources });
    if (out.events.length > 0 || out.births.length > 0) {
      this.emit({ kind: 'events', seq: ++this.seq, tick: this.world.tick, events: out.events, births: out.births });
    }
  }

  private schedule(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    if (this.stopped || this.paused) return;
    const interval = 1000 / (SYNTHETIC_BASE_TICK_RATE * this.speed);
    const loop = (): void => {
      if (this.stopped || this.paused) return;
      const t0 = performance.now();
      this.tickOnce();
      const spent = performance.now() - t0;
      this.timer = setTimeout(loop, Math.max(0, interval - spent));
    };
    this.timer = setTimeout(loop, interval);
  }
}

/** Re-freeze a frame after structured clone across a worker boundary. */
export function refreeze(msg: SourceMessage): SourceMessage {
  if (msg.kind === 'snapshot' || msg.kind === 'frame') {
    return { ...msg, frame: freezeFrame(msg.frame as unknown as MutableAgentFrame) };
  }
  return msg;
}

export function transferablesOf(msg: SourceMessage): Transferable[] {
  if (msg.kind !== 'frame' && msg.kind !== 'snapshot') return [];
  const f = msg.frame as unknown as MutableAgentFrame;
  const list: Transferable[] = [f.ids, f.row, f.col, f.energy, f.hydration, f.health, f.age, f.lineage, f.action, f.symbol, f.inventory].map(
    (a) => a.buffer as ArrayBuffer,
  );
  if (msg.kind === 'frame' && msg.resources) list.push(msg.resources.data.buffer as ArrayBuffer);
  return list;
}
