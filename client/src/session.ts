import type { DataSource } from './data/DataSource';
import { SyntheticSource } from './data/synthetic/SyntheticSource';
import { WebSocketSource } from './data/WebSocketSource';
import type { ControlCommand } from './domain/types';
import type { LodMode } from './render/lod';
import { useUi } from './state/store';
import { WorldModel } from './world/WorldModel';

/** Fixed-rate series sampled from the live stream, independent of React. */
export class LiveSeries {
  readonly tick: number[] = [];
  readonly population: number[] = [];
  /** Mean units of the first resource channel per cell; null when the stream carries no grid. */
  readonly resource: Array<number | null> = [];
  private lastAt = 0;

  constructor(private readonly cap = 2400) {}

  sample(tick: number, population: number, resource: number | null, now: number): void {
    if (this.tick.length > 0 && tick <= this.tick[this.tick.length - 1]!) return;
    if (now - this.lastAt < 250 && this.tick.length > 0) return;
    this.lastAt = now;
    this.tick.push(tick);
    this.population.push(population);
    this.resource.push(resource);
    if (this.tick.length > this.cap) {
      const drop = this.tick.length - this.cap;
      this.tick.splice(0, drop);
      this.population.splice(0, drop);
      this.resource.splice(0, drop);
    }
  }

  clear(): void {
    this.tick.length = 0;
    this.population.length = 0;
    this.resource.length = 0;
    this.lastAt = 0;
  }

  get length(): number {
    return this.tick.length;
  }
}

export interface SessionConfig {
  source: 'synthetic' | 'ws';
  url: string;
  /** Server world id when source === 'ws'. */
  worldId: number | null;
  seed: number;
  map: number;
  agents: number;
  speed: number;
  paused: boolean;
  lod: LodMode;
}

function intParam(p: URLSearchParams, key: string, fallback: number, lo: number, hi: number): number {
  const v = Number(p.get(key));
  return Number.isFinite(v) && p.has(key) ? Math.min(hi, Math.max(lo, Math.round(v))) : fallback;
}

function worldIdFromUrl(url: string): number | null {
  const m = /\/worlds\/(\d+)\/stream/.exec(url);
  return m ? Number(m[1]) : null;
}

function streamUrlForId(worldId: number): string {
  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8000';
  const base = new URL(origin);
  base.protocol = base.protocol === 'https:' ? 'wss:' : 'ws:';
  base.pathname = `/worlds/${worldId}/stream`;
  return base.toString();
}

/**
 * URL parameters: ?world=N (server world id, ws through the dev/preview proxy), or
 * ?source=synthetic|ws &url=ws://host/worlds/1/stream, &seed=, &map=, &agents=, &speed=,
 * &paused=1, &lod=auto|detail|dots|density. With no source parameter the caller shows the
 * connection screen. `?api=http://host:8000` selects a server on another origin.
 */
export function parseConfig(search: string): SessionConfig {
  const p = new URLSearchParams(search);
  const speed = Number(p.get('speed'));
  const worldParam = Number(p.get('world'));
  const hasWorld = p.has('world') && Number.isFinite(worldParam);
  const explicitUrl = p.get('url');
  const url = hasWorld ? streamUrlForId(Math.round(worldParam)) : explicitUrl ?? '';
  const sourceParam = p.get('source');
  const source: SessionConfig['source'] = sourceParam === 'ws' || hasWorld ? 'ws' : sourceParam === 'synthetic' ? 'synthetic' : 'synthetic';
  return {
    source,
    url,
    worldId: hasWorld ? Math.round(worldParam) : url ? worldIdFromUrl(url) : null,
    seed: intParam(p, 'seed', 7, 0, 2 ** 31 - 1),
    map: intParam(p, 'map', 128, 16, 1024),
    agents: intParam(p, 'agents', 600, 0, 200_000),
    speed: Number.isFinite(speed) && speed > 0 ? speed : 1,
    paused: p.get('paused') === '1',
    lod: (['detail', 'dots', 'density'] as const).find((l) => l === p.get('lod')) ?? 'auto',
  };
}

/** True when the URL asks for a world directly; otherwise the app opens the connection screen. */
export function wantsImmediateSession(search: string): boolean {
  const p = new URLSearchParams(search);
  return p.has('world') || p.has('source') || p.has('url');
}

export interface Session {
  readonly config: SessionConfig;
  readonly model: WorldModel;
  readonly source: DataSource;
  readonly series: LiveSeries;
  send(cmd: ControlCommand): void;
  stop(): void;
}

function resourceMean(model: WorldModel): number | null {
  const r = model.resources;
  if (!r || r.data.length === 0 || r.channels < 1) return null;
  const cells = r.data.length / r.channels;
  if (cells <= 0) return null;
  let sum = 0;
  for (let i = 0; i < cells; i++) sum += r.data[i]!;
  return sum / cells;
}

export function startSession(config: SessionConfig): Session {
  const model = new WorldModel();
  const series = new LiveSeries();
  const source: DataSource =
    config.source === 'ws'
      ? new WebSocketSource({ url: config.url })
      : new SyntheticSource({
          seed: config.seed,
          width: config.map,
          height: config.map,
          targetPopulation: config.agents,
          speed: config.speed,
          paused: config.paused,
        });
  let pending: ReturnType<typeof setTimeout> | null = null;
  const flush = (): void => {
    pending = null;
    const latest = model.frames.latest;
    const oldest = model.frames.oldestTick;
    if (latest) series.sample(latest.tick, latest.count, resourceMean(model), performance.now());
    useUi.getState().set({
      status: model.status,
      connection: model.connection,
      tick: latest?.tick ?? 0,
      population: latest?.count ?? 0,
      bufferedRange: oldest !== null && latest ? [oldest, latest.tick] : null,
      dataVersion: useUi.getState().dataVersion + 1,
    });
  };
  model.subscribe((_m, kind) => {
    if (kind === 'status' || kind === 'connection' || kind === 'snapshot') {
      if (pending !== null) clearTimeout(pending);
      flush();
    } else if (pending === null) pending = setTimeout(flush, 150);
  });
  source.start({
    onMessage: (m) => model.ingest(m),
    onConnection: (c) => {
      model.setConnection(c);
      if (c.state === 'open') useUi.getState().set({ controlError: null });
    },
    onControlError: (message) => {
      useUi.getState().set({ controlError: message || null });
    },
  });
  return {
    config,
    model,
    source,
    series,
    send: (cmd) => source.send(cmd),
    stop: () => {
      if (pending !== null) clearTimeout(pending);
      source.stop();
    },
  };
}
