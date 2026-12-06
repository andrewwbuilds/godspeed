import type { DataSource } from './data/DataSource';
import { SyntheticSource } from './data/synthetic/SyntheticSource';
import { WebSocketSource } from './data/WebSocketSource';
import type { ControlCommand } from './domain/types';
import type { LodMode } from './render/lod';
import { useUi } from './state/store';
import { WorldModel } from './world/WorldModel';

export interface SessionConfig {
  source: 'synthetic' | 'ws';
  url: string;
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

/**
 * URL parameters: ?source=synthetic|ws, &url=ws://host/worlds/1/stream, &seed=, &map=, &agents=,
 * &speed=, &paused=1, &lod=auto|detail|dots|density. Defaults: synthetic fixture, seed 7, 128x128, 600 agents.
 */
export function parseConfig(search: string): SessionConfig {
  const p = new URLSearchParams(search);
  const speed = Number(p.get('speed'));
  return {
    source: p.get('source') === 'ws' ? 'ws' : 'synthetic',
    url: p.get('url') ?? 'ws://127.0.0.1:8000/worlds/0/stream',
    seed: intParam(p, 'seed', 7, 0, 2 ** 31 - 1),
    map: intParam(p, 'map', 128, 16, 1024),
    agents: intParam(p, 'agents', 600, 0, 200_000),
    speed: Number.isFinite(speed) && speed > 0 ? speed : 1,
    paused: p.get('paused') === '1',
    lod: (['detail', 'dots', 'density'] as const).find((l) => l === p.get('lod')) ?? 'auto',
  };
}

export interface Session {
  readonly config: SessionConfig;
  readonly model: WorldModel;
  readonly source: DataSource;
  send(cmd: ControlCommand): void;
  stop(): void;
}

export function startSession(config: SessionConfig): Session {
  const model = new WorldModel();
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
  source.start({ onMessage: (m) => model.ingest(m), onConnection: (c) => model.setConnection(c) });
  return {
    config,
    model,
    source,
    send: (cmd) => source.send(cmd),
    stop: () => {
      if (pending !== null) clearTimeout(pending);
      source.stop();
    },
  };
}
