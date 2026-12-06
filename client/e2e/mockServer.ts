import http from 'node:http';
import { readFileSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { WebSocketServer, type WebSocket } from 'ws';

/**
 * Captured analytics payloads from a real server run (fixture adapter, world 4, seed 11,
 * 32×32, 96 agents, paused at tick 141) — see e2e/fixtures/README.md. They are SYNTHETIC MOCK
 * data returned by emergence.api.analyze; tests use them to exercise rendering, not science.
 */
const fixture = (name: string): unknown =>
  JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8'));

/**
 * Minimal stand-in for the Engineer 3 server stream (server/streaming.py wire format), used only
 * by e2e tests: keyframe on connect, ring replay on ?last_seq=, deltas at 10 Hz, resync on request.
 * Data is SYNTHETIC.
 */
function pack(arr: ArrayBufferView, shape: number[], dtype: string) {
  return { dtype, shape, b64: Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64') };
}

export interface MockServer {
  url: string;
  /** REST base (http://127.0.0.1:port) for ?api=… */
  httpUrl: string;
  connections: string[];
  clientMessages: unknown[];
  dropAll(): void;
  skipNextSeq(): void;
  close(): Promise<void>;
}

export async function startMockServer(): Promise<MockServer> {
  const H = 24;
  const W = 24;
  const N = 30;
  const terrain = new Uint8Array(H * W).map((_, i) => ((i % W) + Math.floor(i / W)) % 5 === 0 ? 0 : 2);
  let seq = 0;
  let tick = 0;
  const ring: [number, string][] = [];
  const sockets = new Set<WebSocket>();
  const connections: string[] = [];
  const clientMessages: unknown[] = [];
  let skip = false;
  const pos = (t: number) => Float32Array.from(Array.from({ length: N }, (_, i) => [4 + ((i * 3 + t * 0.2) % 16), 4 + ((i * 5 + t * 0.15) % 16)]).flat());
  const visual = () => Float32Array.from(Array.from({ length: N }, (_, i) => [0.8, 0.7, 1, i % 4, tick, 1, 16]).flat());
  const ids = Int32Array.from({ length: N }, (_, i) => i + 1);
  const envelope = (kind: string, payload: unknown) =>
    JSON.stringify({ schema_version: '0.1.0', world_id: 1, branch_id: 'main', seq, tick, server_time: Date.now() / 1000, kind, mock: true, data_label: 'SYNTHETIC', payload });
  const keyframe = () => {
    seq++;
    return envelope('snapshot', {
      status: { state: runState, tick, tick_rate_hz: runState === 'running' ? 10 : 0, population: N, branch_id: 'main', error: null },
      population: N,
      terrain: pack(terrain, [H, W], 'uint8'),
      resources: pack(new Uint8Array(H * W).fill(128), [1, H, W], 'uint8'),
      agents: { ids: pack(ids, [N], 'int32'), pos: pack(pos(tick), [N, 2], 'float32'), visual: pack(visual(), [N, 7], 'float32') },
      objects: pack(new Float32Array(0), [0, 0], 'float32'),
    });
  };
  const send = (ws: WebSocket, data: string) => {
    if (ws.readyState === ws.OPEN) ws.send(data);
  };
  const timer = setInterval(() => {
    tick++;
    seq++;
    if (skip) {
      skip = false;
      seq++;
    }
    const data = envelope('delta', {
      population: N,
      agents: { upsert: { ids: pack(ids, [N], 'int32'), pos: pack(pos(tick), [N, 2], 'float32'), visual: pack(visual(), [N, 7], 'float32') }, removed: pack(new Int32Array(0), [0], 'int32') },
      terrain: null,
      resources: null,
    });
    ring.push([seq, data]);
    if (ring.length > 200) ring.shift();
    for (const ws of sockets) send(ws, data);
  }, 100);

  let runState: 'created' | 'paused' | 'running' = 'created';
  const stats = { ticks_total: 0, ticks_per_second: 0, last_tick_ms: 0, stream_clients: 0, stream_seq: 0, stream_messages: 0, stream_bytes: 0, dropped_messages: 0, keyframes_sent: 0, pending_interventions: 0, events_stored: 0 };
  const worldInfo = () => ({
    world_id: 1,
    name: 'e2e world',
    branch_id: 'main',
    state: runState,
    tick,
    tick_rate_hz: 10,
    population: N,
    adapter: 'mock_jax',
    policy: 'random',
    policy_mode: 'frozen',
    seed: 5,
    config_hash: 'e2e',
    experiment_id: null,
    mock: true,
    data_label: 'SYNTHETIC',
    sim_version: 'mock_jax-e2e',
    created_at: 1_796_000_000,
    error: null,
    parent_checkpoint_id: null,
    stats,
  });
  const adapters = {
    adapters: {
      fixture: { available: true, mock: true, reason: 'deterministic NumPy fixture' },
      mock_jax: { available: true, mock: true, reason: "Engineer 2's pure-JAX mock gridworld, SYNTHETIC" },
      engine1: { available: false, mock: false, reason: 'not integrated' },
    },
    capabilities: {
      fixture: { adapter: 'fixture', mock: true, data_label: 'SYNTHETIC', sim_version: 'fixture-e2e', observation_format: 'fixture-0', supports_checkpoint: true, interventions: [], terrain_legend: {}, resource_channels: ['food'], agent_visual_fields: ['energy'], event_types: ['consume', 'emit', 'death'], notes: "fixture, task 'food_collection'" },
      mock_jax: { adapter: 'mock_jax', mock: true, data_label: 'SYNTHETIC', sim_version: 'mock_jax-e2e', observation_format: 'mock_jax-0', supports_checkpoint: true, interventions: [], terrain_legend: { '0': 'floor' }, resource_channels: ['food'], agent_visual_fields: ['energy'], event_types: ['consume', 'emit', 'death'], notes: "Engineer 2 mock gridworld, task 'food_collection'. SYNTHETIC" },
    },
  };
  const broadcastStatus = () => {
    seq++;
    const data = envelope('status', { status: { state: runState, tick, tick_rate_hz: runState === 'running' ? 10 : 0, population: N, branch_id: 'main', error: null } });
    for (const ws of sockets) send(ws, data);
  };
  const json = (res: http.ServerResponse, code: number, body: unknown) => {
    res.writeHead(code, { 'content-type': 'application/json' }).end(JSON.stringify(body));
  };
  const server = http.createServer((req, res) => {
    res.setHeader('access-control-allow-origin', '*');
    res.setHeader('access-control-allow-headers', 'content-type');
    if (req.method === 'OPTIONS') {
      res.writeHead(204).end();
      return;
    }
    const url = new URL(req.url ?? '/', 'http://x');
    const path = url.pathname;
    if (req.method === 'POST') {
      req.resume();
      if (path === '/worlds') return json(res, 201, { ...worldInfo(), state: 'created', population: null });
      if (path === '/worlds/1/init') {
        runState = 'paused';
        return json(res, 200, worldInfo());
      }
      if (path === '/worlds/1/start') {
        runState = 'running';
        broadcastStatus();
        return json(res, 200, worldInfo());
      }
      if (path === '/worlds/1/pause') {
        runState = 'paused';
        broadcastStatus();
        return json(res, 200, worldInfo());
      }
      if (path === '/worlds/1/step') {
        tick++;
        return json(res, 200, worldInfo());
      }
      if (path === '/worlds/1/speed') return json(res, 200, worldInfo());
      if (path === '/worlds/1/checkpoints') return json(res, 201, { checkpoint_id: 'ck-1', world_id: 1, branch_id: 'main', tick, label: 'e2e', created_at: 1, size_bytes: 10, policy_mode: 'frozen', mock: true, data_label: 'SYNTHETIC', manifest: {} });
      return json(res, 404, { error: { code: 'not_found', message: `no ${path}` } });
    }
    if (path === '/health') return json(res, 200, { status: 'ok', schema_version: '0.1.0', stream_schema_version: '0.1.0', worlds: 1 });
    if (path === '/adapters') return json(res, 200, adapters);
    if (path === '/worlds') return json(res, 200, [worldInfo()]);
    if (path === '/worlds/1') return json(res, 200, worldInfo());
    if (path === '/worlds/1/capabilities')
      return json(res, 200, { agent_visual_fields: ['energy', 'hydration', 'health', 'lineage_id', 'age', 'last_action', 'last_symbol'], terrain_legend: { '0': 'water', '2': 'grass' }, resource_channels: ['food'] });
    if (path === '/worlds/1/analytics') return json(res, 200, fixture('analytics'));
    if (path === '/worlds/1/genealogy') return json(res, 200, fixture('genealogy'));
    if (path === '/worlds/1/communications') return json(res, 200, fixture('communications'));
    if (path === '/worlds/1/technologies') return json(res, 200, fixture('technologies'));
    if (path === '/worlds/1/communities')
      return json(res, 200, { world_id: 1, branch_id: 'main', kind: 'communities', status: 'unavailable', reason: 'no interaction events in store', result: { status: 'unavailable', reason: 'no interaction events in store' }, mock: true, data_label: 'SYNTHETIC' });
    if (path === '/worlds/1/events') return json(res, 200, fixture('events'));
    if (path === '/worlds/1/history/births') return json(res, 200, fixture('births'));
    if (path === '/branches') return json(res, 200, fixture('branches'));
    if (path === '/worlds/1/checkpoints') return json(res, 200, []);
    if (path === '/experiments') return json(res, 200, []);
    if (path.endsWith('/capabilities')) {
      return json(res, 200, { agent_visual_fields: ['energy', 'hydration', 'health', 'lineage_id', 'age', 'last_action', 'last_symbol'], terrain_legend: { '0': 'water', '2': 'grass' }, resource_channels: ['food'] });
    }
    res.writeHead(404).end();
  });
  const wss = new WebSocketServer({ server });
  wss.on('connection', (ws, req) => {
    connections.push(req.url ?? '');
    sockets.add(ws);
    const last = new URL(req.url ?? '/', 'http://x').searchParams.get('last_seq');
    const lastSeq = last === null ? null : Number(last);
    if (lastSeq !== null && ring.length > 0 && ring[0]![0] <= lastSeq + 1) {
      for (const [s, d] of ring) if (s > lastSeq) send(ws, d);
    } else send(ws, keyframe());
    ws.on('message', (m) => {
      const msg: unknown = JSON.parse(String(m));
      clientMessages.push(msg);
      if ((msg as { type?: string }).type === 'resync') send(ws, keyframe());
    });
    ws.on('close', () => sockets.delete(ws));
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const port = (server.address() as AddressInfo).port;
  return {
    url: `ws://127.0.0.1:${port}/worlds/1/stream`,
    httpUrl: `http://127.0.0.1:${port}`,
    connections,
    clientMessages,
    dropAll: () => {
      for (const ws of sockets) ws.terminate();
      sockets.clear();
    },
    skipNextSeq: () => {
      skip = true;
    },
    close: async () => {
      clearInterval(timer);
      for (const ws of sockets) ws.terminate();
      sockets.clear();
      wss.close();
      server.closeAllConnections?.();
      await new Promise<void>((r) => server.close(() => r()));
    },
  };
}
