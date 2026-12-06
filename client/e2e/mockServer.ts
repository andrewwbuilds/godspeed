import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { WebSocketServer, type WebSocket } from 'ws';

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
      status: { state: 'running', tick, tick_rate_hz: 10, population: N, branch_id: 'main', error: null },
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

  const server = http.createServer((req, res) => {
    res.setHeader('access-control-allow-origin', '*');
    res.setHeader('access-control-allow-headers', 'content-type');
    if (req.method === 'OPTIONS') {
      res.writeHead(204).end();
      return;
    }
    if (req.url?.endsWith('/capabilities')) {
      res.writeHead(200, { 'content-type': 'application/json' }).end(
        JSON.stringify({ agent_visual_fields: ['energy', 'hydration', 'health', 'lineage_id', 'age', 'last_action', 'last_symbol'], terrain_legend: { '0': 'water', '2': 'grass' }, resource_channels: ['food'] }),
      );
      return;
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
      wss.close();
      await new Promise<void>((r) => server.close(() => r()));
    },
  };
}
