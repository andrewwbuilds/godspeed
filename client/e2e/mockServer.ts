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
 * Minimal stand-in for the Engineer 3 server (server/streaming.py + server/app.py wire formats),
 * used only by e2e tests: WS keyframe on connect, ring replay on ?last_seq=, deltas at 10 Hz,
 * resync on request; REST for capabilities, interventions (validated like the real server),
 * checkpoints, forks, branches and the stored-snapshot/event history that replay reads.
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
  /** Every intervention POST body the UI sent, in order. */
  interventionRequests: unknown[];
  dropAll(): void;
  skipNextSeq(): void;
  close(): Promise<void>;
}

interface MockBranch {
  branch_id: string;
  world_id: number;
  name: string | null;
  parent_branch_id: string | null;
  parent_checkpoint_id: string | null;
  fork_tick: number;
  created_at: number;
  policy_mode: string;
  tick: number;
  state: string;
  interventions: Record<string, unknown>[];
  children: string[];
  parent_deleted: boolean;
}

interface MockIntervention {
  intervention_id: string;
  world_id: number;
  branch_id: string;
  intervention_type: string;
  region: [number, number, number, number] | null;
  parameters: Record<string, number | string | boolean>;
  requested_tick: number | null;
  applied_tick: number | null;
  status: 'pending' | 'applied' | 'failed';
  submitted_at: number;
  result: Record<string, unknown> | null;
  mock: boolean;
  data_label: string;
}

const H = 24;
const W = 24;
const N = 30;
const SNAP_EVERY = 5;
const DATA_LABEL = 'SYNTHETIC';

const INTERVENTION_SPECS = [
  {
    intervention_type: 'add_resource',
    description: 'Add food units to every non-wall cell.',
    region: 'optional',
    parameters: { amount: { kind: 'number', description: 'Food added per cell', required: true, minimum: 0, maximum: 5, choices: [], default: null } },
  },
  {
    intervention_type: 'remove_resource',
    description: 'Remove a fraction of the food in a region.',
    region: 'optional',
    parameters: { fraction: { kind: 'number', description: 'Fraction removed', required: true, minimum: 0, maximum: 1, choices: [], default: null } },
  },
  {
    intervention_type: 'set_terrain',
    description: 'Place or clear walls.',
    region: 'required',
    parameters: { terrain: { kind: 'enum', description: 'Cell type', required: true, choices: ['floor', 'wall'], default: null } },
  },
];

export async function startMockServer(): Promise<MockServer> {
  let seq = 0;
  let tick = 0;
  const ring: [number, string][] = [];
  const sockets = new Set<WebSocket>();
  const connections: string[] = [];
  const clientMessages: unknown[] = [];
  const interventionRequests: unknown[] = [];
  let skip = false;
  const pos = (t: number) => Float32Array.from(Array.from({ length: N }, (_, i) => [4 + ((i * 3 + t * 0.2) % 16), 4 + ((i * 5 + t * 0.15) % 16)]).flat());
  const visual = () => Float32Array.from(Array.from({ length: N }, (_, i) => [0.8, 0.7, 1, i % 4, tick, 1, 16]).flat());
  const ids = Int32Array.from({ length: N }, (_, i) => i + 1);
  const envelope = (kind: string, payload: unknown) =>
    JSON.stringify({ schema_version: '0.1.0', world_id: 1, branch_id: 'main', seq, tick, server_time: Date.now() / 1000, kind, mock: true, data_label: DATA_LABEL, payload });

  const terrain = Uint8Array.from({ length: H * W }, (_, i) => (((i % W) + Math.floor(i / W)) % 5 === 0 ? 0 : 2));
  const resQ = new Uint8Array(H * W).fill(128);
  let terrainDirty = false;
  let resDirty = false;

  const keyframe = () => {
    seq++;
    return envelope('snapshot', {
      status: { state: runState, tick, tick_rate_hz: runState === 'running' ? 10 : 0, population: N, branch_id: 'main', error: null },
      population: N,
      terrain: pack(terrain, [H, W], 'uint8'),
      resources: pack(resQ, [1, H, W], 'uint8'),
      agents: { ids: pack(ids, [N], 'int32'), pos: pack(pos(tick), [N, 2], 'float32'), visual: pack(visual(), [N, 7], 'float32') },
      objects: pack(new Float32Array(0), [0, 0], 'float32'),
    });
  };
  const send = (ws: WebSocket, data: string) => {
    if (ws.readyState === ws.OPEN) ws.send(data);
  };

  let runState: 'created' | 'paused' | 'running' = 'running';
  const stats = { ticks_total: 0, ticks_per_second: 0, last_tick_ms: 0, stream_clients: 0, stream_seq: 0, stream_messages: 0, stream_bytes: 0, dropped_messages: 0, keyframes_sent: 0, pending_interventions: 0, events_stored: 0 };

  // ---- branch / checkpoint / intervention state ----

  const branches: MockBranch[] = [
    {
      branch_id: 'main',
      world_id: 1,
      name: 'e2e world',
      parent_branch_id: null,
      parent_checkpoint_id: null,
      fork_tick: 0,
      created_at: 1_796_000_000,
      policy_mode: 'frozen',
      tick: 0,
      state: 'created',
      interventions: [],
      children: [],
      parent_deleted: false,
    },
  ];
  const checkpoints: Record<string, unknown>[] = [];
  const interventions: MockIntervention[] = [];
  let ckSeq = 0;
  let worldSeq = 1;

  const main = () => branches[0]!;
  const branchById = (id: string) => branches.find((b) => b.branch_id === id) ?? null;

  const applyDue = (now: number): void => {
    for (const iv of interventions) {
      if (iv.status !== 'pending') continue;
      if (iv.requested_tick != null && iv.requested_tick > now) continue;
      iv.status = 'applied';
      iv.applied_tick = now;
      iv.result = { applied_at_tick: now };
      if (iv.world_id === 1) {
        const [r0, c0, r1, c1] = iv.region ?? [0, 0, H, W];
        for (let r = Math.max(0, r0); r < Math.min(H, r1); r++) {
          for (let c = Math.max(0, c0); c < Math.min(W, c1); c++) {
            const i = r * W + c;
            if (iv.intervention_type === 'add_resource') resQ[i] = Math.min(255, resQ[i]! + Math.round(Number(iv.parameters.amount) * 20));
            else if (iv.intervention_type === 'remove_resource') resQ[i] = Math.round(resQ[i]! * (1 - Number(iv.parameters.fraction)));
            else if (iv.intervention_type === 'set_terrain') terrain[i] = iv.parameters.terrain === 'wall' ? 1 : 0;
          }
        }
        if (iv.intervention_type === 'set_terrain') terrainDirty = true;
        else resDirty = true;
      }
      main().interventions.push({
        intervention_id: iv.intervention_id,
        intervention_type: iv.intervention_type,
        parameters: iv.parameters,
        region: iv.region,
        applied_tick: now,
      });
      stats.pending_interventions = interventions.filter((x) => x.status === 'pending').length;
    }
  };

  const timer = setInterval(() => {
    if (runState !== 'running') return;
    tick++;
    main().tick = tick;
    main().state = runState;
    applyDue(tick);
    seq++;
    if (skip) {
      skip = false;
      seq++;
    }
    const data = envelope('delta', {
      population: N,
      agents: { upsert: { ids: pack(ids, [N], 'int32'), pos: pack(pos(tick), [N, 2], 'float32'), visual: pack(visual(), [N, 7], 'float32') }, removed: pack(new Int32Array(0), [0], 'int32') },
      terrain: terrainDirty ? { full: pack(terrain, [H, W], 'uint8') } : null,
      resources: resDirty ? { full: pack(resQ, [1, H, W], 'uint8') } : null,
    });
    terrainDirty = false;
    resDirty = false;
    ring.push([seq, data]);
    if (ring.length > 200) ring.shift();
    for (const ws of sockets) send(ws, data);
  }, 100);

  // Forked worlds advance on their own timer while running (independent execution).
  const branchTimer = setInterval(() => {
    for (const b of branches) {
      if (b.world_id !== 1 && b.state === 'running') {
        b.tick += 1;
        applyDue(b.tick);
      }
    }
  }, 100);

  const worldInfo = (b: MockBranch = main()) => ({
    world_id: b.world_id,
    name: b.name,
    branch_id: b.branch_id,
    state: b.world_id === 1 ? runState : b.state,
    tick: b.world_id === 1 ? tick : b.tick,
    tick_rate_hz: 10,
    population: N,
    adapter: 'mock_jax',
    policy: 'random',
    policy_mode: b.policy_mode,
    seed: 5,
    config_hash: 'e2e',
    experiment_id: null,
    mock: true,
    data_label: DATA_LABEL,
    sim_version: 'mock_jax-e2e',
    created_at: b.created_at,
    error: null,
    parent_checkpoint_id: b.parent_checkpoint_id,
    policy_info: {
      policy_id: 'random',
      kind: 'baseline_random',
      version: '0',
      is_baseline: true,
      supports_learning: false,
      learning_enabled: false,
      notes: 'uniform random baseline; SYNTHETIC',
      checkpoint_ref: '',
      metadata: {},
    },
    stats,
  });

  const branchInfo = (b: MockBranch) => ({
    branch_id: b.branch_id,
    world_id: b.world_id,
    name: b.name,
    parent_branch_id: b.parent_branch_id,
    parent_checkpoint_id: b.parent_checkpoint_id,
    fork_tick: b.fork_tick,
    created_at: b.created_at,
    experiment_id: null,
    seed: 5,
    config_hash: 'e2e',
    policy_mode: b.policy_mode,
    checkpoints: checkpoints.filter((c) => c.branch_id === b.branch_id).map((c) => String(c.checkpoint_id)),
    interventions: b.interventions,
    children: b.children,
    live: b.world_id === 1 ? runState !== 'created' : b.state === 'running',
    parent_deleted: b.parent_deleted,
    mock: true,
    data_label: DATA_LABEL,
  });

  const capabilities = (adapter: string) => ({
    adapter,
    sim_version: `${adapter}-e2e`,
    mock: true,
    data_label: DATA_LABEL,
    observation_format: `${adapter}-0`,
    policy: worldInfo().policy_info,
    supports_checkpoint: true,
    interventions: adapter === 'mock_jax' ? INTERVENTION_SPECS : [],
    terrain_legend: { 0: 'water', 1: 'wall', 2: 'grass' },
    resource_channels: ['food'],
    agent_visual_fields: ['energy', 'hydration', 'health', 'lineage_id', 'age', 'last_action', 'last_symbol'],
    event_types: ['consume', 'emit', 'death', 'intervention_applied'],
    notes: "Engineer 2 mock gridworld, task 'food_collection'. SYNTHETIC; not a simulation result.",
  });

  const adapters = {
    adapters: {
      fixture: { available: true, mock: true, reason: 'deterministic NumPy fixture' },
      mock_jax: { available: true, mock: true, reason: "Engineer 2's pure-JAX mock gridworld, SYNTHETIC" },
      engine1: { available: false, mock: false, reason: 'not integrated' },
    },
    capabilities: {
      fixture: { ...capabilities('fixture'), interventions: [] },
      mock_jax: capabilities('mock_jax'),
    },
  };

  // ---- stored history (snapshots + events) per branch ----

  const snapshotRow = (b: MockBranch, t: number) => {
    const rows: number[][] = [];
    const resources: number[][][] = [];
    for (let r = 0; r < H; r++) {
      const trow: number[] = [];
      const rrow: number[][] = [];
      for (let c = 0; c < W; c++) {
        const i = r * W + c;
        const food = b.world_id === 1 ? resQ[i]! / 255 : 0.4 + 0.2 * Math.sin((t + i) / 9);
        trow.push(terrain[i]!);
        rrow.push([food]);
      }
      rows.push(trow);
      resources.push(rrow);
    }
    return {
      schema_version: '0.1.0',
      world_id: b.world_id,
      branch_id: b.branch_id,
      tick: t,
      terrain: rows,
      resources,
      agent_ids: Array.from({ length: N }, (_, i) => i + 1),
      agent_positions: Array.from({ length: N }, (_, i) => [4 + ((i * 3 + t * 0.2) % 16), 4 + ((i * 5 + t * 0.15) % 16)]),
      agent_visual_states: Array.from({ length: N }, (_, i) => [0.8, 0.7, 1, i % 4, t, 1, 16]),
      object_states: [],
      population: N,
      mock: true,
      data_label: DATA_LABEL,
    };
  };

  const snapshotRows = (b: MockBranch): Record<string, unknown>[] => {
    const out: Record<string, unknown>[] = [];
    for (let t = 0; t <= (b.world_id === 1 ? tick : b.tick); t += SNAP_EVERY) out.push(snapshotRow(b, t));
    return out;
  };

  const eventRowsFor = (b: MockBranch) => {
    const out: Record<string, unknown>[] = [];
    const top = b.world_id === 1 ? tick : b.tick;
    for (let t = Math.max(1, top - 60); t <= top; t++) {
      out.push({ world_id: b.world_id, branch_id: b.branch_id, tick: t, event_type: 'consume', agent_id: (t % N) + 1, target_id: null, location: [4, 4], payload: { units: 1 }, data_label: DATA_LABEL, mock: true });
    }
    for (const iv of interventions.filter((x) => x.branch_id === b.branch_id && x.status === 'applied')) {
      out.push({
        world_id: b.world_id,
        branch_id: b.branch_id,
        tick: iv.applied_tick,
        event_type: 'intervention_applied',
        agent_id: null,
        target_id: null,
        location: null,
        payload: { intervention_type: iv.intervention_type, parameters: iv.parameters, region: iv.region },
        data_label: DATA_LABEL,
        mock: true,
      });
    }
    return out.sort((a, b2) => Number(a.tick) - Number(b2.tick));
  };

  const json = (res: http.ServerResponse, code: number, body: unknown) => {
    res.writeHead(code, { 'content-type': 'application/json' }).end(JSON.stringify(body));
  };
  const fail = (res: http.ServerResponse, code: number, codeName: string, message: string, details?: unknown) =>
    json(res, code, { error: { code: codeName, message, details: details ?? null } });

  const readBody = async (req: http.IncomingMessage): Promise<unknown> => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    const text = Buffer.concat(chunks).toString('utf8');
    return text ? JSON.parse(text) : {};
  };

  const validateIntervention = (body: Record<string, unknown>): { ok: true; value: MockIntervention } | { ok: false; code: string; message: string } => {
    const type = String(body.intervention_type ?? '');
    const spec = INTERVENTION_SPECS.find((s) => s.intervention_type === type);
    if (!spec) return { ok: false, code: 'unsupported_intervention', message: `${type} is not supported by adapter 'mock_jax'` };
    const params = (body.parameters ?? {}) as Record<string, number | string | boolean>;
    for (const [name, p] of Object.entries(spec.parameters)) {
      const v = params[name];
      if (v == null) return { ok: false, code: 'invalid_parameters', message: `missing parameter '${name}'` };
      if (p.kind === 'enum') {
        if (!p.choices!.includes(String(v))) return { ok: false, code: 'invalid_parameters', message: `${name} must be one of ${p.choices!.join(', ')}` };
      } else {
        const n = Number(v);
        if (!Number.isFinite(n) || (p.minimum != null && n < p.minimum) || (p.maximum != null && n > p.maximum)) {
          return { ok: false, code: 'invalid_parameters', message: `${name}=${String(v)} outside [${p.minimum}, ${p.maximum}]` };
        }
      }
    }
    let region: [number, number, number, number] | null = null;
    if (Array.isArray(body.region)) {
      const [r0, c0, r1, c1] = body.region as number[];
      if (!(r0! >= 0 && r0! < r1! && r1! <= H && c0! >= 0 && c0! < c1! && c1! <= W)) {
        return { ok: false, code: 'invalid_region', message: `region ${JSON.stringify(body.region)} outside the world` };
      }
      region = [r0!, c0!, r1!, c1!];
    }
    if (spec.region === 'required' && region == null) return { ok: false, code: 'invalid_region', message: 'this intervention requires a region' };
    const sched = body.scheduled_tick == null ? null : Number(body.scheduled_tick);
    if (sched != null && sched < tick) return { ok: false, code: 'scheduled_tick_in_past', message: `scheduled_tick ${sched} is before the current tick ${tick}` };
    return {
      ok: true,
      value: {
        intervention_id: `iv-${interventions.length + 1}`,
        world_id: 1,
        branch_id: 'main',
        intervention_type: type,
        region,
        parameters: params,
        requested_tick: sched,
        applied_tick: null,
        status: 'pending',
        submitted_at: Date.now() / 1000,
        result: null,
        mock: true,
        data_label: DATA_LABEL,
      },
    };
  };

  const server = http.createServer((req, res) => {
    res.setHeader('access-control-allow-origin', '*');
    res.setHeader('access-control-allow-headers', 'content-type');
    res.setHeader('access-control-allow-methods', 'GET, POST, DELETE, OPTIONS');
    if (req.method === 'OPTIONS') {
      res.writeHead(204).end();
      return;
    }
    const url = new URL(req.url ?? '/', 'http://x');
    const path = url.pathname;
    const q = url.searchParams;
    const worldId = Number(/^\/worlds\/(\d+)/.exec(path)?.[1] ?? 1);
    const branch = branches.find((b) => b.world_id === worldId) ?? main();

    if (req.method === 'POST') {
      void (async () => {
        const body = (await readBody(req).catch(() => ({}))) as Record<string, unknown>;
        if (path === '/worlds') return json(res, 201, { ...worldInfo(), state: 'created', population: null });
        if (path === '/worlds/1/init') {
          runState = 'paused';
          main().state = 'paused';
          return json(res, 200, worldInfo());
        }
        if (path === '/worlds/1/start') {
          runState = 'running';
          main().state = 'running';
          broadcastStatus();
          return json(res, 200, worldInfo());
        }
        if (path === '/worlds/1/pause') {
          runState = 'paused';
          main().state = 'paused';
          broadcastStatus();
          return json(res, 200, worldInfo());
        }
        if (path === '/worlds/1/step') {
          tick++;
          applyDue(tick);
          return json(res, 200, worldInfo());
        }
        if (path === '/worlds/1/speed') return json(res, 200, worldInfo());
        if (/^\/worlds\/\d+\/(start|pause|step)$/.test(path)) {
          if (branch.world_id === 1) return json(res, 200, worldInfo());
          branch.state = path.endsWith('start') ? 'running' : path.endsWith('pause') ? 'paused' : branch.state;
          if (path.endsWith('step')) branch.tick += 1;
          return json(res, 200, worldInfo(branch));
        }
        if (path === '/worlds/1/interventions') {
          interventionRequests.push(body);
          const v = validateIntervention(body);
          if (!v.ok) return fail(res, 422, v.code, v.message);
          interventions.push(v.value);
          stats.pending_interventions = interventions.filter((x) => x.status === 'pending').length;
          return json(res, 202, v.value);
        }
        if (path === '/worlds/1/checkpoints') {
          ckSeq += 1;
          const ck = {
            checkpoint_id: `ck-${ckSeq}`,
            world_id: 1,
            branch_id: 'main',
            tick,
            label: (body.label as string | undefined) ?? null,
            created_at: Date.now() / 1000,
            size_bytes: 1024,
            policy_mode: 'frozen',
            mock: true,
            data_label: DATA_LABEL,
            manifest: {},
          };
          checkpoints.push(ck);
          return json(res, 201, ck);
        }
        if (path === '/worlds/1/fork') {
          const ck = checkpoints.find((c) => c.checkpoint_id === body.checkpoint_id);
          if (!ck) return fail(res, 404, 'not_found', `no checkpoint ${String(body.checkpoint_id)}`);
          worldSeq += 1;
          const parent = main();
          const child: MockBranch = {
            branch_id: `br-${worldSeq}`,
            world_id: worldSeq,
            name: (body.name as string | undefined) ?? `fork of ${String(ck.label ?? ck.checkpoint_id)}`,
            parent_branch_id: parent.branch_id,
            parent_checkpoint_id: String(ck.checkpoint_id),
            fork_tick: Number(ck.tick),
            created_at: Date.now() / 1000,
            policy_mode: (body.policy_mode as string | undefined) ?? parent.policy_mode,
            tick: Number(ck.tick),
            state: 'paused',
            interventions: [],
            children: [],
            parent_deleted: false,
          };
          for (const iv of (Array.isArray(body.interventions) ? body.interventions : []) as Record<string, unknown>[]) {
            const type = String(iv.intervention_type ?? '');
            if (!INTERVENTION_SPECS.some((sp) => sp.intervention_type === type)) {
              return fail(res, 422, 'unsupported_intervention', `${type} is not supported by adapter 'mock_jax'`);
            }
            child.interventions.push({
              intervention_id: `iv-fork-${child.branch_id}-${child.interventions.length + 1}`,
              intervention_type: type,
              parameters: iv.parameters ?? {},
              region: iv.region ?? null,
              applied_tick: child.fork_tick,
            });
          }
          parent.children.push(child.branch_id);
          branches.push(child);
          return json(res, 201, worldInfo(child));
        }
        return json(res, 404, { error: { code: 'not_found', message: `no ${path}` } });
      })();
      return;
    }

    if (req.method === 'DELETE') {
      const m = /^\/branches\/([^/]+)$/.exec(path);
      if (m) {
        const b = branchById(decodeURIComponent(m[1]!));
        if (!b) return fail(res, 404, 'not_found', 'no such branch');
        if (b.children.length > 0 && q.get('force') !== 'true') {
          return fail(res, 409, 'branch_has_children', `branch has ${b.children.length} child branch(es)`, { children: b.children });
        }
        const orphans = b.children.slice();
        for (const k of orphans) {
          const kid = branchById(k);
          if (kid) kid.parent_deleted = true;
        }
        const parent = b.parent_branch_id ? branchById(b.parent_branch_id) : null;
        if (parent) parent.children = parent.children.filter((x) => x !== b.branch_id);
        branches.splice(branches.indexOf(b), 1);
        return json(res, 200, { deleted: b.branch_id, orphaned_children: orphans });
      }
      return fail(res, 404, 'not_found', `no ${path}`);
    }

    if (path === '/health') return json(res, 200, { status: 'ok', schema_version: '0.1.0', stream_schema_version: '0.1.0', worlds: branches.length });
    if (path === '/adapters') return json(res, 200, adapters);
    if (path === '/worlds') return json(res, 200, branches.map((b) => worldInfo(b)));
    if (/^\/worlds\/\d+$/.test(path)) return json(res, 200, worldInfo(branch));
    if (/^\/worlds\/\d+\/config$/.test(path))
      return json(res, 200, {
        world_id: branch.world_id,
        config: {
          name: branch.name,
          adapter: 'mock_jax',
          task: 'food_collection',
          policy: 'random',
          policy_mode: branch.policy_mode,
          height: H,
          width: W,
          population: N,
          seed: 5,
          tick_rate_hz: 10,
          telemetry: { movement: 'aggregated', movement_every: 10, snapshot_every: SNAP_EVERY, flush_rows: 50000 },
          experiment_id: null,
          initialize: false,
        },
        config_hash: 'e2e',
        capabilities: capabilities('mock_jax'),
        policy: worldInfo().policy_info,
        mock: true,
        data_label: DATA_LABEL,
      });
    if (/^\/worlds\/\d+\/capabilities$/.test(path)) return json(res, 200, capabilities('mock_jax'));
    if (/^\/worlds\/\d+\/(analytics|genealogy|communications|communities|technologies)$/.test(path)) {
      const kind = path.split('/').pop()!;
      if (kind === 'communities')
        return json(res, 200, { world_id: 1, branch_id: branch.branch_id, kind, status: 'unavailable', reason: 'no interaction events in store', result: { status: 'unavailable', reason: 'no interaction events in store' }, mock: true, data_label: DATA_LABEL });
      return json(res, 200, fixture(kind === 'analytics' ? 'analytics' : kind === 'genealogy' ? 'genealogy' : kind === 'communications' ? 'communications' : 'technologies'));
    }
    if (/^\/worlds\/\d+\/interventions$/.test(path))
      return json(res, 200, interventions.filter((iv) => iv.branch_id === branch.branch_id));
    if (/^\/worlds\/\d+\/checkpoints$/.test(path))
      return json(res, 200, checkpoints.filter((c) => c.branch_id === branch.branch_id));
    if (path === '/branches') return json(res, 200, branches.map(branchInfo));
    if (/^\/branches\/[^/]+$/.test(path)) {
      const b = branchById(decodeURIComponent(path.split('/')[2]!));
      return b ? json(res, 200, branchInfo(b)) : fail(res, 404, 'not_found', 'no such branch');
    }
    const hist = /^\/worlds\/\d+\/history\/([a-z]+)$/.exec(path);
    if (hist) {
      if (hist[1] !== 'snapshots') return json(res, 200, { world_id: branch.world_id, table: hist[1], total: 0, rows: [], segments: [], mock: true, data_label: DATA_LABEL });
      const b = q.get('branch_id') ? branchById(q.get('branch_id')!) ?? branch : branch;
      const rows = snapshotRows(b);
      const limit = Number(q.get('limit') ?? 500);
      const offset = Number(q.get('offset') ?? 0);
      return json(res, 200, { world_id: b.world_id, table: 'snapshots', total: rows.length, rows: rows.slice(offset, offset + limit), segments: [], mock: true, data_label: DATA_LABEL });
    }
    if (/^\/worlds\/\d+\/events$/.test(path)) {
      const b = q.get('branch_id') ? branchById(q.get('branch_id')!) ?? branch : branch;
      const rows = eventRowsFor(b);
      const limit = Number(q.get('limit') ?? 500);
      return json(res, 200, { world_id: b.world_id, total: rows.length, limit, offset: 0, segments: [], rows: rows.slice(0, limit), mock: true, data_label: DATA_LABEL });
    }
    if (path === '/worlds/1/history/births') return json(res, 200, fixture('births'));
    if (path === '/experiments') return json(res, 200, []);
    res.writeHead(404).end();
  });

  const broadcastStatus = () => {
    seq++;
    const data = envelope('status', { status: { state: runState, tick, tick_rate_hz: runState === 'running' ? 10 : 0, population: N, branch_id: 'main', error: null } });
    for (const ws of sockets) send(ws, data);
  };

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
    interventionRequests,
    dropAll: () => {
      for (const ws of sockets) ws.terminate();
      sockets.clear();
    },
    skipNextSeq: () => {
      skip = true;
    },
    close: async () => {
      clearInterval(timer);
      clearInterval(branchTimer);
      for (const ws of sockets) ws.terminate();
      sockets.clear();
      wss.close();
      server.closeAllConnections?.();
      await new Promise<void>((r) => server.close(() => r()));
    },
  };
}
