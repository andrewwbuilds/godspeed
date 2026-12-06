/**
 * Decoder for the Engineer 3 server stream (WS /worlds/{id}/stream, server/streaming.py):
 *
 *   {schema_version, world_id, branch_id, seq, tick, server_time, kind, mock, data_label, payload}
 *
 * kind = snapshot (keyframe) | delta | events | status. Numeric arrays are packed as
 * {dtype, shape, b64} (little-endian, row-major). Field meanings follow contracts/ schema
 * 0.1.0 (WorldSnapshot, SimulationEvent, BirthEvent). The generated client in
 * src/api/generated/ will replace the hand-written payload types here once the server thread
 * lands it; this module is the only place that knows the wire shape.
 */
import {
  SILENT,
  allocFrame,
  freezeFrame,
  type AgentFrame,
  type BirthRecord,
  type DataLabel,
  type ResourceField,
  type SessionStatus,
  type SimEvent,
  type SourceMessage,
  type WorldObjects,
  type WorldStatic,
} from '../domain/types';
import { IdIndex } from '../world/IdIndex';

export const CLIENT_SCHEMA_VERSION = '0.1.0';
export const ENVELOPE_KINDS = ['snapshot', 'delta', 'events', 'status'] as const;
export type EnvelopeKind = (typeof ENVELOPE_KINDS)[number];

export interface Envelope {
  schema_version: string;
  world_id: number;
  branch_id: string;
  seq: number;
  tick: number;
  server_time: number;
  kind: EnvelopeKind;
  mock: boolean;
  data_label: DataLabel;
  payload: Record<string, unknown>;
}

export interface PackedArray {
  dtype: string;
  shape: number[];
  b64: string;
}

/** Visual-state layout of the server fixture adapter; overridden by capabilities. */
export const DEFAULT_VISUAL_FIELDS = ['energy', 'hydration', 'health', 'lineage_id', 'age', 'last_action', 'last_symbol'] as const;

const FIELD_ALIASES: Record<string, readonly string[]> = {
  energy: ['energy'],
  hydration: ['hydration'],
  health: ['health'],
  age: ['age'],
  lineage: ['lineage_id', 'lineage'],
  action: ['last_action', 'action_type', 'action'],
  symbol: ['last_symbol', 'emitted_symbol', 'symbol'],
};

/** Capabilities a server adapter declares (GET /worlds/{id}/capabilities). */
export interface StreamCapabilities {
  agent_visual_fields?: string[];
  terrain_legend?: Record<string, string>;
  resource_channels?: string[];
  inventory_types?: string[];
}

export interface DecodeContext {
  visualFields: string[];
  terrainNames: Record<number, string>;
  resourceNames: string[];
  inventoryTypes: string[];
  world: WorldStatic | null;
  frame: AgentFrame | null;
  /** Quantised resources as sent, [R][H][W] flattened. */
  resourcesQ: Uint8Array | null;
  resourceChannels: number;
  status: SessionStatus | null;
  baseTickRate: number | null;
}

export function newDecodeContext(): DecodeContext {
  return {
    visualFields: [...DEFAULT_VISUAL_FIELDS],
    terrainNames: {},
    resourceNames: [],
    inventoryTypes: [],
    world: null,
    frame: null,
    resourcesQ: null,
    resourceChannels: 0,
    status: null,
    baseTickRate: null,
  };
}

export function applyCapabilities(ctx: DecodeContext, caps: StreamCapabilities): void {
  if (Array.isArray(caps.agent_visual_fields) && caps.agent_visual_fields.length > 0) ctx.visualFields = caps.agent_visual_fields.map(String);
  if (caps.terrain_legend) for (const [k, v] of Object.entries(caps.terrain_legend)) ctx.terrainNames[Number(k)] = String(v);
  if (Array.isArray(caps.resource_channels)) ctx.resourceNames = caps.resource_channels.map(String);
  if (Array.isArray(caps.inventory_types)) ctx.inventoryTypes = caps.inventory_types.map(String);
  else ctx.inventoryTypes = ctx.visualFields.filter((f) => f.startsWith('inv:')).map((f) => f.slice(4));
}

export type DecodeResult = { ok: true; envelope: Envelope; message: SourceMessage | null } | { ok: false; error: string };

type Obj = Record<string, unknown>;

function isObj(v: unknown): v is Obj {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function num(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function nullableNum(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** Semver compatibility: same major, and for 0.x the same minor. */
export function isCompatibleSchema(version: string, client: string = CLIENT_SCHEMA_VERSION): boolean {
  const [ma, mi] = version.split('.');
  const [ca, ci] = client.split('.');
  if (ma !== ca) return false;
  return ca !== '0' || mi === ci;
}

export function parseEnvelope(raw: unknown): Envelope | string {
  let v: unknown = raw;
  if (typeof raw === 'string') {
    try {
      v = JSON.parse(raw);
    } catch {
      return 'malformed JSON';
    }
  }
  if (!isObj(v)) return 'envelope is not an object';
  const kind = v.kind;
  if (typeof kind !== 'string' || !(ENVELOPE_KINDS as readonly string[]).includes(kind)) return `unknown kind ${String(kind)}`;
  if (typeof v.seq !== 'number' || !Number.isInteger(v.seq)) return 'missing integer seq';
  if (typeof v.tick !== 'number') return 'missing tick';
  if (typeof v.schema_version !== 'string') return 'missing schema_version';
  return {
    schema_version: v.schema_version,
    world_id: num(v.world_id, 0),
    branch_id: typeof v.branch_id === 'string' ? v.branch_id : String(v.branch_id ?? 'main'),
    seq: v.seq,
    tick: v.tick,
    server_time: num(v.server_time, 0),
    kind: kind as EnvelopeKind,
    mock: v.mock !== false,
    data_label: v.data_label === 'REAL' ? 'REAL' : 'SYNTHETIC',
    payload: isObj(v.payload) ? v.payload : {},
  };
}

type Typed = Uint8Array | Int8Array | Uint16Array | Int16Array | Int32Array | Uint32Array | Float32Array | Float64Array;

/** Decode a packed {dtype, shape, b64} array (little-endian). */
export function unpack(v: unknown, name: string): { data: Typed; shape: number[] } {
  if (!isObj(v) || typeof v.dtype !== 'string' || typeof v.b64 !== 'string' || !Array.isArray(v.shape)) throw new Error(`${name}: not a packed array`);
  const shape = v.shape.map((d) => num(d, -1));
  if (shape.some((d) => d < 0 || !Number.isInteger(d))) throw new Error(`${name}: bad shape`);
  const bin = atob(v.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const buf = bytes.buffer;
  let data: Typed;
  switch (v.dtype) {
    case 'uint8':
    case 'bool':
      data = bytes;
      break;
    case 'int8':
      data = new Int8Array(buf);
      break;
    case 'uint16':
      data = new Uint16Array(buf);
      break;
    case 'int16':
      data = new Int16Array(buf);
      break;
    case 'int32':
      data = new Int32Array(buf);
      break;
    case 'uint32':
      data = new Uint32Array(buf);
      break;
    case 'float32':
      data = new Float32Array(buf);
      break;
    case 'float64':
      data = new Float64Array(buf);
      break;
    default:
      throw new Error(`${name}: unsupported dtype ${v.dtype}`);
  }
  const expected = shape.reduce((a, b) => a * b, 1);
  if (data.length !== expected) throw new Error(`${name}: ${data.length} values for shape [${shape.join(', ')}]`);
  return { data, shape };
}

/** Encode helper (tests and fixtures). */
export function pack(data: Typed, shape: number[], dtype: string): PackedArray {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]!);
  return { dtype, shape, b64: btoa(bin) };
}

export function decodeEnvelope(raw: unknown, ctx: DecodeContext): DecodeResult {
  const env = parseEnvelope(raw);
  if (typeof env === 'string') return { ok: false, error: env };
  if (!isCompatibleSchema(env.schema_version)) return { ok: false, error: `unsupported schema_version ${env.schema_version} (client ${CLIENT_SCHEMA_VERSION})` };
  try {
    switch (env.kind) {
      case 'status': {
        const st = isObj(env.payload.status) ? env.payload.status : env.payload;
        return { ok: true, envelope: env, message: { kind: 'status', seq: env.seq, status: decodeStatus(st, env, ctx) } };
      }
      case 'snapshot':
        return { ok: true, envelope: env, message: decodeSnapshot(env, ctx) };
      case 'delta':
        if (!ctx.world || !ctx.frame) return { ok: false, error: 'delta before snapshot' };
        return { ok: true, envelope: env, message: decodeDelta(env, ctx) };
      case 'events':
        return { ok: true, envelope: env, message: decodeEvents(env) };
    }
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}

function decodeStatus(p: Obj, env: Envelope, ctx: DecodeContext): SessionStatus {
  const runState = typeof p.state === 'string' ? p.state : 'unknown';
  const rate = nullableNum(p.tick_rate_hz);
  if (rate !== null && ctx.baseTickRate === null) ctx.baseTickRate = rate;
  const base = ctx.baseTickRate ?? rate ?? 8;
  const status: SessionStatus = {
    tick: num(p.tick, env.tick),
    paused: runState === 'paused' || runState === 'created',
    speed: rate !== null ? rate / base : ctx.status?.speed ?? 1,
    baseTickRate: base,
    dataLabel: env.data_label,
    mock: env.mock || env.data_label === 'SYNTHETIC',
    sessionName: `world ${env.world_id} · branch ${env.branch_id}`,
    runState,
  };
  ctx.status = status;
  return status;
}

function fieldIndex(fields: readonly string[], key: keyof typeof FIELD_ALIASES): number {
  for (const alias of FIELD_ALIASES[key]!) {
    const i = fields.indexOf(alias);
    if (i >= 0) return i;
  }
  return -1;
}

/** {ids, pos, visual} packed agent table -> frozen AgentFrame. */
export function decodeAgentTable(a: unknown, tick: number, ctx: DecodeContext): AgentFrame {
  if (!isObj(a)) throw new Error('agents missing');
  const ids = unpack(a.ids, 'agents.ids').data;
  const pos = unpack(a.pos, 'agents.pos');
  const vis = unpack(a.visual, 'agents.visual');
  const n = ids.length;
  if (pos.data.length !== n * 2) throw new Error('agents.pos not aligned with agents.ids');
  const F = vis.shape[1] ?? 0;
  if (vis.shape[0] !== n && n > 0) throw new Error('agents.visual not aligned with agents.ids');
  const fields = ctx.visualFields;
  const iE = fieldIndex(fields, 'energy');
  const iH = fieldIndex(fields, 'hydration');
  const iHp = fieldIndex(fields, 'health');
  const iA = fieldIndex(fields, 'age');
  const iAct = fieldIndex(fields, 'action');
  const iSym = fieldIndex(fields, 'symbol');
  const iLin = fieldIndex(fields, 'lineage');
  const invIdx = ctx.inventoryTypes.map((t) => fields.indexOf(`inv:${t}`));
  const f = allocFrame(n, invIdx.length, tick);
  const v = vis.data;
  const get = (k: number, j: number, fb: number): number => (j >= 0 && j < F ? v[k * F + j]! : fb);
  for (let k = 0; k < n; k++) {
    f.ids[k] = ids[k]!;
    f.row[k] = pos.data[k * 2]!;
    f.col[k] = pos.data[k * 2 + 1]!;
    f.energy[k] = get(k, iE, NaN);
    f.hydration[k] = get(k, iH, NaN);
    f.health[k] = get(k, iHp, NaN);
    f.age[k] = get(k, iA, -1);
    f.action[k] = get(k, iAct, 255);
    f.symbol[k] = get(k, iSym, SILENT);
    f.lineage[k] = get(k, iLin, -1);
    for (let j = 0; j < invIdx.length; j++) f.inventory[k * invIdx.length + j] = get(k, invIdx[j]!, 0);
  }
  return freezeFrame(f);
}

function resourceFieldFrom(q: Uint8Array, channels: number, w: number, h: number, tick: number): ResourceField {
  const cells = w * h;
  const data = new Float32Array(cells * channels);
  for (let k = 0; k < channels; k++) for (let i = 0; i < cells; i++) data[i * channels + k] = q[k * cells + i]! / 255;
  return { tick, channels, data };
}

function terrainNamesFor(ctx: DecodeContext): Record<number, string> {
  return { ...ctx.terrainNames };
}

function decodeObjects(v: unknown): WorldObjects | null {
  if (v === undefined || v === null) return null;
  const o = unpack(v, 'objects');
  const n = o.shape[0] ?? 0;
  const F = o.shape[1] ?? 0;
  if (n === 0 || F < 2) return null;
  const ids = new Int32Array(n);
  const row = new Float32Array(n);
  const col = new Float32Array(n);
  const kind = new Uint8Array(n);
  for (let k = 0; k < n; k++) {
    ids[k] = k;
    row[k] = o.data[k * F]!;
    col[k] = o.data[k * F + 1]!;
    kind[k] = F > 2 ? o.data[k * F + 2]! : 0;
  }
  return { count: n, ids, row, col, kind, kindNames: [] };
}

function decodeSnapshot(env: Envelope, ctx: DecodeContext): SourceMessage {
  const p = env.payload;
  const t = unpack(p.terrain, 'terrain');
  const [height, width] = t.shape as [number, number];
  if (t.shape.length !== 2 || !height || !width) throw new Error('terrain must be [H, W]');
  const terrain = Uint8Array.from(t.data);
  let elevation: Float32Array | null = null;
  if (p.elevation !== undefined && p.elevation !== null) {
    const e = unpack(p.elevation, 'elevation');
    if (e.shape.length !== 2 || e.shape[0] !== height || e.shape[1] !== width) throw new Error('elevation must match terrain [H, W]');
    elevation = Float32Array.from(e.data);
    if (!elevation.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) throw new Error('elevation values must be in [0, 1]');
  }
  let resources: ResourceField | null = null;
  if (p.resources !== undefined) {
    const r = unpack(p.resources, 'resources');
    if (r.shape.length !== 3 || r.shape[1] !== height || r.shape[2] !== width) throw new Error('resources must be [R, H, W]');
    ctx.resourceChannels = r.shape[0]!;
    ctx.resourcesQ = Uint8Array.from(r.data);
    resources = resourceFieldFrom(ctx.resourcesQ, ctx.resourceChannels, width, height, env.tick);
  }
  const world: WorldStatic = {
    worldId: env.world_id,
    branchId: env.branch_id,
    width,
    height,
    terrain,
    elevation,
    resourceTypes: Array.from({ length: ctx.resourceChannels }, (_, k) => ctx.resourceNames[k] ?? `resource ${k}`),
    inventoryTypes: ctx.inventoryTypes,
    terrainNames: terrainNamesFor(ctx),
  };
  ctx.world = world;
  const frame = decodeAgentTable(p.agents, env.tick, ctx);
  ctx.frame = frame;
  const stObj = isObj(p.status) ? p.status : {};
  const status = decodeStatus({ tick: env.tick, ...stObj }, env, ctx);
  return { kind: 'snapshot', seq: env.seq, world, frame, resources, objects: decodeObjects(p.objects), status };
}

/** Apply a GridDelta ({full} | {cells, values}) to a flat grid in place. Returns true if changed. */
export function applyGridDelta(grid: Uint8Array, d: unknown, name: string): boolean {
  if (!isObj(d)) return false;
  if (d.full !== undefined && d.full !== null) {
    const f = unpack(d.full, `${name}.full`).data;
    if (f.length !== grid.length) throw new Error(`${name}.full size mismatch`);
    grid.set(f);
    return true;
  }
  if (d.cells !== undefined && d.cells !== null) {
    const cells = unpack(d.cells, `${name}.cells`).data;
    const values = unpack(d.values, `${name}.values`).data;
    if (cells.length !== values.length) throw new Error(`${name}: cells/values length mismatch`);
    for (let i = 0; i < cells.length; i++) {
      const c = cells[i]!;
      if (c < 0 || c >= grid.length) throw new Error(`${name}: cell ${c} out of range`);
      grid[c] = values[i]!;
    }
    return cells.length > 0;
  }
  return false;
}

/** Merge an agent delta (upsert + removed) into the previous frame, producing a new frame. */
export function mergeAgents(prev: AgentFrame, upsert: AgentFrame, removed: ArrayLike<number>, tick: number): AgentFrame {
  const drop = new Set<number>();
  for (let i = 0; i < removed.length; i++) drop.add(removed[i]!);
  const up = new IdIndex(upsert.ids, upsert.count);
  let keep = 0;
  const keepIdx = new Int32Array(prev.count);
  for (let i = 0; i < prev.count; i++) {
    const id = prev.ids[i]!;
    if (!drop.has(id) && up.get(id) < 0) keepIdx[keep++] = i;
  }
  const inv = prev.inventorySize;
  const f = allocFrame(keep + upsert.count, inv, tick);
  const copy = (dst: number, src: AgentFrame, s: number): void => {
    f.ids[dst] = src.ids[s]!;
    f.row[dst] = src.row[s]!;
    f.col[dst] = src.col[s]!;
    f.energy[dst] = src.energy[s]!;
    f.hydration[dst] = src.hydration[s]!;
    f.health[dst] = src.health[s]!;
    f.age[dst] = src.age[s]!;
    f.lineage[dst] = src.lineage[s]!;
    f.action[dst] = src.action[s]!;
    f.symbol[dst] = src.symbol[s]!;
    for (let j = 0; j < inv; j++) f.inventory[dst * inv + j] = src.inventorySize === inv ? src.inventory[s * inv + j]! : 0;
  };
  for (let k = 0; k < keep; k++) copy(k, prev, keepIdx[k]!);
  for (let k = 0; k < upsert.count; k++) copy(keep + k, upsert, k);
  return freezeFrame(f);
}

function decodeDelta(env: Envelope, ctx: DecodeContext): SourceMessage {
  const p = env.payload;
  const world = ctx.world!;
  const prev = ctx.frame!;
  const a = isObj(p.agents) ? p.agents : {};
  const upsert = decodeAgentTable(a.upsert, env.tick, ctx);
  const removed = a.removed !== undefined ? unpack(a.removed, 'agents.removed').data : new Int32Array(0);
  const frame = mergeAgents(prev, upsert, removed, env.tick);
  ctx.frame = frame;
  let newWorld: WorldStatic | undefined;
  if (p.terrain) {
    const t = Uint8Array.from(world.terrain);
    if (applyGridDelta(t, p.terrain, 'terrain')) {
      newWorld = { ...world, terrain: t };
      ctx.world = newWorld;
    }
  }
  let resources: ResourceField | null = null;
  if (p.resources && ctx.resourcesQ && applyGridDelta(ctx.resourcesQ, p.resources, 'resources')) {
    resources = resourceFieldFrom(ctx.resourcesQ, ctx.resourceChannels, world.width, world.height, env.tick);
  }
  return newWorld ? { kind: 'frame', seq: env.seq, frame, resources, world: newWorld } : { kind: 'frame', seq: env.seq, frame, resources };
}

function parsePayload(v: unknown): Record<string, unknown> {
  if (isObj(v)) return v;
  if (typeof v !== 'string') return {};
  try {
    const parsed: unknown = JSON.parse(v);
    return isObj(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function decodeEvents(env: Envelope): SourceMessage {
  const p = env.payload;
  const events: SimEvent[] = [];
  const births: BirthRecord[] = [];
  const ev = p.events;
  if (isObj(ev) && Array.isArray(ev.event_type)) {
    const col = (k: string): unknown[] => (Array.isArray(ev[k]) ? (ev[k] as unknown[]) : []);
    const [tick, type, agent, target, row, c, payload] = ['tick', 'event_type', 'agent_id', 'target_id', 'row', 'col', 'payload'].map(col) as unknown[][];
    for (let i = 0; i < type!.length; i++) {
      events.push({
        tick: num(tick![i], env.tick),
        type: String(type![i]),
        agentId: nullableNum(agent![i]),
        targetId: nullableNum(target![i]),
        row: nullableNum(row![i]),
        col: nullableNum(c![i]),
        payload: parsePayload(payload![i]),
      });
    }
  }
  const b = p.births;
  if (isObj(b) && Array.isArray(b.offspring_id)) {
    const col = (k: string): unknown[] => (Array.isArray(b[k]) ? (b[k] as unknown[]) : []);
    const tick = col('tick');
    const parent = col('parent_id');
    const genome = col('parent_genome_id');
    const slot = col('offspring_slot');
    b.offspring_id.forEach((id, i) => {
      if (typeof id !== 'number') return;
      births.push({ tick: num(tick[i], env.tick), parentId: nullableNum(parent[i]), offspringId: id, parentGenomeId: nullableNum(genome[i]), offspringSlot: num(slot[i], -1) });
    });
  }
  return { kind: 'events', seq: env.seq, tick: env.tick, events, births };
}
