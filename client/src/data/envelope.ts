/**
 * Server stream envelope (Engineer 3 server, WS /worlds/{id}/stream):
 *   {schema_version, world_id, branch_id, seq, tick, server_time, kind, payload}
 * with kind in snapshot | delta | events | status.
 *
 * Payload field names follow contracts/ schema 0.1.0 (WorldSnapshot, SimulationEvent,
 * BirthEvent). The generated client in src/api/generated/ will replace these hand-written
 * payload types when the server thread lands it; this module is the only place that knows
 * the wire shape, so the swap stays local.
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

export const CLIENT_SCHEMA_VERSION = '0.1.0';
export const ENVELOPE_KINDS = ['snapshot', 'delta', 'events', 'status'] as const;
export type EnvelopeKind = (typeof ENVELOPE_KINDS)[number];

export interface Envelope {
  schema_version: string;
  world_id: number;
  branch_id: string;
  seq: number;
  tick: number;
  server_time: number | string;
  kind: EnvelopeKind;
  payload?: unknown;
}

/** Default layout of agent_visual_states when the server does not name its fields. */
export const DEFAULT_VISUAL_FIELDS = [
  'energy',
  'hydration',
  'health',
  'age',
  'action_type',
  'emitted_symbol',
  'lineage',
] as const;

export interface DecodeContext {
  world: WorldStatic | null;
  visualFields: string[];
  inventoryTypes: string[];
  lastStatus: SessionStatus | null;
}

export function newDecodeContext(): DecodeContext {
  return { world: null, visualFields: [...DEFAULT_VISUAL_FIELDS], inventoryTypes: [], lastStatus: null };
}

export type DecodeResult =
  | { ok: true; envelope: Envelope; message: SourceMessage | null }
  | { ok: false; error: string };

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
    server_time: typeof v.server_time === 'number' || typeof v.server_time === 'string' ? v.server_time : 0,
    kind: kind as EnvelopeKind,
    payload: v.payload,
  };
}

/** Semver compatibility: same major, and for 0.x the same minor. */
export function isCompatibleSchema(version: string, client: string = CLIENT_SCHEMA_VERSION): boolean {
  const [ma, mi] = version.split('.');
  const [ca, ci] = client.split('.');
  if (ma !== ca) return false;
  return ca !== '0' || mi === ci;
}

export function decodeEnvelope(raw: unknown, ctx: DecodeContext): DecodeResult {
  const env = parseEnvelope(raw);
  if (typeof env === 'string') return { ok: false, error: env };
  if (!isCompatibleSchema(env.schema_version)) {
    return { ok: false, error: `unsupported schema_version ${env.schema_version} (client ${CLIENT_SCHEMA_VERSION})` };
  }
  const p = isObj(env.payload) ? env.payload : {};
  try {
    switch (env.kind) {
      case 'status':
        return { ok: true, envelope: env, message: { kind: 'status', seq: env.seq, status: decodeStatus(p, env, ctx) } };
      case 'snapshot':
        return { ok: true, envelope: env, message: decodeSnapshot(p, env, ctx) };
      case 'delta': {
        if (!ctx.world) return { ok: false, error: 'delta before snapshot' };
        const frame = decodeAgents(p, env.tick, ctx);
        const resources = decodeResources(p.resources, ctx.world.width, ctx.world.height, env.tick);
        return { ok: true, envelope: env, message: { kind: 'frame', seq: env.seq, frame, resources } };
      }
      case 'events':
        return { ok: true, envelope: env, message: decodeEvents(p, env) };
    }
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}

function decodeStatus(p: Obj, env: Envelope, ctx: DecodeContext): SessionStatus {
  const label: DataLabel = p.data_label === 'REAL' ? 'REAL' : 'SYNTHETIC';
  const runState = typeof p.state === 'string' ? p.state : typeof p.run_state === 'string' ? p.run_state : 'unknown';
  const prev = ctx.lastStatus;
  const status: SessionStatus = {
    tick: env.tick,
    paused: typeof p.paused === 'boolean' ? p.paused : runState === 'paused',
    speed: num(p.speed, prev?.speed ?? 1),
    baseTickRate: num(p.tick_rate, prev?.baseTickRate ?? 8),
    dataLabel: label,
    mock: p.mock === true || label === 'SYNTHETIC',
    sessionName: typeof p.session_name === 'string' ? p.session_name : `world ${env.world_id} · branch ${env.branch_id}`,
    runState,
  };
  if (Array.isArray(p.visual_state_fields)) ctx.visualFields = p.visual_state_fields.map(String);
  ctx.lastStatus = status;
  return status;
}

function grid2(v: unknown, name: string): number[][] {
  if (!Array.isArray(v) || !v.every(Array.isArray)) throw new Error(`${name} must be a 2D array`);
  return v as number[][];
}

function decodeSnapshot(p: Obj, env: Envelope, ctx: DecodeContext): SourceMessage {
  const terrainRows = grid2(p.terrain, 'terrain');
  const height = terrainRows.length;
  const width = terrainRows[0]?.length ?? 0;
  if (height === 0 || width === 0) throw new Error('empty terrain');
  const terrain = new Uint8Array(width * height);
  for (let r = 0; r < height; r++) {
    const row = terrainRows[r]!;
    if (row.length !== width) throw new Error('ragged terrain');
    for (let c = 0; c < width; c++) terrain[r * width + c] = num(row[c], 0);
  }
  let elevation: Float32Array | null = null;
  if (Array.isArray(p.elevation)) {
    const e = grid2(p.elevation, 'elevation');
    elevation = new Float32Array(width * height);
    for (let r = 0; r < height; r++) for (let c = 0; c < width; c++) elevation[r * width + c] = num(e[r]?.[c], 0);
  }
  if (Array.isArray(p.visual_state_fields)) ctx.visualFields = p.visual_state_fields.map(String);
  if (Array.isArray(p.inventory_types)) ctx.inventoryTypes = p.inventory_types.map(String);
  else ctx.inventoryTypes = ctx.visualFields.filter((f) => f.startsWith('inv:')).map((f) => f.slice(4));
  const resourceTypes = Array.isArray(p.resource_types) ? p.resource_types.map(String) : [];
  const terrainNames: Record<number, string> = {};
  if (isObj(p.terrain_names)) for (const [k, v] of Object.entries(p.terrain_names)) terrainNames[Number(k)] = String(v);
  const world: WorldStatic = {
    worldId: env.world_id,
    branchId: env.branch_id,
    width,
    height,
    terrain,
    elevation,
    resourceTypes,
    inventoryTypes: ctx.inventoryTypes,
    terrainNames,
  };
  ctx.world = world;
  const resources = decodeResources(p.resources, width, height, env.tick);
  const status = decodeStatus(isObj(p.status) ? { ...p, ...p.status } : p, env, ctx);
  return {
    kind: 'snapshot',
    seq: env.seq,
    world: resourceTypes.length === 0 && resources ? { ...world, resourceTypes: Array.from({ length: resources.channels }, (_, i) => `resource ${i}`) } : world,
    frame: decodeAgents(p, env.tick, ctx),
    resources,
    objects: decodeObjects(p),
    status,
  };
}

/** contracts WorldSnapshot agent columns -> AgentFrame. */
export function decodeAgents(p: Obj, tick: number, ctx: DecodeContext): AgentFrame {
  const ids = Array.isArray(p.agent_ids) ? (p.agent_ids as unknown[]) : [];
  const pos = Array.isArray(p.agent_positions) ? (p.agent_positions as unknown[]) : [];
  const vis = Array.isArray(p.agent_visual_states) ? (p.agent_visual_states as unknown[]) : [];
  const lineages = Array.isArray(p.agent_lineages) ? (p.agent_lineages as unknown[]) : null;
  if (pos.length !== ids.length) throw new Error('agent_positions not aligned with agent_ids');
  const fields = ctx.visualFields;
  const fi = (name: string): number => fields.indexOf(name);
  const iE = fi('energy');
  const iH = fi('hydration');
  const iHp = fi('health');
  const iA = fi('age');
  const iAct = fi('action_type');
  const iSym = fi('emitted_symbol');
  const iLin = fi('lineage');
  const invIdx = ctx.inventoryTypes.map((t) => fi(`inv:${t}`));
  const f = allocFrame(ids.length, invIdx.length, tick);
  for (let k = 0; k < ids.length; k++) {
    f.ids[k] = num(ids[k], -1);
    const xy = pos[k];
    if (!Array.isArray(xy) || xy.length < 2) throw new Error('agent position must be (row, col)');
    f.row[k] = num(xy[0], 0);
    f.col[k] = num(xy[1], 0);
    const v = Array.isArray(vis[k]) ? (vis[k] as unknown[]) : [];
    f.energy[k] = iE >= 0 ? num(v[iE], NaN) : NaN;
    f.hydration[k] = iH >= 0 ? num(v[iH], NaN) : NaN;
    f.health[k] = iHp >= 0 ? num(v[iHp], NaN) : NaN;
    f.age[k] = iA >= 0 ? num(v[iA], -1) : -1;
    f.action[k] = iAct >= 0 ? num(v[iAct], 255) : 255;
    f.symbol[k] = iSym >= 0 ? num(v[iSym], SILENT) : SILENT;
    f.lineage[k] = lineages ? num(lineages[k], -1) : iLin >= 0 ? num(v[iLin], -1) : -1;
    for (let j = 0; j < invIdx.length; j++) f.inventory[k * invIdx.length + j] = invIdx[j]! >= 0 ? num(v[invIdx[j]!], 0) : 0;
  }
  return freezeFrame(f);
}

function decodeResources(v: unknown, width: number, height: number, tick: number): ResourceField | null {
  if (!Array.isArray(v) || v.length !== height) return null;
  const channels = Array.isArray(v[0]) && Array.isArray((v[0] as unknown[])[0]) ? ((v[0] as unknown[][])[0]!.length) : 0;
  if (channels === 0) return null;
  const data = new Float32Array(width * height * channels);
  for (let r = 0; r < height; r++) {
    const row = v[r] as unknown[][];
    for (let c = 0; c < width; c++) {
      const cell = row?.[c];
      for (let k = 0; k < channels; k++) data[(r * width + c) * channels + k] = num(cell?.[k], 0);
    }
  }
  return { tick, channels, data };
}

function decodeObjects(p: Obj): WorldObjects | null {
  const states = Array.isArray(p.object_states) ? (p.object_states as unknown[]) : [];
  if (states.length === 0) return null;
  const fields = Array.isArray(p.object_fields) ? p.object_fields.map(String) : ['id', 'row', 'col', 'kind'];
  const ix = (n: string): number => fields.indexOf(n);
  const n = states.length;
  const ids = new Int32Array(n);
  const row = new Float32Array(n);
  const col = new Float32Array(n);
  const kind = new Uint8Array(n);
  for (let k = 0; k < n; k++) {
    const s = Array.isArray(states[k]) ? (states[k] as unknown[]) : [];
    ids[k] = ix('id') >= 0 ? num(s[ix('id')], k) : k;
    row[k] = num(s[ix('row')], 0);
    col[k] = num(s[ix('col')], 0);
    kind[k] = ix('kind') >= 0 ? num(s[ix('kind')], 0) : 0;
  }
  const kindNames = Array.isArray(p.object_kinds) ? p.object_kinds.map(String) : [];
  return { count: n, ids, row, col, kind, kindNames };
}

function decodeEvents(p: Obj, env: Envelope): SourceMessage {
  const rawEvents = Array.isArray(p.events) ? p.events : [];
  const rawBirths = Array.isArray(p.births) ? p.births : [];
  const events: SimEvent[] = [];
  for (const e of rawEvents) {
    if (!isObj(e) || typeof e.event_type !== 'string') continue;
    const loc = Array.isArray(e.location) ? e.location : null;
    let payload: Record<string, unknown> = {};
    if (typeof e.payload === 'string') {
      try {
        const parsed: unknown = JSON.parse(e.payload);
        if (isObj(parsed)) payload = parsed;
      } catch {
        payload = {};
      }
    } else if (isObj(e.payload)) payload = e.payload;
    events.push({
      tick: num(e.tick, env.tick),
      type: e.event_type,
      agentId: nullableNum(e.agent_id),
      targetId: nullableNum(e.target_id),
      row: loc ? nullableNum(loc[0]) : null,
      col: loc ? nullableNum(loc[1]) : null,
      payload,
    });
  }
  const births: BirthRecord[] = [];
  for (const b of rawBirths) {
    if (!isObj(b) || typeof b.offspring_id !== 'number') continue;
    births.push({
      tick: num(b.tick, env.tick),
      parentId: nullableNum(b.parent_id),
      offspringId: b.offspring_id,
      parentGenomeId: nullableNum(b.parent_genome_id),
      offspringSlot: num(b.offspring_slot, -1),
    });
  }
  return { kind: 'events', seq: env.seq, tick: env.tick, events, births };
}
