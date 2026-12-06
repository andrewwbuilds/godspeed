import {
  ACTION_TYPES,
  SILENT,
  type AgentFrame,
  type ConnectionInfo,
  type ResourceField,
  type SessionStatus,
  type SourceMessage,
  type WorldObjects,
  type WorldStatic,
} from '../domain/types';
import { EventLog, type LoggedEvent } from './EventLog';
import { Genealogy } from './Genealogy';
import { indexOf } from './IdIndex';
import { TickBuffer } from './TickBuffer';

export interface AgentDetail {
  id: number;
  alive: boolean;
  tick: number;
  age: number | null;
  lineage: number | null;
  generationKnown: number;
  parent: number | null | undefined;
  children: readonly number[];
  descendants: number;
  birthTick: number | undefined;
  death: { tick: number; cause: string } | undefined;
  row: number | null;
  col: number | null;
  energy: number | null;
  hydration: number | null;
  health: number | null;
  inventory: { name: string; amount: number }[];
  recentActions: { tick: number; action: string; symbol: number | null }[];
  communication: LoggedEvent[];
  interactions: LoggedEvent[];
}

export interface RegionDetail {
  r0: number;
  c0: number;
  r1: number;
  c1: number;
  cells: number;
  agents: number;
  lineages: { lineage: number; count: number }[];
  terrain: { name: string; fraction: number }[];
  resources: { name: string; mean: number }[];
}

const INTERACTION_TYPES = new Set(['give', 'attack', 'transfer', 'manipulate', 'attach', 'detach']);
const COMM_TYPES = new Set(['emit', 'communicate', 'signal']);

function finiteOrNull(v: number | undefined): number | null {
  return v === undefined || !Number.isFinite(v) ? null : v;
}

/**
 * Client-side mirror of authoritative world data. Owns the immutable tick buffer, latest
 * resources, observed events and genealogy. Never mutates received frames.
 */
export class WorldModel {
  world: WorldStatic | null = null;
  objects: WorldObjects | null = null;
  resources: ResourceField | null = null;
  status: SessionStatus | null = null;
  connection: ConnectionInfo = { state: 'idle', attempts: 0, lastSeq: null, detail: '' };
  readonly frames: TickBuffer;
  readonly events = new EventLog(20_000);
  readonly genealogy = new Genealogy();
  /** Increments on every keyframe; renderers rebuild static layers when it changes. */
  worldVersion = 0;
  resourceVersion = 0;
  frameVersion = 0;
  /** wall-clock ms of the newest frame arrival (performance.now domain). */
  lastFrameAt = 0;
  eventCountsByTick = new Map<number, number>();
  private listeners = new Set<(m: WorldModel, kind: SourceMessage['kind'] | 'connection') => void>();

  constructor(frames = new TickBuffer()) {
    this.frames = frames;
  }

  subscribe(fn: (m: WorldModel, kind: SourceMessage['kind'] | 'connection') => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private notify(kind: SourceMessage['kind'] | 'connection'): void {
    for (const l of this.listeners) l(this, kind);
  }

  setConnection(info: ConnectionInfo): void {
    this.connection = info;
    this.notify('connection');
  }

  ingest(msg: SourceMessage, now = typeof performance !== 'undefined' ? performance.now() : Date.now()): void {
    switch (msg.kind) {
      case 'snapshot':
        this.world = msg.world;
        this.objects = msg.objects;
        this.status = msg.status;
        this.frames.clear();
        this.frames.push(msg.frame);
        if (msg.resources) {
          this.resources = msg.resources;
          this.resourceVersion++;
        }
        this.worldVersion++;
        this.frameVersion++;
        this.lastFrameAt = now;
        break;
      case 'frame':
        if (msg.world) {
          this.world = msg.world;
          this.worldVersion++;
        }
        this.frames.push(msg.frame);
        if (msg.resources) {
          this.resources = msg.resources;
          this.resourceVersion++;
        }
        this.frameVersion++;
        this.lastFrameAt = now;
        if (this.status) this.status = { ...this.status, tick: msg.frame.tick };
        break;
      case 'events': {
        const latest = this.frames.latest;
        for (const b of msg.births) {
          this.genealogy.addBirth(b);
        }
        for (const e of msg.events) {
          this.events.push(e);
          if (e.type === 'death' && e.agentId !== null) {
            const prev = this.frames.previous ?? latest;
            let lineage = -1;
            if (prev) {
              const j = indexOf(prev).get(e.agentId);
              if (j >= 0) lineage = prev.lineage[j]!;
            }
            this.genealogy.addDeath(e.agentId, e.tick, String(e.payload.cause ?? 'unknown'), lineage);
          }
        }
        for (const b of msg.births) {
          this.events.push({ tick: b.tick, type: 'birth', agentId: b.offspringId, targetId: b.parentId, row: null, col: null, payload: { parent_id: b.parentId } });
        }
        const total = msg.events.length + msg.births.length;
        this.eventCountsByTick.set(msg.tick, (this.eventCountsByTick.get(msg.tick) ?? 0) + total);
        const oldest = this.frames.oldestTick;
        if (oldest !== null && this.eventCountsByTick.size > 4096) {
          for (const t of this.eventCountsByTick.keys()) if (t < oldest) this.eventCountsByTick.delete(t);
        }
        break;
      }
      case 'status':
        this.status = msg.status;
        break;
    }
    this.notify(msg.kind);
  }

  /** Frame to display: the review tick if set, else newest. */
  frameAt(tick: number | null): AgentFrame | null {
    return tick === null ? this.frames.latest : this.frames.at(tick);
  }

  agentDetail(id: number, viewTick: number | null = null): AgentDetail {
    const frame = this.frameAt(viewTick);
    const idx = frame ? indexOf(frame).get(id) : -1;
    const g = this.genealogy;
    const death = g.death(id);
    const world = this.world;
    const inv: { name: string; amount: number }[] = [];
    if (frame && idx >= 0) {
      for (let k = 0; k < frame.inventorySize; k++) {
        inv.push({ name: world?.inventoryTypes[k] ?? `item ${k}`, amount: frame.inventory[idx * frame.inventorySize + k]! });
      }
    }
    const recentActions: AgentDetail['recentActions'] = [];
    if (frame) {
      for (const f of this.frames.window(frame, 24).reverse()) {
        const j = indexOf(f).get(id);
        if (j < 0) continue;
        const a = f.action[j]!;
        const s = f.symbol[j]!;
        recentActions.push({ tick: f.tick, action: ACTION_TYPES[a] ?? (a === 255 ? 'not reported' : `action ${a}`), symbol: s === SILENT ? null : s });
      }
    }
    const communication = this.events.recent(40, (e) => COMM_TYPES.has(e.type) && e.agentId === id);
    const interactions = this.events.recent(40, (e) => INTERACTION_TYPES.has(e.type) && (e.agentId === id || e.targetId === id));
    const lineage = idx >= 0 && frame ? frame.lineage[idx]! : death?.lineage ?? -1;
    return {
      id,
      alive: idx >= 0,
      tick: frame?.tick ?? 0,
      age: idx >= 0 && frame && frame.age[idx]! >= 0 ? frame.age[idx]! : null,
      lineage: lineage >= 0 ? lineage : null,
      generationKnown: g.ancestors(id).length,
      parent: g.parentOf(id),
      children: g.childrenOf(id),
      descendants: g.descendantCount(id),
      birthTick: g.birthTick(id),
      death: death ? { tick: death.tick, cause: death.cause } : undefined,
      row: idx >= 0 && frame ? frame.row[idx]! : null,
      col: idx >= 0 && frame ? frame.col[idx]! : null,
      energy: idx >= 0 && frame ? finiteOrNull(frame.energy[idx]) : null,
      hydration: idx >= 0 && frame ? finiteOrNull(frame.hydration[idx]) : null,
      health: idx >= 0 && frame ? finiteOrNull(frame.health[idx]) : null,
      inventory: inv,
      recentActions,
      communication,
      interactions,
    };
  }

  regionDetail(r0: number, c0: number, r1: number, c1: number, viewTick: number | null = null): RegionDetail | null {
    const w = this.world;
    if (!w) return null;
    const R0 = Math.max(0, Math.floor(Math.min(r0, r1)));
    const R1 = Math.min(w.height, Math.ceil(Math.max(r0, r1)));
    const C0 = Math.max(0, Math.floor(Math.min(c0, c1)));
    const C1 = Math.min(w.width, Math.ceil(Math.max(c0, c1)));
    const cells = Math.max(0, (R1 - R0) * (C1 - C0));
    const terrainCounts = new Map<number, number>();
    const res = this.resources;
    const sums = new Float64Array(res?.channels ?? 0);
    for (let r = R0; r < R1; r++) {
      for (let c = C0; c < C1; c++) {
        const i = r * w.width + c;
        const t = w.terrain[i]!;
        terrainCounts.set(t, (terrainCounts.get(t) ?? 0) + 1);
        if (res) for (let k = 0; k < res.channels; k++) sums[k] = sums[k]! + res.data[i * res.channels + k]!;
      }
    }
    const frame = this.frameAt(viewTick);
    let agents = 0;
    const lin = new Map<number, number>();
    if (frame) {
      for (let i = 0; i < frame.count; i++) {
        const r = frame.row[i]!;
        const c = frame.col[i]!;
        if (r >= R0 && r < R1 && c >= C0 && c < C1) {
          agents++;
          const l = frame.lineage[i]!;
          lin.set(l, (lin.get(l) ?? 0) + 1);
        }
      }
    }
    return {
      r0: R0,
      c0: C0,
      r1: R1,
      c1: C1,
      cells,
      agents,
      lineages: [...lin.entries()].map(([lineage, count]) => ({ lineage, count })).sort((a, b) => b.count - a.count),
      terrain: [...terrainCounts.entries()]
        .map(([code, n]) => ({ name: w.terrainNames[code] ?? `terrain ${code}`, fraction: cells ? n / cells : 0 }))
        .sort((a, b) => b.fraction - a.fraction),
      resources: Array.from(sums, (s, k) => ({ name: w.resourceTypes[k] ?? `resource ${k}`, mean: cells ? s / cells : 0 })),
    };
  }
}
