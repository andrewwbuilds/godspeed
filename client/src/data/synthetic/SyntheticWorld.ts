import {
  SYNTHETIC_INVENTORY_TYPES,
  SYNTHETIC_OBJECT_KINDS,
  SYNTHETIC_RESOURCE_TYPES,
  SYNTHETIC_TERRAIN_NAMES,
  Terrain,
} from '../../domain/biomes';
import {
  SILENT,
  allocFrame,
  freezeFrame,
  type AgentFrame,
  type BirthRecord,
  type ResourceField,
  type SimEvent,
  type WorldObjects,
  type WorldStatic,
} from '../../domain/types';
import { Rng } from './rng';
import { RESOURCE_CHANNELS, generateObjects, generateTerrain, type GeneratedTerrain } from './worldgen';

/**
 * SYNTHETIC fixture world. Deterministic movement, births, deaths and lineages from a seed.
 *
 * This is NOT a simulation of GODSEED and NOT Engineer 1's world: it is a hand-written
 * stand-in that produces contract-shaped data so the client can be built and tested before
 * real data exists. Behaviours (foraging bias, random symbol emission, random give/attack)
 * are scripted noise and must never be presented as results. Every message it produces is
 * labeled data_label = SYNTHETIC.
 */
export interface SyntheticConfig {
  seed: number;
  width: number;
  height: number;
  targetPopulation: number;
  objectCount?: number;
  /** Fraction of consume actions reported as events (telemetry sampling). */
  consumeEventRate?: number;
}

const INV = SYNTHETIC_INVENTORY_TYPES.length;
const ACT_NOOP = 0;
const ACT_MOVE = 1;
const ACT_CONSUME = 2;
const ACT_PICKUP = 3;
const ACT_GIVE = 5;
const ACT_ATTACK = 6;

export interface StepOutput {
  frame: AgentFrame;
  events: SimEvent[];
  births: BirthRecord[];
}

export class SyntheticWorld {
  readonly cfg: Required<SyntheticConfig>;
  readonly terrainGen: GeneratedTerrain;
  readonly world: WorldStatic;
  readonly objects: WorldObjects;
  tick = 0;

  private readonly rng: Rng;
  private cap: number;
  private alive: Uint8Array;
  private id: Int32Array;
  private row: Float32Array;
  private col: Float32Array;
  private heading: Float32Array;
  private energy: Float32Array;
  private hydration: Float32Array;
  private health: Float32Array;
  private age: Int32Array;
  private maxAge: Int32Array;
  private lineage: Int32Array;
  private action: Uint8Array;
  private symbol: Uint8Array;
  private inv: Float32Array;
  private free: number[] = [];
  private nextId = 1;
  private population = 0;
  private cellHead: Int32Array;
  private cellNext: Int32Array;
  private nextLineage = 1;

  constructor(cfg: SyntheticConfig) {
    this.cfg = { objectCount: Math.round((cfg.width * cfg.height) / 200), consumeEventRate: 0.05, ...cfg };
    this.rng = new Rng(cfg.seed);
    this.terrainGen = generateTerrain(cfg.width, cfg.height, cfg.seed);
    const o = generateObjects(this.terrainGen, this.cfg.objectCount, cfg.seed);
    this.objects = { count: o.ids.length, ...o, kindNames: SYNTHETIC_OBJECT_KINDS };
    this.world = {
      worldId: 0,
      branchId: 'main',
      width: cfg.width,
      height: cfg.height,
      terrain: this.terrainGen.terrain,
      elevation: this.terrainGen.elevation,
      resourceTypes: SYNTHETIC_RESOURCE_TYPES,
      inventoryTypes: SYNTHETIC_INVENTORY_TYPES,
      terrainNames: SYNTHETIC_TERRAIN_NAMES,
    };
    this.cap = Math.max(16, Math.ceil(cfg.targetPopulation * 1.6));
    const cap = this.cap;
    this.alive = new Uint8Array(cap);
    this.id = new Int32Array(cap);
    this.row = new Float32Array(cap);
    this.col = new Float32Array(cap);
    this.heading = new Float32Array(cap);
    this.energy = new Float32Array(cap);
    this.hydration = new Float32Array(cap);
    this.health = new Float32Array(cap);
    this.age = new Int32Array(cap);
    this.maxAge = new Int32Array(cap);
    this.lineage = new Int32Array(cap);
    this.action = new Uint8Array(cap);
    this.symbol = new Uint8Array(cap).fill(SILENT);
    this.inv = new Float32Array(cap * INV);
    for (let s = cap - 1; s >= 0; s--) this.free.push(s);
    this.cellHead = new Int32Array(cfg.width * cfg.height);
    this.cellNext = new Int32Array(cap);
    this.seedFounders();
  }

  get populationCount(): number {
    return this.population;
  }

  private isWalkable(r: number, c: number): boolean {
    if (r < 0 || c < 0 || r >= this.cfg.height || c >= this.cfg.width) return false;
    return this.terrainGen.terrain[(r | 0) * this.cfg.width + (c | 0)] !== Terrain.DEEP_WATER;
  }

  private randomLand(): [number, number] {
    const { width, height } = this.cfg;
    for (let k = 0; k < 10_000; k++) {
      const r = this.rng.int(height);
      const c = this.rng.int(width);
      const t = this.terrainGen.terrain[r * width + c]!;
      if (t !== Terrain.DEEP_WATER && t !== Terrain.SHALLOW_WATER && t !== Terrain.SNOW) return [r + 0.5, c + 0.5];
    }
    return [height / 2, width / 2];
  }

  private seedFounders(): void {
    const target = this.cfg.targetPopulation;
    const groups = Math.max(4, Math.min(64, Math.round(Math.sqrt(target) / 2)));
    const centers: [number, number][] = [];
    for (let g = 0; g < groups; g++) centers.push(this.randomLand());
    const spread = Math.max(2, Math.min(this.cfg.width, this.cfg.height) / 14);
    const initial = Math.max(1, Math.round(target * 0.85));
    for (let k = 0; k < initial; k++) {
      const g = k % groups;
      const [cr, cc] = centers[g]!;
      let r = cr;
      let c = cc;
      for (let t = 0; t < 8; t++) {
        const rr = cr + (this.rng.next() - 0.5) * 2 * spread;
        const c2 = cc + (this.rng.next() - 0.5) * 2 * spread;
        if (this.isWalkable(rr, c2)) {
          r = rr;
          c = c2;
          break;
        }
      }
      this.spawn(r, c, g + 1, 0.55 + 0.3 * this.rng.next(), this.rng.int(300));
    }
    this.nextLineage = groups + 1;
  }

  private spawn(r: number, c: number, lineage: number, energy: number, age: number): number {
    const s = this.free.pop();
    if (s === undefined) return -1;
    this.alive[s] = 1;
    this.id[s] = this.nextId++;
    this.row[s] = r;
    this.col[s] = c;
    this.heading[s] = this.rng.next() * Math.PI * 2;
    this.energy[s] = energy;
    this.hydration[s] = 0.7 + 0.3 * this.rng.next();
    this.health[s] = 1;
    this.age[s] = age;
    this.maxAge[s] = 700 + this.rng.int(900);
    this.lineage[s] = lineage;
    this.action[s] = ACT_NOOP;
    this.symbol[s] = SILENT;
    this.inv.fill(0, s * INV, s * INV + INV);
    this.population++;
    return s;
  }

  private kill(s: number, cause: string, events: SimEvent[]): void {
    events.push({
      tick: this.tick,
      type: 'death',
      agentId: this.id[s]!,
      targetId: null,
      row: this.row[s]!,
      col: this.col[s]!,
      payload: { cause },
    });
    this.alive[s] = 0;
    this.free.push(s);
    this.population--;
  }

  private plantAt(r: number, c: number): number {
    if (r < 0 || c < 0 || r >= this.cfg.height || c >= this.cfg.width) return -1;
    return this.terrainGen.resources[((r | 0) * this.cfg.width + (c | 0)) * RESOURCE_CHANNELS]!;
  }

  private waterAt(r: number, c: number): number {
    if (r < 0 || c < 0 || r >= this.cfg.height || c >= this.cfg.width) return 0;
    return this.terrainGen.resources[((r | 0) * this.cfg.width + (c | 0)) * RESOURCE_CHANNELS + 1]!;
  }

  step(): StepOutput {
    this.tick++;
    const tick = this.tick;
    const rng = this.rng;
    const { width, height, targetPopulation } = this.cfg;
    const res = this.terrainGen.resources;
    const cap = this.terrainGen.plantCap;
    const events: SimEvent[] = [];
    const births: BirthRecord[] = [];

    for (let i = 0, n = width * height; i < n; i++) {
      const k = i * RESOURCE_CHANNELS;
      res[k] = res[k]! + 0.003 * (cap[i]! - res[k]!);
    }

    this.cellHead.fill(-1);
    for (let s = 0; s < this.cap; s++) {
      if (!this.alive[s]) continue;
      const ci = (this.row[s]! | 0) * width + (this.col[s]! | 0);
      this.cellNext[s] = this.cellHead[ci]!;
      this.cellHead[ci] = s;
    }

    const pop = Math.max(1, this.population);
    const pRepro = pop >= targetPopulation ? 0 : 0.012 * Math.min(4, (targetPopulation / pop) ** 2);

    for (let s = 0; s < this.cap; s++) {
      if (!this.alive[s]) continue;
      this.age[s] = this.age[s]! + 1;
      let r = this.row[s]!;
      let c = this.col[s]!;
      const thirsty = this.hydration[s]! < 0.45;
      let act = ACT_NOOP;
      const cellIdx = (r | 0) * width + (c | 0);
      const here = res[cellIdx * RESOURCE_CHANNELS]!;

      if (here > 0.12 && this.energy[s]! < 0.9 && rng.next() < 0.55) {
        const take = Math.min(0.06, here);
        res[cellIdx * RESOURCE_CHANNELS] = here - take;
        this.energy[s] = Math.min(1, this.energy[s]! + take * 1.7);
        act = ACT_CONSUME;
        if (rng.next() < this.cfg.consumeEventRate) {
          events.push({ tick, type: 'consume', agentId: this.id[s]!, targetId: null, row: r, col: c, payload: { resource: 'plant biomass', amount: Math.round(take * 1000) / 1000 } });
        }
      } else {
        let h = this.heading[s]!;
        let best = -1e9;
        let bestH = h;
        for (let k = -1; k <= 1; k++) {
          const hh = h + k * 0.6;
          const lr = r + Math.sin(hh) * 1.6;
          const lc = c + Math.cos(hh) * 1.6;
          let score = this.plantAt(lr, lc);
          if (thirsty) score += 0.8 * this.waterAt(lr, lc);
          if (!this.isWalkable(lr, lc)) score = -1;
          score += rng.next() * 0.2;
          if (score > best) {
            best = score;
            bestH = hh;
          }
        }
        h = bestH + (rng.next() - 0.5) * 0.25;
        const speed = 0.22 + 0.12 * this.energy[s]!;
        const nr = r + Math.sin(h) * speed;
        const nc = c + Math.cos(h) * speed;
        if (this.isWalkable(nr, nc)) {
          r = nr;
          c = nc;
          act = ACT_MOVE;
        } else {
          h += Math.PI * (0.5 + rng.next());
        }
        this.heading[s] = h;
        this.row[s] = r;
        this.col[s] = c;
      }

      if (this.waterAt(r, c) > 0 || this.waterAt(r + 1, c) > 0 || this.waterAt(r - 1, c) > 0 || this.waterAt(r, c + 1) > 0 || this.waterAt(r, c - 1) > 0) {
        this.hydration[s] = Math.min(1, this.hydration[s]! + 0.12);
      }
      this.energy[s] = this.energy[s]! - (0.0035 + (act === ACT_MOVE ? 0.0015 : 0));
      this.hydration[s] = this.hydration[s]! - 0.0045;
      if (this.energy[s]! < 0.15 || this.hydration[s]! < 0.12) this.health[s] = this.health[s]! - 0.012;
      else this.health[s] = Math.min(1, this.health[s]! + 0.004);

      const ci = (r | 0) * width + (c | 0);
      if (act !== ACT_CONSUME && res[ci * RESOURCE_CHANNELS + 2]! > 0.3 && rng.next() < 0.004) {
        const item = rng.int(INV);
        this.inv[s * INV + item] = this.inv[s * INV + item]! + 1;
        act = ACT_PICKUP;
        events.push({ tick, type: 'pickup', agentId: this.id[s]!, targetId: null, row: r, col: c, payload: { item: SYNTHETIC_INVENTORY_TYPES[item]! } });
      }

      if (rng.next() < 0.008) {
        const sym = rng.int(16);
        this.symbol[s] = sym;
        events.push({ tick, type: 'emit', agentId: this.id[s]!, targetId: null, row: r, col: c, payload: { symbol: sym } });
      } else {
        this.symbol[s] = SILENT;
      }

      let other = this.cellHead[cellIdx]!;
      while (other >= 0 && (other === s || !this.alive[other])) other = this.cellNext[other]!;
      if (other >= 0 && rng.next() < 0.012) {
        let held = -1;
        for (let k = 0; k < INV; k++) if (this.inv[s * INV + k]! >= 1) held = k;
        if (held >= 0 && rng.next() < 0.6) {
          this.inv[s * INV + held] = this.inv[s * INV + held]! - 1;
          this.inv[other * INV + held] = this.inv[other * INV + held]! + 1;
          act = ACT_GIVE;
          events.push({ tick, type: 'give', agentId: this.id[s]!, targetId: this.id[other]!, row: r, col: c, payload: { item: SYNTHETIC_INVENTORY_TYPES[held]!, amount: 1 } });
        } else {
          this.health[other] = this.health[other]! - 0.06;
          act = ACT_ATTACK;
          events.push({ tick, type: 'attack', agentId: this.id[s]!, targetId: this.id[other]!, row: r, col: c, payload: { damage: 0.06 } });
        }
      }
      this.action[s] = act;

      if (this.health[s]! <= 0) {
        this.kill(s, this.energy[s]! < 0.15 ? 'starvation' : this.hydration[s]! < 0.12 ? 'dehydration' : 'injury', events);
        continue;
      }
      if (this.age[s]! > this.maxAge[s]!) {
        this.kill(s, 'age', events);
        continue;
      }
      if (this.energy[s]! > 0.7 && this.hydration[s]! > 0.4 && this.age[s]! > 60 && rng.next() < pRepro) {
        const cr = r + (rng.next() - 0.5) * 1.2;
        const cc = c + (rng.next() - 0.5) * 1.2;
        if (this.isWalkable(cr, cc)) {
          const child = this.spawn(cr, cc, this.lineage[s]!, 0.4, 0);
          if (child >= 0) {
            this.energy[s] = this.energy[s]! - 0.3;
            births.push({ tick, parentId: this.id[s]!, offspringId: this.id[child]!, parentGenomeId: null, offspringSlot: child });
          }
        }
      }
    }

    if (this.population < Math.max(2, targetPopulation * 0.05)) {
      const lineage = this.nextLineage++;
      const [r, c] = this.randomLand();
      for (let k = 0; k < Math.max(2, Math.round(targetPopulation * 0.05)); k++) {
        const child = this.spawn(r + rng.next() - 0.5, c + rng.next() - 0.5, lineage, 0.7, 0);
        if (child < 0) break;
        births.push({ tick, parentId: null, offspringId: this.id[child]!, parentGenomeId: null, offspringSlot: child });
      }
    }

    return { frame: this.buildFrame(), events, births };
  }

  buildFrame(): AgentFrame {
    const f = allocFrame(this.population, INV, this.tick);
    let k = 0;
    for (let s = 0; s < this.cap; s++) {
      if (!this.alive[s]) continue;
      f.ids[k] = this.id[s]!;
      f.row[k] = this.row[s]!;
      f.col[k] = this.col[s]!;
      f.energy[k] = Math.max(0, this.energy[s]!);
      f.hydration[k] = Math.max(0, this.hydration[s]!);
      f.health[k] = Math.max(0, this.health[s]!);
      f.age[k] = this.age[s]!;
      f.lineage[k] = this.lineage[s]!;
      f.action[k] = this.action[s]!;
      f.symbol[k] = this.symbol[s]!;
      for (let j = 0; j < INV; j++) f.inventory[k * INV + j] = this.inv[s * INV + j]!;
      k++;
    }
    return freezeFrame(f);
  }

  resourceField(): ResourceField {
    return { tick: this.tick, channels: RESOURCE_CHANNELS, data: this.terrainGen.resources.slice() };
  }
}
