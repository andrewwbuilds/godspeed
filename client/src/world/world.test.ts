import { describe, expect, it } from 'vitest';
import { allocFrame, freezeFrame, type AgentFrame } from '../domain/types';
import { EventLog } from './EventLog';
import { Genealogy } from './Genealogy';
import { IdIndex } from './IdIndex';
import { PlaybackClock, createRenderState, interpolate } from './interpolation';
import { TickBuffer } from './TickBuffer';
import { WorldModel } from './WorldModel';
import { SyntheticWorld } from '../data/synthetic/SyntheticWorld';

function frame(tick: number, agents: [id: number, row: number, col: number][]): AgentFrame {
  const f = allocFrame(agents.length, 2, tick);
  agents.forEach(([id, r, c], i) => {
    f.ids[i] = id;
    f.row[i] = r;
    f.col[i] = c;
    f.lineage[i] = id % 3;
  });
  return freezeFrame(f);
}

function checksum(f: AgentFrame): number {
  let s = 0;
  for (let i = 0; i < f.count; i++) s += f.ids[i]! * 31 + f.row[i]! * 17 + f.col[i]! * 13;
  return s;
}

describe('IdIndex', () => {
  it('maps ids to indices and misses unknown ids', () => {
    const ids = Int32Array.from([5, 900001, -3, 42, 7]);
    const idx = new IdIndex(ids, ids.length);
    expect(idx.get(5)).toBe(0);
    expect(idx.get(900001)).toBe(1);
    expect(idx.get(-3)).toBe(2);
    expect(idx.get(7)).toBe(4);
    expect(idx.get(6)).toBe(-1);
  });

  it('handles 50k ids', () => {
    const n = 50_000;
    const ids = Int32Array.from({ length: n }, (_, i) => i * 7 + 3);
    const idx = new IdIndex(ids, n);
    for (let i = 0; i < n; i += 997) expect(idx.get(i * 7 + 3)).toBe(i);
    expect(idx.get(1)).toBe(-1);
  });
});

describe('TickBuffer', () => {
  it('rejects unfrozen frames', () => {
    const b = new TickBuffer();
    expect(() => b.push(allocFrame(1, 0, 1) as unknown as AgentFrame)).toThrow();
  });

  it('keeps ticks ordered, evicts oldest, finds frame at or before tick', () => {
    const b = new TickBuffer(4, 2);
    for (let t = 1; t <= 6; t++) b.push(frame(t, [[1, t, t]]));
    expect(b.size).toBe(4);
    expect(b.oldestTick).toBe(3);
    expect(b.newestTick).toBe(6);
    expect(b.at(4)?.tick).toBe(4);
    expect(b.at(100)?.tick).toBe(6);
    expect(b.at(1)).toBeNull();
    expect(b.previous?.tick).toBe(5);
  });

  it('resets on a non-increasing tick (restore / resync)', () => {
    const b = new TickBuffer();
    b.push(frame(10, []));
    b.push(frame(11, []));
    b.push(frame(3, []));
    expect(b.size).toBe(1);
    expect(b.newestTick).toBe(3);
  });

  it('respects a memory budget but keeps minFrames', () => {
    const big = (t: number): AgentFrame => freezeFrame({ ...allocFrame(10_000, 4, t) });
    const b = new TickBuffer(512, 3, 1);
    for (let t = 1; t <= 10; t++) b.push(big(t));
    expect(b.size).toBe(3);
  });
});

describe('interpolate', () => {
  it('lerps matched agents, never mutates authoritative frames', () => {
    const prev = frame(1, [
      [1, 0, 0],
      [2, 10, 10],
    ]);
    const next = frame(2, [
      [2, 11, 12],
      [1, 1, 2],
      [3, 5, 5],
    ]);
    const before = [checksum(prev), checksum(next)];
    const out = interpolate(prev, next, 0.5, createRenderState(1));
    expect(out.count).toBe(3);
    expect(out.ids[0]).toBe(2);
    expect(out.row[0]).toBeCloseTo(10.5);
    expect(out.col[0]).toBeCloseTo(11);
    expect(out.row[1]).toBeCloseTo(0.5);
    expect(out.col[1]).toBeCloseTo(1);
    expect(out.row[2]).toBe(5);
    expect(out.fade[2]).toBeCloseTo(0.5);
    expect(out.fade[0]).toBe(1);
    expect([checksum(prev), checksum(next)]).toEqual(before);
    expect(Object.isFrozen(prev) && Object.isFrozen(next)).toBe(true);
  });

  it('clamps alpha and snaps long jumps', () => {
    const prev = frame(1, [[1, 0, 0]]);
    const next = frame(2, [[1, 0, 50]]);
    const out = interpolate(prev, next, 0.5, createRenderState());
    expect(out.col[0]).toBe(50);
    const out2 = interpolate(frame(1, [[1, 0, 0]]), frame(2, [[1, 0, 2]]), 7, createRenderState());
    expect(out2.col[0]).toBe(2);
  });

  it('with no previous frame shows the target exactly', () => {
    const out = interpolate(null, frame(5, [[9, 3, 4]]), 0.2, createRenderState());
    expect(out.row[0]).toBe(3);
    expect(out.fade[0]).toBe(1);
  });
});

describe('PlaybackClock', () => {
  it('advances alpha from 0 to 1 over the frame interval', () => {
    const c = new PlaybackClock();
    c.onFrame(1000, 100);
    expect(c.alpha(1000)).toBe(0);
    expect(c.alpha(1050)).toBeCloseTo(0.5);
    expect(c.alpha(1300)).toBe(1);
  });
});

describe('EventLog', () => {
  it('rings, supports cursors and newest-first queries', () => {
    const log = new EventLog(3);
    for (let t = 0; t < 5; t++) log.push({ tick: t, type: t % 2 ? 'emit' : 'give', agentId: t, targetId: null, row: 0, col: 0, payload: {} });
    expect(log.count).toBe(5);
    expect(log.recent(10).map((e) => e.tick)).toEqual([4, 3, 2]);
    expect(log.since(0).map((e) => e.tick)).toEqual([2, 3, 4]);
    expect(log.since(4).map((e) => e.tick)).toEqual([4]);
    expect(log.recent(10, (e) => e.type === 'emit').map((e) => e.tick)).toEqual([3]);
  });
});

describe('Genealogy', () => {
  it('tracks parents, children, descendants and ancestry from births only', () => {
    const g = new Genealogy();
    g.addBirth({ tick: 1, parentId: null, offspringId: 1, parentGenomeId: null, offspringSlot: 0 });
    g.addBirth({ tick: 2, parentId: 1, offspringId: 2, parentGenomeId: null, offspringSlot: 1 });
    g.addBirth({ tick: 3, parentId: 2, offspringId: 3, parentGenomeId: null, offspringSlot: 2 });
    g.addBirth({ tick: 3, parentId: 1, offspringId: 4, parentGenomeId: null, offspringSlot: 3 });
    expect(g.parentOf(1)).toBeNull();
    expect(g.parentOf(99)).toBeUndefined();
    expect(g.childrenOf(1)).toEqual([2, 4]);
    expect(g.descendantCount(1)).toBe(3);
    expect(g.ancestors(3)).toEqual([2, 1]);
  });
});

describe('WorldModel with the synthetic fixture', () => {
  it('ingests snapshot, frames and events; inspector detail uses observed data only', () => {
    const w = new SyntheticWorld({ seed: 3, width: 48, height: 48, targetPopulation: 120 });
    const m = new WorldModel();
    m.ingest({ kind: 'snapshot', seq: 1, world: w.world, frame: w.buildFrame(), resources: w.resourceField(), objects: w.objects, status: { tick: 0, paused: false, speed: 1, baseTickRate: 8, dataLabel: 'SYNTHETIC', mock: true, sessionName: 't', runState: 'running' } });
    let seq = 2;
    let bornId = -1;
    let parentId = -1;
    for (let t = 0; t < 200; t++) {
      const out = w.step();
      m.ingest({ kind: 'frame', seq: seq++, frame: out.frame, resources: null });
      m.ingest({ kind: 'events', seq: seq++, tick: out.frame.tick, events: out.events, births: out.births });
      const b = out.births.find((x) => x.parentId !== null);
      if (b && bornId < 0) {
        bornId = b.offspringId;
        parentId = b.parentId!;
      }
    }
    expect(m.status?.dataLabel).toBe('SYNTHETIC');
    expect(m.frames.newestTick).toBe(200);
    expect(bornId).toBeGreaterThan(0);
    const d = m.agentDetail(bornId);
    expect(d.parent).toBe(parentId);
    expect(m.agentDetail(parentId).children).toContain(bornId);
    const first = m.frames.latest!;
    const live = m.agentDetail(first.ids[0]!);
    expect(live.alive).toBe(true);
    expect(live.energy).not.toBeNull();
    expect(live.recentActions.length).toBeGreaterThan(0);
    const region = m.regionDetail(0, 0, 48, 48)!;
    expect(region.agents).toBe(first.count);
    expect(region.cells).toBe(48 * 48);
  });
});
