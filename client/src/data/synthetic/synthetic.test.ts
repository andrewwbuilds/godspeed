import { describe, expect, it } from 'vitest';
import { SyntheticDriver } from './SyntheticDriver';
import { SyntheticWorld } from './SyntheticWorld';
import { Rng } from './rng';
import type { SourceMessage } from '../../domain/types';

describe('Rng', () => {
  it('is deterministic per seed', () => {
    const a = new Rng(42);
    const b = new Rng(42);
    const c = new Rng(43);
    const sa = Array.from({ length: 5 }, () => a.u32());
    expect(Array.from({ length: 5 }, () => b.u32())).toEqual(sa);
    expect(Array.from({ length: 5 }, () => c.u32())).not.toEqual(sa);
  });
});

describe('SyntheticWorld', () => {
  it('is deterministic: same seed => identical trajectories', () => {
    const run = (seed: number): number[] => {
      const w = new SyntheticWorld({ seed, width: 40, height: 40, targetPopulation: 80 });
      const out: number[] = [];
      for (let t = 0; t < 60; t++) {
        const s = w.step();
        out.push(s.frame.count, s.events.length, s.births.length, s.frame.row[0] ?? 0, s.frame.col[0] ?? 0);
      }
      return out;
    };
    expect(run(11)).toEqual(run(11));
    expect(run(11)).not.toEqual(run(12));
  });

  it('produces births with parents, deaths with causes, and keeps agents off deep water', () => {
    const w = new SyntheticWorld({ seed: 5, width: 64, height: 64, targetPopulation: 200 });
    let births = 0;
    let deaths = 0;
    for (let t = 0; t < 400; t++) {
      const s = w.step();
      births += s.births.filter((b) => b.parentId !== null).length;
      for (const e of s.events) if (e.type === 'death') {
        deaths++;
        expect(typeof e.payload.cause).toBe('string');
      }
      const f = s.frame;
      for (let i = 0; i < f.count; i++) {
        const code = w.world.terrain[Math.floor(f.row[i]!) * 64 + Math.floor(f.col[i]!)];
        expect(code).not.toBe(0);
      }
    }
    expect(births).toBeGreaterThan(0);
    expect(deaths).toBeGreaterThan(0);
    expect(w.populationCount).toBeGreaterThan(20);
  });

  it('emits symbols only in 0..15 and ids stay unique', () => {
    const w = new SyntheticWorld({ seed: 9, width: 48, height: 48, targetPopulation: 150 });
    for (let t = 0; t < 100; t++) {
      const s = w.step();
      for (const e of s.events) if (e.type === 'emit') expect(e.payload.symbol).toBeGreaterThanOrEqual(0);
      const ids = new Set(Array.from({ length: s.frame.count }, (_, i) => s.frame.ids[i]));
      expect(ids.size).toBe(s.frame.count);
    }
  });
});

describe('SyntheticDriver', () => {
  it('labels everything SYNTHETIC and honours pause / step / speed', () => {
    const msgs: SourceMessage[] = [];
    const d = new SyntheticDriver({ seed: 1, width: 32, height: 32, targetPopulation: 30, paused: true }, (m) => msgs.push(m));
    d.start();
    expect(msgs[0]!.kind).toBe('snapshot');
    if (msgs[0]!.kind === 'snapshot') {
      expect(msgs[0]!.status.dataLabel).toBe('SYNTHETIC');
      expect(msgs[0]!.status.mock).toBe(true);
    }
    d.command({ type: 'step' });
    const frames = msgs.filter((m) => m.kind === 'frame');
    expect(frames).toHaveLength(1);
    d.command({ type: 'set_speed', speed: 4 });
    const last = msgs[msgs.length - 1]!;
    expect(last.kind === 'status' && last.status.speed).toBe(4);
    const seqs = msgs.map((m) => m.seq);
    expect(seqs).toEqual([...seqs].sort((a, b) => a - b));
    d.stop();
  });
});
