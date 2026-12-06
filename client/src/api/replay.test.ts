import { describe, expect, it } from 'vitest';
import { eventsAtTick, lineageShares, parseSnapshotRow, resourceMean, snapshotAt, tickRange } from './replay';

function row(tick: number, over: Record<string, unknown> = {}) {
  return {
    tick,
    branch_id: 'main',
    terrain: [
      [2, 2],
      [2, 0],
    ],
    resources: [
      [[1, 0], [2, 0]],
      [[3, 0], [4, 0]],
    ],
    agent_ids: [1, 2, 3],
    agent_positions: [
      [0, 0],
      [1, 1],
      [0, 1],
    ],
    agent_visual_states: [
      [1, 1, 1, 7, 0, 0, 0],
      [1, 1, 1, 7, 0, 0, 0],
      [1, 1, 1, 3, 0, 0, 0],
    ],
    population: 3,
    ...over,
  };
}

describe('stored snapshot parsing', () => {
  it('parses contract rows and keeps the render-view shape', () => {
    const s = parseSnapshotRow(row(20))!;
    expect(s.tick).toBe(20);
    expect(s.branchId).toBe('main');
    expect(s.terrain[1]![1]).toBe(0);
    expect(s.population).toBe(3);
    expect(resourceMean(s)).toBe(2.5);
  });

  it('rejects rows without a terrain grid instead of inventing one', () => {
    expect(parseSnapshotRow({ tick: 1 })).toBeNull();
  });

  it('finds the newest snapshot at or before a tick', () => {
    const snaps = [row(0), row(10), row(20)].map((r) => parseSnapshotRow(r)!);
    expect(tickRange(snaps)).toEqual([0, 20]);
    expect(snapshotAt(snaps, 15)!.tick).toBe(10);
    expect(snapshotAt(snaps, 25)!.tick).toBe(20);
    expect(snapshotAt(snaps, -5)!.tick).toBe(0);
    expect(snapshotAt([], 3)).toBeNull();
  });

  it('counts lineage shares from the visual state and events at one tick', () => {
    const shares = lineageShares(parseSnapshotRow(row(1))!, 3)!;
    expect(shares).toEqual([
      { lineage: 7, count: 2, share: 2 / 3 },
      { lineage: 3, count: 1, share: 1 / 3 },
    ]);
    expect(lineageShares(null, 3)).toBeNull();
    expect(lineageShares(parseSnapshotRow(row(1))!, null)).toBeNull();
    const events = [
      { tick: 1, event_type: 'consume' },
      { tick: 2, event_type: 'consume' },
      { tick: 2, event_type: 'death' },
    ] as never[];
    expect(eventsAtTick(events, 2)).toHaveLength(2);
  });
});
