import { createApi, describeApiError } from './api';
import type { CheckpointInfo, EventRow } from './generated/types';

/**
 * Stored snapshots (contract table `WorldSnapshot`) are render views written by the server every
 * `telemetry.snapshot_every` ticks. They are explicitly *not* checkpoints: replay draws them and
 * never restores from them.
 */
export interface StoredSnapshot {
  tick: number;
  branchId: string;
  terrain: number[][];
  /** [H][W][R] amounts per resource channel. */
  resources: number[][][];
  agentIds: number[];
  positions: [number, number][];
  visual: number[][];
  population: number;
}

function asNumberGrid(v: unknown): number[][] | null {
  if (!Array.isArray(v) || !Array.isArray(v[0])) return null;
  return v as number[][];
}

export function parseSnapshotRow(row: Record<string, unknown>): StoredSnapshot | null {
  const terrain = asNumberGrid(row.terrain);
  if (!terrain) return null;
  const resources = Array.isArray(row.resources) ? (row.resources as number[][][]) : [];
  const ids = Array.isArray(row.agent_ids) ? (row.agent_ids as number[]) : [];
  const pos = Array.isArray(row.agent_positions) ? (row.agent_positions as [number, number][]) : [];
  const visual = Array.isArray(row.agent_visual_states) ? (row.agent_visual_states as number[][]) : [];
  return {
    tick: Number(row.tick),
    branchId: String(row.branch_id ?? ''),
    terrain,
    resources,
    agentIds: ids,
    positions: pos,
    visual,
    population: Number(row.population ?? ids.length),
  };
}

export interface BranchReplay {
  snapshots: StoredSnapshot[];
  checkpoints: CheckpointInfo[];
  /** Events in the branch timeline, used for the scrubber histogram and the tick's event list. */
  events: EventRow[];
  error: string | null;
}

export async function fetchBranchReplay(worldId: number, branchId: string | null): Promise<BranchReplay> {
  const api = createApi();
  try {
    const [hist, checkpoints, events] = await Promise.all([
      api.history(worldId, 'snapshots', {
        branch_id: branchId ?? undefined,
        limit: 5000,
      }),
      api.listCheckpoints(worldId),
      api.events(worldId, { branch_id: branchId ?? undefined, limit: 10_000 }),
    ]);
    const snapshots = hist.rows
      .map(parseSnapshotRow)
      .filter((s): s is StoredSnapshot => s !== null)
      .sort((a, b) => a.tick - b.tick);
    return { snapshots, checkpoints, events: events.rows, error: null };
  } catch (e) {
    return { snapshots: [], checkpoints: [], events: [], error: describeApiError(e) };
  }
}

export function snapshotAt(snapshots: StoredSnapshot[], tick: number): StoredSnapshot | null {
  if (snapshots.length === 0) return null;
  let lo = 0;
  let hi = snapshots.length - 1;
  let best = snapshots[0]!;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const s = snapshots[mid]!;
    if (s.tick <= tick) {
      if (s.tick >= best.tick) best = s;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return best;
}

export function tickRange(snapshots: StoredSnapshot[]): [number, number] | null {
  if (snapshots.length === 0) return null;
  return [snapshots[0]!.tick, snapshots[snapshots.length - 1]!.tick];
}

/** Mean amount of the first resource channel per non-wall cell (NaN-free; 0 when no channels). */
export function resourceMean(s: StoredSnapshot | null): number | null {
  if (!s || s.resources.length === 0 || s.resources[0]!.length === 0) return null;
  let sum = 0;
  let n = 0;
  for (const row of s.resources) for (const cell of row) {
    if (Array.isArray(cell) && cell.length > 0) {
      sum += cell[0]!;
      n += 1;
    }
  }
  return n === 0 ? null : sum / n;
}

export function eventsAtTick(events: EventRow[], tick: number): EventRow[] {
  return events.filter((e) => e.tick === tick);
}

export interface SeriesPoint {
  tick: number;
  value: number | null;
}

export function seriesOverTime(snapshots: StoredSnapshot[], metric: 'population' | 'resource'): SeriesPoint[] {
  return snapshots.map((s) => ({
    tick: s.tick,
    value: metric === 'population' ? s.population : resourceMean(s),
  }));
}

export interface LineageShare {
  lineage: number;
  count: number;
  share: number;
}

/**
 * Index of the lineage id inside an adapter's agent visual fields, from GET /capabilities.
 * Adapters document their own layout, so this is never assumed; null means the adapter has none.
 */
export function lineageFieldIndex(fields: string[] | null | undefined): number | null {
  const i = fields?.indexOf('lineage_id') ?? -1;
  return i >= 0 ? i : null;
}

/** Living-agent lineage shares from one snapshot, read at the adapter's lineage field index. */
export function lineageShares(s: StoredSnapshot | null, fieldIndex: number | null): LineageShare[] | null {
  if (!s || s.visual.length === 0 || fieldIndex == null) return null;
  const counts = new Map<number, number>();
  for (const v of s.visual) {
    const raw = v[fieldIndex];
    const id = raw != null && Number.isFinite(raw) ? Math.round(raw) : -1;
    counts.set(id, (counts.get(id) ?? 0) + 1);
  }
  const total = s.visual.length;
  return [...counts.entries()]
    .map(([lineage, count]) => ({ lineage, count, share: count / total }))
    .sort((a, b) => b.count - a.count);
}
