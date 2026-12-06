import type { AgentFrame } from '../domain/types';
import { indexOf } from './IdIndex';

/**
 * Render-side agent state. Written every animation frame; never shared with authoritative
 * frames (interpolate() only reads frames and only writes here).
 */
export interface RenderState {
  count: number;
  ids: Int32Array;
  row: Float32Array;
  col: Float32Array;
  lineage: Int32Array;
  /** 0..1 fade-in for agents born since the previous frame. */
  fade: Float32Array;
  /** Index of this agent in the target (newest) frame. */
  src: Int32Array;
}

export function createRenderState(capacity = 1024): RenderState {
  return {
    count: 0,
    ids: new Int32Array(capacity),
    row: new Float32Array(capacity),
    col: new Float32Array(capacity),
    lineage: new Int32Array(capacity),
    fade: new Float32Array(capacity),
    src: new Int32Array(capacity),
  };
}

function ensure(out: RenderState, n: number): void {
  if (out.ids.length >= n) return;
  let cap = out.ids.length;
  while (cap < n) cap *= 2;
  out.ids = new Int32Array(cap);
  out.row = new Float32Array(cap);
  out.col = new Float32Array(cap);
  out.lineage = new Int32Array(cap);
  out.fade = new Float32Array(cap);
  out.src = new Int32Array(cap);
}

/**
 * Blend agent positions from `prev` to `next` at `alpha` in [0, 1]. Agents absent from prev
 * appear at their next position and fade in; moves longer than `snapDistance` cells snap.
 */
export function interpolate(prev: AgentFrame | null, next: AgentFrame, alpha: number, out: RenderState, snapDistance = 3): RenderState {
  const a = alpha < 0 ? 0 : alpha > 1 ? 1 : alpha;
  const n = next.count;
  ensure(out, n);
  const pidx = prev ? indexOf(prev) : null;
  const snap2 = snapDistance * snapDistance;
  for (let i = 0; i < n; i++) {
    const id = next.ids[i]!;
    const nr = next.row[i]!;
    const nc = next.col[i]!;
    out.ids[i] = id;
    out.lineage[i] = next.lineage[i]!;
    out.src[i] = i;
    const j = pidx ? pidx.get(id) : -1;
    if (j >= 0 && prev) {
      const pr = prev.row[j]!;
      const pc = prev.col[j]!;
      const dr = nr - pr;
      const dc = nc - pc;
      if (dr * dr + dc * dc <= snap2) {
        out.row[i] = pr + dr * a;
        out.col[i] = pc + dc * a;
      } else {
        out.row[i] = nr;
        out.col[i] = nc;
      }
      out.fade[i] = 1;
    } else {
      out.row[i] = nr;
      out.col[i] = nc;
      out.fade[i] = prev ? a : 1;
    }
  }
  out.count = n;
  return out;
}

/**
 * Playback clock: maps wall time to an interpolation alpha between the previous and newest
 * frame, given the observed interval between frame arrivals. Renders one tick behind.
 */
export class PlaybackClock {
  private arrivedAt = 0;
  private interval = 125;

  onFrame(now: number, expectedIntervalMs: number): void {
    const observed = this.arrivedAt > 0 ? now - this.arrivedAt : expectedIntervalMs;
    const target = Math.min(expectedIntervalMs * 2, Math.max(8, observed));
    this.interval = this.arrivedAt > 0 ? this.interval * 0.7 + target * 0.3 : expectedIntervalMs;
    this.interval = Math.min(this.interval, Math.max(16, expectedIntervalMs * 1.5));
    this.arrivedAt = now;
  }

  alpha(now: number): number {
    if (this.arrivedAt === 0) return 1;
    const a = (now - this.arrivedAt) / this.interval;
    return a < 0 ? 0 : a > 1 ? 1 : a;
  }

  get intervalMs(): number {
    return this.interval;
  }
}
