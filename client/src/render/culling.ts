import type { Camera } from './camera';
import { ISO_X, ISO_Y } from './camera';

export interface CullOutput {
  /** Indices into the render state of visible agents. */
  index: Uint32Array;
  sx: Float32Array;
  sy: Float32Array;
  count: number;
}

export function createCullOutput(capacity = 1024): CullOutput {
  return { index: new Uint32Array(capacity), sx: new Float32Array(capacity), sy: new Float32Array(capacity), count: 0 };
}

function ensure(out: CullOutput, n: number): void {
  if (out.index.length >= n) return;
  let cap = out.index.length;
  while (cap < n) cap *= 2;
  out.index = new Uint32Array(cap);
  out.sx = new Float32Array(cap);
  out.sy = new Float32Array(cap);
}

/**
 * Project agents to screen space and keep those inside the viewport plus `marginPx`.
 * Linear scan; at 50k agents this is ~0.3 ms in V8 and avoids maintaining a spatial index
 * for moving agents.
 */
export function cullToScreen(
  cam: Camera,
  cols: ArrayLike<number>,
  rows: ArrayLike<number>,
  count: number,
  marginPx: number,
  out: CullOutput,
): number {
  ensure(out, count);
  const z = cam.zoom;
  const iso = cam.projection === 'iso';
  const pcx = iso ? (cam.col - cam.row) * ISO_X : cam.col;
  const pcy = iso ? (cam.col + cam.row) * ISO_Y : cam.row;
  const ox = cam.viewportW / 2 - pcx * z;
  const oy = cam.viewportH / 2 - pcy * z;
  const minX = -marginPx;
  const minY = -marginPx;
  const maxX = cam.viewportW + marginPx;
  const maxY = cam.viewportH + marginPx;
  let k = 0;
  for (let i = 0; i < count; i++) {
    const c = cols[i]!;
    const r = rows[i]!;
    const px = iso ? (c - r) * ISO_X : c;
    const py = iso ? (c + r) * ISO_Y : r;
    const sx = px * z + ox;
    const sy = py * z + oy;
    if (sx >= minX && sx <= maxX && sy >= minY && sy <= maxY) {
      out.index[k] = i;
      out.sx[k] = sx;
      out.sy[k] = sy;
      k++;
    }
  }
  out.count = k;
  return k;
}

/** Index (into out.index order) of the nearest visible agent within radiusPx, or -1. */
export function pickNearest(out: CullOutput, sx: number, sy: number, radiusPx: number): number {
  let best = -1;
  let bestD = radiusPx * radiusPx;
  for (let k = 0; k < out.count; k++) {
    const dx = out.sx[k]! - sx;
    const dy = out.sy[k]! - sy;
    const d = dx * dx + dy * dy;
    if (d <= bestD) {
      bestD = d;
      best = k;
    }
  }
  return best;
}
