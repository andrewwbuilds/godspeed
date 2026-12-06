import { Terrain } from '../domain/biomes';
import type { WorldStatic } from '../domain/types';
import { valueNoise } from '../data/synthetic/noise';
import { AGENT_DENSITY_RAMP, DENSITY_RAMP, biomeColor, rampColor } from './palette';

const PSEUDO_ELEVATION: Record<number, number> = {
  [Terrain.DEEP_WATER]: 0.25,
  [Terrain.SHALLOW_WATER]: 0.38,
  [Terrain.SHORE]: 0.44,
  [Terrain.WETLAND]: 0.45,
  [Terrain.GRASSLAND]: 0.5,
  [Terrain.SCRUB]: 0.52,
  [Terrain.FOREST]: 0.55,
  [Terrain.ROCK]: 0.78,
  [Terrain.SNOW]: 0.9,
};

export function texelsPerCellFor(width: number, height: number, maxTexture = 1024): number {
  return Math.max(1, Math.min(8, Math.floor(maxTexture / Math.max(width, height))));
}

function hashUnit(x: number, y: number): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function isWaterCode(t: number): boolean {
  return t === Terrain.DEEP_WATER || t === Terrain.SHALLOW_WATER;
}

/**
 * Paint the static terrain as RGBA at `s` texels per cell: bilinear biome colours,
 * hillshade from elevation (lit from the north-west), faint contour lines on land, depth
 * tint and shoreline glow on water, and a fine grain. Pure function of the world.
 */
export function paintTerrain(world: WorldStatic, s: number): { width: number; height: number; data: Uint8ClampedArray } {
  const W = world.width;
  const H = world.height;
  const tw = W * s;
  const th = H * s;
  const data = new Uint8ClampedArray(tw * th * 4);
  const n = W * H;
  const cr = new Float32Array(n);
  const cg = new Float32Array(n);
  const cb = new Float32Array(n);
  const elev = new Float32Array(n);
  const water = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = world.terrain[i]!;
    const col = biomeColor(t);
    cr[i] = (col >> 16) & 255;
    cg[i] = (col >> 8) & 255;
    cb[i] = col & 255;
    elev[i] = world.elevation ? world.elevation[i]! : PSEUDO_ELEVATION[t] ?? 0.5;
    water[i] = isWaterCode(t) ? 1 : 0;
  }
  const at = (arr: Float32Array, r: number, c: number): number => {
    const rr = r < 0 ? 0 : r >= H ? H - 1 : r;
    const cc = c < 0 ? 0 : c >= W ? W - 1 : c;
    return arr[rr * W + cc]!;
  };
  const sample = (arr: Float32Array, fr: number, fc: number): number => {
    const r0 = Math.floor(fr);
    const c0 = Math.floor(fc);
    const tr = fr - r0;
    const tc = fc - c0;
    const a = at(arr, r0, c0);
    const b = at(arr, r0, c0 + 1);
    const c = at(arr, r0 + 1, c0);
    const d = at(arr, r0 + 1, c0 + 1);
    return a + (b - a) * tc + (c - a) * tr + (a - b - c + d) * tc * tr;
  };
  const relief = Math.max(W, H) / 24;
  const warpF = 1 / s;
  const idx = (r: number, c: number): number => (r < 0 ? 0 : r >= H ? H - 1 : r) * W + (c < 0 ? 0 : c >= W ? W - 1 : c);
  for (let v = 0; v < th; v++) {
    const fr = (v + 0.5) / s - 0.5;
    for (let u = 0; u < tw; u++) {
      const fc = (u + 0.5) / s - 0.5;
      const wr = fr + (valueNoise(u * warpF, v * warpF, 11) - 0.5) * 1.1 + (valueNoise(u * warpF * 3, v * warpF * 3, 12) - 0.5) * 0.35;
      const wc = fc + (valueNoise(u * warpF, v * warpF, 13) - 0.5) * 1.1 + (valueNoise(u * warpF * 3, v * warpF * 3, 14) - 0.5) * 0.35;
      const ci = idx(Math.round(wr), Math.round(wc));
      const soft = 0.35;
      let r = cr[ci]! * (1 - soft) + sample(cr, fr, fc) * soft;
      let g = cg[ci]! * (1 - soft) + sample(cg, fr, fc) * soft;
      let b = cb[ci]! * (1 - soft) + sample(cb, fr, fc) * soft;
      const e = sample(elev, fr, fc);
      const wet = water[ci]! * 0.6 + sample(water, fr, fc) * 0.4;
      const ex = sample(elev, fr, fc + 0.5) - sample(elev, fr, fc - 0.5);
      const ey = sample(elev, fr + 0.5, fc) - sample(elev, fr - 0.5, fc);
      const shade = 1 + Math.max(-0.45, Math.min(0.45, (-ex - ey) * relief * 0.9));
      if (wet > 0.5) {
        const depth = Math.min(1, Math.max(0, (0.42 - e) * 4));
        const k = 1 - depth * 0.45;
        r *= k;
        g *= k;
        b *= k * 1.05;
        const shoreGlow = Math.max(0, 1 - Math.abs(wet - 0.62) * 6);
        r += shoreGlow * 18;
        g += shoreGlow * 46;
        b += shoreGlow * 52;
      } else {
        r *= shade;
        g *= shade;
        b *= shade;
        const band = (e * 22) % 1;
        if (band < 0.06 && e > 0.46) {
          r += 10;
          g += 12;
          b += 12;
        }
      }
      const grain = (hashUnit(u, v) - 0.5) * 9;
      const o = (v * tw + u) * 4;
      data[o] = r + grain;
      data[o + 1] = g + grain;
      data[o + 2] = b + grain;
      data[o + 3] = 255;
    }
  }
  return { width: tw, height: th, data };
}

/** Vegetation (plant biomass channel) as a soft moss layer, 1 texel per cell. */
export function paintVegetation(field: Float32Array, channels: number, channel: number, cells: number, out?: Uint8Array): Uint8Array {
  const data = out ?? new Uint8Array(cells * 4);
  for (let i = 0; i < cells; i++) {
    const v = Math.min(1, Math.max(0, field[i * channels + channel]!));
    const o = i * 4;
    data[o] = 40 + 30 * v;
    data[o + 1] = 92 + 70 * v;
    data[o + 2] = 48 + 20 * v;
    data[o + 3] = Math.round(105 * v * v);
  }
  return data;
}

/** Resource density overlay with a sequential ramp; near-zero cells transparent. */
export function paintResource(field: Float32Array, channels: number, channel: number, cells: number, out?: Uint8Array): Uint8Array {
  const data = out ?? new Uint8Array(cells * 4);
  for (let i = 0; i < cells; i++) {
    const v = Math.min(1, Math.max(0, field[i * channels + channel]!));
    const col = rampColor(DENSITY_RAMP, v);
    const o = i * 4;
    data[o] = (col >> 16) & 255;
    data[o + 1] = (col >> 8) & 255;
    data[o + 2] = col & 255;
    data[o + 3] = v < 0.02 ? 0 : Math.round(60 + 150 * v);
  }
  return data;
}

/** Agent density heatmap (counts per cell, log-normalised). */
export function paintDensity(counts: Uint16Array, out: Uint8Array): Uint8Array {
  let max = 1;
  for (let i = 0; i < counts.length; i++) if (counts[i]! > max) max = counts[i]!;
  const norm = 1 / Math.log1p(max);
  for (let i = 0; i < counts.length; i++) {
    const c = counts[i]!;
    const o = i * 4;
    if (c === 0) {
      out[o + 3] = 0;
      continue;
    }
    const t = Math.log1p(c) * norm;
    const col = rampColor(AGENT_DENSITY_RAMP, 0.2 + 0.8 * t);
    out[o] = (col >> 16) & 255;
    out[o + 1] = (col >> 8) & 255;
    out[o + 2] = col & 255;
    out[o + 3] = Math.round(110 + 140 * t);
  }
  return out;
}

export function countDensity(cols: ArrayLike<number>, rows: ArrayLike<number>, count: number, width: number, height: number, out: Uint16Array): Uint16Array {
  out.fill(0);
  for (let i = 0; i < count; i++) {
    const c = cols[i]! | 0;
    const r = rows[i]! | 0;
    if (c < 0 || r < 0 || c >= width || r >= height) continue;
    const k = r * width + c;
    if (out[k]! < 65535) out[k] = out[k]! + 1;
  }
  return out;
}
