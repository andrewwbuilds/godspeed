import { Terrain, SYNTHETIC_OBJECT_KINDS } from '../../domain/biomes';
import { fbm } from './noise';
import { Rng } from './rng';

export interface GeneratedTerrain {
  width: number;
  height: number;
  terrain: Uint8Array;
  elevation: Float32Array;
  moisture: Float32Array;
  /** Per-cell carrying capacity of plant biomass in [0, 1]. */
  plantCap: Float32Array;
  /** H*W*3: plant biomass, fresh water, material. */
  resources: Float32Array;
}

export const RESOURCE_CHANNELS = 3;
export const SEA_LEVEL = 0.42;

/**
 * Procedural SYNTHETIC terrain: fBm elevation shaped into an island-ish continent, fBm
 * moisture, Whittaker-style biome lookup. Deterministic in (width, height, seed).
 */
export function generateTerrain(width: number, height: number, seed: number): GeneratedTerrain {
  const n = width * height;
  const terrain = new Uint8Array(n);
  const elevation = new Float32Array(n);
  const moisture = new Float32Array(n);
  const plantCap = new Float32Array(n);
  const resources = new Float32Array(n * RESOURCE_CHANNELS);
  const scale = 4.2 / Math.max(width, height);
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const i = r * width + c;
      const nx = c / width - 0.5;
      const ny = r / height - 0.5;
      const radial = Math.sqrt(nx * nx + ny * ny) * 1.6;
      let e = fbm(c * scale, r * scale, seed, 6);
      const ridge = 1 - Math.abs(fbm(c * scale * 1.7, r * scale * 1.7, seed + 77, 4) * 2 - 1);
      e = 0.62 * e + 0.22 * ridge * ridge + 0.3 - 0.5 * radial * radial;
      e = Math.min(1, Math.max(0, e));
      elevation[i] = e;
      const m = fbm(c * scale * 1.3 + 31.7, r * scale * 1.3 - 12.1, seed + 991, 5);
      moisture[i] = m;
      terrain[i] = biomeOf(e, m);
    }
  }
  for (let i = 0; i < n; i++) {
    const t = terrain[i]!;
    let cap = 0;
    if (t === Terrain.GRASSLAND) cap = 0.55 + 0.3 * moisture[i]!;
    else if (t === Terrain.FOREST) cap = 0.85;
    else if (t === Terrain.WETLAND) cap = 0.7;
    else if (t === Terrain.SCRUB) cap = 0.25;
    else if (t === Terrain.SHORE) cap = 0.12;
    else if (t === Terrain.ROCK) cap = 0.05;
    plantCap[i] = cap;
    resources[i * RESOURCE_CHANNELS] = cap * (0.6 + 0.4 * fbm(i % width * 0.3, Math.floor(i / width) * 0.3, seed + 5, 2));
    resources[i * RESOURCE_CHANNELS + 1] = t === Terrain.SHALLOW_WATER || t === Terrain.WETLAND ? 1 : t === Terrain.DEEP_WATER ? 0.6 : 0;
    resources[i * RESOURCE_CHANNELS + 2] =
      t === Terrain.ROCK ? 0.7 : t === Terrain.FOREST ? 0.45 : t === Terrain.SNOW ? 0.2 : 0.05;
  }
  return { width, height, terrain, elevation, moisture, plantCap, resources };
}

export function biomeOf(e: number, m: number): number {
  if (e < SEA_LEVEL - 0.08) return Terrain.DEEP_WATER;
  if (e < SEA_LEVEL) return Terrain.SHALLOW_WATER;
  if (e < SEA_LEVEL + 0.025) return m > 0.62 ? Terrain.WETLAND : Terrain.SHORE;
  if (e > 0.9) return Terrain.SNOW;
  if (e > 0.78) return Terrain.ROCK;
  if (m > 0.66 && e < SEA_LEVEL + 0.1) return Terrain.WETLAND;
  if (m > 0.52) return Terrain.FOREST;
  if (m > 0.36) return Terrain.GRASSLAND;
  return Terrain.SCRUB;
}

export interface GeneratedObjects {
  ids: Int32Array;
  row: Float32Array;
  col: Float32Array;
  kind: Uint8Array;
}

export function generateObjects(t: GeneratedTerrain, count: number, seed: number): GeneratedObjects {
  const rng = new Rng(seed ^ 0x51ed);
  const ids = new Int32Array(count);
  const row = new Float32Array(count);
  const col = new Float32Array(count);
  const kind = new Uint8Array(count);
  let k = 0;
  let guard = 0;
  while (k < count && guard++ < count * 50) {
    const r = rng.int(t.height);
    const c = rng.int(t.width);
    const code = t.terrain[r * t.width + c]!;
    if (code === Terrain.DEEP_WATER || code === Terrain.SHALLOW_WATER) continue;
    ids[k] = 1_000_000 + k;
    row[k] = r + 0.5;
    col[k] = c + 0.5;
    kind[k] = code === Terrain.ROCK ? 0 : code === Terrain.FOREST ? 1 : rng.int(SYNTHETIC_OBJECT_KINDS.length);
    k++;
  }
  return { ids: ids.slice(0, k), row: row.slice(0, k), col: col.slice(0, k), kind: kind.slice(0, k) };
}
