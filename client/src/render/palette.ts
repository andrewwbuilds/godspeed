import { Terrain } from '../domain/biomes';

/** OKLCH (L 0..1, C ~0..0.37, H degrees) -> packed 0xRRGGBB (gamut-clipped). */
export function oklch(l: number, c: number, hDeg: number): number {
  const h = (hDeg * Math.PI) / 180;
  const a = c * Math.cos(h);
  const b = c * Math.sin(h);
  const l_ = l + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = l - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = l - 0.0894841775 * a - 1.291485548 * b;
  const L = l_ * l_ * l_;
  const M = m_ * m_ * m_;
  const S = s_ * s_ * s_;
  const r = 4.0767416621 * L - 3.3077115913 * M + 0.2309699292 * S;
  const g = -1.2684380046 * L + 2.6097574011 * M - 0.3413193965 * S;
  const bl = -0.0041960863 * L - 0.7034186147 * M + 1.707614701 * S;
  return (enc(r) << 16) | (enc(g) << 8) | enc(bl);
}

function enc(x: number): number {
  const v = x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(Math.max(0, x), 1 / 2.4) - 0.055;
  return Math.round(Math.min(1, Math.max(0, v)) * 255);
}

export function hex(rgb: number): string {
  return `#${rgb.toString(16).padStart(6, '0')}`;
}

export const GOLDEN_ANGLE = 137.50776405;
const LIGHTNESS_TIERS = [0.8, 0.68, 0.87] as const;
const CHROMA_TIERS = [0.15, 0.17, 0.13] as const;

/**
 * Lineage colour. Hue walks the golden angle so consecutive lineage ids are maximally
 * separated; every 7th step moves to the next lightness/chroma tier so 21 lineages get
 * distinct (hue, tier) pairs before hues start to repeat. Beyond that colour is a hint, not
 * an identity: the inspector shows the lineage id and the lineage-focus overlay isolates one.
 * Unknown lineage (-1) is neutral grey.
 */
export function lineageColor(lineage: number): number {
  if (lineage < 0) return 0xa8adb8;
  const cached = lineageCache.get(lineage);
  if (cached !== undefined) return cached;
  const hue = (20 + lineage * GOLDEN_ANGLE) % 360;
  const tier = Math.floor(lineage / 7) % 3;
  const col = oklch(LIGHTNESS_TIERS[tier]!, CHROMA_TIERS[tier]!, hue);
  lineageCache.set(lineage, col);
  return col;
}
const lineageCache = new Map<number, number>();

/** Biome base colours (packed RGB). Muted and dark so agents read on top. */
export const BIOME_COLORS: Readonly<Record<number, number>> = {
  [Terrain.DEEP_WATER]: 0x08182a,
  [Terrain.SHALLOW_WATER]: 0x10324a,
  [Terrain.SHORE]: 0x433f31,
  [Terrain.GRASSLAND]: 0x26371f,
  [Terrain.FOREST]: 0x17301f,
  [Terrain.SCRUB]: 0x3f3626,
  [Terrain.ROCK]: 0x34353d,
  [Terrain.SNOW]: 0x6c737c,
  [Terrain.WETLAND]: 0x1d3a35,
};

export function biomeColor(code: number): number {
  const c = BIOME_COLORS[code];
  if (c !== undefined) return c;
  return oklch(0.32, 0.03, (code * GOLDEN_ANGLE) % 360);
}

/** UI + effect colours, mirrored in styles.css custom properties. */
export const COLORS = {
  void: 0x05070b,
  accent: 0xb6ff6a,
  signal: 0xbfefff,
  give: 0xffc46b,
  attack: 0xff5a6e,
  birth: 0xd8ffb0,
  death: 0x8a8f99,
  selection: 0xffffff,
  synthetic: 0xffb347,
} as const;

/** Sequential ramp for resource density overlays (dark teal -> phosphor -> white). */
export const DENSITY_RAMP: readonly number[] = [0x0b2b3a, 0x0f5a5c, 0x2e9c6e, 0x9bd84f, 0xf3ffb0, 0xffffff];

/** Agent density heatmap ramp (violet -> magenta -> amber -> white), distinct from resource ramps. */
export const AGENT_DENSITY_RAMP: readonly number[] = [0x2a0f3d, 0x6a1b6b, 0xc2367a, 0xff7f50, 0xffd27a, 0xffffff];

export function rampColor(ramp: readonly number[], t: number): number {
  const x = Math.min(1, Math.max(0, t)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(x));
  const f = x - i;
  const a = ramp[i]!;
  const b = ramp[i + 1]!;
  const lerp = (sh: number): number => Math.round(((a >> sh) & 255) * (1 - f) + ((b >> sh) & 255) * f);
  return (lerp(16) << 16) | (lerp(8) << 8) | lerp(0);
}
