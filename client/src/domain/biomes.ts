/**
 * Terrain codes of the SYNTHETIC fixture. Real simulations document their own codes
 * (contracts WorldSnapshot.terrain is environment-documented); unknown codes fall back to a
 * neutral palette in render/palette.ts.
 */
export const Terrain = {
  DEEP_WATER: 0,
  SHALLOW_WATER: 1,
  SHORE: 2,
  GRASSLAND: 3,
  FOREST: 4,
  SCRUB: 5,
  ROCK: 6,
  SNOW: 7,
  WETLAND: 8,
} as const;

export const SYNTHETIC_TERRAIN_NAMES: Readonly<Record<number, string>> = {
  0: 'deep water',
  1: 'shallow water',
  2: 'shore',
  3: 'grassland',
  4: 'forest',
  5: 'dry scrub',
  6: 'rock',
  7: 'snow',
  8: 'wetland',
};

export function isWater(code: number): boolean {
  return code === Terrain.DEEP_WATER || code === Terrain.SHALLOW_WATER;
}

export const SYNTHETIC_RESOURCE_TYPES = ['plant biomass', 'fresh water', 'material'] as const;
export const SYNTHETIC_INVENTORY_TYPES = ['plant', 'material', 'stone', 'fiber'] as const;
export const SYNTHETIC_OBJECT_KINDS = ['stone', 'branch', 'cache'] as const;
