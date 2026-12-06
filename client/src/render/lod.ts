/**
 * Level of detail. detail: glowing bodies, trails, effects. dots: 2-3 px lineage dots,
 * sparse effects. density: per-cell density heatmap, agents hidden (selected agent stays).
 */
export type Lod = 'detail' | 'dots' | 'density';
export type LodMode = 'auto' | Lod;

export interface LodThresholds {
  /** Minimum zoom (px per cell) for detail. */
  detailZoom: number;
  /** Maximum visible agents for detail. */
  detailMaxVisible: number;
  /** Below this zoom, dense views switch to the heatmap. */
  densityZoom: number;
  /** Visible agents above which the heatmap is used when zoom < densityZoom... */
  densityMinVisible: number;
  /** ...and above which it is always used. */
  densityHardVisible: number;
  /** Fractional hysteresis band to avoid flicker at thresholds. */
  hysteresis: number;
}

export const DEFAULT_LOD: LodThresholds = {
  detailZoom: 7,
  detailMaxVisible: 5000,
  densityZoom: 4,
  densityMinVisible: 20_000,
  densityHardVisible: 30_000,
  hysteresis: 0.12,
};

export function chooseLod(zoom: number, visible: number, previous: Lod | null, t: LodThresholds = DEFAULT_LOD): Lod {
  const h = t.hysteresis;
  const bias = (lod: Lod): number => (previous === lod ? 1 : 0);
  const detailZoom = t.detailZoom * (1 - h * bias('detail'));
  const detailMax = t.detailMaxVisible * (1 + h * bias('detail'));
  if (zoom >= detailZoom && visible <= detailMax) return 'detail';
  const densityZoom = t.densityZoom * (1 + h * bias('density'));
  const densityMin = t.densityMinVisible * (1 - h * bias('density'));
  const densityHard = t.densityHardVisible * (1 - h * bias('density'));
  if (visible >= densityHard || (zoom < densityZoom && visible >= densityMin)) return 'density';
  return 'dots';
}

export function resolveLod(mode: LodMode, zoom: number, visible: number, previous: Lod | null, t: LodThresholds = DEFAULT_LOD): Lod {
  return mode === 'auto' ? chooseLod(zoom, visible, previous, t) : mode;
}
