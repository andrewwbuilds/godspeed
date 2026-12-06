import type { WorldRenderer } from './render/WorldRenderer';
import type { Session } from './session';
import { useUi } from './state/store';

/**
 * window.__godseed: read-mostly handle used by Playwright tests and the benchmark harness.
 * Exposes only what the UI already shows plus render timings.
 */
export interface DebugHandle {
  ready(): boolean;
  tick(): number;
  population(): number;
  lod(): string;
  visible(): number;
  zoom(): number | null;
  camera(): { col: number; row: number; zoom: number; projection: string } | null;
  frameTimes(): number[];
  workTimes(): number[];
  resetFrameTimes(): void;
  agentIds(limit: number): number[];
  /** Page (client) coordinates of an agent in the displayed frame. */
  agentScreenPosition(id: number): [number, number] | null;
  centerOn(col: number, row: number, zoom?: number): void;
  fit(): void;
  connection(): string;
  ui(): ReturnType<typeof useUi.getState>;
  heapBytes(): number | null;
  sampleStats(): { nonBackground: number; distinct: number } | null;
  /** Mean of the first resource channel per cell (0..1, quantised grid), null before a keyframe. */
  resourceMean(): number | null;
  /** Terrain code at a cell from the latest keyframe, null before one arrives. */
  terrainAt(row: number, col: number): number | null;
}

declare global {
  interface Window {
    __godseed?: DebugHandle;
  }
}

export function installDebugHandle(session: Session, renderer: { current: WorldRenderer | null }): void {
  window.__godseed = {
    ready: () => !!renderer.current?.camera && session.model.frames.size > 0,
    tick: () => session.model.frames.latest?.tick ?? -1,
    population: () => session.model.frames.latest?.count ?? 0,
    lod: () => renderer.current?.lod ?? 'none',
    visible: () => renderer.current?.cull.count ?? 0,
    zoom: () => renderer.current?.camera?.zoom ?? null,
    camera: () => {
      const c = renderer.current?.camera;
      return c ? { col: c.col, row: c.row, zoom: c.zoom, projection: c.projection } : null;
    },
    frameTimes: () => renderer.current?.frameTimeSamples() ?? [],
    workTimes: () => renderer.current?.workTimeSamples() ?? [],
    resetFrameTimes: () => renderer.current?.resetFrameTimes(),
    agentIds: (limit) => {
      const f = session.model.frames.latest;
      return f ? Array.from({ length: Math.min(limit, f.count) }, (_, i) => f.ids[i]!) : [];
    },
    agentScreenPosition: (id) => {
      const r = renderer.current;
      const p = r?.agentScreenPosition(id);
      if (!r || !p) return null;
      const b = r.app.canvas.getBoundingClientRect();
      return [p[0] + b.left, p[1] + b.top];
    },
    centerOn: (c, r, z) => renderer.current?.centerOn(c, r, z),
    fit: () => renderer.current?.fit(),
    connection: () => session.model.connection.state,
    ui: () => useUi.getState(),
    sampleStats: () => renderer.current?.sampleStats() ?? null,
    heapBytes: () => {
      const m = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
      return m ? m.usedJSHeapSize : null;
    },
    resourceMean: () => {
      const r = session.model.resources;
      if (!r || r.channels < 1) return null;
      const cells = r.data.length / r.channels;
      if (cells <= 0) return null;
      let sum = 0;
      for (let i = 0; i < cells; i++) sum += r.data[i]!;
      return sum / cells;
    },
    terrainAt: (row, col) => {
      const w = session.model.world;
      if (!w) return null;
      if (row < 0 || col < 0 || row >= w.height || col >= w.width) return null;
      return w.terrain[row * w.width + col] ?? null;
    },
  };
}
