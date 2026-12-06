import { describe, expect, it } from 'vitest';
import { createCamera, panBy, screenToWorld, worldTextureMatrix, worldToScreen, zoomAt, follow, MAX_ZOOM, MIN_ZOOM, type Camera } from './camera';
import { createCullOutput, cullToScreen, pickNearest } from './culling';
import { chooseLod, resolveLod, DEFAULT_LOD } from './lod';
import { lineageColor, oklch, rampColor, DENSITY_RAMP } from './palette';
import { countDensity, paintTerrain, texelsPerCellFor } from './terrainPainter';
import { SyntheticWorld } from '../data/synthetic/SyntheticWorld';

function cam(projection: 'topdown' | 'iso' = 'topdown'): Camera {
  const c = createCamera(100, 100, 800, 600);
  c.projection = projection;
  c.col = 50;
  c.row = 50;
  c.zoom = 4;
  return c;
}

describe('camera', () => {
  for (const p of ['topdown', 'iso'] as const) {
    it(`world<->screen round-trips (${p})`, () => {
      const c = cam(p);
      const s = [0, 0];
      for (const [col, row] of [
        [0, 0],
        [12.5, 80.25],
        [99, 1],
      ]) {
        worldToScreen(c, col!, row!, s);
        const w = screenToWorld(c, s[0]!, s[1]!);
        expect(w.col).toBeCloseTo(col!, 6);
        expect(w.row).toBeCloseTo(row!, 6);
      }
      worldToScreen(c, 50, 50, s);
      expect(s).toEqual([400, 300]);
    });

    it(`zoomAt keeps the cursor's world point fixed (${p})`, () => {
      const c = cam(p);
      const before = screenToWorld(c, 123, 456);
      zoomAt(c, 123, 456, 2.5);
      const after = screenToWorld(c, 123, 456);
      expect(after.col).toBeCloseTo(before.col, 6);
      expect(after.row).toBeCloseTo(before.row, 6);
      expect(c.zoom).toBe(10);
    });

    it(`texture matrix agrees with worldToScreen (${p})`, () => {
      const c = cam(p);
      const s = 4;
      const [a, b, cc, d, tx, ty] = worldTextureMatrix(c, s);
      const col = 30;
      const row = 70;
      const u = col * s;
      const v = row * s;
      const out = [0, 0];
      worldToScreen(c, col, row, out);
      expect(a * u + cc * v + tx).toBeCloseTo(out[0]!, 6);
      expect(b * u + d * v + ty).toBeCloseTo(out[1]!, 6);
    });
  }

  it('clamps zoom and pans by screen deltas', () => {
    const c = cam();
    zoomAt(c, 0, 0, 1e9);
    expect(c.zoom).toBe(MAX_ZOOM);
    zoomAt(c, 0, 0, 1e-9);
    expect(c.zoom).toBe(MIN_ZOOM);
    const d = cam();
    panBy(d, 40, -20);
    expect(d.col).toBeCloseTo(40, 6);
    expect(d.row).toBeCloseTo(55, 6);
  });

  it('follow converges frame-rate independently', () => {
    const a = cam();
    const b = cam();
    follow(a, 60, 60, 100);
    for (let i = 0; i < 10; i++) follow(b, 60, 60, 10);
    expect(a.col).toBeCloseTo(b.col, 6);
    expect(a.col).toBeGreaterThan(50);
    expect(a.col).toBeLessThan(60);
  });
});

describe('culling', () => {
  it('keeps exactly the agents inside viewport + margin', () => {
    const c = cam();
    c.zoom = 20;
    const cols = Float32Array.from([50, 0, 99, 70, 71]);
    const rows = Float32Array.from([50, 0, 99, 50, 50]);
    const out = createCullOutput(1);
    const k = cullToScreen(c, cols, rows, cols.length, 10, out);
    expect(Array.from(out.index.subarray(0, k))).toEqual([0, 3]);
    expect(out.sx[0]).toBe(400);
    expect(pickNearest(out, 403, 302, 8)).toBe(0);
    expect(pickNearest(out, 600, 600, 8)).toBe(-1);
  });

  it('scales to 50k agents', () => {
    const n = 50_000;
    const cols = Float32Array.from({ length: n }, (_, i) => (i * 37) % 100);
    const rows = Float32Array.from({ length: n }, (_, i) => (i * 91) % 100);
    const c = cam();
    const out = createCullOutput();
    const k = cullToScreen(c, cols, rows, n, 0, out);
    let expected = 0;
    for (let i = 0; i < n; i++) if (Math.abs(cols[i]! - 50) * 4 <= 400 && Math.abs(rows[i]! - 50) * 4 <= 300) expected++;
    expect(k).toBe(expected);
  });
});

describe('lod', () => {
  it('chooses detail when zoomed in and sparse, density when dense and far', () => {
    expect(chooseLod(20, 500, null)).toBe('detail');
    expect(chooseLod(4.5, 5000, null)).toBe('dots');
    expect(chooseLod(2, 30_000, null)).toBe('density');
    expect(chooseLod(30, 100_000, null)).toBe('density');
    expect(chooseLod(20, 9000, null)).toBe('dots');
  });

  it('has hysteresis at the detail threshold', () => {
    const z = DEFAULT_LOD.detailZoom * 0.95;
    expect(chooseLod(z, 100, null)).toBe('dots');
    expect(chooseLod(z, 100, 'detail')).toBe('detail');
  });

  it('manual modes override auto', () => {
    expect(resolveLod('density', 50, 1, null)).toBe('density');
    expect(resolveLod('auto', 50, 1, null)).toBe('detail');
  });
});

describe('palette', () => {
  it('oklch maps white and black', () => {
    expect(oklch(1, 0, 0)).toBe(0xffffff);
    expect(oklch(0, 0, 0)).toBe(0x000000);
  });

  it('gives the first 21 lineages distinct colours and unknown lineage grey', () => {
    const cols = new Set(Array.from({ length: 21 }, (_, i) => lineageColor(i + 1)));
    expect(cols.size).toBe(21);
    expect(lineageColor(-1)).toBe(0xa8adb8);
  });

  it('ramp endpoints', () => {
    expect(rampColor(DENSITY_RAMP, 0)).toBe(DENSITY_RAMP[0]);
    expect(rampColor(DENSITY_RAMP, 1)).toBe(DENSITY_RAMP[DENSITY_RAMP.length - 1]);
  });
});

describe('terrain painter', () => {
  it('paints an opaque texture of the right size, deterministically', () => {
    const w = new SyntheticWorld({ seed: 2, width: 32, height: 24, targetPopulation: 10 });
    const s = texelsPerCellFor(32, 24);
    expect(s).toBe(8);
    const a = paintTerrain(w.world, s);
    const b = paintTerrain(w.world, s);
    expect(a.width).toBe(256);
    expect(a.height).toBe(192);
    expect(a.data.length).toBe(256 * 192 * 4);
    for (let i = 3; i < a.data.length; i += 4 * 97) expect(a.data[i]).toBe(255);
    expect(Buffer.from(a.data).equals(Buffer.from(b.data))).toBe(true);
  });

  it('counts density per cell', () => {
    const out = countDensity(Float32Array.from([0.5, 0.7, 3.2, -1]), Float32Array.from([0.1, 0.9, 1.5, 0]), 4, 4, 4, new Uint16Array(16));
    expect(out[0]).toBe(2);
    expect(out[4 + 3]).toBe(1);
    expect(out.reduce((a, b) => a + b, 0)).toBe(3);
  });
});
