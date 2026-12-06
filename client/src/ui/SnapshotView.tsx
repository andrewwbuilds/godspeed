import { useEffect, useRef } from 'react';
import type { StoredSnapshot } from '../api/replay';
import { biomeColor, hex, lineageColor, rampColor, DENSITY_RAMP } from '../render/palette';

export interface RegionHighlight {
  /** (row0, col0, row1, col1), half-open. */
  region: [number, number, number, number];
  color: string;
  label?: string;
}

/**
 * Draws one stored WorldSnapshot (terrain + resource overlay + living agents) into a 2D canvas.
 * This is a render view for replay; it is never a checkpoint and never restores anything.
 */
export function SnapshotView({
  snapshot,
  highlights = [],
  resourceOverlay = true,
  height = 260,
  testId = 'snapshot-view',
  label,
}: {
  snapshot: StoredSnapshot | null;
  highlights?: RegionHighlight[];
  resourceOverlay?: boolean;
  height?: number;
  testId?: string;
  label?: string;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !snapshot) return;
    const rows = snapshot.terrain.length;
    const cols = snapshot.terrain[0]?.length ?? 0;
    if (rows === 0 || cols === 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cssW = canvas.clientWidth || 320;
    const cssH = Math.max(80, height);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const cell = Math.min(cssW / cols, cssH / rows);
    const ox = (cssW - cell * cols) / 2;
    const oy = (cssH - cell * rows) / 2;

    let resMax = 0;
    for (const row of snapshot.resources) for (const c of row) if (Array.isArray(c) && c.length) resMax = Math.max(resMax, c[0]!);
    const denom = resMax > 0 ? resMax : 1;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const base = biomeColor(snapshot.terrain[r]![c]!);
        let rgb = base;
        if (resourceOverlay) {
          const cellRes = snapshot.resources[r]?.[c]?.[0];
          if (cellRes != null && cellRes > 0) rgb = rampColor(DENSITY_RAMP, cellRes / denom);
        }
        ctx.fillStyle = hex(rgb);
        ctx.fillRect(ox + c * cell, oy + r * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }

    const rad = Math.max(1, cell * 0.42);
    for (let i = 0; i < snapshot.positions.length; i++) {
      const p = snapshot.positions[i];
      if (!p) continue;
      const lineage = Math.round(snapshot.visual[i]?.[3] ?? -1);
      ctx.fillStyle = hex(lineageColor(lineage));
      ctx.beginPath();
      ctx.arc(ox + (p[1] + 0.5) * cell, oy + (p[0] + 0.5) * cell, rad, 0, Math.PI * 2);
      ctx.fill();
    }

    for (const h of highlights) {
      const [r0, c0, r1, c1] = h.region;
      ctx.strokeStyle = h.color;
      ctx.lineWidth = Math.max(1, Math.min(3, cell * 0.25));
      ctx.strokeRect(ox + c0 * cell, oy + r0 * cell, (c1 - c0) * cell, (r1 - r0) * cell);
    }
  }, [snapshot, highlights, resourceOverlay, height]);

  return (
    <div className="snapshot-host" data-testid={testId}>
      <canvas ref={ref} style={{ width: '100%', height: `${height}px` }} aria-label={label ?? 'stored world snapshot'} role="img" />
      {snapshot && (
        <span className="snapshot-tick num" data-testid={`${testId}-tick`}>
          t{snapshot.tick} · pop {snapshot.population}
        </span>
      )}
    </div>
  );
}
