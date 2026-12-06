/**
 * Camera math, pure and allocation-free on the hot path. World coordinates are (col, row)
 * in cells. "Projected" coordinates apply the optional isometric projection; screen
 * coordinates are projected * zoom, centred on the camera.
 */
export type Projection = 'topdown' | 'iso';

export const ISO_X = Math.SQRT1_2;
export const ISO_Y = Math.SQRT1_2 / 2;

export interface Camera {
  /** World-space centre (cells). */
  col: number;
  row: number;
  /** Screen pixels per projected unit (~pixels per cell). */
  zoom: number;
  projection: Projection;
  viewportW: number;
  viewportH: number;
}

export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 64;

export function createCamera(width: number, height: number, viewportW: number, viewportH: number): Camera {
  const cam: Camera = { col: width / 2, row: height / 2, zoom: 1, projection: 'topdown', viewportW, viewportH };
  fitWorld(cam, width, height);
  return cam;
}

export function fitWorld(cam: Camera, width: number, height: number): void {
  cam.col = width / 2;
  cam.row = height / 2;
  const span = cam.projection === 'iso' ? (width + height) * ISO_X : Math.max(width, height * (cam.viewportW / Math.max(1, cam.viewportH)));
  const spanH = cam.projection === 'iso' ? (width + height) * ISO_Y : height;
  cam.zoom = clampZoom(Math.min(cam.viewportW / span, cam.viewportH / spanH) * 0.95);
}

export function clampZoom(z: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, z));
}

export function projectX(cam: Camera, col: number, row: number): number {
  return cam.projection === 'iso' ? (col - row) * ISO_X : col;
}

export function projectY(cam: Camera, col: number, row: number): number {
  return cam.projection === 'iso' ? (col + row) * ISO_Y : row;
}

/** World -> screen. Writes into out[0], out[1]. */
export function worldToScreen(cam: Camera, col: number, row: number, out: Float64Array | number[]): void {
  const pcx = projectX(cam, cam.col, cam.row);
  const pcy = projectY(cam, cam.col, cam.row);
  out[0] = (projectX(cam, col, row) - pcx) * cam.zoom + cam.viewportW / 2;
  out[1] = (projectY(cam, col, row) - pcy) * cam.zoom + cam.viewportH / 2;
}

/** Screen -> world (col, row). */
export function screenToWorld(cam: Camera, sx: number, sy: number): { col: number; row: number } {
  const pcx = projectX(cam, cam.col, cam.row);
  const pcy = projectY(cam, cam.col, cam.row);
  const px = (sx - cam.viewportW / 2) / cam.zoom + pcx;
  const py = (sy - cam.viewportH / 2) / cam.zoom + pcy;
  if (cam.projection === 'iso') {
    return { col: (px / ISO_X + py / ISO_Y) / 2, row: (py / ISO_Y - px / ISO_X) / 2 };
  }
  return { col: px, row: py };
}

/** Zoom by `factor` keeping the world point under (sx, sy) fixed on screen. */
export function zoomAt(cam: Camera, sx: number, sy: number, factor: number): void {
  const before = screenToWorld(cam, sx, sy);
  cam.zoom = clampZoom(cam.zoom * factor);
  const after = screenToWorld(cam, sx, sy);
  cam.col += before.col - after.col;
  cam.row += before.row - after.row;
}

/** Pan by a screen-space delta. */
export function panBy(cam: Camera, dx: number, dy: number): void {
  const a = screenToWorld(cam, cam.viewportW / 2, cam.viewportH / 2);
  const b = screenToWorld(cam, cam.viewportW / 2 - dx, cam.viewportH / 2 - dy);
  cam.col += b.col - a.col;
  cam.row += b.row - a.row;
}

export function clampToWorld(cam: Camera, width: number, height: number): void {
  cam.col = Math.min(width, Math.max(0, cam.col));
  cam.row = Math.min(height, Math.max(0, cam.row));
}

/** Frame-rate independent exponential follow toward (col, row). */
export function follow(cam: Camera, col: number, row: number, dtMs: number, halfLifeMs = 120): void {
  const k = 1 - Math.pow(0.5, dtMs / halfLifeMs);
  cam.col += (col - cam.col) * k;
  cam.row += (row - cam.row) * k;
}

/** Switch projection keeping the same world centre and apparent scale. */
export function setProjection(cam: Camera, p: Projection): void {
  cam.projection = p;
}

/**
 * Affine matrix (a, b, c, d, tx, ty) mapping texture pixels of a world-aligned texture with
 * `texelsPerCell` texels per cell to screen pixels: x' = a*u + c*v + tx, y' = b*u + d*v + ty.
 */
export function worldTextureMatrix(cam: Camera, texelsPerCell: number): [number, number, number, number, number, number] {
  const s = cam.zoom / texelsPerCell;
  const pcx = projectX(cam, cam.col, cam.row);
  const pcy = projectY(cam, cam.col, cam.row);
  const tx = cam.viewportW / 2 - pcx * cam.zoom;
  const ty = cam.viewportH / 2 - pcy * cam.zoom;
  if (cam.projection === 'iso') return [s * ISO_X, s * ISO_Y, -s * ISO_X, s * ISO_Y, tx, ty];
  return [s, 0, 0, s, tx, ty];
}
