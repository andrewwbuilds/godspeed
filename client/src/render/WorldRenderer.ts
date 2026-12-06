import { Application, BufferImageSource, UPDATE_PRIORITY, Container, Graphics, Matrix, Particle, ParticleContainer, Sprite, Texture, type IParticle } from 'pixi.js';
import type { AgentFrame } from '../domain/types';
import { useUi, type UiState } from '../state/store';
import { indexOf } from '../world/IdIndex';
import { PlaybackClock, createRenderState, interpolate, type RenderState } from '../world/interpolation';
import type { WorldModel } from '../world/WorldModel';
import {
  clampToWorld,
  createCamera,
  fitWorld,
  follow,
  panBy,
  screenToWorld,
  worldTextureMatrix,
  worldToScreen,
  zoomAt,
  type Camera,
} from './camera';
import { createCullOutput, cullToScreen, pickNearest } from './culling';
import { resolveLod, type Lod } from './lod';
import { COLORS, lineageColor } from './palette';
import { countDensity, paintDensity, paintResource, paintTerrain, paintVegetation, texelsPerCellFor } from './terrainPainter';
import { makeDiamondTexture, makeDotTexture, makeGlowTexture, makeRingTexture } from './textures';

const TRAIL_LENGTH = 6;
const TRAIL_MAX_AGENTS = 2500;
const MAX_EFFECTS = 700;

interface Effect {
  kind: 'signal' | 'give' | 'attack' | 'birth' | 'death';
  row: number;
  col: number;
  t0: number;
  dur: number;
}

function packColor(rgb: number, alpha: number): number {
  const bgr = ((rgb & 255) << 16) | (rgb & 0xff00) | ((rgb >> 16) & 255);
  return bgr + (((alpha * 255) | 0) << 24);
}

class ParticlePool {
  readonly container: ParticleContainer;
  private readonly pool: Particle[] = [];

  private uniformScale = -1;

  constructor(
    readonly texture: Texture,
    dynamicVertex = true,
  ) {
    this.container = new ParticleContainer({
      texture,
      dynamicProperties: { position: true, color: true, vertex: dynamicVertex, rotation: false, uvs: false },
    });
    this.container.cullable = false;
  }

  /** For pools with static vertex data: re-upload only when the shared scale changes. */
  setUniformScale(scale: number, active: IParticle[]): void {
    if (scale === this.uniformScale) return;
    this.uniformScale = scale;
    for (const p of this.pool) {
      p.scaleX = scale;
      p.scaleY = scale;
    }
    void active;
    this.container.update();
  }

  /** Ensure exactly n active particles; returns the active array to write into. */
  activate(n: number): IParticle[] {
    const active = this.container.particleChildren;
    while (this.pool.length < n) {
      const s = this.uniformScale > 0 ? this.uniformScale : 1;
      this.pool.push(new Particle({ texture: this.texture, anchorX: 0.5, anchorY: 0.5, scaleX: s, scaleY: s }));
    }
    if (active.length !== n) {
      if (active.length > n) active.length = n;
      else for (let i = active.length; i < n; i++) active.push(this.pool[i]!);
      this.container.update();
    }
    return active;
  }
}

function bufferTexture(data: Uint8Array | Uint8ClampedArray, width: number, height: number, linear: boolean): Texture {
  const source = new BufferImageSource({ resource: data, width, height, scaleMode: linear ? 'linear' : 'nearest' });
  return new Texture({ source });
}

export interface PickResult {
  kind: 'agent' | 'object';
  id: number;
}

/**
 * Pixi world renderer. Owns its own render loop (Pixi ticker), reads UI state from the
 * Zustand store without subscribing (no React renders per frame), reads authoritative data
 * from WorldModel, and writes only render-side state.
 */
export class WorldRenderer {
  readonly app = new Application();
  camera: Camera | null = null;
  private cameraWorld: [number, number] | null = null;
  private model: WorldModel;
  private root = new Container();
  private terrainSprite: Sprite | null = null;
  private vegetationSprite: Sprite | null = null;
  private resourceSprite: Sprite | null = null;
  private densitySprite: Sprite | null = null;
  private gridGfx = new Graphics();
  private overlayGfx = new Graphics();
  private agentsDetail!: ParticlePool;
  private agentsDots!: ParticlePool;
  private trails!: ParticlePool;
  private effectsPool!: ParticlePool;
  private objectsPool!: ParticlePool;
  private texelsPerCell = 1;
  private worldVersion = -1;
  private resourceVersion = -1;
  private resourceChannelShown: number | null | undefined = undefined;
  private frameVersion = -1;
  private densityFrame: AgentFrame | null = null;
  private densityCounts = new Uint16Array(0);
  private densityRgba = new Uint8Array(0);
  private vegRgba = new Uint8Array(0);
  private resRgba = new Uint8Array(0);
  private clock = new PlaybackClock();
  readonly renderState: RenderState = createRenderState();
  readonly cull = createCullOutput();
  lod: Lod = 'dots';
  private effects: Effect[] = [];
  private eventCursor = 0;
  private lastNow = 0;
  private frameTimes = new Float32Array(600);
  private frameTimeCount = 0;
  private workTimes = new Float32Array(600);
  private workCount = 0;
  private frameStart = 0;
  private lastStatsAt = 0;
  private dragRegion: { r0: number; c0: number; r1: number; c1: number } | null = null;
  private viewFrame: AgentFrame | null = null;
  private destroyed = false;
  private initialized = false;

  constructor(model: WorldModel) {
    this.model = model;
  }

  async init(parent: HTMLElement): Promise<void> {
    await this.app.init({
      resizeTo: parent,
      background: COLORS.void,
      antialias: false,
      preference: 'webgl',
      resolution: Math.min(2, window.devicePixelRatio || 1),
      autoDensity: true,
      powerPreference: 'high-performance',
    });
    this.initialized = true;
    if (this.destroyed) {
      this.app.destroy(true, { children: true, texture: true });
      return;
    }
    this.app.canvas.setAttribute('data-testid', 'world-canvas');
    this.app.canvas.setAttribute('aria-label', 'World view');
    this.app.canvas.setAttribute('role', 'img');
    parent.appendChild(this.app.canvas);
    this.agentsDetail = new ParticlePool(makeGlowTexture(), false);
    this.agentsDots = new ParticlePool(makeDotTexture(), false);
    this.trails = new ParticlePool(makeDotTexture(), false);
    this.effectsPool = new ParticlePool(makeRingTexture());
    this.objectsPool = new ParticlePool(makeDiamondTexture());
    this.agentsDetail.container.blendMode = 'add';
    this.trails.container.blendMode = 'add';
    this.effectsPool.container.blendMode = 'add';
    this.app.stage.addChild(this.root);
    this.root.addChild(
      this.gridGfx,
      this.objectsPool.container,
      this.trails.container,
      this.agentsDots.container,
      this.agentsDetail.container,
      this.effectsPool.container,
      this.overlayGfx,
    );
    this.app.ticker.add(() => this.frame());
    this.app.ticker.add(() => this.recordWork(), undefined, UPDATE_PRIORITY.UTILITY);
  }

  destroy(): void {
    this.destroyed = true;
    if (this.initialized) this.app.destroy(true, { children: true, texture: true });
  }

  private rebuildWorld(): void {
    const w = this.model.world;
    if (!w) return;
    this.texelsPerCell = texelsPerCellFor(w.width, w.height);
    const painted = paintTerrain(w, this.texelsPerCell);
    for (const s of [this.terrainSprite, this.vegetationSprite, this.resourceSprite, this.densitySprite]) s?.destroy({ texture: true, textureSource: true });
    this.terrainSprite = new Sprite(bufferTexture(painted.data, painted.width, painted.height, true));
    const cells = w.width * w.height;
    this.vegRgba = new Uint8Array(cells * 4);
    this.resRgba = new Uint8Array(cells * 4);
    this.densityRgba = new Uint8Array(cells * 4);
    this.densityCounts = new Uint16Array(cells);
    this.vegetationSprite = new Sprite(bufferTexture(this.vegRgba, w.width, w.height, true));
    this.resourceSprite = new Sprite(bufferTexture(this.resRgba, w.width, w.height, true));
    this.densitySprite = new Sprite(bufferTexture(this.densityRgba, w.width, w.height, true));
    this.root.addChildAt(this.densitySprite, 0);
    this.root.addChildAt(this.resourceSprite, 0);
    this.root.addChildAt(this.vegetationSprite, 0);
    this.root.addChildAt(this.terrainSprite, 0);
    const vw = this.app.screen.width;
    const vh = this.app.screen.height;
    const sameSize = this.cameraWorld?.[0] === w.width && this.cameraWorld?.[1] === w.height;
    if (!this.camera || !sameSize) {
      const projection = this.camera?.projection ?? useUi.getState().projection;
      this.camera = createCamera(w.width, w.height, vw, vh);
      this.camera.projection = projection;
      fitWorld(this.camera, w.width, w.height);
      this.cameraWorld = [w.width, w.height];
    }
    this.resourceVersion = -1;
    this.densityFrame = null;
    this.effects = [];
    this.eventCursor = this.model.events.count;
  }

  private refreshResources(ui: UiState): void {
    const w = this.model.world;
    const r = this.model.resources;
    if (!w || !r || !this.vegetationSprite || !this.resourceSprite) return;
    const channel = ui.overlays.resource;
    if (this.resourceVersion === this.model.resourceVersion && this.resourceChannelShown === channel) return;
    const cells = w.width * w.height;
    paintVegetation(r.data, r.channels, 0, cells, this.vegRgba);
    this.vegetationSprite.texture.source.update();
    if (channel !== null && channel < r.channels) {
      paintResource(r.data, r.channels, channel, cells, this.resRgba);
      this.resourceSprite.texture.source.update();
    }
    this.resourceVersion = this.model.resourceVersion;
    this.resourceChannelShown = channel;
  }

  private recordWork(): void {
    this.workTimes[this.workCount % this.workTimes.length] = performance.now() - this.frameStart;
    this.workCount++;
  }

  /** One animation frame. Public for deterministic benchmarking. */
  frame(): void {
    const now = performance.now();
    this.frameStart = now;
    const dt = this.lastNow ? now - this.lastNow : 16.7;
    this.lastNow = now;
    if (this.frameTimeCount > 0 || dt < 1000) {
      this.frameTimes[this.frameTimeCount % this.frameTimes.length] = dt;
      this.frameTimeCount++;
    }
    const model = this.model;
    const ui = useUi.getState();
    if (model.worldVersion !== this.worldVersion) {
      this.worldVersion = model.worldVersion;
      this.rebuildWorld();
    }
    const cam = this.camera;
    const world = model.world;
    if (!cam || !world) return;
    cam.viewportW = this.app.screen.width;
    cam.viewportH = this.app.screen.height;
    if (cam.projection !== ui.projection) cam.projection = ui.projection;
    this.refreshResources(ui);

    if (model.frameVersion !== this.frameVersion) {
      this.frameVersion = model.frameVersion;
      const st = model.status;
      const expected = st ? 1000 / (st.baseTickRate * Math.max(0.0625, st.speed)) : 125;
      this.clock.onFrame(model.lastFrameAt || now, st?.paused ? 160 : expected);
    }

    let next: AgentFrame | null;
    let prev: AgentFrame | null;
    let alpha: number;
    if (ui.reviewTick !== null) {
      next = model.frames.at(ui.reviewTick);
      prev = null;
      alpha = 1;
    } else {
      next = model.frames.latest;
      prev = model.frames.previous;
      alpha = this.clock.alpha(now);
    }
    this.viewFrame = next;
    const rs = this.renderState;
    if (next) interpolate(prev, next, alpha, rs);
    else rs.count = 0;

    const sel = ui.selection;
    let selIndex = -1;
    if (sel?.kind === 'agent' && next) selIndex = indexOf(next).get(sel.id);
    if (ui.follow && selIndex >= 0) follow(cam, rs.col[selIndex]!, rs.row[selIndex]!, dt);
    clampToWorld(cam, world.width, world.height);

    const visible = cullToScreen(cam, rs.col, rs.row, rs.count, 24, this.cull);
    this.lod = resolveLod(ui.lodMode, cam.zoom, visible, this.lod);

    const m = worldTextureMatrix(cam, this.texelsPerCell);
    this.terrainSprite?.setFromMatrix(new Matrix(...m));
    const m1 = worldTextureMatrix(cam, 1);
    const mat1 = new Matrix(...m1);
    if (this.vegetationSprite) {
      this.vegetationSprite.visible = ui.overlays.vegetation;
      this.vegetationSprite.setFromMatrix(mat1);
    }
    if (this.resourceSprite) {
      this.resourceSprite.visible = ui.overlays.resource !== null && (model.resources?.channels ?? 0) > ui.overlays.resource;
      this.resourceSprite.setFromMatrix(mat1);
    }
    const density = this.lod === 'density';
    if (this.densitySprite) {
      this.densitySprite.visible = density;
      this.densitySprite.setFromMatrix(mat1);
      if (density && next && this.densityFrame !== next) {
        this.densityFrame = next;
        countDensity(next.col, next.row, next.count, world.width, world.height, this.densityCounts);
        paintDensity(this.densityCounts, this.densityRgba);
        this.densitySprite.texture.source.update();
      }
    }
    this.drawGrid(ui, cam, world.width, world.height);

    const selLineage = selIndex >= 0 ? rs.lineage[selIndex]! : -2;
    const focus = ui.overlays.lineageFocus && selLineage !== -2;
    this.drawAgents(cam, rs, density, selIndex, focus, selLineage);
    this.drawTrails(ui, cam, next, focus, selLineage);
    this.drawEffects(ui, cam, now, density);
    this.drawObjects(ui, cam);
    this.drawOverlay(ui, cam, rs, selIndex, now);

    if (now - this.lastStatsAt > 500) {
      this.lastStatsAt = now;
      this.publishStats(visible, cam.zoom);
    }
  }

  private drawAgents(cam: Camera, rs: RenderState, density: boolean, selIndex: number, focus: boolean, selLineage: number): void {
    const detail = this.lod === 'detail';
    const pool = detail ? this.agentsDetail : this.agentsDots;
    const other = detail ? this.agentsDots : this.agentsDetail;
    other.activate(0);
    const cull = this.cull;
    if (density) {
      const n = selIndex >= 0 ? 1 : 0;
      const ps = pool.activate(n);
      if (n === 1) {
        const p = ps[0]!;
        const s = [0, 0];
        worldToScreen(cam, rs.col[selIndex]!, rs.row[selIndex]!, s);
        p.x = s[0]!;
        p.y = s[1]!;
        pool.setUniformScale((detail ? 18 : 6) / pool.texture.width, ps);
        p.color = packColor(lineageColor(rs.lineage[selIndex]!), 1);
      }
      return;
    }
    const ps = pool.activate(cull.count);
    const texW = pool.texture.width;
    const px = detail ? Math.min(30, Math.max(10, cam.zoom * 1.25)) : Math.min(5, Math.max(2, cam.zoom * 0.55));
    pool.setUniformScale(Math.round((px / texW) * 64) / 64, ps);
    const dimColor = packColor(0x5a606c, 0.35);
    let lastLin = -3;
    let lastColor = 0;
    for (let k = 0; k < cull.count; k++) {
      const i = cull.index[k]!;
      const p = ps[k]!;
      p.x = cull.sx[k]!;
      p.y = cull.sy[k]!;
      const lin = rs.lineage[i]!;
      const fade = rs.fade[i]!;
      if (focus && lin !== selLineage) p.color = fade === 1 ? dimColor : packColor(0x5a606c, 0.35 * fade);
      else if (fade === 1) {
        if (lin !== lastLin) {
          lastLin = lin;
          lastColor = packColor(lineageColor(lin), 1);
        }
        p.color = lastColor;
      } else p.color = packColor(lineageColor(lin), fade);
    }
  }

  private drawTrails(ui: UiState, cam: Camera, next: AgentFrame | null, focus: boolean, selLineage: number): void {
    if (this.lod !== 'detail' || !ui.overlays.trails || !next) {
      this.trails.activate(0);
      return;
    }
    const frames = this.model.frames.window(next, TRAIL_LENGTH + 1);
    frames.pop();
    const cull = this.cull;
    const agents = Math.min(cull.count, TRAIL_MAX_AGENTS);
    const ps = this.trails.activate(agents * frames.length);
    const rs = this.renderState;
    const dotPx = Math.max(1.5, Math.min(4, cam.zoom * 0.22));
    this.trails.setUniformScale(Math.round((dotPx / this.trails.texture.width) * 64) / 64, ps);
    const tmp = [0, 0];
    let k = 0;
    for (let f = 0; f < frames.length; f++) {
      const fr = frames[f]!;
      const idx = indexOf(fr);
      const age = frames.length - f;
      const alpha = 0.42 * (1 - age / (frames.length + 1));
      for (let a = 0; a < agents; a++) {
        const i = cull.index[a]!;
        const j = idx.get(rs.ids[i]!);
        const p = ps[k++]!;
        if (j < 0) {
          p.color = 0;
          continue;
        }
        worldToScreen(cam, fr.col[j]!, fr.row[j]!, tmp);
        p.x = tmp[0]!;
        p.y = tmp[1]!;
        const lin = rs.lineage[i]!;
        p.color = focus && lin !== selLineage ? 0 : packColor(lineageColor(lin), alpha);
      }
    }
  }

  private drawEffects(ui: UiState, cam: Camera, now: number, density: boolean): void {
    const fresh = this.model.events.since(this.eventCursor);
    this.eventCursor = this.model.events.count;
    if (ui.reviewTick === null && ui.overlays.effects) {
      for (const e of fresh) {
        if (e.row === null || e.col === null) continue;
        let kind: Effect['kind'] | null = null;
        if (e.type === 'emit') kind = 'signal';
        else if (e.type === 'give') kind = 'give';
        else if (e.type === 'attack') kind = 'attack';
        else if (e.type === 'death') kind = 'death';
        if (kind) this.effects.push({ kind, row: e.row, col: e.col, t0: now, dur: kind === 'signal' ? 1100 : 700 });
      }
    }
    if (this.effects.length > MAX_EFFECTS) this.effects.splice(0, this.effects.length - MAX_EFFECTS);
    this.effects = this.effects.filter((e) => now - e.t0 < e.dur);
    if (!ui.overlays.effects || density || ui.reviewTick !== null) {
      this.effectsPool.activate(0);
      return;
    }
    const detail = this.lod === 'detail';
    const n = this.effects.length;
    const ps = this.effectsPool.activate(n * 2);
    const tex = this.effectsPool.texture.width;
    const base = detail ? Math.min(40, Math.max(12, cam.zoom * 1.2)) : Math.max(6, cam.zoom * 1.2);
    const tmp = [0, 0];
    for (let k = 0; k < n; k++) {
      const e = this.effects[k]!;
      worldToScreen(cam, e.col, e.row, tmp);
      const t = (now - e.t0) / e.dur;
      for (let ring = 0; ring < 2; ring++) {
        const p = ps[k * 2 + ring]!;
        p.x = tmp[0]!;
        p.y = tmp[1]!;
        let size = 0;
        let alpha = 0;
        let color: number = COLORS.signal;
        if (e.kind === 'signal') {
          const tt = t - ring * 0.25;
          if (tt > 0) {
            size = base * (0.3 + tt * 1.2);
            alpha = 0.55 * (1 - tt);
          }
        } else if (ring === 0) {
          color = e.kind === 'give' ? COLORS.give : e.kind === 'attack' ? COLORS.attack : COLORS.death;
          size = e.kind === 'death' ? base * (1 - t * 0.7) : base * (0.4 + t * 0.8);
          alpha = (e.kind === 'death' ? 0.5 : 0.7) * (1 - t);
        }
        p.scaleX = p.scaleY = size / tex;
        p.color = alpha > 0 ? packColor(color, alpha) : 0;
      }
    }
  }

  private drawObjects(ui: UiState, cam: Camera): void {
    const o = this.model.objects;
    if (!o || !ui.overlays.objects || this.lod === 'density' || cam.zoom < 3) {
      this.objectsPool.activate(0);
      return;
    }
    const ps = this.objectsPool.activate(o.count);
    const px = Math.min(12, Math.max(4, cam.zoom * 0.5));
    const scale = px / this.objectsPool.texture.width;
    const tmp = [0, 0];
    const tones = [0xc9c3b6, 0xa8875a, 0x7fb7c9];
    for (let k = 0; k < o.count; k++) {
      worldToScreen(cam, o.col[k]!, o.row[k]!, tmp);
      const p = ps[k]!;
      p.x = tmp[0]!;
      p.y = tmp[1]!;
      p.scaleX = p.scaleY = scale;
      p.color = packColor(tones[o.kind[k]! % tones.length]!, 0.85);
    }
  }

  private drawGrid(ui: UiState, cam: Camera, width: number, height: number): void {
    const g = this.gridGfx;
    g.clear();
    if (!ui.overlays.grid || cam.zoom < 6) return;
    const tl = screenToWorld(cam, 0, 0);
    const br = screenToWorld(cam, cam.viewportW, cam.viewportH);
    const tr = screenToWorld(cam, cam.viewportW, 0);
    const bl = screenToWorld(cam, 0, cam.viewportH);
    const c0 = Math.max(0, Math.floor(Math.min(tl.col, br.col, tr.col, bl.col)));
    const c1 = Math.min(width, Math.ceil(Math.max(tl.col, br.col, tr.col, bl.col)));
    const r0 = Math.max(0, Math.floor(Math.min(tl.row, br.row, tr.row, bl.row)));
    const r1 = Math.min(height, Math.ceil(Math.max(tl.row, br.row, tr.row, bl.row)));
    const a = [0, 0];
    const b = [0, 0];
    for (let c = c0; c <= c1; c++) {
      worldToScreen(cam, c, r0, a);
      worldToScreen(cam, c, r1, b);
      g.moveTo(a[0]!, a[1]!).lineTo(b[0]!, b[1]!);
    }
    for (let r = r0; r <= r1; r++) {
      worldToScreen(cam, c0, r, a);
      worldToScreen(cam, c1, r, b);
      g.moveTo(a[0]!, a[1]!).lineTo(b[0]!, b[1]!);
    }
    g.stroke({ width: 1, color: 0xffffff, alpha: 0.06 });
  }

  private drawRegion(g: Graphics, cam: Camera, r0: number, c0: number, r1: number, c1: number, dashed: boolean): void {
    const pts = [
      [c0, r0],
      [c1, r0],
      [c1, r1],
      [c0, r1],
    ].map(([c, r]) => {
      const s = [0, 0];
      worldToScreen(cam, c!, r!, s);
      return s;
    });
    g.poly(pts.flat() as number[], true)
      .fill({ color: COLORS.accent, alpha: dashed ? 0.05 : 0.08 })
      .stroke({ width: 1.5, color: COLORS.accent, alpha: 0.9 });
  }

  private drawOverlay(ui: UiState, cam: Camera, rs: RenderState, selIndex: number, now: number): void {
    const g = this.overlayGfx;
    g.clear();
    const sel = ui.selection;
    const s = [0, 0];
    if (sel?.kind === 'agent' && selIndex >= 0) {
      worldToScreen(cam, rs.col[selIndex]!, rs.row[selIndex]!, s);
      const r = Math.max(9, Math.min(26, cam.zoom * 1.2)) + Math.sin(now / 260) * 1.5;
      g.circle(s[0]!, s[1]!, r).stroke({ width: 1.5, color: COLORS.selection, alpha: 0.95 });
      g.circle(s[0]!, s[1]!, r + 5).stroke({ width: 1, color: lineageColor(rs.lineage[selIndex]!), alpha: 0.6 });
      for (let q = 0; q < 4; q++) {
        const ang = (q * Math.PI) / 2 + now / 1600;
        g.moveTo(s[0]! + Math.cos(ang) * (r + 8), s[1]! + Math.sin(ang) * (r + 8)).lineTo(s[0]! + Math.cos(ang) * (r + 14), s[1]! + Math.sin(ang) * (r + 14));
      }
      g.stroke({ width: 1.5, color: COLORS.selection, alpha: 0.8 });
    } else if (sel?.kind === 'object' && this.model.objects) {
      const o = this.model.objects;
      for (let k = 0; k < o.count; k++) {
        if (o.ids[k] !== sel.id) continue;
        worldToScreen(cam, o.col[k]!, o.row[k]!, s);
        const r = Math.max(8, cam.zoom * 0.7);
        g.rect(s[0]! - r, s[1]! - r, r * 2, r * 2).stroke({ width: 1.5, color: COLORS.selection, alpha: 0.95 });
      }
    } else if (sel?.kind === 'region') {
      this.drawRegion(g, cam, sel.r0, sel.c0, sel.r1, sel.c1, false);
    }
    const d = this.dragRegion;
    if (d) this.drawRegion(g, cam, d.r0, d.c0, d.r1, d.c1, true);
  }

  private publishStats(visible: number, zoom: number): void {
    const n = Math.min(this.frameTimeCount, this.frameTimes.length);
    const arr = Array.from(this.frameTimes.subarray(0, n)).sort((a, b) => a - b);
    const q = (p: number): number => (n ? arr[Math.min(n - 1, Math.floor(p * n))]! : 0);
    const p50 = q(0.5);
    useUi.getState().set({
      stats: { fps: p50 > 0 ? 1000 / p50 : 0, frameMsP50: p50, frameMsP95: q(0.95), visible, lod: this.lod, zoom },
    });
  }

  /** Frame interval samples (ms) recorded so far, oldest first within the ring. */
  frameTimeSamples(): number[] {
    const n = Math.min(this.frameTimeCount, this.frameTimes.length);
    return Array.from(this.frameTimes.subarray(0, n));
  }

  /** Pixel statistics of the rendered stage (tests): fraction of non-background pixels, distinct colours. */
  sampleStats(): { nonBackground: number; distinct: number } {
    const { pixels } = this.app.renderer.extract.pixels(this.app.stage);
    const bg = [(COLORS.void >> 16) & 255, (COLORS.void >> 8) & 255, COLORS.void & 255];
    let non = 0;
    let total = 0;
    const seen = new Set<number>();
    for (let i = 0; i < pixels.length; i += 4 * 97) {
      total++;
      const r = pixels[i]!;
      const g = pixels[i + 1]!;
      const b = pixels[i + 2]!;
      if (Math.abs(r - bg[0]!) + Math.abs(g - bg[1]!) + Math.abs(b - bg[2]!) > 12) non++;
      seen.add(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3));
    }
    return { nonBackground: total ? non / total : 0, distinct: seen.size };
  }

  /** Main-thread work per frame (ms): world update + Pixi render submission. */
  workTimeSamples(): number[] {
    return Array.from(this.workTimes.subarray(0, Math.min(this.workCount, this.workTimes.length)));
  }

  resetFrameTimes(): void {
    this.frameTimeCount = 0;
    this.workCount = 0;
  }

  // ---- interaction API (used by input handlers, keyboard shortcuts and tests) ----

  pick(sx: number, sy: number): PickResult | null {
    const cam = this.camera;
    if (!cam) return null;
    if (this.lod !== 'density') {
      const k = pickNearest(this.cull, sx, sy, Math.max(10, cam.zoom * 0.8));
      if (k >= 0) return { kind: 'agent', id: this.renderState.ids[this.cull.index[k]!]! };
    }
    const o = this.model.objects;
    if (o && useUi.getState().overlays.objects && cam.zoom >= 3) {
      const s = [0, 0];
      let best = -1;
      let bestD = 100;
      for (let k = 0; k < o.count; k++) {
        worldToScreen(cam, o.col[k]!, o.row[k]!, s);
        const d = (s[0]! - sx) ** 2 + (s[1]! - sy) ** 2;
        if (d < bestD) {
          bestD = d;
          best = k;
        }
      }
      if (best >= 0) return { kind: 'object', id: o.ids[best]! };
    }
    return null;
  }

  pan(dx: number, dy: number): void {
    if (this.camera) panBy(this.camera, dx, dy);
  }

  zoom(sx: number, sy: number, factor: number): void {
    if (this.camera) zoomAt(this.camera, sx, sy, factor);
  }

  fit(): void {
    const w = this.model.world;
    if (this.camera && w) fitWorld(this.camera, w.width, w.height);
  }

  centerOn(col: number, row: number, zoom?: number): void {
    if (!this.camera) return;
    this.camera.col = col;
    this.camera.row = row;
    if (zoom !== undefined) this.camera.zoom = zoom;
  }

  screenToWorld(sx: number, sy: number): { col: number; row: number } | null {
    return this.camera ? screenToWorld(this.camera, sx, sy) : null;
  }

  worldToScreen(col: number, row: number): [number, number] | null {
    if (!this.camera) return null;
    const s = [0, 0];
    worldToScreen(this.camera, col, row, s);
    return [s[0]!, s[1]!];
  }

  setDragRegion(r: { r0: number; c0: number; r1: number; c1: number } | null): void {
    this.dragRegion = r;
  }

  /** Screen position of an agent in the currently displayed frame. */
  agentScreenPosition(id: number): [number, number] | null {
    const f = this.viewFrame;
    if (!f || !this.camera) return null;
    const i = indexOf(f).get(id);
    if (i < 0 || i >= this.renderState.count) return null;
    return this.worldToScreen(this.renderState.col[i]!, this.renderState.row[i]!);
  }
}
