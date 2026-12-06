import { Texture } from 'pixi.js';

function canvas(size: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('2d canvas unavailable');
  return [c, ctx];
}

/** Agent body: bright core, soft halo. White so particle tint carries lineage colour. */
export function makeGlowTexture(size = 64): Texture {
  const [c, ctx] = canvas(size);
  const h = size / 2;
  const g = ctx.createRadialGradient(h, h, 0, h, h, h);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.22, 'rgba(255,255,255,1)');
  g.addColorStop(0.3, 'rgba(255,255,255,0.55)');
  g.addColorStop(0.55, 'rgba(255,255,255,0.14)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  ctx.beginPath();
  ctx.arc(h, h, size * 0.13, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(10,12,16,0.55)';
  ctx.fill();
  return Texture.from(c);
}

export function makeDotTexture(size = 8): Texture {
  const [c, ctx] = canvas(size);
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, size / 2 - 0.5, 0, Math.PI * 2);
  ctx.fillStyle = '#fff';
  ctx.fill();
  return Texture.from(c);
}

export function makeRingTexture(size = 128, width = 3): Texture {
  const [c, ctx] = canvas(size);
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, size / 2 - width, 0, Math.PI * 2);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = width;
  ctx.stroke();
  return Texture.from(c);
}

export function makeDiamondTexture(size = 16): Texture {
  const [c, ctx] = canvas(size);
  const h = size / 2;
  ctx.beginPath();
  ctx.moveTo(h, 1);
  ctx.lineTo(size - 1, h);
  ctx.lineTo(h, size - 1);
  ctx.lineTo(1, h);
  ctx.closePath();
  ctx.fillStyle = 'rgba(255,255,255,0.9)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(0,0,0,0.6)';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  return Texture.from(c);
}
