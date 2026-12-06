#!/usr/bin/env node
/**
 * GODSEED client rendering benchmark.
 *
 * Measures frame-interval distribution (p50/p95/p99), mean FPS, JS heap, achieved tick rate,
 * LOD and visible agents for the SYNTHETIC fixture at several populations and map sizes, in
 * headless Chromium. On CPU-only machines Chromium renders WebGL with SwiftShader (software):
 * numbers characterise this machine + software rendering, NOT representative GPU hardware.
 * The synthetic fixture runs in a Web Worker in the same browser and competes for CPU.
 *
 * Usage (from repo root):
 *   pnpm --dir client exec vite build
 *   node benchmarks/client/run_render_bench.mjs [--quick] [--seconds 6] [--maps 64,128] [--pops 100,50000]
 *       [--lod auto|detail|dots|density] [--seed 1] [--out benchmarks/client/results/x.json]
 */
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const clientDir = path.resolve(here, '../../client');
const require = createRequire(path.join(clientDir, 'package.json'));
const { chromium } = require('@playwright/test');

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : fallback;
};
const quick = args.includes('--quick');
const seconds = Number(flag('--seconds', quick ? '3' : '6'));
const warmup = Number(flag('--warmup', '2'));
const port = Number(flag('--port', '4174'));
const seed = Number(flag('--seed', '1'));
const out = flag('--out', path.join(here, 'results', `render_${new Date().toISOString().slice(0, 10)}.json`));
const list = (name, fallback) => (flag(name) ? flag(name).split(',').map(Number) : fallback);
const lod = flag('--lod', 'auto');
const populations = list('--pops', quick ? [100, 10000] : [100, 1000, 10000, 50000]);
const maps = list('--maps', quick ? [128] : [64, 128, 256]);
const custom = args.includes('--pops') || args.includes('--maps');

const scenarios = [];
for (const map of maps) for (const agents of populations) scenarios.push({ map, agents, camera: 'fit' });
if (!quick && !custom) {
  scenarios.push({ map: 256, agents: 1000, camera: 'detail' });
  scenarios.push({ map: 256, agents: 10000, camera: 'detail' });
  scenarios.push({ map: 256, agents: 50000, camera: 'detail' });
}

function quantile(sorted, q) {
  if (sorted.length === 0) return null;
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
}

async function waitForServer(url, ms = 30000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`preview server did not start at ${url}`);
}

const viteBin = path.join(clientDir, 'node_modules', 'vite', 'bin', 'vite.js');
const preview = spawn(process.execPath, [viteBin, 'preview', '--port', String(port), '--strictPort', '--host', '127.0.0.1'], { cwd: clientDir, stdio: 'ignore' });
const base = `http://127.0.0.1:${port}`;
try {
  await waitForServer(base);
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--enable-precise-memory-info', '--ignore-gpu-blocklist'] });
  const version = browser.version();
  const results = [];
  let glRenderer = 'unknown';
  for (const sc of scenarios) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
    const t0 = Date.now();
    await page.goto(`${base}/?source=synthetic&agents=${sc.agents}&map=${sc.map}&seed=${seed}&lod=${lod}`);
    await page.waitForFunction(() => window.__godseed?.ready() === true, null, { timeout: 120000 });
    const loadMs = Date.now() - t0;
    const renderer = await page.evaluate(() => {
      const c = document.querySelector('canvas');
      const gl = c?.getContext('webgl2') ?? c?.getContext('webgl');
      const ext = gl?.getExtension('WEBGL_debug_renderer_info');
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown';
    });
    glRenderer = renderer;
    if (sc.camera === 'detail') await page.evaluate((m) => window.__godseed.centerOn(m / 2, m / 2, 16), sc.map);
    await page.waitForTimeout(warmup * 1000);
    const tickStart = await page.evaluate(() => window.__godseed.tick());
    await page.evaluate(() => window.__godseed.resetFrameTimes());
    const wall0 = Date.now();
    await page.waitForTimeout(seconds * 1000);
    const wall = (Date.now() - wall0) / 1000;
    const m = await page.evaluate(() => ({
      frames: window.__godseed.frameTimes(),
      work: window.__godseed.workTimes(),
      tick: window.__godseed.tick(),
      population: window.__godseed.population(),
      lod: window.__godseed.lod(),
      visible: window.__godseed.visible(),
      heap: window.__godseed.heapBytes(),
    }));
    const frames = m.frames.slice(1).sort((a, b) => a - b);
    const total = m.frames.slice(1).reduce((a, b) => a + b, 0);
    const row = {
      ...sc,
      lod_mode: lod,
      population: m.population,
      lod: m.lod,
      visible: m.visible,
      frames: frames.length,
      fps_mean: total > 0 ? +(frames.length / (total / 1000)).toFixed(1) : null,
      frame_ms_p50: +quantile(frames, 0.5)?.toFixed(2),
      frame_ms_p95: +quantile(frames, 0.95)?.toFixed(2),
      frame_ms_p99: +quantile(frames, 0.99)?.toFixed(2),
      work_ms_p50: +quantile([...m.work].sort((a, b) => a - b), 0.5)?.toFixed(2),
      work_ms_p95: +quantile([...m.work].sort((a, b) => a - b), 0.95)?.toFixed(2),
      ticks_per_s: +((m.tick - tickStart) / wall).toFixed(2),
      heap_mb: m.heap ? +(m.heap / 1048576).toFixed(1) : null,
      load_ms: loadMs,
    };
    results.push(row);
    console.log(JSON.stringify(row));
    await page.close();
  }
  await browser.close();
  const meta = {
    data_label: 'SYNTHETIC',
    note: 'Headless Chromium with SwiftShader software WebGL on a CPU-only cloud VM. Not representative-hardware numbers. Synthetic fixture runs in a Web Worker in the same browser.',
    command: `node benchmarks/client/run_render_bench.mjs ${args.join(' ')}`.trim(),
    seed,
    seconds,
    warmup_s: warmup,
    viewport: '1440x900 @1x',
    base_tick_rate_hz: 8,
    chromium: version,
    webgl_renderer: glRenderer,
    cpus: os.cpus().length,
    cpu_model: os.cpus()[0]?.model,
    mem_gb: +(os.totalmem() / 2 ** 30).toFixed(1),
    date: new Date().toISOString(),
  };
  mkdirSync(path.dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify({ meta, results }, null, 2));
  console.log(`\nwrote ${out}`);
  console.log('\n| map | target | population | camera | lod | visible | fps | frame p50 ms | p95 ms | p99 ms | main-thread work p50 / p95 ms | ticks/s | heap MB |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of results) {
    console.log(`| ${r.map} | ${r.agents} | ${r.population} | ${r.camera} | ${r.lod} | ${r.visible} | ${r.fps_mean} | ${r.frame_ms_p50} | ${r.frame_ms_p95} | ${r.frame_ms_p99} | ${r.work_ms_p50} / ${r.work_ms_p95} | ${r.ticks_per_s} | ${r.heap_mb} |`);
  }
} finally {
  preview.kill();
}
