#!/usr/bin/env node
/**
 * AND-32 proof capture: drives the built client against a live mock_jax server and writes
 * screenshots + measurements. Run after `benchmarks/client/setup_and32_world.py`.
 *
 *   cd client && pnpm exec vite build && pnpm exec vite preview --port 4173 --strictPort &
 *   node benchmarks/client/capture_and32.mjs --out /tmp/and32_ui.json --renders <dir>
 *
 * The browser is Chromium with SwiftShader (software WebGL) on a CPU-only machine, so the frame
 * times below are not representative hardware. Data is SYNTHETIC (mock_jax).
 */
import { chromium } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const arg = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
};
const out = arg('out', '/tmp/and32_ui.json');
const renders = arg('renders', '/tmp/and32-renders');
const appUrl = arg('app', 'http://127.0.0.1:4173');
const apiUrl = arg('api', 'http://127.0.0.1:8000');
const worldId = Number(arg('world', '1'));
mkdirSync(renders, { recursive: true });

const shot = async (page, name) => {
  const file = path.join(renders, name);
  await page.screenshot({ path: file, fullPage: false });
  return file;
};

const pct = (arr, q) => {
  if (arr.length === 0) return null;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
};

const setRunning = async (page, api, running) => {
  const state = await page.evaluate(async (u) => (await (await fetch(`${u}/worlds/1`)).json()).state, api);
  if (running && state !== 'running') await page.evaluate(async (u) => fetch(`${u}/worlds/1/start`, { method: 'POST' }), api);
  if (!running && state === 'running') await page.evaluate(async (u) => fetch(`${u}/worlds/1/pause`, { method: 'POST' }), api);
};

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));

const measurements = { world_id: worldId, data_label: 'SYNTHETIC (mock_jax), not a simulation result', frames: {}, latency_ms: {}, screenshots: [] };

await page.goto(`${appUrl}/?world=${worldId}&api=${encodeURIComponent(apiUrl)}`);
await page.waitForFunction(() => window.__godseed?.ready() === true, null, { timeout: 60_000 });
await page.waitForTimeout(1500);
await setRunning(page, apiUrl, false);
await page.waitForTimeout(500);

// Frame times with the interventions panel closed.
await page.evaluate(() => window.__godseed.resetFrameTimes());
await page.waitForTimeout(2500);
const closed = await page.evaluate(() => window.__godseed.frameTimes());
measurements.frames.panel_closed = { p50: pct(closed, 0.5), p95: pct(closed, 0.95), samples: closed.length };
measurements.screenshots.push(await shot(page, '01-world-view.png'));

// Interventions panel: only advertised specs, applied and pending lists.
await page.getByTestId('btn-intervene').click();
await page.getByTestId('intervention-panel').waitFor({ state: 'visible' });
await page.waitForTimeout(1200);
measurements.screenshots.push(await shot(page, '02-interventions-panel.png'));

await page.evaluate(() => window.__godseed.resetFrameTimes());
await page.waitForTimeout(2500);
const openFrames = await page.evaluate(() => window.__godseed.frameTimes());
measurements.frames.panel_open = { p50: pct(openFrames, 0.5), p95: pct(openFrames, 0.95), samples: openFrames.length };

// Schedule a regional resource intervention through the form and measure the round trip.
const t0 = Date.now();
await page.getByTestId('spec-add_resource').check();
await page.getByTestId('param-amount').fill('2');
await page.getByTestId('region-r0').fill('2');
await page.getByTestId('region-c0').fill('2');
await page.getByTestId('region-r1').fill('14');
await page.getByTestId('region-c1').fill('14');
await page.selectOption('[data-testid=schedule-mode]', 'at');
const nowTick = await page.evaluate(() => window.__godseed.tick());
await page.getByTestId('scheduled-tick').fill(String(nowTick + 40));
await page.getByTestId('schedule-intervention').click();
await page.getByTestId('pending-interventions').locator('text=add_resource').first().waitFor({ timeout: 15_000 });
measurements.latency_ms.ui_schedule_intervention_form_and_post_ms = Date.now() - t0;
measurements.screenshots.push(await shot(page, '03-intervention-pending.png'));

// Resume the world so the pending intervention reaches its tick boundary and applies.
await setRunning(page, apiUrl, true);
await page.waitForFunction(
  () => !document.querySelector('[data-testid=pending-interventions]')?.textContent?.includes('add_resource'),
  null,
  { timeout: 60_000 },
);
await page.waitForTimeout(800);
measurements.screenshots.push(await shot(page, '04-intervention-applied.png'));
// Freeze the root timeline so the branch and replay screenshots show the same era.
await setRunning(page, apiUrl, false);
await page.waitForTimeout(800);

// Branching: pick the two forks and compare.
await page.getByTestId('close-interventions').click();
await page.getByTestId('nav-branches').click();
await page.getByTestId('branch-list').waitFor({ state: 'visible', timeout: 20_000 });
await page.waitForTimeout(1000);
measurements.screenshots.push(await shot(page, '05-branch-tree.png'));
const branches = await page.evaluate(async (api) => {
  const r = await fetch(`${api}/branches`);
  const text = await r.text();
  return (JSON.parse(text)).map((b) => ({
    branch_id: b.branch_id,
    name: b.name,
    parent_branch_id: b.parent_branch_id,
    policy_mode: b.policy_mode,
    interventions: b.interventions.length,
  }));
}, apiUrl);

measurements.branches = branches;
const forks = branches.filter((b) => b.parent_branch_id);
if (forks[1]) await page.selectOption('[data-testid=cmp-b]', forks[1].branch_id);
const tc0 = Date.now();
await page.getByTestId('compare').click();
await page.getByTestId('compare-table').waitFor({ state: 'visible', timeout: 60_000 });
measurements.latency_ms.ui_branch_compare_ms = Date.now() - tc0;
await page.waitForTimeout(800);
measurements.screenshots.push(await shot(page, '06-branch-compare.png'));

// Replay: two branches side by side at the same tick.
await page.getByTestId('nav-replay').click();
await page.getByTestId('replay-a-snapshot').waitFor({ state: 'visible', timeout: 30_000 });
await page.getByTestId('replay-a-snapshot-tick').waitFor({ state: 'visible', timeout: 30_000 });
for (let attempt = 0; attempt < 4; attempt++) {
  if (forks[1]) await page.selectOption('[data-testid=replay-branch-b]', forks[1].branch_id);
  try {
    await page.getByTestId('replay-b-snapshot-tick').waitFor({ state: 'visible', timeout: 8_000 });
    break;
  } catch (e) {
    if (attempt === 3) throw e;
  }
}
const scrub = await page.getByTestId('replay-a-scrubber');
await scrub.evaluate((el) => {
  const input = el;
  const max = Number(input.max);
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  setter?.call(input, String(Math.round(max * 0.6)));
  input.dispatchEvent(new Event('input', { bubbles: true }));
});
await page.waitForTimeout(800);
measurements.screenshots.push(await shot(page, '07-replay-same-tick.png'));

await page.selectOption('[data-testid=replay-mode]', 'independent');
const scrubB = page.getByTestId('replay-b-scrubber');
await scrubB.evaluate((el) => {
  const input = el;
  const max = Number(input.max);
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  setter?.call(input, String(Math.round(max * 0.25)));
  input.dispatchEvent(new Event('input', { bubbles: true }));
});
await page.waitForTimeout(800);
measurements.screenshots.push(await shot(page, '08-replay-independent-ticks.png'));

// Browser-side endpoint timings for the reads each screen performs.
measurements.latency_ms.browser = await page.evaluate(async (api) => {
  const time = async (fn) => {
    const t = performance.now();
    await fn();
    return performance.now() - t;
  };
  const once = async (p, init) => {
    const r = await fetch(`${api}${p}`, init);
    await r.text();
  };
  const med = async (fn) => {
    const samples = [];
    for (let i = 0; i < 3; i++) samples.push(await time(fn));
    return Number([...samples].sort((a, b) => a - b)[1].toFixed(1));
  };
  return {
    capabilities: await med(() => once('/worlds/1/capabilities')),
    interventions: await med(() => once('/worlds/1/interventions')),
    branches: await med(() => once('/branches')),
    checkpoints: await med(() => once('/worlds/1/checkpoints')),
    snapshot_history: await med(() => once('/worlds/1/history/snapshots?limit=300')),
    events: await med(() => once('/worlds/1/events?limit=10000')),
    analytics: await med(() => once('/worlds/1/analytics')),
  };
}, apiUrl);

measurements.page_errors = errors;
writeFileSync(out, JSON.stringify(measurements, null, 2));
console.log(JSON.stringify(measurements, null, 2));
await browser.close();
