/**
 * Screenshot of a live world driven by a FROZEN TRAINED POLICY checkpoint (SYNTHETIC mock_jax).
 *
 *   node scripts/trained_policy_shot.mjs <out.png> [appBase] [worldId]
 *
 * Needs the Python server (uvicorn server.app:app) with a `checkpoint:<name>` world already
 * created and running, and the client dev server (pnpm dev, which proxies /worlds to :8000).
 * The shot proves the provenance strip names the trained policy rather than a baseline.
 */
import { chromium } from '@playwright/test';

const out = process.argv[2] ?? 'trained_policy.png';
const app = process.argv[3] ?? 'http://127.0.0.1:5173';
const world = process.argv[4] ?? '1';

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));

await page.goto(`${app}/?world=${world}`, { waitUntil: 'domcontentloaded' });
await page.waitForSelector('[data-testid=data-label-policy]', { timeout: 30_000 });
await page.waitForFunction(() => (window.__godseed?.tick() ?? -1) > 2, null, { timeout: 60_000 });
const kind = await page.textContent('[data-testid=data-label-policy]');
await page.waitForTimeout(1500);
await page.screenshot({ path: out, fullPage: false });
console.log('provenance policy kind:', kind);
console.log('page errors:', errors.slice(0, 5));
await browser.close();
