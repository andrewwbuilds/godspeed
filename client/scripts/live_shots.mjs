/**
 * Screenshots of every screen against a live server (SYNTHETIC/MOCK data).
 *
 *   node scripts/live_shots.mjs <out-dir> [appBase] [mockjaxWorld] [fixtureWorld]
 *
 * The client must be served with the API proxy (pnpm dev) or the worlds addressed through
 * ?api=. Worlds must already exist on the server; see reports/<thread>.md for the commands.
 */
import { mkdirSync } from 'node:fs';
import { chromium } from '@playwright/test';

const out = process.argv[2] ?? 'renders';
const app = process.argv[3] ?? 'http://127.0.0.1:5173';
const mockjax = process.argv[4] ?? '5';
const fixture = process.argv[5] ?? '4';
mkdirSync(out, { recursive: true });

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));

async function goto(url) {
  await page.goto(url, { waitUntil: 'domcontentloaded' });
}

async function analytics(name, world, screen, extraWait = 0) {
  await goto(`${app}/?world=${world}#${screen}`);
  const slug = screen === 'dashboard' ? 'civilization' : screen === 'lab' ? 'research-laboratory' : screen;
  await page.waitForSelector(`[data-testid=analytics-${slug}]`, { timeout: 30_000 });
  // wait until no domain is still loading
  await page.waitForFunction(() => !document.querySelector('.data-loading'), null, { timeout: 120_000 });
  if (extraWait) await page.waitForTimeout(extraWait);
  await page.screenshot({ path: `${out}/${name}.png`, fullPage: true });
  console.log(name, (await page.evaluate(() => document.querySelector('.analytics-screen')?.scrollHeight)) ?? 0, 'px');
}

await goto(`${app}/`);
await page.waitForSelector('[data-testid=connect-screen]', { timeout: 20_000 });
await page.waitForSelector('[data-testid=adapter]', { timeout: 20_000 });
await page.screenshot({ path: `${out}/01_connect.png`, fullPage: true });
await page.selectOption('[data-testid=adapter]', 'mock_jax');
await page.fill('[data-testid=population]', '512');
await page.fill('[data-testid=map]', '64');
await page.fill('[data-testid=seed]', '7');
await page.screenshot({ path: `${out}/02_connect_filled.png`, fullPage: true });

await goto(`${app}/?world=${mockjax}`);
await page.waitForFunction(() => (window.__godseed?.tick() ?? -1) > 2, null, { timeout: 60_000 });
await page.waitForTimeout(1200);
await page.screenshot({ path: `${out}/03_world_mock_jax.png` });

await analytics('04_dashboard_mock_jax', mockjax, 'dashboard');
await analytics('05_genealogy_mock_jax', mockjax, 'genealogy', 800);
await analytics('06_communication_fixture', fixture, 'communication', 500);
await analytics('07_technology_fixture', fixture, 'technology', 500);
await analytics('08_timeline_mock_jax', mockjax, 'timeline', 800);
await analytics('09_lab_mock_jax', mockjax, 'lab', 500);

console.log('page errors:', errors.slice(0, 5));
await browser.close();
