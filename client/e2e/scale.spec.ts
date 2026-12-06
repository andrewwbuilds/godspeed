import { expect, test } from '@playwright/test';
import { openWorld } from './helpers';

test('10k agents on a 256 map render with graceful LOD', async ({ page }) => {
  test.setTimeout(120_000);
  await openWorld(page, '?agents=10000&map=256&seed=11');
  await expect.poll(() => page.evaluate(() => window.__godseed!.population()), { timeout: 30_000 }).toBeGreaterThan(8000);
  const lod = await page.evaluate(() => window.__godseed!.lod());
  expect(['dots', 'density']).toContain(lod);
  await page.waitForTimeout(2000);
  const samples = await page.evaluate(() => window.__godseed!.frameTimes());
  expect(samples.length).toBeGreaterThan(5);
  const stats = await page.evaluate(() => window.__godseed!.sampleStats());
  expect(stats!.nonBackground).toBeGreaterThan(0.4);
  await page.evaluate(() => window.__godseed!.centerOn(128, 128, 24));
  await expect.poll(() => page.evaluate(() => window.__godseed!.lod())).toBe('detail');
  await page.evaluate(() => window.__godseed!.centerOn(128, 128, 1));
  await expect.poll(() => page.evaluate(() => window.__godseed!.lod())).not.toBe('detail');
});
