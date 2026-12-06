import { expect, test } from '@playwright/test';
import { startMockServer, type MockServer } from './mockServer';
import { tick } from './helpers';

let server: MockServer;

test.beforeEach(async () => {
  server = await startMockServer();
});

test.afterEach(async () => {
  await server.close();
});

test('websocket source streams, resyncs on a gap and resumes after a dropped connection', async ({ page }) => {
  await page.goto(`/?source=ws&url=${encodeURIComponent(server.url)}`);
  await page.waitForFunction(() => window.__godseed?.ready() === true);
  await expect(page.getByTestId('hud-connection')).toHaveText(/open/);
  await expect(page.getByTestId('data-label')).toContainText('SYNTHETIC');
  const t0 = await tick(page);
  await expect.poll(() => tick(page)).toBeGreaterThan(t0 + 3);

  server.skipNextSeq();
  await expect.poll(() => server.clientMessages.some((m) => (m as { type: string }).type === 'resync')).toBe(true);
  const t1 = await tick(page);
  await expect.poll(() => tick(page)).toBeGreaterThan(t1 + 3);

  server.dropAll();
  await expect(page.getByTestId('hud-connection')).toHaveText(/reconnecting|open/);
  await expect.poll(() => server.connections.length).toBeGreaterThan(1);
  expect(server.connections.at(-1)).toMatch(/last_seq=\d+/);
  await expect(page.getByTestId('hud-connection')).toHaveText(/open/);
  const t2 = await tick(page);
  await expect.poll(() => tick(page)).toBeGreaterThan(t2 + 3);
});
