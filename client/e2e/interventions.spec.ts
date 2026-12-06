import { expect, test } from '@playwright/test';
import { startMockServer, type MockServer } from './mockServer';
import { connectMockWorld, pageErrors, tick } from './helpers';

let server: MockServer;

test.beforeEach(async () => {
  server = await startMockServer();
});

test.afterEach(async () => {
  await server.close();
});

test('the panel lists only the interventions the server advertises', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await page.getByTestId('btn-pause').click();
  await page.getByTestId('btn-intervene').click();
  const panel = page.getByTestId('intervention-panel');
  await expect(panel).toBeVisible();
  const specs = page.getByTestId('intervention-specs').locator('input[type=radio]');
  await expect(specs).toHaveCount(3);
  await expect(page.getByTestId('spec-add_resource')).toBeVisible();
  await expect(page.getByTestId('spec-remove_resource')).toBeVisible();
  await expect(page.getByTestId('spec-set_terrain')).toBeVisible();
  // Nothing the adapter does not implement is offered.
  await expect(page.getByTestId('spec-set_temperature')).toHaveCount(0);
  await expect(panel).toContainText('mock_jax · MOCK');
  expect(pageErrors(page)).toEqual([]);
});

test('a scheduled intervention reaches the server, applies at a tick boundary and shows in the world view', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await expect.poll(() => tick(page)).toBeGreaterThan(2);
  await page.getByTestId('btn-pause').click();
  await expect(page.getByTestId('hud-state')).toHaveText('paused');

  const before = await page.evaluate(() => window.__godseed!.resourceMean());
  expect(before).not.toBeNull();

  await page.getByTestId('btn-intervene').click();
  await page.getByTestId('spec-add_resource').check();
  await page.getByTestId('param-amount').fill('2');
  await page.getByTestId('region-whole-world').check();
  await page.getByTestId('schedule-intervention').click();

  // Pending on the panel and on the world-screen timeline before the next boundary.
  await expect(page.getByTestId('pending-interventions')).toContainText('add_resource');
  await expect(page.getByTestId('pending-interventions')).toContainText('amount=2');
  await expect(page.getByTestId('timeline-marks').locator('.timeline-mark.pending')).toHaveCount(1);

  // The request body is exactly what the form built; the mock server validates it like the real one.
  expect(server.interventionRequests).toHaveLength(1);
  expect(server.interventionRequests[0]).toEqual({
    intervention_type: 'add_resource',
    region: null,
    parameters: { amount: 2 },
    scheduled_tick: null,
  });

  await page.getByTestId('btn-pause').click();
  await expect(page.getByTestId('applied-interventions')).toContainText('add_resource', { timeout: 15_000 });
  await expect(page.getByTestId('pending-interventions')).not.toContainText('add_resource');
  await expect(page.getByTestId('applied-interventions')).toContainText('applied t');

  // The environmental change reaches the rendered world through the stream's resource delta.
  await expect
    .poll(async () => page.evaluate(() => window.__godseed!.resourceMean()), { timeout: 15_000 })
    .toBeGreaterThan(before! + 0.02);
  await expect(page.getByTestId('intervention-marks')).toBeVisible();

  // No page errors from the new panel.
  expect(pageErrors(page)).toEqual([]);
});

test('the backend rejects an unadvertised intervention even if a client asks for it', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  const res = (await page.evaluate(async (url) => {
    const r = await fetch(`${url}/worlds/1/interventions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ intervention_type: 'set_temperature', parameters: { kelvin: 300 } }),
    });
    return { status: r.status, body: await r.json() };
  }, server.httpUrl)) as { status: number; body: { error?: { code?: string } } };
  expect(res.status).toBe(422);
  expect(res.body.error?.code).toBe('unsupported_intervention');
});

test('a scheduled future tick is honoured and past ticks are refused by the server', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await page.getByTestId('btn-pause').click();
  await page.getByTestId('btn-intervene').click();
  await page.getByTestId('spec-remove_resource').check();
  await page.getByTestId('param-fraction').fill('0.5');
  await page.getByTestId('region-whole-world').check();
  await page.selectOption('[data-testid=schedule-mode]', 'at');
  const current = await tick(page);
  const target = current + 30;
  await page.getByTestId('scheduled-tick').fill(String(target));
  await page.getByTestId('schedule-intervention').click();
  await expect(page.getByTestId('pending-interventions')).toContainText(`t${target}`);

  const past = await page.evaluate(async ([url, t]) => {
    const r = await fetch(`${url}/worlds/1/interventions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ intervention_type: 'remove_resource', parameters: { fraction: 0.1 }, scheduled_tick: Math.max(0, t - 5) }),
    });
    return { status: r.status, body: await r.json() };
  }, [server.httpUrl, current] as [string, number]);
  expect(past.status).toBe(422);
  expect((past.body as { error?: { code?: string } }).error?.code).toBe('scheduled_tick_in_past');
});
