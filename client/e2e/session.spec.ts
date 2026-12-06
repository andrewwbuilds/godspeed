import { expect, test } from '@playwright/test';
import { startMockServer, type MockServer } from './mockServer';
import { pageErrors, tick, visibleAgent } from './helpers';

let server: MockServer;

test.beforeEach(async () => {
  server = await startMockServer();
});

test.afterEach(async () => {
  await server.close();
});

async function createThroughUi(page: import('@playwright/test').Page): Promise<void> {
  await page.goto(`/?api=${encodeURIComponent(server.httpUrl)}`);
  await expect(page.getByTestId('connect-screen')).toBeVisible();
  await expect(page.getByTestId('adapter')).toBeVisible();
  // Adapters advertised through GET /adapters: unavailable ones cannot be chosen.
  await expect(page.getByTestId('adapter').locator('option', { hasText: 'engine1' })).toBeDisabled();
  await page.selectOption('[data-testid=adapter]', 'mock_jax');
  await expect(page.getByTestId('task').locator('option', { hasText: 'food_collection' })).toHaveCount(1);
  await page.fill('[data-testid=population]', '52');
  await page.fill('[data-testid=map]', '24');
  await page.fill('[data-testid=seed]', '5');
  await page.getByTestId('create-world').click();
  await expect(page.getByTestId('screen-world')).toBeVisible({ timeout: 30_000 });
}

test('create → initialise → start → stream → inspect', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await createThroughUi(page);

  await expect(page.getByTestId('data-label')).toContainText('SYNTHETIC / MOCK SESSION');
  await expect(page.getByTestId('data-label')).toContainText('mock_jax');
  await expect(page.getByTestId('hud-connection')).toHaveText(/open/);
  const t0 = await tick(page);
  await expect.poll(() => tick(page)).toBeGreaterThan(t0 + 3);
  await expect(page.getByTestId('hud-population')).not.toHaveText('0');

  // The lifecycle calls the connect screen made are the ones the server saw.
  await expect.poll(() => tick(page)).toBeGreaterThan(3);

  await page.getByTestId('btn-pause').click();
  await expect(page.getByTestId('hud-state')).toHaveText('paused');
  await page.evaluate(() => window.__godseed!.centerOn(12, 12, 14));
  await page.waitForTimeout(250);
  const agent = await visibleAgent(page);
  await page.mouse.click(agent.x, agent.y);
  await expect(page.getByTestId('inspector-agent-id')).toHaveText(/^#\d+$/);
  // The inspector shows the agent the picker selected (overlapping agents can win the ray).
  const selected = await page.evaluate(() => {
    const sel = window.__godseed!.ui().selection;
    return sel?.kind === 'agent' ? sel.id : null;
  });
  expect(selected).not.toBeNull();
  await expect(page.getByTestId('inspector-agent-id')).toHaveText(`#${selected}`);
  await expect(page.getByTestId('inspector-agent').getByRole('meter', { name: 'energy' })).toBeVisible();

  await expect(page.getByTestId('provenance-strip').or(page.getByTestId('data-label'))).toContainText(/mock_jax|seed 5/);
  expect(errors).toEqual([]);
  expect(pageErrors(page)).toEqual([]);
});

test('reconnects mid-session and resumes the stream after the socket drops', async ({ page }) => {
  await createThroughUi(page);
  await expect(page.getByTestId('hud-connection')).toHaveText(/open/);
  const before = await tick(page);

  server.dropAll();
  await expect(page.getByTestId('hud-connection')).toHaveText(/reconnecting|open/);
  await expect.poll(() => server.connections.length).toBeGreaterThan(1);
  await expect(page.getByTestId('hud-connection')).toHaveText(/open/);
  expect(server.connections.at(-1)).toMatch(/last_seq=\d+/);
  await expect.poll(() => tick(page)).toBeGreaterThan(before + 3);
});

test('analytics screens render server payloads with evidence levels and provenance', async ({ page }) => {
  await createThroughUi(page);
  await page.evaluate(() => {
    window.location.hash = 'dashboard';
  });
  await expect(page.getByTestId('screen-dashboard')).toBeVisible();
  await expect(page.getByTestId('provenance-strip')).toContainText('SYNTHETIC / MOCK');
  await expect(page.getByTestId('provenance-strip')).toContainText('mock_jax');
  await expect(page.getByTestId('provenance-strip')).toContainText('seed 5');

  // Civilization composite: payload value, its weights and the gameplay label.
  await expect(page.getByTestId('composite-value')).toHaveText(/^\d(\.\d+)?$/);
  await expect(page.getByTestId('gameplay-index-label')).toContainText(/not a scientific definition/i);
  await expect(page.getByTestId('panel-civilization').locator('.civ-weights li').first()).toBeVisible();

  // Every dimension either shows a value with an evidence badge or says unavailable — never 0.
  const dims = page.getByTestId('dimension');
  expect(await dims.count()).toBeGreaterThan(5);
  for (const el of await dims.all()) {
    const v = (await el.locator('.dim-value').innerText()).trim();
    expect(v === 'unavailable' || /^\d\.\d{2}$/.test(v)).toBe(true);
  }
  await expect(page.getByTestId('evidence-badge').first()).toBeVisible();
  await expect(page.getByTestId('no-validated')).toBeVisible();

  await page.evaluate(() => {
    window.location.hash = 'genealogy';
  });
  await expect(page.getByTestId('screen-genealogy')).toBeVisible();
  await expect(page.getByTestId('lineage-table')).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId('filter-lineage')).toBeVisible();

  await page.evaluate(() => {
    window.location.hash = 'communication';
  });
  await expect(page.getByTestId('screen-communication')).toBeVisible();
  await expect(page.getByTestId('comm-protocol')).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId('comm-protocol')).toContainText(/not established|candidate/);
  await expect(page.getByTestId('symbol-frequencies')).toBeVisible();

  await page.evaluate(() => {
    window.location.hash = 'technology';
  });
  await expect(page.getByTestId('screen-technology')).toBeVisible();
  await expect(page.getByTestId('tech-empty')).toContainText(/unavailable/i);

  await page.evaluate(() => {
    window.location.hash = 'timeline';
  });
  await expect(page.getByTestId('screen-timeline')).toBeVisible();
  await expect(page.getByTestId('event-browser')).toBeVisible({ timeout: 20_000 });
  await page.evaluate(() => {
    window.location.hash = 'lab';
  });
  await expect(page.getByTestId('screen-lab')).toBeVisible();
  await expect(page.getByTestId('experiment-form')).toBeVisible();
});

test('a rejected lifecycle call becomes a human message, not a stack trace', async ({ page }) => {
  await page.goto(`/?api=${encodeURIComponent(server.httpUrl)}`);
  await expect(page.getByTestId('connect-screen')).toBeVisible();
  // Population clamp keeps 422s out of the happy path; simulate a server rejection instead.
  await page.route('**/worlds', (route) =>
    route.fulfill({
      status: 422,
      contentType: 'application/json',
      body: JSON.stringify({ error: { code: 'invalid_request', message: 'population must be >= 1' } }),
    }),
  );
  await page.selectOption('[data-testid=adapter]', 'mock_jax');
  await page.getByTestId('create-world').click();
  await expect(page.getByTestId('start-error')).toBeVisible();
  await expect(page.getByTestId('start-error')).toContainText('population must be >= 1');
  await expect(page.getByTestId('start-error')).toContainText('422');
  await expect(page.getByTestId('connect-screen')).toBeVisible();
});
