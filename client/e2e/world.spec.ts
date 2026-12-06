import { expect, test } from '@playwright/test';
import { openWorld, pageErrors, pause, tick, visibleAgent } from './helpers';

test.describe('world view (synthetic fixture)', () => {
  test('renders terrain and agents, labels the session SYNTHETIC, and ticks', async ({ page }) => {
    await openWorld(page);
    await expect(page.getByTestId('data-label')).toContainText('SYNTHETIC / MOCK SESSION');
    await expect(page.getByTestId('world-canvas')).toBeVisible();
    const t0 = await tick(page);
    await expect.poll(() => tick(page)).toBeGreaterThan(t0 + 3);
    const stats = await page.evaluate(() => window.__godseed!.sampleStats());
    expect(stats!.nonBackground).toBeGreaterThan(0.4);
    expect(stats!.distinct).toBeGreaterThan(40);
    await expect(page.getByTestId('hud-population')).not.toHaveText('0');
    await expect(page.getByTestId('event-feed').locator('.feed-row').first()).toBeVisible();
    expect(pageErrors(page)).toEqual([]);
  });

  test('pause, single-step and speed are wired to the data source', async ({ page }) => {
    await openWorld(page);
    await pause(page);
    const t0 = await tick(page);
    await page.waitForTimeout(600);
    expect(await tick(page)).toBe(t0);
    await page.getByTestId('btn-step').click();
    await expect.poll(() => tick(page)).toBe(t0 + 1);
    await page.keyboard.press('.');
    await expect.poll(() => tick(page)).toBe(t0 + 2);
    await page.getByTestId('speed').selectOption('4');
    await page.getByTestId('btn-pause').click();
    await expect(page.getByTestId('hud-state')).toHaveText('running');
    const t1 = await tick(page);
    await page.waitForTimeout(1000);
    expect((await tick(page)) - t1).toBeGreaterThan(12);
  });

  test('selecting an agent fills the inspector with observable fields only', async ({ page }) => {
    await openWorld(page, '?seed=3&agents=400&map=96');
    await pause(page);
    await page.evaluate(() => window.__godseed!.centerOn(48, 48, 12));
    await page.waitForTimeout(300);
    const a = await visibleAgent(page);
    await page.mouse.click(a.x, a.y);
    const panel = page.getByTestId('inspector-agent');
    await expect(panel).toBeVisible();
    await expect(page.getByTestId('inspector-agent-id')).toHaveText(`#${a.id}`);
    for (const label of ['persistent id', 'age', 'lineage', 'parent', 'children', 'descendants', 'position']) {
      await expect(panel.locator('dt', { hasText: label }).first()).toBeVisible();
    }
    for (const meter of ['energy', 'hydration', 'health']) await expect(panel.getByRole('meter', { name: meter })).toBeVisible();
    await expect(panel.getByText('Inventory')).toBeVisible();
    await expect(panel.getByText('Recent actions')).toBeVisible();
    await expect(panel.getByText('Communication')).toBeVisible();
    await expect(panel.getByText('Interactions')).toBeVisible();
    await expect(panel).not.toContainText(/weight|gradient|logit|policy param/i);
    await page.keyboard.press('Escape');
    await expect(page.getByTestId('inspector-agent')).toHaveCount(0);
  });

  test('shift-drag selects a region', async ({ page }) => {
    await openWorld(page, '?seed=3&agents=400&map=96');
    await pause(page);
    await page.keyboard.down('Shift');
    await page.mouse.move(500, 250);
    await page.mouse.down();
    await page.mouse.move(800, 600, { steps: 6 });
    await page.mouse.up();
    await page.keyboard.up('Shift');
    await expect(page.getByTestId('inspector-region')).toBeVisible();
    await expect(page.getByTestId('region-agents')).toHaveText(/\d+/);
  });

  test('event feed links select the agent', async ({ page }) => {
    await openWorld(page);
    await expect(page.getByTestId('event-feed').locator('.agent-link').first()).toBeVisible();
    await pause(page);
    const link = page.getByTestId('event-feed').locator('.agent-link').first();
    const text = await link.textContent();
    await link.click();
    await expect(page.getByTestId('inspector-agent-id')).toHaveText(text!);
  });
});

test.describe('camera', () => {
  test('relief uses the current world and opens a tile in the inspector', async ({ page }) => {
    await openWorld(page, '?map=64&agents=0&paused=1');
    await page.getByTestId('proj-relief').click();
    await expect(page.getByRole('img', { name: '3D terrain relief' })).toBeVisible();
    await expect(page.getByTestId('hud-lod')).toContainText('relief');
    await expect(page.getByTestId('data-label')).toContainText('SYNTHETIC / MOCK SESSION');

    await page.getByRole('button', { name: 'Contours', exact: true }).click();
    await expect(page.getByRole('button', { name: 'Contours', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await page.getByTestId('overlay-resource').selectOption('0');
    await page.mouse.click(700, 445);
    await expect(page.getByTestId('inspector-region')).toBeVisible();

    await page.getByTestId('proj-iso').click();
    await expect(page.getByTestId('world-canvas')).toBeVisible();
    await expect(page.getByTestId('proj-iso')).toHaveAttribute('aria-pressed', 'true');
    expect(pageErrors(page)).toEqual([]);
  });

  test('wheel zooms at the cursor, drag pans, keyboard and fit work', async ({ page }) => {
    await openWorld(page);
    const cam0 = (await page.evaluate(() => window.__godseed!.camera()))!;
    await page.mouse.move(720, 450);
    await page.mouse.wheel(0, -600);
    await expect.poll(async () => (await page.evaluate(() => window.__godseed!.camera()))!.zoom).toBeGreaterThan(cam0.zoom * 1.5);
    const cam1 = (await page.evaluate(() => window.__godseed!.camera()))!;
    await page.mouse.move(700, 450);
    await page.mouse.down();
    await page.mouse.move(600, 400, { steps: 5 });
    await page.mouse.up();
    const cam2 = (await page.evaluate(() => window.__godseed!.camera()))!;
    expect(cam2.col).toBeGreaterThan(cam1.col);
    expect(cam2.row).toBeGreaterThan(cam1.row);
    await page.keyboard.press('-');
    expect((await page.evaluate(() => window.__godseed!.camera()))!.zoom).toBeLessThan(cam2.zoom);
    await page.keyboard.press('0');
    const fitted = (await page.evaluate(() => window.__godseed!.camera()))!;
    expect(fitted.zoom).toBeCloseTo(cam0.zoom, 3);
  });

  test('follow keeps the selected agent near the viewport centre', async ({ page }) => {
    await openWorld(page, '?seed=4&agents=300&map=96');
    await page.evaluate(() => window.__godseed!.centerOn(48, 48, 10));
    await pause(page);
    await page.waitForTimeout(200);
    const a = await visibleAgent(page);
    await page.mouse.click(a.x, a.y);
    await page.getByTestId('btn-follow').click();
    await page.getByTestId('btn-pause').click();
    await page.waitForTimeout(2500);
    const pos = await page.evaluate((id) => window.__godseed!.agentScreenPosition(id), a.id);
    const box = (await page.getByTestId('world-canvas').boundingBox())!;
    expect(pos).not.toBeNull();
    expect(Math.abs(pos![0] - (box.x + box.width / 2))).toBeLessThan(40);
    expect(Math.abs(pos![1] - (box.y + box.height / 2))).toBeLessThan(40);
  });

  test('isometric projection toggles and still renders', async ({ page }) => {
    await openWorld(page);
    await page.getByTestId('proj-iso').click();
    await expect.poll(async () => (await page.evaluate(() => window.__godseed!.camera()))!.projection).toBe('iso');
    await page.keyboard.press('0');
    await page.waitForTimeout(300);
    const stats = await page.evaluate(() => window.__godseed!.sampleStats());
    expect(stats!.nonBackground).toBeGreaterThan(0.25);
    await page.keyboard.press('i');
    await expect.poll(async () => (await page.evaluate(() => window.__godseed!.camera()))!.projection).toBe('topdown');
  });
});

test.describe('overlays and LOD', () => {
  test('overlay toggles update layers; LOD can be forced', async ({ page }) => {
    await openWorld(page);
    for (const key of ['vegetation', 'trails', 'effects', 'objects', 'grid', 'lineageFocus'] as const) {
      const box = page.getByTestId(`overlay-${key}`);
      const before = await box.isChecked();
      await box.click();
      await expect(box).toBeChecked({ checked: !before });
      expect(await page.evaluate((k) => window.__godseed!.ui().overlays[k], key)).toBe(!before);
    }
    await page.getByTestId('overlay-resource').selectOption({ label: 'plant biomass' });
    expect(await page.evaluate(() => window.__godseed!.ui().overlays.resource)).toBe(0);
    await page.getByTestId('lod-mode').selectOption('density');
    await expect.poll(() => page.evaluate(() => window.__godseed!.lod())).toBe('density');
    await page.getByTestId('lod-mode').selectOption('detail');
    await expect.poll(() => page.evaluate(() => window.__godseed!.lod())).toBe('detail');
    await page.getByTestId('lod-mode').selectOption('auto');
    await page.evaluate(() => window.__godseed!.centerOn(64, 64, 20));
    await expect.poll(() => page.evaluate(() => window.__godseed!.lod())).toBe('detail');
  });

  test('timeline scrubber enters review mode and LIVE returns', async ({ page }) => {
    await openWorld(page);
    await expect.poll(() => tick(page)).toBeGreaterThan(10);
    const slider = page.getByTestId('scrubber');
    await slider.focus();
    for (let i = 0; i < 5; i++) await page.keyboard.press('ArrowLeft');
    await expect(page.getByTestId('hud-state')).toHaveText('review');
    await page.getByTestId('btn-live').click();
    await expect(page.getByTestId('hud-state')).toHaveText('running');
  });
});

test.describe('navigation', () => {
  test('stub screens say "No data yet" and never show fake stats', async ({ page }) => {
    await openWorld(page);
    for (const id of ['dashboard', 'genealogy', 'communication', 'technology', 'timeline', 'lab']) {
      await page.getByTestId(`nav-${id}`).click();
      await expect(page.getByTestId(`screen-${id}`)).toBeVisible();
      await expect(page.getByTestId('no-data')).toHaveText(/No data yet/i);
      await expect(page.getByTestId(`screen-${id}`)).not.toContainText(/\d+(\.\d+)?\s*%/);
    }
    await page.getByTestId('nav-world').click();
    await expect(page.getByTestId('screen-world')).toBeVisible();
  });
});
