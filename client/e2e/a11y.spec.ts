import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { openWorld } from './helpers';

test.describe('accessibility and layout', () => {
  test('world view has no serious or critical axe violations', async ({ page }) => {
    await openWorld(page);
    const res = await new AxeBuilder({ page }).analyze();
    const bad = res.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(bad.map((v) => `${v.id}: ${v.nodes.length}`)).toEqual([]);
  });

  test('stub screen has no serious or critical axe violations', async ({ page }) => {
    await openWorld(page);
    await page.getByTestId('nav-genealogy').click();
    const res = await new AxeBuilder({ page }).analyze();
    const bad = res.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(bad.map((v) => `${v.id}: ${v.nodes.length}`)).toEqual([]);
  });

  test('controls are keyboard reachable with visible names', async ({ page }) => {
    await openWorld(page);
    await expect(page.getByRole('navigation', { name: 'Screens' })).toBeVisible();
    await expect(page.getByRole('button', { name: /Pause|Resume/ })).toBeVisible();
    await page.getByTestId('nav-world').focus();
    await page.keyboard.press('Tab');
    const focused = await page.evaluate(() => document.activeElement?.getAttribute('data-testid'));
    expect(focused).toBe('nav-dashboard');
  });

  for (const vp of [
    { width: 390, height: 844, name: 'phone' },
    { width: 1024, height: 768, name: 'tablet' },
    { width: 1920, height: 1080, name: 'desktop' },
  ]) {
    test(`responsive layout: ${vp.name}`, async ({ page }) => {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await openWorld(page);
      await expect(page.getByTestId('world-canvas')).toBeVisible();
      await expect(page.getByTestId('btn-pause')).toBeInViewport();
      await expect(page.getByTestId('data-label')).toBeInViewport();
      await expect(page.getByTestId('inspector')).toBeInViewport();
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflow).toBeLessThanOrEqual(0);
    });
  }
});
