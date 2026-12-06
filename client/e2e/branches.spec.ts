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

async function checkpoint(page: import('@playwright/test').Page, label: string): Promise<string> {
  const res = (await page.evaluate(
    async ([url, name]) => {
      const r = await fetch(`${url}/worlds/1/checkpoints`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ label: name }),
      });
      return (await r.json()) as { checkpoint_id: string };
    },
    [server.httpUrl, label] as [string, string],
  )) as { checkpoint_id: string };
  return res.checkpoint_id;
}

test('forks a branch from a checkpoint, labels it, runs it, compares metrics and deletes it behind a confirmation', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await expect.poll(() => tick(page)).toBeGreaterThan(4);
  await page.getByTestId('btn-pause').click();
  await page.evaluate(() => {
    window.location.hash = 'branches';
  });
  await expect(page.getByTestId('screen-branches')).toBeVisible();

  // A checkpoint is needed before forking; create it through the API the Timeline screen uses.
  const ck = await checkpoint(page, 'before fork');
  await expect(page.getByTestId(`checkpoint-${ck}`)).toBeVisible({ timeout: 15_000 });

  await page.getByTestId('fork-name').fill('low food');
  // The baseline policy is fixed: the server rejects continued_learning for it, so the client
  // offers the option but disables it rather than sending a request the server would refuse.
  await expect(page.locator('[data-testid=fork-policy-mode] option[value=continued_learning]')).toBeDisabled();
  await page.selectOption('[data-testid=fork-policy-mode]', 'frozen');
  await page.getByTestId('fork-iv-remove_resource').getByRole('checkbox').check();
  await page.getByTestId('fork-param-remove_resource-fraction').fill('0.6');
  await page.getByTestId('fork-branch').click();
  await expect(page.getByTestId('branches-notice')).toContainText('forked low food');

  const node = page.getByTestId('branch-node').filter({ hasText: 'low food' });
  await expect(node).toBeVisible();
  await expect(node.getByTestId('policy-mode-frozen')).toHaveText('frozen policy');
  await expect(node.getByTestId('branch-origin')).toContainText('checkpoint before fork');
  await expect(node.getByTestId('branch-interventions')).toContainText('remove_resource');
  await expect(node.getByTestId('branch-iv-list')).toContainText('fraction=0.6');

  // Independent execution: run the fork and watch its own tick advance.
  const forkTick = async (): Promise<number> =>
    page.evaluate(async (url) => {
      const r = await fetch(`${url}/worlds/2`);
      return ((await r.json()) as { tick: number }).tick;
    }, server.httpUrl);
  const before = await forkTick();
  await node.getByRole('button', { name: 'run' }).click();
  await expect.poll(forkTick, { timeout: 15_000 }).toBeGreaterThan(before + 2);

  // Compare: both branches selected, the table shows a value or an explicit unavailable.
  await page.selectOption('[data-testid=cmp-b]', { label: 'low food' });
  await page.getByTestId('compare').click();
  await expect(page.getByTestId('compare-table')).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId('compare-col-main')).toBeVisible();
  const cells = page.getByTestId('compare-table').locator('tbody tr').filter({ hasText: 'population' }).locator('td.num');
  await expect(cells).toHaveCount(2);
  for (const v of await cells.allInnerTexts()) expect(v === 'unavailable' || /[\d,]+/.test(v)).toBe(true);
  await expect(page.getByTestId('compare-table')).toContainText(/frozen policy/);

  // Delete behind a typed confirmation.
  await node.getByTestId('branch-delete').click();
  const dialog = page.getByTestId('delete-confirm');
  await expect(dialog).toBeVisible();
  await expect(page.getByTestId('delete-confirm-go')).toBeDisabled();
  await page.getByTestId('delete-confirm-text').fill('low food');
  await page.getByTestId('delete-confirm-go').click();
  await expect(page.getByTestId('branches-notice')).toContainText('deleted branch low food');
  await expect(page.getByTestId('branch-node').filter({ hasText: 'low food' })).toHaveCount(0);

  expect(pageErrors(page)).toEqual([]);
});

test('refuses to delete a branch that has children without force', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await page.getByTestId('btn-pause').click();
  const ck = await checkpoint(page, 'parent point');
  const res = (await page.evaluate(
    async ([url, id]) => {
      const r = await fetch(`${url}/worlds/1/fork`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ checkpoint_id: id, name: 'parent branch' }),
      });
      return { status: r.status, body: (await r.json()) as { world_id: number } };
    },
    [server.httpUrl, ck] as [string, string],
  )) as { status: number; body: { world_id: number } };
  expect(res.status).toBe(201);

  const conflict = (await page.evaluate(async (url) => {
    const del = await fetch(`${url}/branches/main`, { method: 'DELETE' });
    return { status: del.status, body: (await del.json()) as { error?: { code?: string } } };
  }, server.httpUrl)) as { status: number; body: { error?: { code?: string } } };
  expect(conflict.status).toBe(409);
  expect(conflict.body.error?.code).toBe('branch_has_children');
});
