import { expect, test } from '@playwright/test';
import { startMockServer, type MockServer } from './mockServer';
import { connectMockWorld, pageErrors, selectValue, setRange, tick } from './helpers';

let server: MockServer;

test.beforeEach(async () => {
  server = await startMockServer();
});

test.afterEach(async () => {
  await server.close();
});

async function forkBranch(page: import('@playwright/test').Page, label: string): Promise<void> {
  await page.evaluate(async ([url, name]) => {
    const ckRes = await fetch(`${url}/worlds/1/checkpoints`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ label: 'replay fork point' }),
    });
    const ck = (await ckRes.json()) as { checkpoint_id: string };
    await fetch(`${url}/worlds/1/fork`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ checkpoint_id: ck.checkpoint_id, name }),
    });
  }, [server.httpUrl, label] as [string, string]);
}

test('scrubs stored events and snapshots of one branch', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await expect.poll(() => tick(page), { timeout: 20_000 }).toBeGreaterThan(12);
  await page.getByTestId('btn-pause').click();
  await page.evaluate(() => {
    window.location.hash = 'replay';
  });
  await expect(page.getByTestId('screen-replay')).toBeVisible();
  await expect(page.getByTestId('replay-a-snapshot')).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId('replay-a-readout')).toContainText(/stored snapshots/);
  const readout = await page.getByTestId('replay-a-readout').innerText();
  const count = Number(/· (\d+) stored snapshots/.exec(readout)?.[1] ?? '0');
  expect(count).toBeGreaterThan(1);

  const latestTick = Number(/^t(\d+)/.exec(await page.getByTestId('replay-a-snapshot-tick').innerText())?.[1] ?? '0');
  expect(latestTick).toBeGreaterThan(0);

  // Scrub to an earlier stored tick: the drawn snapshot and its readout follow.
  await setRange(page, 'replay-a-scrubber', 5);
  await expect.poll(async () => Number(/^t(\d+)/.exec(await page.getByTestId('replay-a-snapshot-tick').innerText())?.[1] ?? '999')).toBeLessThanOrEqual(5);
  await expect(page.getByTestId('replay-events')).toContainText(/Events at t/);
  await expect(page.getByTestId('replay-events').locator('tbody tr').first()).toBeVisible();

  expect(pageErrors(page)).toEqual([]);
});

test('places two branches side by side at the same tick, and at their own ticks', async ({ page }) => {
  await connectMockWorld(page, server.httpUrl);
  await expect.poll(() => tick(page), { timeout: 20_000 }).toBeGreaterThan(12);
  await page.getByTestId('btn-pause').click();
  await forkBranch(page, 'branch B');

  await page.evaluate(() => {
    window.location.hash = 'replay';
  });
  await expect(page.getByTestId('screen-replay')).toBeVisible();
  await expect(page.getByTestId('replay-a-snapshot')).toBeVisible({ timeout: 20_000 });
  const forks = (await page.evaluate(async (url) => (await (await fetch(`${url}/branches`)).json()) as { branch_id: string; name: string | null }[], server.httpUrl)) as { branch_id: string; name: string | null }[];
  const bBranch = forks.find((b) => b.name === 'branch B');
  expect(bBranch).toBeTruthy();
  await selectValue(page, 'replay-branch-b', bBranch!.branch_id);
  // The tick readout only exists once that branch's stored snapshots have loaded.
  await expect(page.getByTestId('replay-b-snapshot-tick')).toBeVisible({ timeout: 20_000 });

  // Same tick: both panes read the same replay tick.
  await setRange(page, 'replay-a-scrubber', 10);
  await expect.poll(async () => page.getByTestId('replay-a-snapshot-tick').innerText()).toContain('t10');
  const tickA = await page.getByTestId('replay-a-snapshot-tick').innerText();
  const tickB = await page.getByTestId('replay-b-snapshot-tick').innerText();
  expect(tickB).toBe(tickA);

  // Independent ticks: B can sit elsewhere while A stays put.
  await page.selectOption('[data-testid=replay-mode]', 'independent');
  await setRange(page, 'replay-b-scrubber', 5);
  await expect.poll(async () => page.getByTestId('replay-b-snapshot-tick').innerText()).toBe('t5 · pop 30');
  await expect(page.getByTestId('replay-a-snapshot-tick')).toHaveText(tickA);

  expect(pageErrors(page)).toEqual([]);
});
