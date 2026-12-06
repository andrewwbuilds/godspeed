import { expect, type Page } from '@playwright/test';

export async function openWorld(page: Page, query = ''): Promise<void> {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const q = query || '?source=synthetic';
  const withSource = /(?:^|[?&])(source|world|url)=/.test(q) ? q : `${q}&source=synthetic`;
  await page.goto(`/${withSource}`);
  await page.waitForFunction(() => window.__godseed?.ready() === true, null, { timeout: 30_000 });
  (page as unknown as { __errors: string[] }).__errors = errors;
}

export function pageErrors(page: Page): string[] {
  return (page as unknown as { __errors?: string[] }).__errors ?? [];
}

export async function tick(page: Page): Promise<number> {
  return page.evaluate(() => window.__godseed!.tick());
}

export async function pause(page: Page): Promise<void> {
  const btn = page.getByTestId('btn-pause');
  if ((await btn.getAttribute('aria-pressed')) !== 'true') await btn.click();
  await expect(btn).toHaveAttribute('aria-pressed', 'true');
}

/** Find a visible agent near the viewport centre and return its id and screen position. */
export async function visibleAgent(page: Page): Promise<{ id: number; x: number; y: number }> {
  const found = await page.evaluate(() => {
    const g = window.__godseed!;
    const cam = g.camera()!;
    const ids = g.agentIds(100_000);
    let best: { id: number; x: number; y: number; d: number } | null = null;
    const w = window.innerWidth;
    const h = window.innerHeight;
    for (const id of ids) {
      const p = g.agentScreenPosition(id);
      if (!p) continue;
      const [x, y] = p;
      if (x < 420 || x > w - 400 || y < 140 || y > h - 120) continue;
      const d = (x - w / 2) ** 2 + (y - h / 2) ** 2;
      if (!best || d < best.d) best = { id, x, y, d };
    }
    void cam;
    return best;
  });
  if (!found) throw new Error('no visible agent in the free area of the viewport');
  return { id: found.id, x: found.x, y: found.y };
}

/** Create, initialise and start a mock_jax world through the connection screen. */
export async function connectMockWorld(page: Page, httpUrl: string): Promise<void> {
  await page.goto(`/?api=${encodeURIComponent(httpUrl)}`);
  await expect(page.getByTestId('connect-screen')).toBeVisible();
  await page.selectOption('[data-testid=adapter]', 'mock_jax');
  await page.fill('[data-testid=population]', '48');
  await page.fill('[data-testid=map]', '24');
  await page.fill('[data-testid=seed]', '5');
  await page.getByTestId('create-world').click();
  await expect(page.getByTestId('screen-world')).toBeVisible({ timeout: 30_000 });
}

/** POST through the browser so the mock server sees the same origin and CORS as the app. */
export async function apiPost(page: Page, httpUrl: string, path: string, body: unknown): Promise<unknown> {
  const res = await page.evaluate(
    async ([url, p, b]) => {
      const r = await fetch(`${url}${p}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(b) });
      return { status: r.status, body: await r.json() };
    },
    [httpUrl, path, body] as [string, string, unknown],
  );
  return res;
}

/** Set a controlled range slider and fire the input event React listens to. */
export async function setRange(page: Page, testId: string, value: number): Promise<void> {
  await page.getByTestId(testId).evaluate((el, v) => {
    const input = el as HTMLInputElement;
    // React tracks the value property; go through the native setter so the change is observed.
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
    setter?.call(input, String(v));
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }, value);
}

/** Select an option by value with an explicit change event (robust to poll-driven re-renders). */
export async function selectValue(page: Page, testId: string, value: string): Promise<void> {
  await page.getByTestId(testId).evaluate((el, v) => {
    const select = el as HTMLSelectElement;
    const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')?.set;
    setter?.call(select, v);
    select.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}
