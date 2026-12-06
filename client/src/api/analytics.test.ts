import { describe, expect, it } from 'vitest';
import { ApiError, describeApiError } from './api';
import { fetchAnalytics, findingsOf, type AnalyticsPayload } from './analytics';
import type { GodseedApi } from './generated/client';

describe('describeApiError', () => {
  it('keeps the status code and says what a 409 means', () => {
    const msg = describeApiError(new ApiError(409, 'not_initialized', 'world has no state yet', null));
    expect(msg).toContain('world has no state yet');
    expect(msg).toContain('409');
    expect(msg).toMatch(/not in a state/i);
  });
  it('surfaces 422 field messages', () => {
    const msg = describeApiError(new ApiError(422, 'invalid_request', 'population must be >= 1', null));
    expect(msg).toContain('population must be >= 1');
    expect(msg).toContain('422');
  });
  it('explains a network failure without inventing a status', () => {
    expect(describeApiError(new TypeError('Failed to fetch'))).toMatch(/cannot reach the server/i);
  });
});

function fakeApi(response: unknown): GodseedApi {
  const fn = async () => response;
  return {
    getAnalytics: fn,
    getGenealogy: fn,
    getCommunications: fn,
    getCommunities: fn,
    getTechnologies: fn,
  } as unknown as GodseedApi;
}

const envelope = (inner: Record<string, unknown>) => ({
  world_id: 1,
  branch_id: 'main',
  kind: 'analytics',
  status: inner.status ?? 'ok',
  reason: inner.reason ?? null,
  result: { schema: 's', status: inner.status ?? 'ok', data_label: 'MOCK', evidence_legend: {}, elapsed_s: 0.5, ...inner },
  mock: true,
  data_label: 'SYNTHETIC',
});

describe('fetchAnalytics', () => {
  it('unwraps the nested domain payload when ok', async () => {
    const res = await fetchAnalytics<AnalyticsPayload>(
      fakeApi(envelope({ result: { civilization: { composite: { value: 0.25 } } } })),
      1,
      'analytics',
    );
    expect(res.status).toBe('ok');
    expect(res.payload?.civilization?.composite?.value).toBe(0.25);
    expect(res.dataLabel).toBe('MOCK');
    expect(res.elapsedS).toBe(0.5);
  });

  it('never turns unavailable into an empty payload or a zero', async () => {
    const res = await fetchAnalytics(
      fakeApi(envelope({ status: 'unavailable', reason: 'no emission events in store' })),
      1,
      'communications',
    );
    expect(res.status).toBe('unavailable');
    expect(res.payload).toBeNull();
    expect(res.reason).toBe('no emission events in store');
  });

  it('reports an error status with the server message', async () => {
    const res = await fetchAnalytics(
      fakeApi(envelope({ status: 'error', error: { code: 'analysis_failed', message: 'StoreError: bad column' } })),
      1,
      'genealogy',
    );
    expect(res.status).toBe('error');
    expect(res.reason).toContain('bad column');
    expect(findingsOf(res)).toEqual([]);
  });
});
