import { describe, expect, it } from 'vitest';
import { LiveSeries, parseConfig, wantsImmediateSession } from './session';

describe('session URL parsing', () => {
  it('opens the connection screen when no source is named', () => {
    const c = parseConfig('');
    expect(wantsImmediateSession('')).toBe(false);
    expect(c.source).toBe('synthetic');
  });

  it('accepts ?world=N and derives the stream URL', () => {
    const c = parseConfig('?world=7');
    expect(wantsImmediateSession('?world=7')).toBe(true);
    expect(c.source).toBe('ws');
    expect(c.worldId).toBe(7);
    expect(c.url).toMatch(/\/worlds\/7\/stream$/);
  });

  it('keeps the legacy ?source=ws&url= form and reads the world id from the URL', () => {
    const c = parseConfig('?source=ws&url=ws%3A%2F%2F127.0.0.1%3A8000%2Fworlds%2F3%2Fstream');
    expect(c.source).toBe('ws');
    expect(c.worldId).toBe(3);
    expect(c.url).toContain('/worlds/3/stream');
  });

  it('keeps the local fixture reachable directly', () => {
    const c = parseConfig('?source=synthetic&seed=9&agents=1000&map=64');
    expect(c.source).toBe('synthetic');
    expect(c.seed).toBe(9);
    expect(c.agents).toBe(1000);
    expect(c.map).toBe(64);
  });
});

describe('LiveSeries', () => {
  it('samples at most every 250 ms, never goes backwards, and keeps a bounded window', () => {
    const s = new LiveSeries(4);
    s.sample(1, 10, 0.5, 0);
    s.sample(2, 11, 0.5, 100); // too soon
    s.sample(3, 12, null, 400);
    s.sample(2, 9, null, 800); // out of order ignored
    s.sample(4, 13, null, 1000);
    s.sample(5, 14, null, 1400);
    s.sample(6, 15, null, 1800);
    expect(s.tick).toEqual([3, 4, 5, 6]);
    expect(s.population).toEqual([12, 13, 14, 15]);
    expect(s.resource[0]).toBeNull();
  });
});
