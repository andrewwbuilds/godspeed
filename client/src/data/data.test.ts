import { describe, expect, it, vi } from 'vitest';
import { applyCapabilities, decodeEnvelope, isCompatibleSchema, mergeAgents, newDecodeContext, pack } from './envelope';
import { WebSocketSource, httpBaseFor, type FetchLike, type WebSocketLike } from './WebSocketSource';
import type { SourceMessage } from '../domain/types';

const base = { schema_version: '0.1.0', world_id: 0, branch_id: 'main', server_time: 0, mock: true, data_label: 'SYNTHETIC' };

function agents(ids: number[], pos: number[][], visual: number[][]) {
  const F = visual[0]?.length ?? 7;
  return {
    ids: pack(Int32Array.from(ids), [ids.length], 'int32'),
    pos: pack(Float32Array.from(pos.flat()), [ids.length, 2], 'float32'),
    visual: pack(Float32Array.from(visual.flat()), [ids.length, F], 'float32'),
  };
}

function snapshot(seq: number, tick: number) {
  return {
    ...base,
    seq,
    tick,
    kind: 'snapshot',
    payload: {
      status: { state: 'running', tick, tick_rate_hz: 10, population: 2 },
      population: 2,
      terrain: pack(Uint8Array.from([0, 3, 4, 6]), [2, 2], 'uint8'),
      resources: pack(Uint8Array.from([0, 51, 102, 255]), [1, 2, 2], 'uint8'),
      agents: agents(
        [7, 8],
        [
          [0.5, 0.5],
          [1.5, 1.2],
        ],
        // energy, hydration, health, lineage_id, age, last_action, last_symbol
        [
          [0.9, 0.8, 1, 3, 12, 1, 16],
          [0.1, 0.2, 0.3, 4, 40, 2, 5],
        ],
      ),
      objects: pack(new Float32Array(0), [0, 0], 'float32'),
    },
  };
}

function delta(seq: number, tick: number, extra: Record<string, unknown> = {}) {
  return {
    ...base,
    seq,
    tick,
    kind: 'delta',
    payload: {
      population: 2,
      agents: { upsert: agents([7], [[0.6, 0.6]], [[0.9, 0.8, 1, 3, 13, 1, 16]]), removed: pack(new Int32Array(0), [0], 'int32') },
      terrain: null,
      resources: null,
      ...extra,
    },
  };
}

describe('envelope decoding (server wire format)', () => {
  it('decodes a packed keyframe with the fixture visual-state layout', () => {
    const ctx = newDecodeContext();
    const r = decodeEnvelope(JSON.stringify(snapshot(1, 10)), ctx);
    expect(r.ok).toBe(true);
    if (!r.ok || r.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    const m = r.message;
    expect(m.world.width).toBe(2);
    expect(Array.from(m.world.terrain)).toEqual([0, 3, 4, 6]);
    expect(m.world.elevation).toBeNull();
    expect(m.frame.count).toBe(2);
    expect(m.frame.col[1]).toBeCloseTo(1.2);
    expect(m.frame.energy[1]).toBeCloseTo(0.1);
    expect(m.frame.age[0]).toBe(12);
    expect(m.frame.lineage[1]).toBe(4);
    expect(m.frame.action[1]).toBe(2);
    expect(m.resources?.channels).toBe(1);
    expect(m.resources?.data[3]).toBe(1);
    expect(m.status.dataLabel).toBe('SYNTHETIC');
    expect(m.status.mock).toBe(true);
    expect(m.status.paused).toBe(false);
    expect(Object.isFrozen(m.frame)).toBe(true);
  });

  it('keeps an optional elevation grid aligned with terrain', () => {
    const keyframe = snapshot(1, 10);
    const heights = Float32Array.from([0.25, 0.5, 0.75, 1]);
    const withElevation = (shape: number[]) => ({
      ...keyframe, payload: { ...keyframe.payload, elevation: pack(heights, shape, 'float32') },
    });
    const result = decodeEnvelope(withElevation([2, 2]), newDecodeContext());
    if (!result.ok || result.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    expect(result.message.world.elevation).toEqual(heights);
    expect(decodeEnvelope(withElevation([1, 4]), newDecodeContext())).toEqual({
      ok: false, error: 'elevation must match terrain [H, W]',
    });
  });

  it('honours capabilities field names and reports missing fields as not provided', () => {
    const ctx = newDecodeContext();
    applyCapabilities(ctx, { agent_visual_fields: ['health', 'energy'], terrain_legend: { '0': 'water' }, resource_channels: ['food'] });
    const s = snapshot(1, 1);
    s.payload.agents = agents(
      [1, 2],
      [
        [0, 0],
        [1, 1],
      ],
      [
        [0.5, 0.25],
        [1, 0],
      ],
    );
    const r = decodeEnvelope(s, ctx);
    if (!r.ok || r.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    expect(r.message.frame.health[0]).toBe(0.5);
    expect(r.message.frame.energy[0]).toBe(0.25);
    expect(Number.isNaN(r.message.frame.hydration[0])).toBe(true);
    expect(r.message.frame.lineage[0]).toBe(-1);
    expect(r.message.world.terrainNames[0]).toBe('water');
    expect(r.message.world.resourceTypes).toEqual(['food']);
  });

  it('applies agent upserts/removals and sparse grid deltas without touching the previous frame', () => {
    const ctx = newDecodeContext();
    const s = decodeEnvelope(snapshot(1, 10), ctx);
    if (!s.ok || s.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    const before = s.message.frame;
    const r = decodeEnvelope(
      delta(2, 11, {
        agents: { upsert: agents([9], [[1, 1]], [[0.5, 0.5, 0.5, 4, 0, 0, 16]]), removed: pack(Int32Array.from([8]), [1], 'int32') },
        resources: { cells: pack(Int32Array.from([0]), [1], 'int32'), values: pack(Uint8Array.from([255]), [1], 'uint8') },
        terrain: { full: pack(Uint8Array.from([1, 1, 1, 1]), [2, 2], 'uint8') },
      }),
      ctx,
    );
    if (!r.ok || r.message?.kind !== 'frame') throw new Error('expected frame');
    const f = r.message.frame;
    expect(Array.from({ length: f.count }, (_, i) => f.ids[i])).toEqual([7, 9]);
    expect(r.message.resources?.data[0]).toBe(1);
    expect(Array.from(r.message.world!.terrain)).toEqual([1, 1, 1, 1]);
    expect(before.count).toBe(2);
    expect(before.ids[1]).toBe(8);
  });

  it('mergeAgents keeps unchanged agents and replaces upserted ones', () => {
    const ctx = newDecodeContext();
    const s = decodeEnvelope(snapshot(1, 10), ctx);
    if (!s.ok || s.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    const d = decodeEnvelope(delta(2, 11), ctx);
    if (!d.ok || d.message?.kind !== 'frame') throw new Error('expected frame');
    const f = d.message.frame;
    expect(f.count).toBe(2);
    const i7 = Array.from({ length: f.count }, (_, i) => f.ids[i]).indexOf(7);
    expect(f.row[i7]).toBeCloseTo(0.6);
    expect(f.age[i7]).toBe(13);
    expect(mergeAgents(f, f, [], 12).count).toBe(2);
  });

  it('decodes columnar events and births', () => {
    const r = decodeEnvelope(
      {
        ...base,
        seq: 3,
        tick: 5,
        kind: 'events',
        payload: {
          events: { tick: [5], event_type: ['emit'], agent_id: [7], target_id: [null], row: [1], col: [2], payload: ['{"symbol": 3}'] },
          births: { tick: [5], parent_id: [7], offspring_id: [9], offspring_slot: [2] },
        },
      },
      newDecodeContext(),
    );
    if (!r.ok || r.message?.kind !== 'events') throw new Error('expected events');
    expect(r.message.events).toHaveLength(1);
    expect(r.message.events[0]!.payload.symbol).toBe(3);
    expect(r.message.events[0]!.row).toBe(1);
    expect(r.message.events[0]!.targetId).toBeNull();
    expect(r.message.births[0]!.parentId).toBe(7);
  });

  it('decodes status and derives speed relative to the first tick rate', () => {
    const ctx = newDecodeContext();
    const a = decodeEnvelope({ ...base, seq: 1, tick: 0, kind: 'status', payload: { status: { state: 'paused', tick: 0, tick_rate_hz: 10 } } }, ctx);
    const b = decodeEnvelope({ ...base, seq: 2, tick: 0, kind: 'status', payload: { status: { state: 'running', tick: 0, tick_rate_hz: 40 } } }, ctx);
    if (!a.ok || a.message?.kind !== 'status' || !b.ok || b.message?.kind !== 'status') throw new Error('expected status');
    expect(a.message.status.paused).toBe(true);
    expect(b.message.status.speed).toBe(4);
  });

  it('rejects malformed envelopes, unknown kinds, incompatible schema, bad arrays and deltas before a keyframe', () => {
    const ctx = newDecodeContext();
    expect(decodeEnvelope('{nope', ctx).ok).toBe(false);
    expect(decodeEnvelope({ ...base, seq: 1, tick: 0, kind: 'weird' }, ctx).ok).toBe(false);
    expect(decodeEnvelope({ ...base, seq: 1.5, tick: 0, kind: 'status' }, ctx).ok).toBe(false);
    expect(decodeEnvelope({ ...base, schema_version: '0.2.0', seq: 1, tick: 0, kind: 'status' }, ctx).ok).toBe(false);
    expect(decodeEnvelope(delta(2, 1), ctx).ok).toBe(false);
    const bad = snapshot(1, 1);
    bad.payload.agents.pos = pack(Float32Array.from([0, 0]), [1, 2], 'float32');
    expect(decodeEnvelope(bad, ctx).ok).toBe(false);
    const bad2 = snapshot(1, 1);
    bad2.payload.terrain = { dtype: 'uint8', shape: [3, 3], b64: bad2.payload.terrain.b64 };
    expect(decodeEnvelope(bad2, ctx).ok).toBe(false);
  });

  it('schema compatibility follows semver with 0.x minor pinning', () => {
    expect(isCompatibleSchema('0.1.7')).toBe(true);
    expect(isCompatibleSchema('0.2.0')).toBe(false);
    expect(isCompatibleSchema('1.0.0')).toBe(false);
    expect(isCompatibleSchema('1.4.0', '1.0.0')).toBe(true);
  });

  it('derives the REST base from the stream url', () => {
    expect(httpBaseFor('ws://127.0.0.1:8000/worlds/3/stream')).toBe('http://127.0.0.1:8000/worlds/3');
    expect(httpBaseFor('wss://x.y/worlds/1/stream?last_seq=4')).toBe('https://x.y/worlds/1');
  });
});

class FakeSocket implements WebSocketLike {
  static all: FakeSocket[] = [];
  readyState = 0;
  sent: unknown[] = [];
  onopen: ((ev: unknown) => void) | null = null;
  onclose: ((ev: unknown) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }
  send(d: string): void {
    this.sent.push(JSON.parse(d));
  }
  close(): void {
    this.readyState = 3;
    this.onclose?.({});
  }
  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }
  deliver(m: unknown): void {
    this.onmessage?.({ data: JSON.stringify(m) });
  }
}

describe('WebSocketSource', () => {
  it('applies contiguous seqs, detects gaps, requests resync, and resumes after reconnect', () => {
    vi.useFakeTimers();
    FakeSocket.all = [];
    const msgs: SourceMessage[] = [];
    const states: string[] = [];
    const calls: { url: string; body?: string }[] = [];
    const fetch: FetchLike = (url, init) => {
      calls.push({ url, ...(init?.body !== undefined ? { body: init.body } : {}) });
      return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({}) });
    };
    const src = new WebSocketSource({ url: 'ws://x/worlds/1/stream', fetch: null, createSocket: (u) => new FakeSocket(u), random: () => 1, baseBackoffMs: 100 });
    src.start({ onMessage: (m) => msgs.push(m), onConnection: (c) => states.push(c.state) });
    const s1 = FakeSocket.all[0]!;
    expect(s1.url).toBe('ws://x/worlds/1/stream');
    s1.open();
    s1.deliver(snapshot(1, 10));
    s1.deliver(delta(2, 11));
    s1.deliver(delta(2, 11));
    s1.deliver(delta(4, 13));
    expect(s1.sent.at(-1)).toEqual({ type: 'resync', last_seq: 2 });
    s1.deliver(delta(5, 14));
    expect(s1.sent.filter((m) => (m as { type: string }).type === 'resync')).toHaveLength(1);
    s1.deliver(delta(3, 12));
    expect(msgs.map((m) => m.seq)).toEqual([1, 2, 3]);
    expect(src.droppedOutOfOrder).toBe(3);

    s1.close();
    expect(states.at(-1)).toBe('reconnecting');
    vi.advanceTimersByTime(100);
    const s2 = FakeSocket.all[1]!;
    expect(s2.url).toBe('ws://x/worlds/1/stream?last_seq=3');
    s2.open();
    expect(states.at(-1)).toBe('open');
    s2.deliver(delta(4, 13));
    expect(msgs.map((m) => m.seq)).toEqual([1, 2, 3, 4]);
    s2.deliver(snapshot(50, 100));
    expect(msgs.at(-1)!.kind).toBe('snapshot');
    expect(src.info.lastSeq).toBe(50);

    src.stop();
    const ctl = new WebSocketSource({ url: 'ws://x/worlds/1/stream', fetch, createSocket: (u) => new FakeSocket(u) });
    ctl.send({ type: 'pause' });
    ctl.send({ type: 'resume' });
    ctl.send({ type: 'step' });
    ctl.send({ type: 'set_speed', speed: 2 });
    expect(calls.map((c) => c.url)).toEqual(['http://x/worlds/1/pause', 'http://x/worlds/1/start', 'http://x/worlds/1/step', 'http://x/worlds/1/speed']);
    expect(JSON.parse(calls[3]!.body!)).toEqual({ tick_rate_hz: 16 });
    expect(states.at(-1)).toBe('closed');
    vi.useRealTimers();
  });

  it('backs off exponentially up to the cap while the server is down', () => {
    vi.useFakeTimers();
    FakeSocket.all = [];
    const src = new WebSocketSource({ url: 'ws://x/worlds/1/stream', fetch: null, createSocket: (u) => new FakeSocket(u), random: () => 1, baseBackoffMs: 100, maxBackoffMs: 400 });
    src.start({ onMessage: () => {}, onConnection: () => {} });
    const delays: number[] = [];
    for (let i = 0; i < 5; i++) {
      const s = FakeSocket.all.at(-1)!;
      s.close();
      let waited = 0;
      while (FakeSocket.all.at(-1) === s) {
        vi.advanceTimersByTime(10);
        waited += 10;
      }
      delays.push(waited);
    }
    expect(delays).toEqual([100, 200, 400, 400, 400]);
    src.stop();
    vi.useRealTimers();
  });

  it('counts malformed frames without crashing', () => {
    FakeSocket.all = [];
    const src = new WebSocketSource({ url: 'ws://x/worlds/1/stream', fetch: null, createSocket: (u) => new FakeSocket(u) });
    src.start({ onMessage: () => {}, onConnection: () => {} });
    src.onRaw('garbage');
    src.onRaw(JSON.stringify({ kind: 'snapshot' }));
    expect(src.decodeErrors).toBe(2);
    src.stop();
  });
});
