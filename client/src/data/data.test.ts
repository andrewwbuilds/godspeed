import { describe, expect, it, vi } from 'vitest';
import { decodeEnvelope, isCompatibleSchema, newDecodeContext } from './envelope';
import { WebSocketSource, type WebSocketLike } from './WebSocketSource';
import type { SourceMessage } from '../domain/types';

const base = { schema_version: '0.1.0', world_id: 0, branch_id: 'main', server_time: 0 };

function snapshot(seq: number, tick: number) {
  return {
    ...base,
    seq,
    tick,
    kind: 'snapshot',
    payload: {
      terrain: [
        [0, 3],
        [4, 6],
      ],
      resources: [
        [[0.1], [0.2]],
        [[0.3], [0.4]],
      ],
      agent_ids: [7, 8],
      agent_positions: [
        [0.5, 0.5],
        [1.5, 1.2],
      ],
      agent_visual_states: [
        [0.9, 0.8, 1, 12, 1, 16, 3],
        [0.1, 0.2, 0.3, 40, 2, 5, 4],
      ],
      object_states: [],
      population: 2,
      data_label: 'SYNTHETIC',
      mock: true,
    },
  };
}

function delta(seq: number, tick: number) {
  return { ...base, seq, tick, kind: 'delta', payload: { agent_ids: [7], agent_positions: [[0.6, 0.6]], agent_visual_states: [[0.9, 0.8, 1, 13, 1, 16, 3]] } };
}

describe('envelope decoding', () => {
  it('decodes a WorldSnapshot keyframe with the default visual-state layout', () => {
    const ctx = newDecodeContext();
    const r = decodeEnvelope(JSON.stringify(snapshot(1, 10)), ctx);
    expect(r.ok).toBe(true);
    if (!r.ok || r.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    const m = r.message;
    expect(m.world.width).toBe(2);
    expect(Array.from(m.world.terrain)).toEqual([0, 3, 4, 6]);
    expect(m.frame.count).toBe(2);
    expect(m.frame.col[1]).toBeCloseTo(1.2);
    expect(m.frame.energy[1]).toBeCloseTo(0.1);
    expect(m.frame.age[0]).toBe(12);
    expect(m.frame.lineage[1]).toBe(4);
    expect(m.resources?.channels).toBe(1);
    expect(m.status.dataLabel).toBe('SYNTHETIC');
    expect(Object.isFrozen(m.frame)).toBe(true);
  });

  it('honours server-named visual fields and reports missing ones as NaN', () => {
    const ctx = newDecodeContext();
    const s = snapshot(1, 1);
    (s.payload as Record<string, unknown>).visual_state_fields = ['health', 'energy'];
    (s.payload as Record<string, unknown>).agent_visual_states = [
      [0.5, 0.25],
      [1, 0],
    ];
    const r = decodeEnvelope(s, ctx);
    if (!r.ok || r.message?.kind !== 'snapshot') throw new Error('expected snapshot');
    expect(r.message.frame.health[0]).toBe(0.5);
    expect(r.message.frame.energy[0]).toBe(0.25);
    expect(Number.isNaN(r.message.frame.hydration[0])).toBe(true);
    expect(r.message.frame.lineage[0]).toBe(-1);
  });

  it('decodes contract events and births', () => {
    const r = decodeEnvelope(
      {
        ...base,
        seq: 3,
        tick: 5,
        kind: 'events',
        payload: {
          events: [{ tick: 5, event_type: 'emit', agent_id: 7, target_id: null, location: [1, 2], payload: '{"symbol": 3}' }, { bogus: true }],
          births: [{ tick: 5, parent_id: 7, offspring_id: 9, parent_genome_id: null, offspring_slot: 2 }],
        },
      },
      newDecodeContext(),
    );
    if (!r.ok || r.message?.kind !== 'events') throw new Error('expected events');
    expect(r.message.events).toHaveLength(1);
    expect(r.message.events[0]!.payload.symbol).toBe(3);
    expect(r.message.events[0]!.row).toBe(1);
    expect(r.message.births[0]!.parentId).toBe(7);
  });

  it('rejects malformed envelopes, unknown kinds, incompatible schema and deltas before a keyframe', () => {
    const ctx = newDecodeContext();
    expect(decodeEnvelope('{nope', ctx).ok).toBe(false);
    expect(decodeEnvelope({ ...base, seq: 1, tick: 0, kind: 'weird' }, ctx).ok).toBe(false);
    expect(decodeEnvelope({ ...base, seq: 1.5, tick: 0, kind: 'status' }, ctx).ok).toBe(false);
    expect(decodeEnvelope({ ...base, schema_version: '0.2.0', seq: 1, tick: 0, kind: 'status' }, ctx).ok).toBe(false);
    expect(decodeEnvelope(delta(2, 1), ctx).ok).toBe(false);
    const bad = snapshot(1, 1);
    (bad.payload as Record<string, unknown>).agent_positions = [[0, 0]];
    expect(decodeEnvelope(bad, ctx).ok).toBe(false);
  });

  it('schema compatibility follows semver with 0.x minor pinning', () => {
    expect(isCompatibleSchema('0.1.7')).toBe(true);
    expect(isCompatibleSchema('0.2.0')).toBe(false);
    expect(isCompatibleSchema('1.0.0')).toBe(false);
    expect(isCompatibleSchema('1.4.0', '1.0.0')).toBe(true);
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
    const src = new WebSocketSource({ url: 'ws://x/stream', createSocket: (u) => new FakeSocket(u), random: () => 1, baseBackoffMs: 100 });
    src.start({ onMessage: (m) => msgs.push(m), onConnection: (c) => states.push(c.state) });
    const s1 = FakeSocket.all[0]!;
    expect(s1.url).toBe('ws://x/stream');
    s1.open();
    expect(s1.sent[0]).toMatchObject({ type: 'hello', last_seq: null });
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
    expect(s2.url).toBe('ws://x/stream?last_seq=3');
    s2.open();
    expect(states.at(-1)).toBe('open');
    s2.deliver(delta(4, 13));
    expect(msgs.map((m) => m.seq)).toEqual([1, 2, 3, 4]);
    s2.deliver(snapshot(50, 100));
    expect(msgs.at(-1)!.kind).toBe('snapshot');
    expect(src.info.lastSeq).toBe(50);

    src.send({ type: 'set_speed', speed: 2 });
    expect(s2.sent.at(-1)).toEqual({ type: 'control', action: 'set_speed', speed: 2 });
    src.stop();
    expect(states.at(-1)).toBe('closed');
    vi.useRealTimers();
  });

  it('backs off exponentially up to the cap while the server is down', () => {
    vi.useFakeTimers();
    FakeSocket.all = [];
    const src = new WebSocketSource({ url: 'ws://x', createSocket: (u) => new FakeSocket(u), random: () => 1, baseBackoffMs: 100, maxBackoffMs: 400 });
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
    const src = new WebSocketSource({ url: 'ws://x', createSocket: (u) => new FakeSocket(u) });
    src.start({ onMessage: () => {}, onConnection: () => {} });
    src.onRaw('garbage');
    src.onRaw(JSON.stringify({ kind: 'snapshot' }));
    expect(src.decodeErrors).toBe(2);
    src.stop();
  });
});
