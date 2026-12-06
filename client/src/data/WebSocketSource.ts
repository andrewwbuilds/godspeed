import type { ConnectionInfo, ConnectionState, ControlCommand } from '../domain/types';
import type { DataSource, DataSourceHandlers } from './DataSource';
import { applyCapabilities, decodeEnvelope, newDecodeContext, type DecodeContext, type StreamCapabilities } from './envelope';

export interface WebSocketLike {
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: string): void;
  close(): void;
}

export type FetchLike = (url: string, init?: { method?: string; headers?: Record<string, string>; body?: string }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export interface WebSocketSourceOptions {
  url: string;
  /** REST base for controls and capabilities; derived from url (ws://h/worlds/1/stream -> http://h/worlds/1). */
  httpBase?: string;
  fetch?: FetchLike | null;
  createSocket?: (url: string) => WebSocketLike;
  baseBackoffMs?: number;
  maxBackoffMs?: number;
  random?: () => number;
}

export function httpBaseFor(wsUrl: string): string {
  const u = new URL(wsUrl);
  u.protocol = u.protocol === 'wss:' ? 'https:' : 'http:';
  u.search = '';
  u.pathname = u.pathname.replace(/\/stream\/?$/, '');
  return u.toString().replace(/\/$/, '');
}

/**
 * Live server stream. Tracks the last applied seq; on reconnect it asks the server to resume
 * from it (`?last_seq=N`), and on a gap mid-stream it sends {type: "resync", last_seq} and
 * drops non-contiguous messages until the server replays from last_seq + 1 or sends a fresh
 * keyframe snapshot. Reconnects with jittered exponential backoff. Controls go to the
 * server's REST lifecycle endpoints (POST start | pause | step | speed); capabilities (visual
 * field layout, terrain legend, resource channels) are read once from GET /capabilities.
 */
export class WebSocketSource implements DataSource {
  readonly kind = 'websocket' as const;
  private ws: WebSocketLike | null = null;
  private handlers: DataSourceHandlers | null = null;
  private ctx: DecodeContext = newDecodeContext();
  private lastSeq: number | null = null;
  private attempts = 0;
  private stopped = false;
  private resyncPending = false;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private state: ConnectionState = 'idle';
  decodeErrors = 0;
  droppedOutOfOrder = 0;
  lastError = '';

  constructor(private readonly opts: WebSocketSourceOptions) {}

  start(h: DataSourceHandlers): void {
    this.handlers = h;
    this.stopped = false;
    const f = this.fetchImpl();
    if (!f) {
      this.connect();
      return;
    }
    this.setState('connecting', 'reading capabilities');
    const timeout = new Promise<null>((res) => setTimeout(() => res(null), 1500));
    void Promise.race([
      f(`${this.httpBase}/capabilities`)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
      timeout,
    ]).then((caps) => {
      if (caps && typeof caps === 'object') applyCapabilities(this.ctx, caps as StreamCapabilities);
      this.connect();
    });
  }

  private get httpBase(): string {
    return this.opts.httpBase ?? httpBaseFor(this.opts.url);
  }

  private fetchImpl(): FetchLike | null {
    if (this.opts.fetch !== undefined) return this.opts.fetch;
    return typeof fetch === 'function' ? (fetch as unknown as FetchLike) : null;
  }

  stop(): void {
    this.stopped = true;
    if (this.retryTimer !== null) clearTimeout(this.retryTimer);
    this.retryTimer = null;
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onclose = null;
      ws.close();
    }
    this.setState('closed', 'stopped');
  }

  /** Map a control to the server's REST lifecycle call. */
  controlRequest(cmd: ControlCommand): { path: string; body?: unknown } {
    switch (cmd.type) {
      case 'pause':
        return { path: 'pause' };
      case 'resume':
        return { path: 'start' };
      case 'step':
        return { path: 'step', body: { ticks: 1 } };
      case 'set_speed':
        return { path: 'speed', body: { tick_rate_hz: (this.ctx.baseTickRate ?? 8) * cmd.speed } };
    }
  }

  send(cmd: ControlCommand): void {
    const f = this.fetchImpl();
    if (!f) return;
    const req = this.controlRequest(cmd);
    void f(`${this.httpBase}/${req.path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      ...(req.body !== undefined ? { body: JSON.stringify(req.body) } : {}),
    })
      .then(async (r) => {
        if (r.ok) {
          this.lastError = '';
          this.handlers?.onControlError?.('');
          return;
        }
        let detail = '';
        try {
          const body = (await r.json()) as { error?: { message?: string; code?: string } } | { detail?: unknown };
          const e = (body as { error?: { message?: string } }).error;
          detail = e?.message ?? '';
        } catch {
          detail = '';
        }
        const msg = `${detail || req.path} (HTTP ${r.status})`;
        this.lastError = msg;
        this.handlers?.onControlError?.(msg);
      })
      .catch(() => {
        const msg = `control ${req.path} failed: the server did not answer`;
        this.lastError = msg;
        this.handlers?.onControlError?.(msg);
      });
  }

  get info(): ConnectionInfo {
    return { state: this.state, attempts: this.attempts, lastSeq: this.lastSeq, detail: this.lastError };
  }

  connectUrl(): string {
    if (this.lastSeq === null) return this.opts.url;
    const sep = this.opts.url.includes('?') ? '&' : '?';
    return `${this.opts.url}${sep}last_seq=${this.lastSeq}`;
  }

  private sendJson(msg: unknown): void {
    if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(msg));
  }

  private setState(s: ConnectionState, detail = ''): void {
    this.state = s;
    if (detail) this.lastError = detail;
    this.handlers?.onConnection(this.info);
  }

  private connect(): void {
    if (this.stopped) return;
    this.setState(this.attempts === 0 && this.lastSeq === null ? 'connecting' : 'reconnecting');
    const create = this.opts.createSocket ?? ((u: string) => new WebSocket(u) as unknown as WebSocketLike);
    let ws: WebSocketLike;
    try {
      ws = create(this.connectUrl());
    } catch (e) {
      this.lastError = e instanceof Error ? e.message : String(e);
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.attempts = 0;
      this.resyncPending = false;
      this.setState('open', '');
    };
    ws.onmessage = (ev) => this.onRaw(ev.data);
    ws.onerror = () => {
      this.lastError = 'socket error';
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.scheduleReconnect();
    };
  }

  private scheduleReconnect(): void {
    if (this.stopped) return;
    const base = this.opts.baseBackoffMs ?? 250;
    const max = this.opts.maxBackoffMs ?? 5000;
    const rand = this.opts.random ?? Math.random;
    const delay = Math.min(max, base * 2 ** this.attempts) * (0.5 + rand() / 2);
    this.attempts++;
    this.setState('reconnecting', this.lastError || 'connection lost');
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      this.connect();
    }, delay);
  }

  /** Exposed for tests: process one raw frame from the socket. */
  onRaw(data: unknown): void {
    const res = decodeEnvelope(data, this.ctx);
    if (!res.ok) {
      this.decodeErrors++;
      this.lastError = res.error;
      return;
    }
    const { envelope, message } = res;
    const isKeyframe = envelope.kind === 'snapshot';
    if (!isKeyframe) {
      if (this.lastSeq === null) {
        if (envelope.kind !== 'status') return;
      } else if (envelope.seq <= this.lastSeq) {
        this.droppedOutOfOrder++;
        return;
      } else if (envelope.seq !== this.lastSeq + 1) {
        this.droppedOutOfOrder++;
        if (!this.resyncPending) {
          this.resyncPending = true;
          this.sendJson({ type: 'resync', last_seq: this.lastSeq });
        }
        return;
      }
    }
    if (isKeyframe || this.lastSeq !== null) {
      this.lastSeq = envelope.seq;
      this.resyncPending = false;
    }
    if (message) this.handlers?.onMessage(message);
  }
}
