import type { ConnectionInfo, ConnectionState, ControlCommand } from '../domain/types';
import type { DataSource, DataSourceHandlers } from './DataSource';
import { CLIENT_SCHEMA_VERSION, decodeEnvelope, newDecodeContext, type DecodeContext } from './envelope';

export interface WebSocketLike {
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: string): void;
  close(): void;
}

export interface WebSocketSourceOptions {
  url: string;
  createSocket?: (url: string) => WebSocketLike;
  baseBackoffMs?: number;
  maxBackoffMs?: number;
  random?: () => number;
}

/**
 * Live server stream. Tracks the last applied seq; on reconnect it asks the server to resume
 * from it (`?last_seq=N`), and on a gap mid-stream it sends {type: "resync", last_seq} and
 * drops non-contiguous messages until the server replays from last_seq + 1 or sends a fresh
 * keyframe snapshot. Reconnects with jittered exponential backoff.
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
    this.connect();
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

  send(cmd: ControlCommand): void {
    const msg = cmd.type === 'set_speed' ? { type: 'control', action: 'set_speed', speed: cmd.speed } : { type: 'control', action: cmd.type };
    this.sendJson(msg);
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
      this.sendJson({ type: 'hello', client: 'godseed-client', schema_version: CLIENT_SCHEMA_VERSION, last_seq: this.lastSeq });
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
