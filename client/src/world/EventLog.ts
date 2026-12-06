import type { SimEvent } from '../domain/types';

export interface LoggedEvent extends SimEvent {
  /** Monotonic client-side sequence for cursors. */
  readonly n: number;
}

/** Bounded append-only ring of observed events. */
export class EventLog {
  private buf: LoggedEvent[] = [];
  private head = 0;
  private total = 0;

  constructor(readonly capacity = 20_000) {}

  push(e: SimEvent): LoggedEvent {
    const le: LoggedEvent = { ...e, n: this.total++ };
    if (this.buf.length < this.capacity) this.buf.push(le);
    else {
      this.buf[this.head] = le;
      this.head = (this.head + 1) % this.capacity;
    }
    return le;
  }

  get count(): number {
    return this.total;
  }

  /** Events with n >= cursor still in the ring, oldest first. */
  since(cursor: number): LoggedEvent[] {
    const out: LoggedEvent[] = [];
    const len = this.buf.length;
    const firstN = this.total - len;
    const start = Math.max(cursor, firstN);
    for (let n = start; n < this.total; n++) out.push(this.buf[(this.head + (n - firstN)) % len]!);
    return out;
  }

  /** Newest first, up to `limit`, optionally filtered. */
  recent(limit: number, filter?: (e: LoggedEvent) => boolean): LoggedEvent[] {
    const out: LoggedEvent[] = [];
    const len = this.buf.length;
    for (let k = 0; k < len && out.length < limit; k++) {
      const e = this.buf[(this.head + len - 1 - k) % len]!;
      if (!filter || filter(e)) out.push(e);
    }
    return out;
  }

  clear(): void {
    this.buf = [];
    this.head = 0;
  }
}
