import type { AgentFrame } from '../domain/types';

export function frameBytes(f: AgentFrame): number {
  return f.count * (4 * 8 + 3 + 4 * f.inventorySize) + 64;
}

/**
 * Bounded ring of authoritative, frozen frames ordered by tick. Capacity adapts to a memory
 * budget so 50k-agent sessions keep fewer frames than small ones.
 */
export class TickBuffer {
  private frames: AgentFrame[] = [];
  private bytes = 0;

  constructor(
    readonly maxFrames = 512,
    readonly minFrames = 8,
    readonly budgetBytes = 96 * 1024 * 1024,
  ) {}

  get size(): number {
    return this.frames.length;
  }

  get latest(): AgentFrame | null {
    return this.frames[this.frames.length - 1] ?? null;
  }

  get previous(): AgentFrame | null {
    return this.frames[this.frames.length - 2] ?? null;
  }

  get oldestTick(): number | null {
    return this.frames[0]?.tick ?? null;
  }

  get newestTick(): number | null {
    return this.latest?.tick ?? null;
  }

  /** Append a frame. A non-increasing tick (restore, branch switch, keyframe resync) resets. */
  push(frame: AgentFrame): void {
    if (!Object.isFrozen(frame)) throw new Error('TickBuffer only accepts frozen frames');
    const last = this.latest;
    if (last && frame.tick <= last.tick) this.clear();
    this.frames.push(frame);
    this.bytes += frameBytes(frame);
    while (this.frames.length > this.minFrames && (this.frames.length > this.maxFrames || this.bytes > this.budgetBytes)) {
      const old = this.frames.shift()!;
      this.bytes -= frameBytes(old);
    }
  }

  clear(): void {
    this.frames = [];
    this.bytes = 0;
  }

  /** Frame at exactly `tick`, or the newest frame at or before it. */
  at(tick: number): AgentFrame | null {
    const fs = this.frames;
    let lo = 0;
    let hi = fs.length - 1;
    let best: AgentFrame | null = null;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const f = fs[mid]!;
      if (f.tick <= tick) {
        best = f;
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return best;
  }

  /** Frame immediately before the given one in the buffer. */
  before(frame: AgentFrame): AgentFrame | null {
    const i = this.frames.indexOf(frame);
    return i > 0 ? this.frames[i - 1]! : null;
  }

  /** Last n frames ending at `frame` (inclusive), oldest first. */
  window(frame: AgentFrame, n: number): AgentFrame[] {
    const i = this.frames.lastIndexOf(frame);
    if (i < 0) return [frame];
    return this.frames.slice(Math.max(0, i - n + 1), i + 1);
  }

  get memoryBytes(): number {
    return this.bytes;
  }
}
