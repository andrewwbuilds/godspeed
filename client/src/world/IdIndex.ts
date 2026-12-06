import type { ReadonlyNumArray } from '../domain/types';

/** Open-addressing int32 id -> index map. ~10x faster to build than Map for 50k ids. */
export class IdIndex {
  private readonly keys: Int32Array;
  private readonly vals: Int32Array;
  private readonly mask: number;

  constructor(ids: ReadonlyNumArray, count: number) {
    let size = 16;
    while (size < count * 2) size <<= 1;
    this.mask = size - 1;
    this.keys = new Int32Array(size).fill(-2147483648);
    this.vals = new Int32Array(size);
    for (let i = 0; i < count; i++) this.set(ids[i]!, i);
  }

  private slot(id: number): number {
    let h = Math.imul(id, 0x9e3779b1) >>> 0;
    h ^= h >>> 16;
    return h & this.mask;
  }

  private set(id: number, index: number): void {
    let s = this.slot(id);
    while (this.keys[s] !== -2147483648 && this.keys[s] !== id) s = (s + 1) & this.mask;
    this.keys[s] = id;
    this.vals[s] = index;
  }

  get(id: number): number {
    let s = this.slot(id);
    for (;;) {
      const k = this.keys[s]!;
      if (k === id) return this.vals[s]!;
      if (k === -2147483648) return -1;
      s = (s + 1) & this.mask;
    }
  }
}

const cache = new WeakMap<object, IdIndex>();

/** Cached index for an immutable frame. */
export function indexOf(frame: { readonly ids: ReadonlyNumArray; readonly count: number }): IdIndex {
  let idx = cache.get(frame);
  if (!idx) {
    idx = new IdIndex(frame.ids, frame.count);
    cache.set(frame, idx);
  }
  return idx;
}
