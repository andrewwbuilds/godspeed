import type { BirthRecord } from '../domain/types';

/** Parent/child graph built only from observed BirthEvents (contracts BirthEvent). */
export class Genealogy {
  private parent = new Map<number, number | null>();
  private children = new Map<number, number[]>();
  private bornAt = new Map<number, number>();
  private deaths = new Map<number, { tick: number; cause: string; lineage: number }>();

  addBirth(b: BirthRecord): void {
    if (this.parent.has(b.offspringId)) return;
    this.parent.set(b.offspringId, b.parentId);
    this.bornAt.set(b.offspringId, b.tick);
    if (b.parentId !== null) {
      const list = this.children.get(b.parentId);
      if (list) list.push(b.offspringId);
      else this.children.set(b.parentId, [b.offspringId]);
    }
  }

  addDeath(id: number, tick: number, cause: string, lineage: number): void {
    if (!this.deaths.has(id)) this.deaths.set(id, { tick, cause, lineage });
  }

  /** undefined = birth not observed by this client (e.g. initial population or joined late). */
  parentOf(id: number): number | null | undefined {
    return this.parent.get(id);
  }

  birthTick(id: number): number | undefined {
    return this.bornAt.get(id);
  }

  childrenOf(id: number): readonly number[] {
    return this.children.get(id) ?? [];
  }

  death(id: number): { tick: number; cause: string; lineage: number } | undefined {
    return this.deaths.get(id);
  }

  /** Number of observed descendants (BFS over observed births). */
  descendantCount(id: number, limit = 100_000): number {
    let count = 0;
    const stack = [...this.childrenOf(id)];
    while (stack.length > 0 && count < limit) {
      const c = stack.pop()!;
      count++;
      for (const g of this.childrenOf(c)) stack.push(g);
    }
    return count;
  }

  /** Observed ancestry chain, nearest first; stops where the birth was not observed. */
  ancestors(id: number, limit = 64): number[] {
    const out: number[] = [];
    let cur = this.parent.get(id);
    while (cur !== undefined && cur !== null && out.length < limit) {
      out.push(cur);
      cur = this.parent.get(cur);
    }
    return out;
  }

  get size(): number {
    return this.parent.size;
  }
}
