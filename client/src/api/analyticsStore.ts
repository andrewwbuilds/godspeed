import { useEffect, useRef } from 'react';
import { create } from 'zustand';
import { createApi, describeApiError } from './api';
import { fetchAnalytics, type AnalyticsKind, type DomainResponse } from './analytics';
import { useUi } from '../state/store';

export interface KindEntry {
  state: 'idle' | 'loading' | 'ok' | 'unavailable' | 'error';
  payload: unknown | null;
  reason: string | null;
  error: string | null;
  fetchedAt: number | null;
  elapsedS: number | null;
  dataLabel: string;
  mock: boolean;
}

const EMPTY: KindEntry = {
  state: 'idle',
  payload: null,
  reason: null,
  error: null,
  fetchedAt: null,
  elapsedS: null,
  dataLabel: '',
  mock: false,
};

interface AnalyticsState {
  worldId: number | null;
  branchId: string | null;
  entries: Record<AnalyticsKind, KindEntry>;
  setWorld: (worldId: number | null, branchId: string | null) => void;
  load: (kind: AnalyticsKind, branchId?: string | null) => Promise<void>;
}

const KINDS: AnalyticsKind[] = ['analytics', 'genealogy', 'communications', 'communities', 'technologies'];

function initialState(): Record<AnalyticsKind, KindEntry> {
  return Object.fromEntries(KINDS.map((k) => [k, EMPTY])) as Record<AnalyticsKind, KindEntry>;
}

export const useAnalytics = create<AnalyticsState>((set, get) => ({
  worldId: null,
  branchId: null,
  entries: initialState(),
  setWorld: (worldId, branchId) => {
    if (get().worldId === worldId && get().branchId === branchId) return;
    set({ worldId, branchId, entries: initialState() });
  },
  load: async (kind, branchId) => {
    const { worldId } = get();
    if (worldId === null) return;
    const branch = branchId === undefined ? get().branchId : branchId;
    set((s) => ({ entries: { ...s.entries, [kind]: { ...s.entries[kind], state: 'loading', error: null } } }));
    try {
      const res: DomainResponse<unknown> = await fetchAnalytics(createApi(), worldId, kind, branch);
      set((s) => ({
        entries: {
          ...s.entries,
          [kind]: {
            state: res.status,
            payload: res.payload,
            reason: res.reason,
            error: res.status === 'error' ? res.reason ?? 'analytics failed' : null,
            fetchedAt: res.fetchedAt,
            elapsedS: res.elapsedS,
            dataLabel: res.dataLabel,
            mock: res.mock,
          },
        },
      }));
    } catch (e) {
      set((s) => ({
        entries: { ...s.entries, [kind]: { ...s.entries[kind], state: 'error', error: describeApiError(e) } },
      }));
    }
  },
}));

/**
 * Load the given analytics domains for the attached world, refresh them when the branch changes,
 * and poll slowly while the caller stays mounted. Fetches live outside React state updates so a
 * running world keeps rendering at full rate.
 */
export function useAnalyticsData(kinds: AnalyticsKind[], opts: { pollMs?: number } = {}) {
  const worldId = useUi((s) => s.world?.id ?? null);
  const branchId = useUi((s) => s.world?.branchId ?? null);
  const key = kinds.join(',');
  const entries = useAnalytics((s) => s.entries);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    const store = useAnalytics.getState();
    store.setWorld(worldId, branchId);
    const loadAll = (): void => {
      if (worldId === null) return;
      for (const k of key.split(',') as AnalyticsKind[]) void useAnalytics.getState().load(k);
    };
    loadAll();
    if (timer.current) clearInterval(timer.current);
    timer.current = setInterval(loadAll, opts.pollMs ?? 20_000);
    return () => {
      if (timer.current) clearInterval(timer.current);
      timer.current = null;
    };
  }, [worldId, branchId, key, opts.pollMs]);

  return { worldId, branchId, entries };
}

export function refreshKinds(kinds: AnalyticsKind[]): void {
  for (const k of kinds) void useAnalytics.getState().load(k);
}
