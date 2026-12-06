import { useCallback, useEffect, useRef, useState } from 'react';
import { createApi, describeApiError } from './api';
import { branchFamily } from './control';
import type { BranchInfo, CapabilitiesOut, CheckpointInfo, InterventionRecord } from './generated/types';

export interface ControlSnapshot {
  capabilities: CapabilitiesOut | null;
  interventions: InterventionRecord[];
  checkpoints: CheckpointInfo[];
  branches: BranchInfo[];
  /** Map bounds from GET /worlds/{id}/config; needed to validate regions before the round trip. */
  bounds: { height: number; width: number };
  error: string | null;
  fetchedAt: number | null;
}

const EMPTY: ControlSnapshot = {
  capabilities: null,
  interventions: [],
  checkpoints: [],
  branches: [],
  bounds: { height: 64, width: 64 },
  error: null,
  fetchedAt: null,
};

/**
 * Reads the authoritative control surface for one server world: the advertised interventions,
 * the pending/applied records, its checkpoints and the branch tree. Polls while enabled; every
 * mutation still goes through the server's own POST endpoints, never through this cache.
 */
export function useWorldControl(
  worldId: number | null,
  opts: { enabled?: boolean; pollMs?: number; branchId?: string | null } = {},
): {
  data: ControlSnapshot;
  refresh: () => Promise<void>;
  loading: boolean;
} {
  const enabled = opts.enabled ?? true;
  const pollMs = opts.pollMs ?? 2000;
  const [data, setData] = useState<ControlSnapshot>(EMPTY);
  const [loading, setLoading] = useState(false);
  const alive = useRef(true);
  const timer = useRef<number | null>(null);

  const load = useCallback(async (): Promise<void> => {
    if (worldId == null) {
      setData(EMPTY);
      return;
    }
    setLoading(true);
    try {
      const api = createApi();
      const [capabilities, interventions, checkpoints, branches, config] = await Promise.all([
        api.capabilities(worldId),
        api.listInterventions(worldId),
        api.listCheckpoints(worldId),
        api.listBranches(),
        api.getConfig(worldId),
      ]);
      if (!alive.current) return;
      setData({
        capabilities,
        interventions,
        checkpoints,
        branches: branchFamily(branches, opts.branchId),
        bounds: { height: config.config.height ?? 64, width: config.config.width ?? 64 },
        error: null,
        fetchedAt: Date.now(),
      });
    } catch (e) {
      if (!alive.current) return;
      setData((prev) => ({ ...prev, error: describeApiError(e) }));
    } finally {
      if (alive.current) setLoading(false);
    }
  }, [worldId, opts.branchId]);

  useEffect(() => {
    alive.current = true;
    void load();
    if (!enabled || worldId == null) return () => {
      alive.current = false;
    };
    timer.current = window.setInterval(() => void load(), pollMs);
    return () => {
      alive.current = false;
      if (timer.current !== null) window.clearInterval(timer.current);
    };
  }, [load, enabled, pollMs, worldId]);

  return { data, refresh: load, loading };
}
