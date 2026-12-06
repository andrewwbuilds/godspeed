import type { WorldInfo } from './generated/types';
import type { WorldSession } from '../state/store';

export function toWorldSession(w: WorldInfo): WorldSession {
  return {
    id: w.world_id,
    adapter: w.adapter,
    simVersion: w.sim_version,
    mock: w.mock,
    dataLabel: w.data_label,
    branchId: w.branch_id,
    seed: w.seed,
    policy: w.policy,
    policyMode: w.policy_mode,
    policyKind: w.policy_info?.kind ?? 'baseline_random',
    policyIsBaseline: w.policy_info?.is_baseline ?? true,
    policyVersion: w.policy_info?.version ?? 'unknown',
    name: w.name,
    configHash: w.config_hash,
  };
}
