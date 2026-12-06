import { describe, expect, it } from 'vitest';
import type { WorldInfo } from './generated/types';
import { toWorldSession } from './worldSession';

const base: WorldInfo = {
  world_id: 3,
  name: 'ckpt',
  branch_id: 'main',
  state: 'running' as WorldInfo['state'],
  tick: 12,
  tick_rate_hz: 10,
  population: 128,
  adapter: 'mock_jax',
  policy: 'checkpoint:exp1-food-collection-gru',
  policy_mode: 'frozen',
  seed: 1,
  config_hash: 'abc',
  experiment_id: null,
  mock: true,
  data_label: 'SYNTHETIC',
  sim_version: 'mocks-gridworld@contract-0.1.0',
  created_at: 0,
  error: null,
  parent_checkpoint_id: null,
  stats: {
    ticks_total: 12,
    ticks_per_second: 10,
    last_tick_ms: 4,
    stream_clients: 0,
    stream_seq: 3,
    stream_messages: 3,
    stream_bytes: 100,
    dropped_messages: 0,
    keyframes_sent: 1,
    pending_interventions: 0,
    events_stored: 0,
  },
};

describe('world metadata carried into the provenance strip', () => {
  it('marks a frozen trained checkpoint as trained, not a baseline', () => {
    const w = toWorldSession({
      ...base,
      policy_info: {
        policy_id: 'learning.checkpoint:exp1-food-collection-gru',
        kind: 'trained',
        version: 'exp1-shared-gru@update60',
        is_baseline: false,
        supports_learning: false,
        learning_enabled: false,
        notes: 'FROZEN TRAINED POLICY',
        checkpoint_ref: 'checkpoint:exp1-food-collection-gru',
        metadata: { hidden_size: 128 },
      },
    });
    expect(w.policyKind).toBe('trained');
    expect(w.policyIsBaseline).toBe(false);
    expect(w.policyVersion).toBe('exp1-shared-gru@update60');
    expect(w.policy).toBe('checkpoint:exp1-food-collection-gru');
  });

  it('treats an old server without policy_info as a labelled baseline', () => {
    const w = toWorldSession(base);
    expect(w.policyKind).toBe('baseline_random');
    expect(w.policyIsBaseline).toBe(true);
  });
});
