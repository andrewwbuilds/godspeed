import { describe, expect, it } from 'vitest';
import {
  branchFamily,
  branchTree,
  buildIntervention,
  defaultParams,
  describeIntervention,
  draftFor,
  originLabel,
  policyModeLabel,
} from './control';
import type { BranchInfo, InterventionSpecOut } from './generated/types';

const spec = (over: Partial<InterventionSpecOut> = {}): InterventionSpecOut => ({
  intervention_type: 'add_resource',
  description: 'Add food',
  region: 'optional',
  parameters: { amount: { kind: 'number', description: 'per cell', required: true, minimum: 0, maximum: 5 } },
  ...over,
});

const draft = (over: Partial<ReturnType<typeof draftFor>> = {}) => ({ ...draftFor(spec(), { height: 24, width: 24 }), ...over });

describe('buildIntervention', () => {
  it('shapes a valid request with a region and explicit tick', () => {
    const res = buildIntervention(spec(), draft({ region: { r0: '1', c0: '2', r1: '4', c1: '6' }, params: { amount: '2.5' }, scheduledTick: '12' }), {
      height: 24,
      width: 24,
    });
    expect(res).toEqual({
      ok: true,
      request: { intervention_type: 'add_resource', region: [1, 2, 4, 6], parameters: { amount: 2.5 }, scheduled_tick: 12 },
    });
  });

  it('sends a null region for whole-world requests and a null tick for the next boundary', () => {
    const res = buildIntervention(spec(), draft({ wholeWorld: true, params: { amount: '1' } }), { height: 24, width: 24 });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.request.region).toBeNull();
      expect(res.request.scheduled_tick).toBeNull();
      expect(res.request.parameters).toEqual({ amount: 1 });
    }
  });

  it('rejects out-of-range numbers, non-integers and unknown enum choices', () => {
    expect(buildIntervention(spec(), draft({ params: { amount: '9' } }), { height: 24, width: 24 })).toEqual({ ok: false, error: 'amount must be ≤ 5' });
    const intSpec = spec({ parameters: { n: { kind: 'integer', description: 'n', required: true, minimum: 1, maximum: 3 } } });
    expect(buildIntervention(intSpec, draft({ params: { n: '1.5' } }), { height: 24, width: 24 })).toEqual({ ok: false, error: 'n must be a whole number' });
    const enumSpec = spec({ parameters: { terrain: { kind: 'enum', description: 't', required: true, choices: ['floor', 'wall'] } } });
    expect(buildIntervention(enumSpec, draft({ params: { terrain: 'grass' } }), { height: 24, width: 24 })).toEqual({ ok: false, error: 'terrain must be one of floor, wall' });
  });

  it('requires a region when the spec does and rejects inverted or out-of-map regions', () => {
    const required = spec({ region: 'required' });
    const inverted = buildIntervention(required, draft({ wholeWorld: true, params: { amount: '1' }, region: { r0: '5', c0: '0', r1: '2', c1: '4' } }), { height: 24, width: 24 });
    expect(inverted).toEqual({ ok: false, error: 'region must satisfy 0 ≤ row0 < row1 ≤ 24 and 0 ≤ col0 < c1 ≤ 24' });
    const outside = buildIntervention(required, draft({ params: { amount: '1' }, region: { r0: '0', c0: '0', r1: '30', c1: '4' } }), { height: 24, width: 24 });
    expect(outside.ok).toBe(false);
  });
});

describe('defaults and descriptions', () => {
  it('prefills defaults and first enum choice', () => {
    const s = spec({ parameters: { a: { kind: 'number', description: '', required: true, default: 1.5 }, b: { kind: 'enum', description: '', required: true, choices: ['floor', 'wall'] } } });
    expect(defaultParams(s)).toEqual({ a: '1.5', b: 'floor' });
  });

  it('renders parameters and region in one line', () => {
    expect(describeIntervention({ intervention_type: 'set_terrain', parameters: { terrain: 'wall' }, region: [0, 0, 2, 2] })).toBe('set_terrain [0,0,2,2] terrain=wall');
  });
});

const branch = (id: string, over: Partial<BranchInfo> = {}): BranchInfo => ({
  branch_id: id,
  world_id: 1,
  name: id,
  parent_branch_id: null,
  parent_checkpoint_id: null,
  fork_tick: 0,
  created_at: 1,
  experiment_id: null,
  seed: 0,
  config_hash: 'h',
  policy_mode: 'frozen',
  checkpoints: [],
  interventions: [],
  children: [],
  live: false,
  mock: true,
  data_label: 'SYNTHETIC',
  ...over,
});

describe('branch helpers', () => {
  const branches = [
    branch('root', { children: ['a', 'b'] }),
    branch('a', { parent_branch_id: 'root', fork_tick: 10, children: ['a1'] }),
    branch('a1', { parent_branch_id: 'a', fork_tick: 20 }),
    branch('b', { parent_branch_id: 'root', fork_tick: 12 }),
    branch('other', { world_id: 9 }),
  ];

  it('flattens the forest depth first and treats orphaned parents as roots', () => {
    const rows = branchTree([branches[2]!, branches[1]!, branches[0]!, branches[3]!]);
    expect(rows.map((r) => [r.branch.branch_id, r.depth])).toEqual([
      ['root', 0],
      ['a', 1],
      ['a1', 2],
      ['b', 1],
    ]);
    expect(branchTree([branches[2]!]).map((r) => r.depth)).toEqual([0]);
  });

  it('keeps the connected world family only', () => {
    expect(branchFamily(branches, 'a1').map((b) => b.branch_id)).toEqual(['root', 'a', 'a1', 'b']);
    expect(branchFamily(branches, null)).toHaveLength(5);
  });

  it('labels the origin checkpoint and the policy mode', () => {
    expect(originLabel(branch('x'), [])).toBe('root timeline');
    expect(originLabel(branch('x', { parent_checkpoint_id: 'ck-1' }), [{ checkpoint_id: 'ck-1', label: 'before', tick: 42 }])).toBe(
      'checkpoint before @ t42',
    );
    expect(policyModeLabel('continued_learning')).toBe('continued learning');
    expect(policyModeLabel('frozen')).toBe('frozen policy');
  });
});
