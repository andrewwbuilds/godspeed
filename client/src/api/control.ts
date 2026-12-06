import type {
  BranchInfo,
  CapabilitiesOut,
  CheckpointInfo,
  InterventionRecord,
  InterventionRequest,
  InterventionSpecOut,
  ParamSpecOut,
} from './generated/types';

/**
 * Client-side helpers for the authoritative intervention, checkpoint and branch endpoints.
 * Nothing here mutates world state: every intervention is shaped into a request body and the
 * server (GET /worlds/{id}/capabilities + POST /worlds/{id}/interventions) is the validator.
 */

export interface ParsedRegion {
  r0: string;
  c0: string;
  r1: string;
  c1: string;
}

export interface InterventionDraft {
  interventionType: string;
  /** Whole world when the spec's region is optional and this is checked (or when region is none). */
  wholeWorld: boolean;
  region: ParsedRegion;
  params: Record<string, string>;
  /** Empty string = next tick boundary. */
  scheduledTick: string;
}

export function defaultParams(spec: InterventionSpecOut): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [name, p] of Object.entries(spec.parameters)) {
    out[name] = p.default == null ? (p.choices?.[0] != null ? String(p.choices[0]) : '') : String(p.default);
  }
  return out;
}

export function draftFor(spec: InterventionSpecOut, mapSize: { height: number; width: number }): InterventionDraft {
  return {
    interventionType: spec.intervention_type,
    wholeWorld: spec.region === 'none',
    region: { r0: '0', c0: '0', r1: String(Math.min(checkSize(mapSize.height), 16)), c1: String(Math.min(checkSize(mapSize.width), 16)) },
    params: defaultParams(spec),
    scheduledTick: '',
  };
}

function checkSize(n: number): number {
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 1;
}

export type BuildResult =
  | { ok: true; request: InterventionRequest }
  | { ok: false; error: string };

function parseParam(name: string, spec: ParamSpecOut, raw: string): { value: number | string } | { error: string } {
  if (spec.kind === 'enum') {
    const choices = spec.choices ?? [];
    const match = choices.find((c) => String(c) === raw.trim());
    if (match === undefined) return { error: `${name} must be one of ${choices.map(String).join(', ')}` };
    return { value: match };
  }
  const n = Number(raw);
  if (raw.trim() === '' || !Number.isFinite(n)) return { error: `${name} must be a number` };
  if (spec.kind === 'integer' && !Number.isInteger(n)) return { error: `${name} must be a whole number` };
  if (spec.minimum != null && n < spec.minimum) return { error: `${name} must be ≥ ${spec.minimum}` };
  if (spec.maximum != null && n > spec.maximum) return { error: `${name} must be ≤ ${spec.maximum}` };
  return { value: n };
}

/**
 * Validate a draft against the server's own capability spec so the form can explain a rejection
 * before the round trip. The server re-validates everything; this never replaces that check.
 */
export function buildIntervention(
  spec: InterventionSpecOut,
  draft: InterventionDraft,
  bounds: { height: number; width: number },
): BuildResult {
  const parameters: Record<string, number | string> = {};
  for (const [name, p] of Object.entries(spec.parameters)) {
    const res = parseParam(name, p, draft.params[name] ?? '');
    if ('error' in res) return { ok: false, error: res.error };
    parameters[name] = res.value;
  }
  let region: [number, number, number, number] | null = null;
  if (spec.region !== 'none' && !(spec.region === 'optional' && draft.wholeWorld)) {
    const nums = [draft.region.r0, draft.region.c0, draft.region.r1, draft.region.c1].map(Number);
    if (nums.some((n) => !Number.isInteger(n))) return { ok: false, error: 'region needs four whole numbers (row0, col0, row1, col1)' };
    const [r0, c0, r1, c1] = nums as [number, number, number, number];
    if (!(0 <= r0 && r0 < r1 && r1 <= bounds.height && 0 <= c0 && c0 < c1 && c1 <= bounds.width)) {
      return {
        ok: false,
        error: `region must satisfy 0 ≤ row0 < row1 ≤ ${bounds.height} and 0 ≤ col0 < c1 ≤ ${bounds.width}`,
      };
    }
    region = [r0, c0, r1, c1];
  }
  let scheduled: number | null = null;
  if (draft.scheduledTick.trim() !== '') {
    const t = Number(draft.scheduledTick);
    if (!Number.isInteger(t) || t < 0) return { ok: false, error: 'scheduled tick must be a whole tick ≥ 0' };
    scheduled = t;
  }
  return {
    ok: true,
    request: {
      intervention_type: spec.intervention_type,
      region,
      parameters,
      scheduled_tick: scheduled,
    },
  };
}

/** One-line rendering of a record's parameters and region, used in the pending list and labels. */
export function describeIntervention(r: {
  intervention_type: string;
  parameters: Record<string, unknown>;
  region?: unknown[] | null;
}): string {
  const params = Object.entries(r.parameters)
    .map(([k, v]) => `${k}=${String(v)}`)
    .join(' ');
  const region = Array.isArray(r.region) ? ` [${r.region.join(',')}]` : '';
  return `${r.intervention_type}${region}${params ? ` ${params}` : ''}`;
}

export function interventionTick(r: InterventionRecord): number | null {
  return r.applied_tick ?? r.requested_tick;
}

export function branchLabel(b: BranchInfo): string {
  return b.name?.trim() ? b.name : b.branch_id;
}

export function originLabel(b: BranchInfo, checkpoints: { checkpoint_id: string; label: string | null; tick: number }[]): string {
  if (!b.parent_checkpoint_id) return 'root timeline';
  const ck = checkpoints.find((c) => c.checkpoint_id === b.parent_checkpoint_id);
  return ck ? `checkpoint ${ck.label ?? ck.checkpoint_id.slice(0, 10)} @ t${ck.tick}` : `checkpoint ${b.parent_checkpoint_id.slice(0, 10)}`;
}

export function policyModeLabel(mode: string): string {
  return mode === 'continued_learning' ? 'continued learning' : 'frozen policy';
}

export interface BranchTreeRow {
  branch: BranchInfo;
  depth: number;
}

/** Flat depth-first order of the branch forest, roots first. Deleted parents leave orphans at depth 0. */
export function branchTree(branches: BranchInfo[]): BranchTreeRow[] {
  const ids = new Set(branches.map((b) => b.branch_id));
  const byParent = new Map<string | null, BranchInfo[]>();
  for (const b of branches) {
    const parent = b.parent_branch_id && ids.has(b.parent_branch_id) ? b.parent_branch_id : null;
    const list = byParent.get(parent) ?? [];
    list.push(b);
    byParent.set(parent, list);
  }
  for (const list of byParent.values()) list.sort((a, b) => a.fork_tick - b.fork_tick || a.created_at - b.created_at);
  const out: BranchTreeRow[] = [];
  const walk = (parent: string | null, depth: number): void => {
    for (const b of byParent.get(parent) ?? []) {
      out.push({ branch: b, depth });
      walk(b.branch_id, depth + 1);
    }
  };
  walk(null, 0);
  return out;
}

/**
 * Branches of the connected world's family. GET /branches lists every branch on the server, and a
 * fork's branch record carries its own (child) world id, so the family is found by walking from the
 * current branch to its root and collecting that root's descendants.
 */
export function branchFamily(branches: BranchInfo[], current: string | null | undefined): BranchInfo[] {
  if (!current) return branches;
  const byId = new Map(branches.map((b) => [b.branch_id, b]));
  if (!byId.has(current)) return branches;
  let root = byId.get(current)!;
  const seen = new Set<string>([root.branch_id]);
  while (root.parent_branch_id && byId.has(root.parent_branch_id) && !seen.has(root.parent_branch_id)) {
    root = byId.get(root.parent_branch_id)!;
    seen.add(root.branch_id);
  }
  const family: BranchInfo[] = [];
  const walk = (id: string): void => {
    const b = byId.get(id);
    if (!b) return;
    family.push(b);
    for (const child of b.children) walk(child);
  };
  walk(root.branch_id);
  return family.length > 0 ? family : branches;
}

export function interventionTypesOf(b: BranchInfo): string[] {
  return b.interventions
    .map((iv) => (typeof iv.intervention_type === 'string' ? iv.intervention_type : ''))
    .filter((t) => t !== '');
}

/** Name of the capability spec a UI should offer, or null when the server does not advertise it. */
export function advertised(specs: InterventionSpecOut[], name: string): InterventionSpecOut | null {
  return specs.find((s) => s.intervention_type === name) ?? null;
}

export type { BranchInfo, CapabilitiesOut, CheckpointInfo, InterventionRecord, InterventionSpecOut };
