import type { GodseedApi } from './generated/client';

export type AnalyticsKind =
  | 'analytics'
  | 'genealogy'
  | 'communications'
  | 'communities'
  | 'technologies';

/** Server evidence levels. Displayed verbatim; never promoted by the client. */
export type EvidenceLevel =
  | 'observed_event'
  | 'statistical_pattern'
  | 'experimentally_validated'
  | 'speculative';

export interface EffectSize {
  name?: string;
  value?: number | null;
  ci_low?: number | null;
  ci_high?: number | null;
  ci_level?: number;
  ci_method?: string;
}

export interface StatTest {
  test?: string;
  statistic_name?: string;
  statistic?: number | null;
  null_model?: string;
  n_units?: number | null;
  unit?: string;
  p_value?: number | null;
  alpha?: number | null;
  effect_size?: EffectSize | null;
  n_permutations?: number | null;
  alternative?: string;
  p_adjusted?: number | null;
  per_unit_p?: number[] | null;
}

export interface Provenance {
  world_ids?: number[];
  tick_range?: [number, number] | null;
  branch_id?: string | null;
  experiment_id?: string | null;
  seeds?: number[];
  config_hash?: string | null;
  sim_version?: string | null;
  policy_version?: string | null;
  analysis_version?: string | null;
}

export interface Finding {
  id?: string;
  domain?: string;
  kind?: string;
  claim?: string;
  evidence_level?: EvidenceLevel;
  outcome?: 'detected' | 'not_detected' | string;
  data_label?: string;
  provenance?: Provenance;
  tests?: StatTest[];
  experiment?: Record<string, unknown> | null;
  events?: Array<Record<string, unknown>>;
  metrics?: Record<string, unknown>;
  limitations?: string[];
  validation_hooks?: Array<Record<string, unknown>>;
}

export interface PipelineResult {
  data_label?: string;
  findings?: Finding[];
  validation_requests?: Array<Record<string, unknown>>;
  stage_seconds?: Record<string, number>;
  skipped?: Record<string, string>;
  multiple_comparisons?: string;
}

export interface CivilizationDimension {
  name: string;
  definition?: string;
  status: 'available' | 'unavailable' | string;
  value: number | null;
  ci95?: [number | null, number | null];
  per_world?: Record<string, number | null>;
  evidence_level?: EvidenceLevel | null;
  source?: string | null;
  reason?: string | null;
}

export interface CivilizationComposite {
  label?: string;
  weights?: Record<string, number>;
  coverage?: number;
  missing?: string[];
  value?: number | null;
  ci95?: [number | null, number | null];
  note?: string;
}

export interface CivilizationDashboard {
  label?: string;
  data_label?: string;
  dimensions?: CivilizationDimension[];
  composite?: CivilizationComposite;
}

export interface AnalyticsPayload {
  pipeline?: PipelineResult;
  civilization?: CivilizationDashboard;
}

export interface GenealogyWorld {
  world_id: number;
  n_agents?: number;
  n_founders?: number;
  max_generation?: number;
  living_at_end?: number;
  n_lineages?: number;
  n_extinct?: number;
}

export interface LineageRow {
  world_id: number;
  root_id: number;
  size: number;
  living: number;
  max_generation: number;
  founding_tick: number;
  extinct: boolean;
  extinction_tick: number | null;
  last_death_agent?: number | null;
  persistence: number;
}

export interface GenealogyPayload {
  domain?: string;
  status?: string;
  data_label?: string;
  evidence_level?: EvidenceLevel;
  n_agents?: number;
  end_tick?: number;
  worlds?: GenealogyWorld[];
  lineages?: LineageRow[];
  findings?: Finding[];
}

export interface CommunityWorld {
  world_id: number;
  n_agents?: number;
  n_edges?: number;
  n_interactions?: number;
  n_communities?: number;
  modularity?: number | null;
  edge_reciprocity?: number | null;
  weighted_reciprocity?: number | null;
  high_centrality_agents?: number[];
}

export interface CommunitiesPayload {
  domain?: string;
  data_label?: string;
  n_worlds?: number;
  worlds?: CommunityWorld[];
  persistence?: Array<Record<string, unknown>>;
  temporal?: Array<Record<string, unknown>>;
  findings?: Record<string, { status?: string; reason?: string; claim?: string; evidence_level?: EvidenceLevel }>;
  wording?: string;
}

export interface SymbolStats {
  n_messages?: number;
  n_senders?: number;
  frequencies?: Record<string, number>;
  entropy_bits_mm?: number | null;
  entropy_bits_plugin?: number | null;
}

export interface CommunicationPayload {
  status?: string;
  data_label?: string;
  symbols?: { n_messages?: number; per_world?: Record<string, SymbolStats> };
  conditional?: Record<string, unknown>;
  sender_receiver_graph?: { edges?: Array<Record<string, unknown>>; n_edges?: number };
  response_latency?: { status?: string; reason?: string };
  temporal?: {
    circular_null?: Finding;
    iid_null?: Finding;
    autocorrelation_sensitive?: boolean;
    mean_bigram_mi_bits?: number | null;
    mean_autocorrelation_time?: number | null;
  };
  cue?: { status?: string; reason?: string; estimator?: string; cic_note?: string; requires_policy_reevaluation?: boolean; per_world?: Record<string, unknown>; aggregate?: Record<string, unknown> };
  cross_population?: { status?: string; reason?: string };
  findings?: Finding[];
}

export interface AssemblyDesign {
  design_id: string;
  n_assemblies: number;
  n_worlds: number;
  max_per_world?: number;
  worlds?: number[];
  n_parts: number;
  n_types: number;
  n_edges: number;
  n_cycles: number;
  mean_lifetime?: number | null;
  n_build_sequences?: number | null;
  recurring: boolean;
  cross_world: boolean;
}

export interface TechnologyWorld {
  world_id: number;
  n_assemblies?: number;
  n_designs?: number;
  mean_parts?: number;
  max_parts?: number;
  mean_cycles?: number;
  median_lifetime?: number | null;
  frac_censored?: number;
}

export interface TechnologiesPayload {
  domain?: string;
  status?: string;
  data_label?: string;
  n_assemblies?: number;
  worlds?: TechnologyWorld[];
  designs?: AssemblyDesign[];
  duplicates?: Array<{ world_id: number; design_id: string; assembly_ids: number[]; n: number }>;
  findings?: Finding[];
  unavailable?: string[];
}

export interface DomainResponse<T> {
  kind: AnalyticsKind;
  status: 'ok' | 'unavailable' | 'error';
  /** Parsed domain payload when status === 'ok'. */
  payload: T | null;
  /** Server-provided reason for unavailable/error; never invented client-side. */
  reason: string | null;
  /** Evidence legend as returned by the analytics envelope (empty if the server sends none). */
  evidenceLegend: Record<string, string>;
  dataLabel: string;
  mock: boolean;
  elapsedS: number | null;
  fetchedAt: number;
}

interface RawEnvelope {
  world_id: number;
  branch_id: string;
  kind: string;
  status: 'ok' | 'unavailable' | 'error';
  reason?: string | null;
  result?: {
    schema?: string;
    status?: string;
    reason?: string | null;
    data_label?: string;
    evidence_legend?: Record<string, string>;
    elapsed_s?: number;
    result?: unknown;
    error?: { code?: string; message?: string };
  } | null;
  mock: boolean;
  data_label: string;
}

export async function fetchAnalytics<T>(
  api: GodseedApi,
  worldId: number,
  kind: AnalyticsKind,
  branchId?: string | null,
): Promise<DomainResponse<T>> {
  const query = branchId ? { branch_id: branchId } : undefined;
  const raw = (await (kind === 'analytics'
    ? api.getAnalytics(worldId, query)
    : kind === 'genealogy'
      ? api.getGenealogy(worldId, query)
      : kind === 'communications'
        ? api.getCommunications(worldId, query)
        : kind === 'communities'
          ? api.getCommunities(worldId, query)
          : api.getTechnologies(worldId, query))) as RawEnvelope;
  const inner = raw.result;
  const status = (inner?.status ?? raw.status) as DomainResponse<T>['status'];
  let reason = inner?.reason ?? raw.reason ?? null;
  if (status === 'error' && inner?.error?.message) reason = inner.error.message;
  const payload = status === 'ok' ? ((inner?.result ?? null) as T | null) : null;
  return {
    kind,
    status,
    payload,
    reason,
    evidenceLegend: inner?.evidence_legend ?? {},
    dataLabel: inner?.data_label ?? raw.data_label ?? '',
    mock: raw.mock,
    elapsedS: inner?.elapsed_s ?? null,
    fetchedAt: Date.now(),
  };
}

export function findingsOf(res: DomainResponse<unknown> | undefined | null): Finding[] {
  const p = res?.payload as { findings?: Finding[] } | null | undefined;
  const findings = p?.findings;
  return Array.isArray(findings) ? findings : [];
}
