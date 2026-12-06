import { createApi, describeApiError } from './api';
import { fetchAnalytics, type AnalyticsPayload, type CivilizationDimension, type GenealogyPayload } from './analytics';
import type { BranchInfo } from './generated/types';
import { lineageFieldIndex, lineageShares, parseSnapshotRow, resourceMean, type LineageShare, type SeriesPoint, type StoredSnapshot } from './replay';

/**
 * Metrics for one branch at comparison time. Every value comes from a server endpoint or is
 * derived from stored rows; a missing source is `null` with a `reason`, never zero.
 */
export interface BranchMetrics {
  branch: BranchInfo;
  worldTick: number | null;
  worldState: string | null;
  population: number | null;
  snapshotCount: number;
  latest: StoredSnapshot | null;
  resourceNow: number | null;
  resourceSeries: SeriesPoint[];
  populationSeries: SeriesPoint[];
  lineages: LineageShare[] | null;
  composite: number | null;
  coverage: number | null;
  compositeLabel: string;
  dimensions: CivilizationDimension[];
  analyticsStatus: 'ok' | 'unavailable' | 'error' | 'none';
  analyticsReason: string | null;
  genealogyStatus: 'ok' | 'unavailable' | 'error' | 'none';
  genealogyReason: string | null;
  livingLineages: number | null;
  livingAgents: number | null;
  reasons: string[];
  latencyMs: { world: number; snapshots: number; analytics: number; genealogy: number };
  error: string | null;
}

const SERIES_POINTS = 300;

async function snapshotSeries(
  worldId: number,
  branchId: string,
): Promise<{ count: number; latest: StoredSnapshot | null; series: SeriesPoint[]; population: SeriesPoint[] }> {
  const api = createApi();
  const first = await api.history(worldId, 'snapshots', { branch_id: branchId, limit: 1 });
  const total = first.total;
  if (total === 0) return { count: 0, latest: null, series: [], population: [] };
  const tail = await api.history(worldId, 'snapshots', {
    branch_id: branchId,
    limit: SERIES_POINTS,
    offset: Math.max(0, total - SERIES_POINTS),
  });
  const snaps = tail.rows
    .map(parseSnapshotRow)
    .filter((s): s is StoredSnapshot => s !== null)
    .sort((a, b) => a.tick - b.tick);
  const series: SeriesPoint[] = snaps.map((s) => ({ tick: s.tick, value: resourceMean(s) }));
  const population = snaps.map((s) => ({ tick: s.tick, value: s.population }));
  return { count: total, latest: snaps.at(-1) ?? null, series, population };
}

export async function branchMetrics(branch: BranchInfo): Promise<BranchMetrics> {
  // A fork's branch record carries its own world id; every read goes through that world so the
  // server's segment check (world -> branch) is satisfied.
  const worldId = branch.world_id;
  const api = createApi();
  const reasons: string[] = [];
  const latencyMs = { world: 0, snapshots: 0, analytics: 0, genealogy: 0 };
  let worldTick: number | null = null;
  let worldState: string | null = null;
  let population: number | null = null;
  let snapshotCount = 0;
  let latest: StoredSnapshot | null = null;
  let resourceSeries: SeriesPoint[] = [];
  let populationSeries: SeriesPoint[] = [];
  let dimensions: CivilizationDimension[] = [];
  let composite: number | null = null;
  let coverage: number | null = null;
  let compositeLabel = '';
  let analyticsStatus: BranchMetrics['analyticsStatus'] = 'none';
  let analyticsReason: string | null = null;
  let genealogyStatus: BranchMetrics['genealogyStatus'] = 'none';
  let genealogyReason: string | null = null;
  let livingLineages: number | null = null;
  let livingAgents: number | null = null;
  let error: string | null = null;

  const t0 = performance.now();
  try {
    const w = await api.getWorld(branch.world_id);
    worldTick = w.tick;
    worldState = w.state;
    population = w.population;
  } catch (e) {
    reasons.push(`branch world ${branch.world_id} is not live (${describeApiError(e)}); its stored rows are still compared`);
  } finally {
    latencyMs.world = performance.now() - t0;
  }

  const t1 = performance.now();
  try {
    const snaps = await snapshotSeries(worldId, branch.branch_id);
    snapshotCount = snaps.count;
    latest = snaps.latest;
    resourceSeries = snaps.series;
    populationSeries = snaps.population;
    if (snaps.count === 0) {
      reasons.push('no stored snapshots for this branch (telemetry.snapshot_every = 0 at world creation)');
    }
  } catch (e) {
    reasons.push(`stored snapshots unavailable: ${describeApiError(e)}`);
  } finally {
    latencyMs.snapshots = performance.now() - t1;
  }

  const t2 = performance.now();
  const analytics = await fetchAnalytics<AnalyticsPayload>(api, worldId, 'analytics', branch.branch_id);
  latencyMs.analytics = performance.now() - t2;
  analyticsStatus = analytics.status;
  analyticsReason = analytics.reason;
  if (analytics.status === 'ok') {
    const civ = analytics.payload?.civilization;
    dimensions = civ?.dimensions ?? [];
    composite = civ?.composite?.value ?? null;
    coverage = civ?.composite?.coverage ?? null;
    compositeLabel = civ?.composite?.label ?? '';
    if (!civ) reasons.push('analytics payload carried no civilization dashboard');
  }

  const t3 = performance.now();
  const genealogy = await fetchAnalytics<GenealogyPayload>(api, worldId, 'genealogy', branch.branch_id);
  latencyMs.genealogy = performance.now() - t3;
  genealogyStatus = genealogy.status;
  genealogyReason = genealogy.reason;
  if (genealogy.status === 'ok') {
    const g = genealogy.payload as GenealogyPayload | null;
    const world = g?.worlds?.find((w) => w.world_id === branch.world_id);
    livingAgents = world?.living_at_end ?? null;
    const lineages = g?.lineages ?? [];
    livingLineages = lineages.filter((l) => l.living > 0).length || null;
  }

  let visualFields: string[] = [];
  try {
    visualFields = (await api.capabilities(worldId)).agent_visual_fields;
  } catch {
    reasons.push('capabilities unavailable; visual field layout unknown, so lineage shares are not read');
  }
  const lineageIndex = lineageFieldIndex(visualFields);
  const shares = lineageShares(latest, lineageIndex);
  if (shares) {
    // Observed from the branch's newest stored snapshot: distinct lineage ids among living agents.
    livingLineages = shares.filter((l) => l.lineage >= 0).length;
  } else if (livingLineages == null && genealogyStatus === 'ok') {
    reasons.push('lineage shares need a stored snapshot; genealogy rows are on their own analysis tick');
  }
  return {
    branch,
    worldTick,
    worldState,
    population,
    snapshotCount,
    latest,
    resourceNow: resourceMean(latest),
    resourceSeries,
    populationSeries,
    lineages: shares,
    composite,
    coverage,
    compositeLabel,
    dimensions,
    analyticsStatus,
    analyticsReason,
    genealogyStatus,
    genealogyReason,
    livingLineages,
    livingAgents,
    reasons,
    latencyMs,
    error,
  };
}
