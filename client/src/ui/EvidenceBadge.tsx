import { EvidenceIcon, type EvidenceLevel } from './EvidenceIcon';
import type { EvidenceLevel as ServerEvidence } from '../api/analytics';

export const SERVER_EVIDENCE: Record<ServerEvidence, { level: EvidenceLevel; label: string; short: string }> = {
  observed_event: { level: 'observed', label: 'observed event — recorded directly by the simulation', short: 'observed' },
  statistical_pattern: { level: 'statistical', label: 'statistical pattern — detected against a null model, not causally tested', short: 'statistical' },
  experimentally_validated: { level: 'validated', label: 'experimentally validated — survived controlled interventions', short: 'validated' },
  speculative: { level: 'speculative', label: 'speculative — hypothesis only, not tested', short: 'speculative' },
};

const UNKNOWN = { level: 'observed' as EvidenceLevel, label: 'evidence level not supplied by the payload', short: 'unlabeled' };

export function evidenceMeta(level: string | null | undefined): { level: EvidenceLevel; label: string; short: string; raw: string | null } {
  if (!level) return { ...UNKNOWN, raw: null };
  const m = SERVER_EVIDENCE[level as ServerEvidence];
  return m ? { ...m, raw: level } : { ...UNKNOWN, raw: level };
}

/** A finding's evidence level exactly as the analytics payload states it. */
export function EvidenceBadge({ level, nUnits, unit }: { level: string | null | undefined; nUnits?: number | null; unit?: string | null }) {
  const m = evidenceMeta(level);
  return (
    <span className={`ev-badge ev-badge-${m.level}`} title={m.label} data-testid="evidence-badge" data-level={m.raw ?? 'none'}>
      <EvidenceIcon level={m.level} size={10} />
      <span className="ev-badge-text">{m.short}</span>
      {nUnits != null && (
        <span className="ev-badge-n" title={`n = ${nUnits} independent ${unit ?? 'units'}`}>
          n={nUnits} {unit ?? ''}
        </span>
      )}
    </span>
  );
}

/** For descriptive aggregates that carry no evidence level of their own. */
export function DescriptiveBadge({ label = 'descriptive' }: { label?: string }) {
  return (
    <span className="ev-badge ev-badge-descriptive" title="Descriptive summary of recorded rows. No null model or intervention supports a stronger claim.">
      {label}
    </span>
  );
}

export function NotDetectedBadge({ outcome }: { outcome?: string | null }) {
  if (outcome !== 'not_detected') return null;
  return (
    <span className="ev-badge ev-badge-none" title="The test did not detect its target; the null model was not rejected.">
      not detected
    </span>
  );
}
