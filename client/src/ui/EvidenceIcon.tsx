export type EvidenceLevel = 'observed' | 'statistical' | 'validated' | 'speculative';

export const EVIDENCE_LABELS: Record<EvidenceLevel, string> = {
  observed: 'Observed event — recorded directly by the simulation',
  statistical: 'Statistical pattern — detected by analysis, not causally tested',
  validated: 'Experimentally validated — survived controlled interventions',
  speculative: 'Speculative interpretation — hypothesis only',
};

/**
 * Evidence-level glyphs. Shape carries the meaning (colour is secondary) so the levels stay
 * distinguishable for colour-blind users and in greyscale:
 *   observed = solid dot, statistical = three rising bars, validated = check in a diamond,
 *   speculative = dashed hollow circle.
 */
export function EvidenceIcon({ level, size = 12 }: { level: EvidenceLevel; size?: number }) {
  const common = { width: size, height: size, viewBox: '0 0 12 12', role: 'img', 'aria-label': EVIDENCE_LABELS[level] } as const;
  switch (level) {
    case 'observed':
      return (
        <svg {...common} className="ev ev-observed">
          <title>{EVIDENCE_LABELS[level]}</title>
          <circle cx="6" cy="6" r="3.5" fill="currentColor" />
        </svg>
      );
    case 'statistical':
      return (
        <svg {...common} className="ev ev-statistical">
          <title>{EVIDENCE_LABELS[level]}</title>
          <rect x="1" y="7" width="2.4" height="4" fill="currentColor" />
          <rect x="4.8" y="4.5" width="2.4" height="6.5" fill="currentColor" />
          <rect x="8.6" y="1.5" width="2.4" height="9.5" fill="currentColor" />
        </svg>
      );
    case 'validated':
      return (
        <svg {...common} className="ev ev-validated">
          <title>{EVIDENCE_LABELS[level]}</title>
          <path d="M6 0.6 L11.4 6 L6 11.4 L0.6 6 Z" fill="none" stroke="currentColor" strokeWidth="1.2" />
          <path d="M3.6 6.1 L5.3 7.8 L8.5 4.4" fill="none" stroke="currentColor" strokeWidth="1.4" />
        </svg>
      );
    case 'speculative':
      return (
        <svg {...common} className="ev ev-speculative">
          <title>{EVIDENCE_LABELS[level]}</title>
          <circle cx="6" cy="6" r="4.4" fill="none" stroke="currentColor" strokeWidth="1.2" strokeDasharray="2 1.6" />
        </svg>
      );
  }
}

export function EvidenceLegend() {
  return (
    <ul className="evidence-legend" aria-label="Evidence levels">
      {(Object.keys(EVIDENCE_LABELS) as EvidenceLevel[]).map((l) => (
        <li key={l}>
          <EvidenceIcon level={l} /> <span>{l}</span>
        </li>
      ))}
    </ul>
  );
}
