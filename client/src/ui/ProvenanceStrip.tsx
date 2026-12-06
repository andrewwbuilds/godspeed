import { useUi } from '../state/store';

/**
 * Persistent provenance strip: what the data is (REAL/SYNTHETIC/MOCK), which adapter produced it,
 * which branch and seed, and which world. Shown on every analytics screen and on the world view.
 */
export function ProvenanceStrip({ compact = false }: { compact?: boolean }) {
  const world = useUi((s) => s.world);
  const status = useUi((s) => s.status);
  const connection = useUi((s) => s.connection);
  const kind = useUi((s) => s.sessionKind);

  const label = world?.dataLabel ?? status?.dataLabel ?? null;
  const mock = world?.mock ?? status?.mock ?? false;
  const tone = label === 'REAL' && !mock ? 'real' : label ? 'synthetic' : 'unknown';
  const text = !label ? 'NO DATA' : label === 'REAL' && !mock ? 'REAL' : `${label} / MOCK`;

  return (
    <div className={`prov-strip prov-${tone}`} data-testid="provenance-strip">
      <span className="prov-tag">{text}</span>
      {kind === 'server' && world ? (
        <>
          <span className="prov-item">
            <span className="prov-k">adapter</span> {world.adapter}
          </span>
          <span className="prov-item">
            <span className="prov-k">branch</span> {world.branchId || '—'}
          </span>
          <span className="prov-item">
            <span className="prov-k">seed</span> {world.seed}
          </span>
          <span className="prov-item">
            <span className="prov-k">world</span> #{world.id}
          </span>
          {!compact && (
            <span className="prov-item" data-testid="provenance-policy">
              <span className="prov-k">policy</span> {world.policy}
              <span
                className={`prov-policy-kind ${world.policyIsBaseline ? 'prov-policy-baseline' : 'prov-policy-trained'}`}
                title={
                  world.policyIsBaseline
                    ? 'Labelled baseline policy, not a trained result'
                    : `Frozen trained policy ${world.policyVersion} (inference only)`
                }
                data-testid="provenance-policy-kind"
              >
                {world.policyIsBaseline ? 'BASELINE' : 'TRAINED'}
              </span>
            </span>
          )}
          <span className={`prov-link conn-${connection.state}`} title={`stream ${connection.state}`}>
            {connection.state}
          </span>
        </>
      ) : (
        <>
          <span className="prov-item">
            <span className="prov-k">source</span> local synthetic fixture
          </span>
          <span className="prov-item">
            <span className="prov-k">server</span> not attached
          </span>
        </>
      )}
      {tone === 'synthetic' && <span className="prov-note">not a result</span>}
    </div>
  );
}
