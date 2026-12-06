import { useUi } from '../state/store';

/** Persistent provenance tag. Synthetic/mock data is never shown without it. */
export function DataLabelBanner() {
  const status = useUi((s) => s.status);
  const connection = useUi((s) => s.connection);
  const world = useUi((s) => s.world);
  if (!status) {
    return (
      <div className="provenance provenance-unknown" role="status" data-testid="data-label">
        NO DATA · {connection.state.toUpperCase()}
      </div>
    );
  }
  if (status.dataLabel === 'SYNTHETIC' || status.mock) {
    return (
      <div className="provenance provenance-synthetic" role="status" data-testid="data-label" title="Generated fixture data. Nothing shown is an experimental result.">
        <span className="provenance-tag">SYNTHETIC / MOCK SESSION</span>
        <span className="provenance-note">
          {world ? `${world.adapter} · ${world.branchId.slice(0, 10)} · seed ${world.seed}` : 'fixture data'} · not results
        </span>
        {world && (
          <span className="provenance-policy" data-testid="data-label-policy">
            policy {world.policy}
            <span
              className={`prov-policy-kind ${world.policyIsBaseline ? 'prov-policy-baseline' : 'prov-policy-trained'}`}
              title={
                world.policyIsBaseline
                  ? 'Labelled baseline policy, not a trained result'
                  : `Frozen trained policy ${world.policyVersion} (inference only)`
              }
            >
              {world.policyIsBaseline ? 'BASELINE' : 'TRAINED'}
            </span>
          </span>
        )}
      </div>
    );
  }
  return (
    <div className="provenance provenance-real" role="status" data-testid="data-label">
      REAL · {status.sessionName}
    </div>
  );
}
