import type { Screen } from '../state/store';
import { EvidenceLegend } from './EvidenceIcon';
import { DataLabelBanner } from './DataLabelBanner';

const COPY: Record<Exclude<Screen, 'world'>, { title: string; body: string }> = {
  dashboard: {
    title: 'Civilization dashboard',
    body: 'Population, resources, lineage distributions, behavioural diversity and candidate communities will appear here once the analytics pipeline produces them for a real run.',
  },
  genealogy: {
    title: 'Genealogy explorer',
    body: 'Lineage trees filtered by agent, lineage, generation and branch, built from recorded birth events.',
  },
  communication: {
    title: 'Communication explorer',
    body: 'Symbol frequencies, sender–receiver graphs and causal validation results (removal, shuffling, substitution, delay). Associations are shown only with their evidence level.',
  },
  technology: {
    title: 'Technology explorer',
    body: 'Recurring object assemblies with measured functional benefit. Multi-component structures are not labelled technology without a with/without comparison.',
  },
  timeline: {
    title: 'Timeline explorer',
    body: 'Historical events, checkpoints and branch comparison from the server event store.',
  },
  branches: {
    title: 'Branches',
    body: 'Fork worlds from checkpoints, run branches independently and compare their metrics. Branches label their origin checkpoint, policy mode and interventions since fork.',
  },
  replay: {
    title: 'Replay',
    body: 'Scrub stored events and render snapshots of one branch, or put two branches side by side at the same tick or at their own ticks.',
  },
  lab: {
    title: 'Research laboratory',
    body: 'Experiment configuration, controls, metric export and reproducible analysis.',
  },
};

export function EmptyScreen({ screen }: { screen: Exclude<Screen, 'world'> }) {
  const c = COPY[screen];
  return (
    <main className="empty-screen" data-testid={`screen-${screen}`}>
      <DataLabelBanner />
      <div className="empty-card panel">
        <h1>{c.title}</h1>
        <p className="empty-state" data-testid="no-data">
          No data yet
        </p>
        <p>{c.body}</p>
        <p className="fineprint">Nothing on this screen is shown until it is computed from recorded data. Every finding will carry one of these evidence levels:</p>
        <EvidenceLegend />
      </div>
    </main>
  );
}
