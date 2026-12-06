import { useState } from 'react';
import type { LodMode } from '../render/lod';
import { useUi, type Overlays } from '../state/store';
import { useApp } from './context';

const TOGGLES: { key: Exclude<keyof Overlays, 'resource'>; label: string }[] = [
  { key: 'vegetation', label: 'Vegetation' },
  { key: 'trails', label: 'Movement trails' },
  { key: 'effects', label: 'Interaction & signal effects' },
  { key: 'objects', label: 'Objects' },
  { key: 'grid', label: 'Cell grid' },
  { key: 'lineageFocus', label: 'Isolate selected lineage' },
];

export function OverlayPanel() {
  const { session, renderer } = useApp();
  const overlays = useUi((s) => s.overlays);
  const setOverlay = useUi((s) => s.setOverlay);
  const lodMode = useUi((s) => s.lodMode);
  const projection = useUi((s) => s.projection);
  const relief = useUi((s) => s.relief);
  const set = useUi((s) => s.set);
  useUi((s) => s.dataVersion);
  const [open, setOpen] = useState(() => typeof window === 'undefined' || window.innerWidth > 820);
  const resourceTypes = session.model.world?.resourceTypes ?? [];
  const hasElevation = session.model.world?.elevation != null;
  return (
    <section className={open ? 'overlays panel' : 'overlays panel collapsed'} aria-label="Overlays" data-testid="overlay-panel">
      <div className="panel-head">
        <span className="panel-title">Layers</span>
        <button type="button" className="btn btn-ghost" aria-expanded={open} onClick={() => setOpen(!open)} aria-label={open ? 'Collapse layers' : 'Expand layers'}>
          {open ? '–' : '+'}
        </button>
      </div>
      {open ? (
        <div className="overlay-body">
          {TOGGLES.map((t) => (
            <label key={t.key} className="check">
              <input type="checkbox" data-testid={`overlay-${t.key}`} checked={overlays[t.key]} disabled={relief && t.key !== 'vegetation' && t.key !== 'lineageFocus'} onChange={(e) => setOverlay(t.key, e.target.checked)} />
              <span>{t.label}</span>
            </label>
          ))}
          <label className="field">
            <span className="label">resource density</span>
            <select
              data-testid="overlay-resource"
              value={overlays.resource ?? -1}
              onChange={(e) => setOverlay('resource', Number(e.target.value) < 0 ? null : Number(e.target.value))}
            >
              <option value={-1}>off</option>
              {resourceTypes.map((r, i) => (
                <option key={r} value={i}>
                  {r}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span className="label">detail</span>
            <select data-testid="lod-mode" value={lodMode} disabled={relief} onChange={(e) => set({ lodMode: e.target.value as LodMode })}>
              <option value="auto">auto</option>
              <option value="detail">bodies</option>
              <option value="dots">dots</option>
              <option value="density">density</option>
            </select>
          </label>
          <div className="seg" role="group" aria-label="Projection">
            <button type="button" className="btn btn-small" aria-pressed={!relief && projection === 'topdown'} data-testid="proj-topdown" onClick={() => set({ projection: 'topdown', relief: false })}>
              Top-down
            </button>
            <button type="button" className="btn btn-small" aria-pressed={!relief && projection === 'iso'} data-testid="proj-iso" onClick={() => set({ projection: 'iso', relief: false })}>
              Isometric
            </button>
            <button type="button" className="btn btn-small" aria-pressed={relief} data-testid="proj-relief" disabled={!hasElevation}
              title={hasElevation ? 'Orbit the terrain in 3D' : 'This session has no elevation layer'} onClick={() => set({ relief: true })}>
              3D Relief
            </button>
            {!relief ? <button type="button" className="btn btn-small" onClick={() => renderer.current?.fit()}>Fit</button> : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
