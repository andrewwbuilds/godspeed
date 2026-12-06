import { useEffect, useRef, useState } from 'react';
import type { AgentFrame, ResourceField, WorldStatic } from '../domain/types';
import { SEA_LEVEL } from '../data/synthetic/worldgen';
import { lineageColor } from '../render/palette';
import { TerrainMap, type AgentMarker } from '../render/relief/terrain-map.mjs';
import { useUi, type Selection } from '../state/store';
import { indexOf } from '../world/IdIndex';
import { useApp } from './context';

const BIOME_CODES: Readonly<Record<string, number>> = {
  'deep water': 0, 'shallow water': 1, shallows: 1, sand: 2, shore: 2, grassland: 3,
  forest: 4, mountain: 5, rock: 5, snow: 6, 'dry scrub': 7, wetland: 8,
};
const MAX_MARKERS = 6000;

function biomesFor(world: WorldStatic): Uint8Array {
  const codes = new Uint8Array(256).fill(9);
  for (const [code, name] of Object.entries(world.terrainNames)) {
    codes[Number(code)] = BIOME_CODES[name.toLowerCase().replaceAll('_', ' ')] ?? 9;
  }
  return Uint8Array.from(world.terrain, code => codes[code]!);
}

function markersFor(frame: AgentFrame | null, selectedId: number | null, isolate: boolean): AgentMarker[] {
  if (!frame) return [];
  const markers: AgentMarker[] = [];
  const stride = Math.max(1, Math.ceil(frame.count / MAX_MARKERS));
  const selectedIndex = selectedId === null ? -1 : indexOf(frame).get(selectedId);
  const selectedLineage = frame.lineage[selectedIndex] ?? -1;
  const add = (i: number): void => {
    const row = frame.row[i]!;
    const col = frame.col[i]!;
    if (!Number.isFinite(row) || !Number.isFinite(col)) return;
    const selected = i === selectedIndex;
    const lineage = frame.lineage[i]!;
    markers.push({
      agent_id: frame.ids[i]!, position: [row - 0.5, col - 0.5], selected,
      color: selected ? 0xffffff : isolate && selectedLineage >= 0 && lineage !== selectedLineage ? 0x656f77 : lineageColor(lineage),
    });
  };
  for (let i = 0; i < frame.count; i += stride) add(i);
  if (selectedIndex >= 0 && selectedIndex % stride !== 0) add(selectedIndex);
  return markers;
}

export default function ReliefView() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const mapRef = useRef<TerrainMap | null>(null);
  const { session } = useApp();
  const [error, setError] = useState(false);
  const [contours, setContours] = useState(false);

  useEffect(() => {
    const element = canvas.current;
    const { model } = session;
    if (!element) return;
    let world: WorldStatic | null = null;
    let frame: AgentFrame | null | undefined;
    let selected: Selection = null;
    let isolate = false;
    let vegetation: boolean | undefined;
    let resource: ResourceField | null | undefined;
    let channel: number | null | undefined;
    let markerCount = 0;
    let previousTime = 0;
    let reportTime = performance.now();
    const intervals: number[] = [];

    function sync(map: TerrainMap, time: number): void {
      const nextWorld = model.world;
      if (!nextWorld?.elevation) {
        useUi.getState().set({ relief: false });
        return;
      }
      const ui = useUi.getState();
      const changed = world !== nextWorld;
      if (changed) {
        const initial = world === null;
        world = nextWorld;
        map.setGrid({ rows: world.height, cols: world.width, biomes: biomesFor(world), elevation: nextWorld.elevation },
          model.status?.dataLabel === 'SYNTHETIC' && session.config.source === 'synthetic' ? SEA_LEVEL : undefined,
          !initial);
      }
      const vegetationChanged = vegetation !== ui.overlays.vegetation;
      if (changed || vegetationChanged) {
        vegetation = ui.overlays.vegetation;
        map.setVegetation(vegetation);
      }
      const channelChanged = channel !== ui.overlays.resource;
      if (changed || channelChanged || (channel !== null && resource !== model.resources)) {
        resource = model.resources;
        channel = ui.overlays.resource;
        map.setResourceField(resource, channel);
      }
      const nextFrame = model.frameAt(ui.reviewTick);
      const selectedId = ui.selection?.kind === 'agent' ? ui.selection.id : null;
      const selectionChanged = selected !== ui.selection;
      if (changed || frame !== nextFrame || selectionChanged || isolate !== ui.overlays.lineageFocus || vegetationChanged || channelChanged) {
        frame = nextFrame;
        selected = ui.selection;
        isolate = ui.overlays.lineageFocus;
        const markers = markersFor(frame, selectedId, isolate);
        markerCount = markers.length;
        map.setAgentMarkers(markers);
      }
      if (changed || selectionChanged) {
        if (selected?.kind === 'region') map.selectTile(selected.r0, selected.c0);
        else map.clearSelection();
      }
      if (ui.follow && frame && selectedId !== null) {
        const i = indexOf(frame).get(selectedId);
        if (i >= 0) map.focusTile(frame.row[i]! - 0.5, frame.col[i]! - 0.5);
      }
      if (previousTime && time - previousTime < 1000) intervals.push(time - previousTime);
      previousTime = time;
      if (time - reportTime > 650 && intervals.length) {
        intervals.sort((a, b) => a - b);
        const median = intervals[Math.floor((intervals.length - 1) * 0.5)]!;
        const p95 = intervals[Math.floor((intervals.length - 1) * 0.95)]!;
        useUi.getState().set({ stats: { ...ui.stats, fps: 1000 / median, frameMsP50: median, frameMsP95: p95, lod: 'dots', visible: markerCount } });
        intervals.length = 0;
        reportTime = time;
      }
    }

    let map: TerrainMap;
    try {
      map = new TerrainMap(element, {
        terrainBrightness: 0.69,
        onPick: (row, col) => useUi.getState().select({ kind: 'region', r0: row, r1: row, c0: col, c1: col }),
        onAgentPick: id => useUi.getState().select({ kind: 'agent', id }),
        onFrame: sync,
      });
    } catch {
      setError(true);
      return;
    }
    mapRef.current = map;
    // Mount the first grid explicitly before the renderer's animation loop begins.
    sync(map, performance.now());
    const stopFollow = (): void => {
      if (useUi.getState().follow) useUi.getState().set({ follow: false });
    };
    element.addEventListener('pointerdown', stopFollow);
    return () => {
      element.removeEventListener('pointerdown', stopFollow);
      mapRef.current = null;
      map.dispose();
    };
  }, [session]);

  return (
    <div className="world-host relief-host" data-testid="world-host">
      <canvas ref={canvas} role="img" aria-label="3D terrain relief" data-testid="relief-canvas" tabIndex={0} onKeyDown={event => {
        const map = mapRef.current;
        if (!map) return;
        if (event.key === '+' || event.key === '=') map.zoom(1.25);
        else if (event.key === '-') map.zoom(0.8);
        else if (event.key === 'Home' || event.key === '0') map.reset();
        else return;
        event.preventDefault();
        event.stopPropagation();
      }} />
      {error ? (
        <div className="relief-controls panel" role="status">
          <span>3D relief requires WebGL 2.</span>
          <button className="btn btn-small" type="button" onClick={() => useUi.getState().set({ relief: false })}>Return to map</button>
        </div>
      ) : (
        <div className="relief-controls panel" role="group" aria-label="3D camera controls">
          <button className="btn btn-small" type="button" aria-label="Zoom out" onClick={() => mapRef.current?.zoom(0.8)}>−</button>
          <button className="btn btn-small" type="button" aria-label="Zoom in" onClick={() => mapRef.current?.zoom(1.25)}>+</button>
          <button className="btn btn-small" type="button" onClick={() => mapRef.current?.reset()}>Fit</button>
          <button className="btn btn-small" type="button" aria-pressed={contours} onClick={() => {
            mapRef.current?.setContours(!contours);
            setContours(!contours);
          }}>Contours</button>
        </div>
      )}
    </div>
  );
}
