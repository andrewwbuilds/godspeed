import { create } from 'zustand';
import type { ConnectionInfo, SessionStatus } from '../domain/types';
import type { Projection } from '../render/camera';
import type { Lod, LodMode } from '../render/lod';

export type Screen =
  | 'world'
  | 'dashboard'
  | 'genealogy'
  | 'communication'
  | 'technology'
  | 'timeline'
  | 'branches'
  | 'replay'
  | 'lab';

export type Selection =
  | { kind: 'agent'; id: number }
  | { kind: 'object'; id: number }
  | { kind: 'region'; r0: number; c0: number; r1: number; c1: number }
  | null;

export interface Overlays {
  vegetation: boolean;
  resource: number | null;
  trails: boolean;
  effects: boolean;
  objects: boolean;
  grid: boolean;
  lineageFocus: boolean;
}

export interface RenderStats {
  fps: number;
  frameMsP50: number;
  frameMsP95: number;
  visible: number;
  lod: Lod;
  zoom: number;
}

export interface WorldSession {
  id: number;
  adapter: string;
  simVersion: string | null;
  mock: boolean;
  dataLabel: string;
  branchId: string;
  seed: number;
  policy: string;
  policyMode: string;
  /** "trained" for a frozen checkpoint policy, "baseline_*" for the labelled baselines. */
  policyKind: string;
  policyIsBaseline: boolean;
  policyVersion: string;
  name: string | null;
  configHash: string;
}

export type SessionKind = 'none' | 'synthetic' | 'server';

export interface UiState {
  screen: Screen;
  sessionKind: SessionKind;
  /** Server world metadata (null for the local synthetic fixture or before connecting). */
  world: WorldSession | null;
  /** Last control/lifecycle rejection, shown until dismissed. */
  controlError: string | null;
  /** Interventions panel (world screen). Lists only what the adapter advertises. */
  interventionsOpen: boolean;
  status: SessionStatus | null;
  connection: ConnectionInfo;
  tick: number;
  population: number;
  bufferedRange: [number, number] | null;
  selection: Selection;
  follow: boolean;
  overlays: Overlays;
  lodMode: LodMode;
  projection: Projection;
  reviewTick: number | null;
  stats: RenderStats;
  /** Bumped when model data the panels show has changed (throttled). */
  dataVersion: number;
  set: (patch: Partial<UiState>) => void;
  setOverlay: <K extends keyof Overlays>(key: K, value: Overlays[K]) => void;
  select: (s: Selection) => void;
}

export const useUi = create<UiState>((set) => ({
  screen: 'world',
  sessionKind: 'none',
  world: null,
  controlError: null,
  interventionsOpen: false,
  status: null,
  connection: { state: 'idle', attempts: 0, lastSeq: null, detail: '' },
  tick: 0,
  population: 0,
  bufferedRange: null,
  selection: null,
  follow: false,
  overlays: { vegetation: true, resource: null, trails: true, effects: true, objects: true, grid: false, lineageFocus: false },
  lodMode: 'auto',
  projection: 'topdown',
  reviewTick: null,
  stats: { fps: 0, frameMsP50: 0, frameMsP95: 0, visible: 0, lod: 'dots', zoom: 1 },
  dataVersion: 0,
  set: (patch) => set(patch),
  setOverlay: (key, value) => set((s) => ({ overlays: { ...s.overlays, [key]: value } })),
  select: (selection) => set((s) => ({ selection, follow: selection?.kind === 'agent' ? s.follow : false })),
}));
