/**
 * Client-side world model. Field names follow contracts/ schema 0.1.0 (WorldSnapshot,
 * SimulationEvent, BirthEvent); positions are (row, col) in world cells.
 *
 * Authoritative data is read-only: frames hold ReadonlyArrayLike views so the renderer can
 * never write into them. Interpolation writes only into its own RenderState.
 */

export type DataLabel = 'REAL' | 'SYNTHETIC';

export interface ReadonlyNumArray {
  readonly [index: number]: number;
  readonly length: number;
}

/** Contract ActionType (contracts/README.md). */
export const ACTION_TYPES = [
  'NOOP',
  'MOVE',
  'CONSUME',
  'PICKUP',
  'DROP',
  'GIVE',
  'ATTACK',
  'MANIPULATE',
] as const;
export type ActionName = (typeof ACTION_TYPES)[number];

/** Contract SILENT / NO_MESSAGE value. */
export const SILENT = 16;

/** Agent table at one authoritative tick. Immutable once built (see freezeFrame). */
export interface AgentFrame {
  readonly tick: number;
  readonly count: number;
  readonly ids: ReadonlyNumArray;
  readonly row: ReadonlyNumArray;
  readonly col: ReadonlyNumArray;
  /** Observable state normalised to [0, 1]; NaN when the source does not provide the field. */
  readonly energy: ReadonlyNumArray;
  readonly hydration: ReadonlyNumArray;
  readonly health: ReadonlyNumArray;
  /** Ticks since birth; -1 when not provided. */
  readonly age: ReadonlyNumArray;
  /** Lineage (founder) id; -1 when unknown. */
  readonly lineage: ReadonlyNumArray;
  /** Contract ActionType index of the action taken at this tick; 255 when not provided. */
  readonly action: ReadonlyNumArray;
  /** Emitted symbol 0..15, SILENT (16) when silent. */
  readonly symbol: ReadonlyNumArray;
  /** count * inventorySize, row-major. */
  readonly inventory: ReadonlyNumArray;
  readonly inventorySize: number;
}

export interface MutableAgentFrame {
  tick: number;
  count: number;
  ids: Int32Array;
  row: Float32Array;
  col: Float32Array;
  energy: Float32Array;
  hydration: Float32Array;
  health: Float32Array;
  age: Int32Array;
  lineage: Int32Array;
  action: Uint8Array;
  symbol: Uint8Array;
  inventory: Float32Array;
  inventorySize: number;
}

export function allocFrame(count: number, inventorySize: number, tick = 0): MutableAgentFrame {
  return {
    tick,
    count,
    ids: new Int32Array(count),
    row: new Float32Array(count),
    col: new Float32Array(count),
    energy: new Float32Array(count),
    hydration: new Float32Array(count),
    health: new Float32Array(count),
    age: new Int32Array(count),
    lineage: new Int32Array(count).fill(-1),
    action: new Uint8Array(count).fill(255),
    symbol: new Uint8Array(count).fill(SILENT),
    inventory: new Float32Array(count * inventorySize),
    inventorySize,
  };
}

export function freezeFrame(f: MutableAgentFrame): AgentFrame {
  return Object.freeze({ ...f });
}

/** Static (or slowly changing) world description from a keyframe snapshot. */
export interface WorldStatic {
  readonly worldId: number;
  readonly branchId: string;
  readonly width: number;
  readonly height: number;
  /** H*W terrain codes, row-major. */
  readonly terrain: Uint8Array;
  /** H*W elevation in [0, 1] when the source provides it (fixture extension), else null. */
  readonly elevation: Float32Array | null;
  readonly resourceTypes: readonly string[];
  readonly inventoryTypes: readonly string[];
  readonly terrainNames: Readonly<Record<number, string>>;
}

/** H*W*R resource amounts, normalised to [0, 1] per type. */
export interface ResourceField {
  readonly tick: number;
  readonly channels: number;
  readonly data: Float32Array;
}

export interface WorldObjects {
  readonly count: number;
  readonly ids: Int32Array;
  readonly row: Float32Array;
  readonly col: Float32Array;
  readonly kind: Uint8Array;
  readonly kindNames: readonly string[];
}

/** contracts SimulationEvent row. */
export interface SimEvent {
  readonly tick: number;
  readonly type: string;
  readonly agentId: number | null;
  readonly targetId: number | null;
  readonly row: number | null;
  readonly col: number | null;
  readonly payload: Readonly<Record<string, unknown>>;
}

/** contracts BirthEvent row. */
export interface BirthRecord {
  readonly tick: number;
  readonly parentId: number | null;
  readonly offspringId: number;
  readonly parentGenomeId: number | null;
  readonly offspringSlot: number;
}

export interface SessionStatus {
  readonly tick: number;
  readonly paused: boolean;
  readonly speed: number;
  /** Nominal ticks per second at speed 1. */
  readonly baseTickRate: number;
  readonly dataLabel: DataLabel;
  readonly mock: boolean;
  readonly sessionName: string;
  readonly runState: string;
}

export type ControlCommand =
  | { readonly type: 'pause' }
  | { readonly type: 'resume' }
  | { readonly type: 'step' }
  | { readonly type: 'set_speed'; readonly speed: number };

export type SourceMessage =
  | {
      readonly kind: 'snapshot';
      readonly seq: number;
      readonly world: WorldStatic;
      readonly frame: AgentFrame;
      readonly resources: ResourceField | null;
      readonly objects: WorldObjects | null;
      readonly status: SessionStatus;
    }
  | {
      readonly kind: 'frame';
      readonly seq: number;
      readonly frame: AgentFrame;
      readonly resources: ResourceField | null;
      /** Present when the world's static layers changed (e.g. a terrain intervention). */
      readonly world?: WorldStatic;
    }
  | {
      readonly kind: 'events';
      readonly seq: number;
      readonly tick: number;
      readonly events: readonly SimEvent[];
      readonly births: readonly BirthRecord[];
    }
  | { readonly kind: 'status'; readonly seq: number; readonly status: SessionStatus };

export type ConnectionState = 'idle' | 'connecting' | 'open' | 'reconnecting' | 'closed';

export interface ConnectionInfo {
  readonly state: ConnectionState;
  readonly attempts: number;
  readonly lastSeq: number | null;
  readonly detail: string;
}
