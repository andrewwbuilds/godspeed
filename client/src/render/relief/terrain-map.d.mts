interface ReliefGrid {
  rows: number;
  cols: number;
  biomes: Uint8Array;
  elevation: Float32Array;
}

export interface AgentMarker {
  agent_id: number;
  position: [row: number, col: number];
  color: number;
  selected: boolean;
}

interface ReliefOptions {
  onPick?: (row: number, col: number) => void;
  onAgentPick?: (id: number) => void;
  onFrame?: (map: TerrainMap, time: number) => void;
  terrainBrightness?: number;
}

export class TerrainMap {
  constructor(canvas: HTMLCanvasElement, options?: ReliefOptions);
  setGrid(grid: ReliefGrid, seaLevel?: number, keepView?: boolean): void;
  setAgentMarkers(agents: readonly AgentMarker[]): void;
  setResourceField(field: { data: Float32Array; channels: number } | null, channel: number | null): void;
  setVegetation(visible: boolean): void;
  setContours(visible: boolean): void;
  selectTile(row: number, col: number): void;
  clearSelection(): void;
  focusTile(row: number, col: number): void;
  reset(overhead?: boolean): void;
  zoom(factor: number): void;
  dispose(): void;
}
