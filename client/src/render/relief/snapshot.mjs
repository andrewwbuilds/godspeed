export const BIOMES = Object.freeze([
  { label: 'Deep water', color: '#173649' },
  { label: 'Shallows', color: '#4b9890' },
  { label: 'Shore', color: '#ceb98a' },
  { label: 'Grassland', color: '#859957' },
  { label: 'Forest', color: '#416b4a' },
  { label: 'Mountain', color: '#8e8584' },
  { label: 'Snow', color: '#d4ded3' },
  { label: 'Dry scrub', color: '#95865d' },
  { label: 'Wetland', color: '#4b7b6b' },
  { label: 'Unclassified', color: '#63716e' },
]);

export const RESOURCE_LAYERS = Object.freeze({
  vegetation: { label: 'Food', color: '#d4e980' },
  wood: { label: 'Wood', color: '#7be1a4' },
  stone: { label: 'Stone', color: '#c8b2ef' },
  ore: { label: 'Ore', color: '#ffae65' },
});

export function readWorld(snapshot, seaLevel) {
  const { terrain, resources, resource_layers: names } = snapshot ?? {};
  const rows = terrain?.length;
  const cols = terrain?.[0]?.length;
  const elevationIndex = Array.isArray(names) ? names.indexOf('elevation') : -1;
  if (!Array.isArray(terrain) || !rows || !cols || elevationIndex === -1 || resources?.length !== rows) {
    throw new Error('Choose a GODSEED WorldSnapshot JSON file with terrain and an elevation layer.');
  }

  const size = rows * cols;
  const biomes = new Uint8Array(size);
  const elevation = new Float32Array(size);
  const layers = {};
  const maxima = {};
  const counts = Array(BIOMES.length).fill(0);
  const layerIndices = new Map();
  for (const name of Object.keys(RESOURCE_LAYERS)) {
    const channel = names.indexOf(name);
    if (channel !== -1) {
      layerIndices.set(name, channel);
      layers[name] = new Float32Array(size);
      maxima[name] = 0;
    }
  }

  for (let row = 0; row < rows; row++) {
    if (terrain[row]?.length !== cols || resources[row]?.length !== cols) {
      throw new Error('The snapshot’s terrain and resource grids must have matching dimensions.');
    }
    for (let col = 0; col < cols; col++) {
      const index = row * cols + col;
      const biome = terrain[row][col];
      const values = resources[row][col];
      const height = values?.[elevationIndex];
      if (!Number.isInteger(biome) || biome < 0 || biome > 6 || !Number.isFinite(height)) {
        throw new Error(`Tile ${row}, ${col} has an invalid biome or elevation.`);
      }
      biomes[index] = biome;
      elevation[index] = height;
      counts[biome]++;
      for (const [name, channel] of layerIndices) {
        const amount = values[channel];
        if (!Number.isFinite(amount)) throw new Error(`Tile ${row}, ${col} has an invalid ${name} value.`);
        layers[name][index] = amount;
        maxima[name] = Math.max(maxima[name], amount);
      }
    }
  }

  const agents = Array.isArray(snapshot.agents) ? snapshot.agents.filter(agent => {
    const [row, col] = agent?.position ?? [];
    return Number.isInteger(row) && Number.isInteger(col) && row >= 0 && row < rows && col >= 0 && col < cols;
  }) : [];

  return {
    ...prepareSurface({ rows, cols, biomes, elevation }, seaLevel, counts), layers, maxima, agents,
    population: Number.isFinite(snapshot.population) ? snapshot.population : agents.length,
    tick: Number.isFinite(snapshot.tick) ? snapshot.tick : 0,
    id: snapshot.world_id ?? 0,
  };
}

export function prepareSurface({ rows, cols, biomes, elevation }, seaLevel, counts = null) {
  let lowestLand = Infinity;
  let highestDeep = -Infinity;
  for (let i = 0; i < elevation.length; i++) {
    if (biomes[i] === 0) highestDeep = Math.max(highestDeep, elevation[i]);
    if (biomes[i] >= 2) lowestLand = Math.min(lowestLand, elevation[i]);
  }
  // Native simulation deep water ends 0.05 below sea level. When no WorldConfig
  // was supplied, recover a useful datum from the terrain and elevation grids.
  const estimatedSea = Math.min(highestDeep + 0.05, lowestLand);
  const waterline = Number.isFinite(seaLevel) ? seaLevel :
    (Number.isFinite(estimatedSea) ? estimatedSea : (Number.isFinite(lowestLand) ? lowestLand : 0.35));
  const heightScale = Math.min(rows, cols) * 0.54;
  const surface = Float32Array.from(elevation, (value, index) => {
    const raised = (value - waterline) * heightScale;
    return biomes[index] >= 2 ? Math.max(0.10, raised) : Math.max(0, raised - 0.28);
  });
  if (!counts) {
    counts = Array(BIOMES.length).fill(0);
    for (const biome of biomes) counts[biome]++;
  }
  return { rows, cols, counts, biomes, elevation, surface, waterline };
}
