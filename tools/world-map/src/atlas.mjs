import { BIOMES, RESOURCE_LAYERS } from '../../../client/src/render/relief/snapshot.mjs';
import { TerrainMap } from '../../../client/src/render/relief/terrain-map.mjs';

const byId = id => document.getElementById(id);
const canvas = byId('map');
const layerButtons = [...document.querySelectorAll('[data-layer]')];
const formatted = new Intl.NumberFormat('en', { maximumFractionDigits: 2 });
const points = [
  { label: 'Mirror Lake', row: 25, col: 45, lift: 2.7 },
  { label: 'Crown Ridge', row: 44, col: 66, lift: 1.1 },
  { label: 'Pine Reach', row: 105, col: 77, lift: 2.3 },
];
const markerElements = points.map(({ label }) => {
  const marker = document.createElement('div');
  const text = document.createElement('span');
  marker.className = 'landmark';
  text.textContent = label;
  marker.append(text);
  byId('landmarks').append(marker);
  return marker;
});
let landmarks = [];
let selected = null;
let layer = 'terrain';
let world;
let map;
let lastPose = '';

function updateMapChrome({ camera, controls }) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const angle = controls.getAzimuthalAngle();
  const pose = `${width},${height},${camera.zoom},${camera.position.toArray()},${controls.target.toArray()}`;
  if (pose === lastPose) return;
  lastPose = pose;
  byId('needle').style.transform = `rotate(${-angle}rad)`;
  byId('scale-bar').style.width = `${16 * canvas.clientWidth * camera.zoom / (camera.right - camera.left)}px`;
  for (const [index, point] of landmarks.entries()) {
    const projected = point.clone().project(camera);
    const x = (projected.x + 1) * width / 2;
    const y = (1 - projected.y) * height / 2 - 17;
    const marker = markerElements[index];
    marker.hidden = layer !== 'terrain' || x < 58 || x > width - 58 || y < 85 || y > height - 26 || !map.canSee(point);
    marker.style.transform = `translate3d(${x}px,${y}px,0)`;
  }
}

function showError(message = '') {
  byId('map-error').hidden = !message;
  byId('map-error').textContent = message;
}

function clearTile() {
  selected = null;
  map?.clearSelection();
  byId('tile-data').hidden = true;
  byId('clear-tile').hidden = true;
  byId('tile-empty').hidden = false;
}

function inspect(row, col) {
  if (!world) return;
  selected = [row, col];
  map.selectTile(row, col);
  const index = row * world.cols + col;
  byId('tile-biome').textContent = BIOMES[world.biomes[index]].label;
  byId('tile-coordinates').textContent = `Row ${row} · Col ${col}`;
  const details = [['Elevation', world.elevation[index]], ...Object.entries(world.layers).map(([name, values]) => [RESOURCE_LAYERS[name].label, values[index]])];
  byId('tile-values').replaceChildren(...details.flatMap(([name, amount]) => {
    const label = document.createElement('dt');
    const value = document.createElement('dd');
    label.textContent = name;
    value.textContent = formatted.format(amount);
    return [label, value];
  }));
  byId('tile-data').hidden = false;
  byId('clear-tile').hidden = false;
  byId('tile-empty').hidden = true;
}

function chooseLayer(next) {
  layer = next;
  map.setLayer(layer);
  for (const button of layerButtons) button.setAttribute('aria-pressed', String(button.dataset.layer === next));
  const resource = RESOURCE_LAYERS[layer];
  byId('biome-key').hidden = Boolean(resource);
  byId('resource-key').hidden = !resource;
  if (resource) {
    byId('resource-key').style.setProperty('--resource-color', resource.color);
    byId('resource-max').textContent = formatted.format(world.maxima[layer]);
  }
  lastPose = '';
}

function showWorld(payload, demo = false) {
  const next = map.setSnapshot(payload.snapshot ?? payload, { seaLevel: payload.seaLevel });
  world = next;
  const showFounders = world.tick === 0;
  byId('title').textContent = demo ? 'The First Basin' : `World ${world.id}`;
  byId('world-id').textContent = `World ${String(world.id).padStart(2, '0')}`;
  if (Number.isInteger(payload.seed)) byId('world-id').append(document.createElement('span'), ` Seed ${payload.seed}`);
  byId('world-facts').textContent = `${world.cols} × ${world.rows} tiles · ${world.population} ${showFounders ? 'founders' : 'agents'}`;
  byId('snapshot-status').textContent = `Engine snapshot · Tick ${world.tick}`;
  byId('founder-label').textContent = showFounders ? 'Founder markers' : 'Agent markers';
  byId('founders').disabled = world.agents.length === 0;
  map.setAgents(byId('founders').checked);
  map.setContours(byId('contours').checked);
  for (const button of layerButtons) button.disabled = button.dataset.layer !== 'terrain' && !world.layers[button.dataset.layer];
  const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });
  byId('biome-key').replaceChildren(...BIOMES.flatMap((biome, code) => {
    if (!world.counts[code]) return [];
    const entry = document.createElement('li');
    const swatch = document.createElement('i');
    const coverage = document.createElement('b');
    swatch.style.setProperty('--swatch', biome.color);
    coverage.textContent = percent.format(world.counts[code] / (world.rows * world.cols));
    entry.append(swatch, biome.label, coverage);
    return [entry];
  }));
  for (const marker of markerElements) marker.hidden = true;
  landmarks = demo ? points.map(({ row, col, lift }) => map.tilePoint(row, col, lift)) : [];
  chooseLayer('terrain');
  clearTile();
  showError();
}

function installControls() {
  for (const button of layerButtons) button.addEventListener('click', () => chooseLayer(button.dataset.layer));
  byId('open-file').addEventListener('click', () => byId('snapshot-file').click());
  byId('snapshot-file').addEventListener('change', async event => {
    const [file] = event.target.files;
    if (!file) return;
    try {
      showWorld(JSON.parse(await file.text()));
    } catch (error) {
      showError(error instanceof SyntaxError ? 'Choose a valid JSON snapshot.' : error.message);
    } finally {
      event.target.value = '';
    }
  });
  byId('zoom-in').addEventListener('click', () => map.zoom(1.25));
  byId('zoom-out').addEventListener('click', () => map.zoom(0.8));
  byId('overhead').addEventListener('click', () => map.reset(true));
  byId('reset').addEventListener('click', () => map.reset());
  byId('clear-tile').addEventListener('click', clearTile);
  byId('founders').addEventListener('change', event => map.setAgents(event.target.checked));
  byId('contours').addEventListener('change', event => map.setContours(event.target.checked));
  canvas.addEventListener('keydown', event => {
    const steps = { ArrowDown: [1, 0], ArrowUp: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    if (steps[event.key]) {
      const [row, col] = selected ?? [Math.floor(world.rows / 2), Math.floor(world.cols / 2)];
      const [dr, dc] = steps[event.key];
      inspect(Math.max(0, Math.min(world.rows - 1, row + dr)), Math.max(0, Math.min(world.cols - 1, col + dc)));
    } else if (event.key === 'Home') map.reset();
    else if (event.key === 'Escape') clearTile();
    else if (event.key === '+' || event.key === '=') map.zoom(1.25);
    else if (event.key === '-') map.zoom(0.8);
    else return;
    event.preventDefault();
  });
}

try {
  map = new TerrainMap(canvas, { onPick: inspect, onFrame: updateMapChrome });
  showWorld(JSON.parse(byId('initial-world').textContent), true);
  installControls();
} catch (error) {
  showError('The 3D world needs a browser with working WebGL 2.');
  console.error(error);
}
