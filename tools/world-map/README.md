# The First Basin

The First Basin is a 128 × 128 island preset for GODSEED. Crown Ridge divides the island,
Mirror Lake sits in its northwestern basin, and Pine Reach follows the southern coast.
The atlas renders the engine's terrain, normalized elevation, resource stocks and
founder positions from the tick-zero snapshot. It also opens other native `WorldSnapshot`
JSON exports with terrain and elevation.

## Use it in GODSEED

On the client, choose **World → Layers → 3D Relief**. Drag to orbit, right-drag to pan,
scroll or pinch to zoom, and click a tile or marker to open the inspector. The 3D
projection appears for sessions with elevation. The synthetic fixture already supplies
it. The dedicated atlas below opens the First Basin engine snapshot offline.

## Build the offline atlas

From the repo root with the Python simulation dependencies installed:

```sh
python tools/world-map/export_snapshot.py
npm ci --prefix tools/world-map
npm --prefix tools/world-map run build
```

Open `tools/world-map/dist/godseed-map.html` in a WebGL 2 browser. The file includes the
renderer, fonts and seed snapshot. In **Map layers**, choose Food, Wood, Stone or Ore to
inspect stocks. **Open snapshot** accepts the engine's native JSON exports, including
the examples in `docs/simulation/samples/`.

To run the same geography in the simulation:

```sh
python -m simulation.run --config configs/worlds/first_basin.yaml --seed 36
```
