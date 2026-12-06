# GODSEED visual design

The world view should read as an instrument looking into a living system, not as a business
dashboard: a dark specimen field, muted procedural terrain, and bright, self-luminous agents
whose colour carries lineage. Panels are thin glass with instrument registration marks. Every
number is set in a monospaced face so it reads as a measurement.

Implementation: `client/src/render/palette.ts` (colours), `client/src/styles.css` (UI tokens),
`client/src/render/terrainPainter.ts` (terrain), `client/src/render/textures.ts` (sprites),
`client/src/ui/EvidenceIcon.tsx` (evidence glyphs).

## Principles

1. **Agents are the brightest thing on screen.** Terrain is dark and desaturated (OKLCH
   lightness ~0.2–0.45); agents are drawn additively at lightness 0.68–0.9. Effects sit
   between the two.
2. **Colour is a hint; shape and text carry identity.** Lineage colour is never the only way to
   tell two lineages apart: the inspector shows the lineage id, and *Isolate lineage* greys out
   every other lineage. Evidence levels differ by glyph shape, not just colour.
3. **No meaning is drawn that was not measured.** Communication is drawn as a spatial ripple at
   the emitter, in one neutral colour for every symbol. Symbol indices appear only as `#k` in
   the inspector and feed, with the note that they are arbitrary tokens.
4. **Provenance is always visible.** A synthetic or mock session shows a hazard-striped
   `SYNTHETIC / MOCK SESSION · fixture data · not results` tag in the chrome of every screen.
   Real sessions show a plain outlined `REAL` tag.
5. **Precision over decoration.** Thin 1 px hairlines, tabular numerals, no drop shadows on
   data, no gradients that encode nothing.

## Palette

| token | hex | use |
|---|---|---|
| void | `#05070b` | background outside the world, canvas clear colour |
| panel | `rgba(9,13,19,0.82)` + 10 px backdrop blur | HUD, inspector, feed, layers |
| hairline | `rgba(196,226,255,0.10)` / strong `0.22` | borders, separators, registration marks |
| ink | `#dbe3ea` | primary text |
| ink-dim | `#8a95a3` | labels, secondary text |
| ink-faint | `#5b6573` | ticks, fine print |
| accent (phosphor) | `#b6ff6a` | focus, active state, live data, brand mark |
| signal | `#bfefff` | communication ripples, agent links |
| give | `#ffc46b` | transfer pulses |
| attack | `#ff5a6e` | attack pulses, LIVE indicator |
| birth | `#d8ffb0` | birth glyphs |
| death | `#8a8f99` | death implosions |
| synthetic | `#ffb347` / `#f39b2a` | SYNTHETIC hazard tag only; never used for data |

## Typography

- **IBM Plex Sans Condensed** (400/500/600) for UI labels. Labels are uppercase with
  0.12 em tracking at 10 px, which keeps panels dense without shrinking text.
- **IBM Plex Mono** (400/500) for every number, id, tick and symbol, with tabular numerals so
  counters do not jitter.
- Both ship with the app via `@fontsource` (SIL OFL), so there is no network dependency.

## Terrain and biomes

Terrain is painted once per keyframe into a texture with up to 8 texels per cell (capped at a
1024 px texture): biome colour sampled at a noise-warped position (organic boundaries instead
of cell staircases), blended 35 % with bilinear colour, hillshade from elevation lit from the
north-west, faint contour lines every 1/22 of elevation on land, depth tint and a shoreline glow
on water, and a fine grain. Vegetation (plant biomass) is a separate soft moss layer updated as
resources change, so grazing is visible.

| code (synthetic fixture) | biome | base colour |
|---|---|---|
| 0 | deep water | `#08182a` |
| 1 | shallow water | `#10324a` |
| 2 | shore | `#433f31` |
| 3 | grassland | `#26371f` |
| 4 | forest | `#17301f` |
| 5 | dry scrub | `#3f3626` |
| 6 | rock | `#34353d` |
| 7 | snow | `#6c737c` |
| 8 | wetland | `#1d3a35` |

Real simulations document their own terrain codes (contracts: WorldSnapshot.terrain is
environment-documented). Codes without an entry get a neutral low-chroma colour derived from
the code (`biomeColor`) and their legend name from the server capabilities.

Resource-density overlays use one sequential ramp for every resource type
(`#0b2b3a → #0f5a5c → #2e9c6e → #9bd84f → #f3ffb0 → #ffffff`), transparent below 2 %.
The agent density heatmap (far-zoom LOD) uses a separate warm ramp
(`#2a0f3d → #6a1b6b → #c2367a → #ff7f50 → #ffd27a → #ffffff`) on a log scale so it is never
confused with a resource layer.

## Lineage colours

`lineageColor(id)` in `palette.ts`:

- Hue walks the golden angle (137.5°) from 20°, so consecutive lineage ids land far apart on
  the hue wheel.
- Lightness/chroma cycles through three tiers every 7 ids: (L 0.80, C 0.15), (0.68, 0.17),
  (0.87, 0.13). The first 21 lineages get distinct (hue, tier) pairs (unit-tested).
- Colours are computed in OKLCH, so equal steps look equally different, and gamut-clipped to
  sRGB.
- Beyond ~20 simultaneous lineages colours inevitably repeat. That is accepted: colour is a
  hint. Identity comes from the inspector (lineage `L<id>`), *Isolate lineage* (others drawn
  grey at 35 % alpha, trails hidden), and the region inspector's lineage census.
- Unknown lineage (`-1`: not reported and not derivable from observed births) is neutral grey
  `#a8adb8`.

## Agents, motion and effects

| element | rendering |
|---|---|
| agent body (detail LOD) | soft glow sprite (white core, halo, dark pupil) tinted by lineage, additive blend, 10–30 px |
| agent dot (dots LOD) | 2–5 px disc in lineage colour |
| density (far LOD) | per-cell count heatmap; the selected agent stays drawn on top |
| movement | positions interpolated between the last two authoritative ticks; newborns fade in |
| trails | the agent's positions in the previous 6 buffered ticks as fading dots (detail LOD only) |
| communication | two concentric signal-coloured rings expanding from the emitter over 1.1 s; identical for every symbol |
| give / attack | one expanding ring in give / attack colour at the actor |
| death | a grey ring contracting and fading |
| selection | white ring with a slow pulse, outer ring in lineage colour, four rotating tick marks |
| region selection | accent rectangle, 8 % fill |
| objects | small diamonds in three tones by kind, hidden below 3 px/cell |

## Evidence-level iconography

Every observation or finding is tagged with one of four levels. Shape carries the meaning so
the glyphs survive colour blindness and greyscale.

| level | glyph | colour | meaning |
|---|---|---|---|
| observed | ● solid dot | ink `#dbe3ea` | recorded directly by the simulation (events, births, deaths, positions) |
| statistical | ▁▃▅ three rising bars | `#7fd3ff` | pattern detected by analysis, not causally tested |
| validated | ◇ with check | `#b6ff6a` | survived controlled interventions (ablation, shuffling, null models) |
| speculative | ◌ dashed hollow circle | `#c79bff` | a hypothesis or interpretation only |

In this release only *observed* appears (event feed, inspector histories) because nothing else
has been computed. The stub screens show the legend and "No data yet".

## Layout

- Left: navigation rail (World, Civilization, Genealogy, Communication, Technology, Timeline,
  Laboratory). Glyph + label; labels hide below 820 px.
- World screen: full-bleed canvas; HUD across the top (playback, tick, population, run state,
  render FPS / p95, LOD, link state); provenance tag below it; layers panel top-left; event
  feed bottom-left; inspector on the right; timeline scrubber along the bottom.
- Below 820 px the panels stack in one column (HUD, tag, layers, inspector, timeline) and the
  event feed hides; the canvas stays full-bleed underneath.

## Isometric view

`I` or *Isometric* switches to a 2:1 isometric projection (rotate 45°, squash y by 0.5). It is
a pure camera projection applied to the terrain texture and to agent screen positions, so
picking, culling, follow and region selection work unchanged. Elevation is conveyed by
hillshade, not by vertical displacement.

## 3D relief

World → Layers → **3D Relief** projects the same terrain and agent positions into an
orbitable orthographic diorama. Elevation is visually exaggerated. The renderer draws
seven native biomes plus scrub and wetland when supplied by the fixture, softens cell
boundaries, and shows the shoreline against a cutaway base. Agent markers retain their
lineage colours. A click opens the shared inspector for an agent or a single tile.

3D Relief is available for sessions that supply elevation. The synthetic client does so;
a server stream can include packed `elevation` with the same `[H, W]` shape as `terrain`
in its keyframe. The view uses the current resource layer, vegetation toggle and lineage
filter. The map of **The First Basin** uses the same renderer with the native engine's
seed-36 snapshot and dedicated resource legend. See [the atlas](../../tools/world-map/README.md).
