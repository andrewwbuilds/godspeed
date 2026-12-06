import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { BIOMES, RESOURCE_LAYERS, prepareSurface, readWorld } from './snapshot.mjs';

const clamp = THREE.MathUtils.clamp;
const mix = THREE.MathUtils.lerp;
const palette = BIOMES.map(biome => new THREE.Color(biome.color));
const waterDepth = new THREE.Color('#2b6672');
const shallows = new THREE.Color('#248187');
const dryGrass = new THREE.Color('#b1a66a');
const weatheredRock = new THREE.Color('#566666');
const VIEW_DIRECTION = new THREE.Vector3(0.80, 1.17, 1.36).normalize();
const directions = [[0, -1], [1, 0], [0, 1], [-1, 0]];

function noise(x, y) {
  const value = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return value - Math.floor(value);
}

function sample(world, x, z) {
  const col = clamp(x + (world.cols - 1) / 2, 0, world.cols - 1);
  const row = clamp(z + (world.rows - 1) / 2, 0, world.rows - 1);
  const left = Math.floor(col);
  const top = Math.floor(row);
  const right = Math.min(left + 1, world.cols - 1);
  const bottom = Math.min(top + 1, world.rows - 1);
  return [top * world.cols + left, top * world.cols + right,
    bottom * world.cols + left, bottom * world.cols + right, col - left, row - top];
}

function interpolate(values, [a, b, c, d, tx, tz]) {
  return mix(mix(values[a], values[b], tx), mix(values[c], values[d], tx), tz);
}

function surfaceMaterial(uniforms) {
  const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95 });
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>
        attribute float wet;
        attribute float elevation;
        varying vec3 surfacePosition;
        varying float surfaceWet;
        varying float surfaceElevation;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        surfacePosition = position;
        surfaceWet = wet;
        surfaceElevation = elevation;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform float waterTime;
        uniform float showContours;
        varying vec3 surfacePosition;
        varying float surfaceWet;
        varying float surfaceElevation;

        float grain(vec2 point) {
          vec2 cell = floor(point);
          vec2 blend = fract(point);
          blend = blend * blend * (3.0 - 2.0 * blend);
          vec4 hash = fract(sin(vec4(dot(cell, vec2(127.1, 311.7))) +
            vec4(0.0, 127.1, 311.7, 438.8)) * 43758.5453);
          return mix(mix(hash.x, hash.y, blend.x), mix(hash.z, hash.w, blend.x), blend.y);
        }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec2 p = surfacePosition.xz;
        float water = smoothstep(0.57, 0.95, surfaceWet);
        float grainValue = grain(p * 6.5) * 0.52 + grain(p * 1.7) * 0.48;
        float landGrain = mix(0.87, 1.13, grainValue);
        float swell = sin(p.x * 0.96 + p.y * 0.46 + grain(p * 0.17) * 5.0 + waterTime * 0.34);
        float ripple = pow(max(0.0, swell), 10.0) * smoothstep(0.48, 0.75, grain(p * 0.62));
        float shoal = 1.0 - smoothstep(0.04, 0.12, abs(surfaceWet - 0.66));
        diffuseColor.rgb *= mix(landGrain, 0.96 + swell * 0.035, water);
        diffuseColor.rgb += vec3(0.033, 0.074, 0.065) * (ripple * water + shoal * 0.28);
        float bands = surfaceElevation * 25.0;
        float trace = abs(fract(bands - 0.5) - 0.5);
        float line = 1.0 - smoothstep(0.018, max(0.045, fwidth(bands)) + 0.045, trace);
        diffuseColor.rgb *= 1.0 - 0.36 * showContours * line * (1.0 - water);`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(roughnessFactor, 0.54, water);`);
  };
  return material;
}

function tinted(geometry, rgb) {
  const color = new THREE.Color(rgb);
  const count = geometry.getAttribute('position').count;
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) color.toArray(colors, i * 3);
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geometry;
}

function conifer() {
  const trunk = tinted(new THREE.CylinderGeometry(0.065, 0.115, 0.68, 5), '#6e5142');
  trunk.translate(0, 0.32, 0);
  const tiers = [
    [0.56, 0.83, 0.74, 0.0, '#315642'],
    [0.45, 0.83, 1.08, 0.4, '#426f51'],
    [0.31, 0.74, 1.40, 0.8, '#558461'],
  ].map(([radius, height, y, rotation, color]) => {
    const crown = tinted(new THREE.ConeGeometry(radius, height, 6), color);
    crown.rotateY(rotation);
    crown.translate(0, y, 0);
    return crown;
  });
  const parts = [trunk, ...tiers];
  const geometry = mergeGeometries(parts);
  for (const part of parts) part.dispose();
  return geometry;
}

export class TerrainMap {
  constructor(canvas, { onPick = () => {}, onAgentPick, onFrame = () => {}, terrainBrightness = 1 } = {}) {
    this.canvas = canvas;
    this.onPick = onPick;
    this.onAgentPick = onAgentPick;
    this.onFrame = onFrame;
    this.terrainBrightness = terrainBrightness;
    this.showTrees = true;
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 2200);
    this.renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 0.96;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.shadowMap.autoUpdate = false;
    this.scene.add(new THREE.HemisphereLight(0xe4fff6, 0x6a7580, 1.62));
    this.sun = new THREE.DirectionalLight(0xffe1b9, 2.35);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(1536, 1536);
    this.sun.shadow.normalBias = 0.22;
    this.sun.shadow.bias = -0.00013;
    this.scene.add(this.sun, this.sun.target);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.105;
    this.controls.minPolarAngle = 0.0001;
    this.controls.maxPolarAngle = Math.PI * 0.455;
    this.controls.minZoom = 0.62;
    this.controls.maxZoom = 5;
    this.controls.rotateSpeed = 0.66;
    this.controls.zoomSpeed = 0.86;
    this.controls.touches.ONE = THREE.TOUCH.ROTATE;
    this.controls.touches.TWO = THREE.TOUCH.DOLLY_PAN;

    this.uniforms = { waterTime: { value: 0 }, showContours: { value: 0 } };
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    this.raycaster = new THREE.Raycaster();
    this.pointerDown = event => {
      if (event.isPrimary) this.press = [event.clientX, event.clientY, event.button];
      else this.press = null;
    };
    this.pointerUp = event => this.pick(event);
    canvas.addEventListener('pointerdown', this.pointerDown);
    canvas.addEventListener('pointerup', this.pointerUp);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.renderer.setAnimationLoop(time => {
      if (document.hidden || !this.world) return;
      this.controls.update();
      this.uniforms.waterTime.value = this.reducedMotion.matches ? 0 : time / 1000;
      this.renderer.render(this.scene, this.camera);
      this.onFrame(this, time);
    });
  }

  setSnapshot(snapshot, { seaLevel } = {}) {
    const world = readWorld(snapshot, seaLevel);
    this.mountWorld(world);
    this.setAgentMarkers(world.agents, true);
    return world;
  }

  setGrid(grid, seaLevel, keepView = false) {
    const world = prepareSurface(grid, seaLevel);
    this.mountWorld(world, keepView && this.world?.rows === world.rows && this.world?.cols === world.cols);
  }

  mountWorld(world, keepView = false) {
    if (this.model) this.releaseModel();
    this.world = world;
    this.model = new THREE.Group();
    this.scene.add(this.model);
    const diagonal = Math.hypot(world.rows, world.cols);
    this.baseDepth = Math.max(1.6, Math.min(world.rows, world.cols) * 0.047);
    this.focus = new THREE.Vector3(0, diagonal * 0.022, 0);
    this.sun.position.set(-diagonal * 0.60, diagonal * 0.67, diagonal * 0.42);
    const shadowCamera = this.sun.shadow.camera;
    Object.assign(shadowCamera, { left: -diagonal * 0.58, right: diagonal * 0.58,
      top: diagonal * 0.58, bottom: -diagonal * 0.58, far: diagonal * 2.6 });
    shadowCamera.updateProjectionMatrix();
    this.makeTerrain();
    this.makeBase();
    this.makeTrees();
    this.agents = new THREE.Group();
    this.pins = null;
    this.agentIds = [];
    this.model.add(this.agents);
    this.layerActive = false;
    this.refreshTrees();
    this.resize();
    if (!keepView) this.reset();
    this.renderer.shadowMap.needsUpdate = true;
  }

  heightAt(x, z, corners = sample(this.world, x, z)) {
    return interpolate(this.world.surface, corners);
  }

  tilePoint(row, col, rise = 0) {
    const x = col + 0.5 - this.world.cols / 2;
    const z = row + 0.5 - this.world.rows / 2;
    return new THREE.Vector3(x, this.heightAt(x, z) + rise, z);
  }

  makeTerrain() {
    const { rows, cols, biomes, elevation, waterline } = this.world;
    this.segmentsX = Math.min(320, cols * 2);
    this.segmentsZ = Math.min(320, rows * 2);
    const geometry = new THREE.PlaneGeometry(cols, rows, this.segmentsX, this.segmentsZ);
    geometry.rotateX(-Math.PI / 2);
    const positions = geometry.getAttribute('position');
    const wet = Float32Array.from(biomes, biome => Number(biome < 2));
    const wetVertices = new Float32Array(positions.count);
    const heights = new Float32Array(positions.count);
    this.samples = new Array(positions.count);
    this.baseColors = new Float32Array(positions.count * 3);
    const tileColors = new Array(biomes.length);
    const tileColorAt = i => {
      if (tileColors[i]) return tileColors[i];
      const biome = biomes[i];
      const color = palette[biome].clone();
      const drift = noise(i % cols, Math.floor(i / cols));
      if (biome === 0) color.lerp(waterDepth, clamp((elevation[i] - waterline + 0.16) * 4, 0, 0.65));
      if (biome === 1) color.lerp(shallows, clamp((waterline - elevation[i]) * 12, 0, 0.65));
      if (biome === 3) color.lerp(dryGrass, drift * 0.25);
      if (biome === 5) color.lerp(weatheredRock, drift * 0.30);
      tileColors[i] = color.multiplyScalar((0.87 + drift * 0.23) * this.terrainBrightness);
      return tileColors[i];
    };
    const color = new THREE.Color();
    const lower = new THREE.Color();
    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i);
      const z = positions.getZ(i);
      const corners = sample(this.world, x, z);
      const [a, b, c, d, tx, tz] = corners;
      this.samples[i] = corners;
      positions.setY(i, this.heightAt(x, z, corners));
      wetVertices[i] = interpolate(wet, corners);
      heights[i] = interpolate(elevation, corners);
      color.copy(tileColorAt(a)).lerp(tileColorAt(b), tx);
      lower.copy(tileColorAt(c)).lerp(tileColorAt(d), tx);
      color.lerp(lower, tz).toArray(this.baseColors, i * 3);
    }
    geometry.computeVertexNormals();
    geometry.setAttribute('wet', new THREE.BufferAttribute(wetVertices, 1));
    geometry.setAttribute('elevation', new THREE.BufferAttribute(heights, 1));
    geometry.setAttribute('color', new THREE.BufferAttribute(this.baseColors.slice(), 3));
    this.land = new THREE.Mesh(geometry, surfaceMaterial(this.uniforms));
    this.land.castShadow = true;
    this.land.receiveShadow = true;
    this.model.add(this.land);
  }

  makeBase() {
    const halfX = this.world.cols / 2;
    const halfZ = this.world.rows / 2;
    const rim = [];
    for (let i = 0; i < this.segmentsX; i++) rim.push([mix(-halfX, halfX, i / this.segmentsX), -halfZ]);
    for (let i = 0; i < this.segmentsZ; i++) rim.push([halfX, mix(-halfZ, halfZ, i / this.segmentsZ)]);
    for (let i = 0; i < this.segmentsX; i++) rim.push([mix(halfX, -halfX, i / this.segmentsX), halfZ]);
    for (let i = 0; i < this.segmentsZ; i++) rim.push([-halfX, mix(halfZ, -halfZ, i / this.segmentsZ)]);
    const sections = [0, -0.10, -0.21, -0.35, -0.78, -0.88, -1];
    const colors = ['#244655', '#284c57', '#132c39', '#183742', '#0d2531', '#234551', '#102831'];
    const strata = ['#68734f', '#514d40', '#373b32', '#333e3b', '#0d2531', '#234551', '#102831'];
    const positions = [];
    const vertexColors = [];
    const indices = [];
    const color = new THREE.Color();
    const stratum = new THREE.Color();
    rim.forEach(([x, z], i) => {
      const rise = this.heightAt(x, z);
      sections.forEach((fraction, j) => {
        const y = this.baseDepth * fraction + rise * Math.max(0, 1 + fraction * 5);
        positions.push(x, y, z);
        color.set(colors[j]).lerp(stratum.set(strata[j]), clamp(rise / 6, 0, 1))
          .multiplyScalar(0.89 + noise(i * 0.7, j * 3) * 0.20);
        color.toArray(vertexColors, vertexColors.length);
        if (j < sections.length - 1) {
          const a = i * sections.length + j;
          const b = ((i + 1) % rim.length) * sections.length + j;
          indices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      });
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(vertexColors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const rock = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.83 });
    this.model.add(new THREE.Mesh(geometry, rock));

    const bottom = new THREE.Mesh(new THREE.PlaneGeometry(this.world.cols, this.world.rows),
      new THREE.MeshBasicMaterial({ color: 0x132b36 }));
    bottom.rotation.x = Math.PI / 2;
    bottom.position.y = -this.baseDepth;
    this.model.add(bottom);

    const rimPoints = rim.map(([x, z]) => new THREE.Vector3(x, this.heightAt(x, z) + 0.04, z));
    const lineStyle = new THREE.LineBasicMaterial({ color: 0x9bc6bf, opacity: 0.31, transparent: true });
    this.model.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(rimPoints), lineStyle));

    const ticks = [];
    const interval = Math.max(4, Math.round(rim.length / 32));
    rim.forEach(([x, z], i) => {
      if (i % interval !== 0) return;
      const length = i % (interval * 2) === 0 ? 1.46 : 0.79;
      const dx = Math.abs(x) === halfX ? Math.sign(x) * length : 0;
      const dz = Math.abs(z) === halfZ ? Math.sign(z) * length : 0;
      const y = this.heightAt(x, z) + 0.04;
      ticks.push(new THREE.Vector3(x, y, z), new THREE.Vector3(x + dx, y, z + dz));
    });
    this.model.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ticks), lineStyle));
  }

  makeTrees() {
    const { rows, cols, biomes, layers } = this.world;
    const samples = [];
    const forestChance = Math.min(0.94, 1900 / Math.max(1, this.world.counts[4]));
    for (let i = 0; i < biomes.length; i++) {
      if (biomes[i] !== 4 || (layers?.wood && layers.wood[i] <= 0)) continue;
      const row = Math.floor(i / cols);
      const col = i % cols;
      if (noise(col + 21, row + 16) > forestChance) continue;
      const x = col + 0.5 - cols / 2 + (noise(row, col) - 0.5) * 0.74;
      const z = row + 0.5 - rows / 2 + (noise(col + 6, row + 9) - 0.5) * 0.74;
      const rand = noise(x, z);
      const scale = 0.54 + rand * 0.88;
      samples.push({ x, z, rand, scale });
      if (rand > 0.58 && forestChance > 0.8) {
        samples.push({ x: x + 0.43, z: z - 0.31, rand: 1 - rand, scale: scale * 0.62 });
      }
    }
    this.trees = new THREE.InstancedMesh(conifer(),
      new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.91 }), samples.length);
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    samples.forEach(({ x, z, rand, scale }, i) => {
      dummy.position.set(x, this.heightAt(x, z) - 0.12, z);
      dummy.rotation.set(0, rand * Math.PI * 2, (rand - 0.5) * 0.13);
      dummy.scale.set(scale * 0.83, scale, scale * 0.83);
      dummy.updateMatrix();
      this.trees.setMatrixAt(i, dummy.matrix);
      color.setHSL(0.24 + rand * 0.18, 0.19 + rand * 0.11, 0.72 + rand * 0.25);
      this.trees.setColorAt(i, color);
    });
    this.trees.castShadow = true;
    this.trees.receiveShadow = true;
    this.model.add(this.trees);
  }

  setAgentMarkers(agents, withStems = false) {
    const { cols, rows, biomes } = this.world;
    if (!this.pins || this.pins.instanceMatrix.count < agents.length) {
      if (this.pins) {
        this.agents.remove(this.pins);
        this.pins.geometry.dispose();
        this.pins.material.dispose();
        this.pins.dispose();
      }
      const capacity = 2 ** Math.ceil(Math.log2(Math.max(1, agents.length)));
      this.pins = new THREE.InstancedMesh(new THREE.OctahedronGeometry(0.39),
        new THREE.MeshBasicMaterial({ color: 0xffffff }), capacity);
      this.pins.frustumCulled = false;
      this.pins.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      this.agents.add(this.pins);
    }
    const pins = this.pins;
    pins.count = agents.length;
    this.agentIds.length = agents.length;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const stems = [];
    agents.forEach(({ position: [row, col], agent_id: id, color: tint = 0xffe3a1, selected }, i) => {
      const tile = this.tilePoint(row, col, 0.16);
      const index = clamp(Math.round(row), 0, rows - 1) * cols + clamp(Math.round(col), 0, cols - 1);
      const rise = biomes[index] === 4 && this.trees.visible ? 2.45 : 1.0;
      dummy.position.copy(tile).addScaledVector(THREE.Object3D.DEFAULT_UP, rise);
      dummy.scale.set(1, 1.36, 1).multiplyScalar(selected ? 1.85 : 1);
      dummy.updateMatrix();
      pins.setMatrixAt(i, dummy.matrix);
      pins.setColorAt(i, color.set(tint));
      this.agentIds[i] = id;
      if (withStems) stems.push(tile, dummy.position.clone());
    });
    pins.instanceMatrix.needsUpdate = true;
    if (pins.instanceColor) pins.instanceColor.needsUpdate = true;
    pins.boundingSphere = null;
    if (withStems) {
      this.agents.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(stems),
        new THREE.LineBasicMaterial({ color: 0xeac87f, opacity: 0.63, transparent: true })));
    }
  }

  setLayer(layer) {
    const values = this.world.layers?.[layer];
    this.paintLayer(values, this.world.maxima?.[layer] || 1, RESOURCE_LAYERS[layer]?.color);
  }

  setResourceField(field, channel) {
    const visible = field && channel !== null && channel >= 0 && channel < field.channels &&
      field.data.length === this.world.rows * this.world.cols * field.channels;
    this.paintLayer(visible ? field.data : null, 1, '#d1fba0', field?.channels, channel);
  }

  paintLayer(values, peak, hue, stride = 1, offset = 0) {
    const colors = this.land.geometry.getAttribute('color');
    colors.array.set(this.baseColors);
    if (values) {
      const accent = new THREE.Color(hue);
      const ground = new THREE.Color('#354b4b');
      const color = new THREE.Color();
      this.samples.forEach(([a, b, c, d, tx, tz], i) => {
        color.fromArray(this.baseColors, i * 3).lerp(ground, 0.62).multiplyScalar(0.66);
        const weight = mix(mix(values[a * stride + offset], values[b * stride + offset], tx),
          mix(values[c * stride + offset], values[d * stride + offset], tx), tz);
        const amount = clamp(weight / peak, 0, 1);
        color.lerp(accent, Math.pow(amount, 0.68) * 0.91).toArray(colors.array, i * 3);
      });
    }
    colors.needsUpdate = true;
    this.layerActive = Boolean(values);
    this.refreshTrees();
  }

  setVegetation(visible) {
    this.showTrees = visible;
    this.refreshTrees();
  }

  refreshTrees() {
    if (!this.trees) return;
    const visibility = this.showTrees && !this.layerActive;
    if (this.trees.visible === visibility) return;
    this.trees.visible = visibility;
    this.renderer.shadowMap.needsUpdate = true;
  }

  setAgents(visible) { this.agents.visible = visible; }
  setContours(visible) { this.uniforms.showContours.value = Number(visible); }

  selectTile(row, col) {
    this.clearSelection();
    const center = this.tilePoint(row, col);
    const points = [];
    for (const [dx, dz] of directions) {
      for (const along of [-0.46, -0.23, 0, 0.23]) {
        const x = center.x + dx * 0.46 - dz * along;
        const z = center.z + dz * 0.46 + dx * along;
        points.push(new THREE.Vector3(x, this.heightAt(x, z) + 0.28, z));
      }
    }
    this.selection = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({ color: 0xffedb1 }));
    this.model.add(this.selection);
  }

  clearSelection() {
    if (!this.selection) return;
    this.model.remove(this.selection);
    this.selection.geometry.dispose();
    this.selection.material.dispose();
    this.selection = null;
  }

  pick(event) {
    const press = this.press;
    this.press = null;
    if (!this.land || !press || press[2] !== 0 || !event.isPrimary ||
        Math.hypot(event.clientX - press[0], event.clientY - press[1]) > 5) return;
    const rect = this.canvas.getBoundingClientRect();
    this.raycaster.setFromCamera(new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      1 - ((event.clientY - rect.top) / rect.height) * 2,
    ), this.camera);
    const [hit] = this.raycaster.intersectObject(this.land);
    const [pin] = this.onAgentPick && this.pins && this.agents.visible ? this.raycaster.intersectObject(this.pins) : [];
    if (pin && (!hit || pin.distance < hit.distance) && this.agentIds[pin.instanceId] !== undefined) {
      if (this.onAgentPick) {
        this.onAgentPick(this.agentIds[pin.instanceId]);
        return;
      }
    }
    if (hit) {
      this.onPick(clamp(Math.floor(hit.point.z + this.world.rows / 2), 0, this.world.rows - 1),
        clamp(Math.floor(hit.point.x + this.world.cols / 2), 0, this.world.cols - 1));
    }
  }

  resize() {
    if (!this.world) return;
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (width < 1 || height < 1) return;
    const aspect = width / height;
    const diameter = Math.hypot(this.world.rows, this.world.cols);
    const size = Math.max(diameter * 0.69, diameter / (aspect * 0.94));
    Object.assign(this.camera, { left: -size * aspect / 2, right: size * aspect / 2,
      top: size / 2, bottom: -size / 2, far: diameter * 9 });
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  reset(overhead = false) {
    // Flush any damped deltas from the previous orbit before resetting the pose.
    this.controls.enableDamping = false;
    this.controls.update();
    this.controls.target.copy(this.focus);
    this.camera.position.copy(this.focus).addScaledVector(
      overhead ? new THREE.Vector3(0, 1, 0.0002) : VIEW_DIRECTION,
      Math.hypot(this.world.rows, this.world.cols) * 1.48,
    );
    this.camera.zoom = 1;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.controls.enableDamping = !this.reducedMotion.matches;
  }

  zoom(factor) {
    this.camera.zoom = clamp(this.camera.zoom * factor, this.controls.minZoom, this.controls.maxZoom);
    this.camera.updateProjectionMatrix();
  }

  focusTile(row, col) {
    const nextTarget = this.tilePoint(row, col, 1);
    this.camera.position.add(nextTarget.clone().sub(this.controls.target));
    this.controls.target.copy(nextTarget);
  }

  canSee(point) {
    const step = this.camera.position.clone().sub(this.controls.target).normalize();
    const probe = point.clone();
    const { cols, rows } = this.world;
    for (let i = 0; i < Math.min(cols, rows); i++) {
      probe.add(step);
      if (Math.abs(probe.x) > cols / 2 || Math.abs(probe.z) > rows / 2) return true;
      if (this.heightAt(probe.x, probe.z) > probe.y + 0.15) return false;
    }
    return true;
  }

  releaseModel() {
    this.clearSelection();
    const materials = new Set();
    this.model.traverse(object => {
      object.geometry?.dispose();
      if (object.isInstancedMesh) object.dispose();
      if (object.material) materials.add(object.material);
    });
    for (const material of materials) material.dispose();
    this.scene.remove(this.model);
  }

  dispose() {
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener('pointerdown', this.pointerDown);
    this.canvas.removeEventListener('pointerup', this.pointerUp);
    this.controls.dispose();
    if (this.model) this.releaseModel();
    this.sun.shadow.dispose();
    this.renderer.dispose();
  }
}
