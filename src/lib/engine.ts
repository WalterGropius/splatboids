import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PackedSplats, SparkRenderer, SplatMesh, setPackedSplat } from "@sparkjsdev/spark";
import { CpuBoidSim } from "./sim/cpu";
import { type BoidParams, type BoidSim, FLOATS_PER_BOID } from "./sim/types";
import { WebGpuBoidSim } from "./sim/webgpu";
import { DEFAULT_JELLY, FlowGrid, type JellyParams, JellySim } from "./jelly/jelly";
import { FieldGrid } from "./jelly/marching";
import { createBackDepthMaterial, createBackdrop, createJellyMaterial } from "./jelly/materials";

export type ColorMode = "heading" | "speed" | "density";
export type Backend = "auto" | "webgpu" | "cpu";
export const CPU_MAX_BOIDS = 15000;

export interface RenderParams {
  /** Base gaussian radius (world units). */
  splatScale: number;
  /** How much a gaussian stretches along its velocity at max speed. */
  stretch: number;
  /** Cross-section thickness relative to splatScale. */
  thickness: number;
  opacity: number;
  colorMode: ColorMode;
  autoRotate: boolean;
  showAttractor: boolean;
  /** Draw the gaussians (turn off to see only the jello). */
  showSplats: boolean;
  showBox: boolean;
}

export const DEFAULT_RENDER: RenderParams = {
  splatScale: 0.045,
  stretch: 2.2,
  thickness: 0.55,
  opacity: 0.85,
  colorMode: "heading",
  autoRotate: true,
  showAttractor: false,
  showSplats: true,
  showBox: true,
};

/** Upper bound on marching-cubes output, to keep a runaway field from eating memory. */
const MAX_JELLY_VERTICES = 1_500_000;
/** Boids beyond this many are subsampled when the flock itself becomes the liquid. */
const FLOCK_FIELD_BOIDS = 40000;

export interface EngineStats {
  fps: number;
  simMs: number;
  backend: "webgpu" | "cpu" | "…";
  count: number;
  jellyMs: number;
  triangles: number;
}

// iq cosine palette: a + b * cos(2π (c t + d))
function palette(t: number, out: THREE.Color, mode: ColorMode) {
  const tau = Math.PI * 2;
  if (mode === "heading") {
    out.r = 0.55 + 0.45 * Math.cos(tau * (t + 0.0));
    out.g = 0.55 + 0.45 * Math.cos(tau * (t + 0.33));
    out.b = 0.55 + 0.45 * Math.cos(tau * (t + 0.67));
  } else if (mode === "speed") {
    // deep indigo -> magenta -> amber -> white-hot
    out.r = 0.5 + 0.5 * Math.cos(tau * (1.0 * t + 0.5));
    out.g = 0.5 + 0.5 * Math.cos(tau * (0.7 * t + 0.75));
    out.b = 0.5 + 0.5 * Math.cos(tau * (0.4 * t + 0.25));
    out.r = Math.min(1, out.r * 1.1 + t * 0.2);
  } else {
    // teal -> lime -> warm yellow for crowded boids
    out.r = 0.2 + 0.8 * t * t;
    out.g = 0.45 + 0.5 * Math.sqrt(t);
    out.b = 0.75 - 0.6 * t;
  }
  return out;
}

export class SplatBoidsEngine {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private spark: SparkRenderer;
  private mesh: SplatMesh | null = null;
  private packed: PackedSplats | null = null;
  private bounds: THREE.LineSegments;
  private attractorMarker: THREE.Mesh;
  private sim: BoidSim | null = null;
  private lastVersion = -1;
  private building = 0;
  private resizeObserver: ResizeObserver;
  private clock = new THREE.Timer();
  private time = 0;
  private frames = 0;
  private fpsAccum = 0;
  private simMs = 0;
  private color = new THREE.Color();
  private disposed = false;
  private attractor: [number, number, number] = [0, 0, 0];
  private floor: THREE.GridHelper;
  private backdrop: THREE.Mesh;

  // ---- jello layer
  private jellyScene = new THREE.Scene();
  private backScene = new THREE.Scene();
  private jellyGeom = new THREE.BufferGeometry();
  private jellyMat = createJellyMaterial();
  private backMat = createBackDepthMaterial();
  private jellyFront: THREE.Mesh;
  private jellyBack: THREE.Mesh;
  private rtScene: THREE.WebGLRenderTarget;
  private rtBack: THREE.WebGLRenderTarget;
  private field: FieldGrid | null = null;
  private fieldKey = "";
  private flow: FlowGrid | null = null;
  private flowKey = "";
  private boidsPerCell = 1;
  private jellySim: JellySim | null = null;
  private jellyKey = "";
  private fieldDirty = false;
  private geomArrays: Float32Array | null = null;
  private jellyMs = 0;
  private bufferSize = new THREE.Vector2();

  params: BoidParams;
  render: RenderParams;
  jelly: JellyParams = { ...DEFAULT_JELLY };
  onStats?: (s: EngineStats) => void;

  constructor(
    private container: HTMLElement,
    params: BoidParams,
    render: RenderParams,
  ) {
    this.params = params;
    this.render = render;

    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x05060a, 1);
    this.renderer.autoClear = false;
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(55, 1, 0.05, 200);
    this.camera.position.set(14, 7, 16);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.autoRotateSpeed = 0.35;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 60;

    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.scene.add(this.spark);

    const box = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
    this.bounds = new THREE.LineSegments(
      box,
      new THREE.LineBasicMaterial({ color: 0x3a4060, transparent: true, opacity: 0.35 }),
    );
    this.scene.add(this.bounds);

    this.attractorMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.12, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 }),
    );
    this.scene.add(this.attractorMarker);

    this.floor = new THREE.GridHelper(1, 16, 0x4a5490, 0x262c4a);
    const fm = this.floor.material as THREE.Material;
    fm.transparent = true;
    fm.opacity = 0.35;
    this.scene.add(this.floor);

    this.backdrop = createBackdrop();
    this.scene.add(this.backdrop);

    // Jello: one geometry, drawn twice (back faces → thickness, front faces → refraction).
    this.jellyFront = new THREE.Mesh(this.jellyGeom, this.jellyMat);
    this.jellyBack = new THREE.Mesh(this.jellyGeom, this.backMat);
    this.jellyFront.frustumCulled = false;
    this.jellyBack.frustumCulled = false;
    this.jellyScene.add(this.jellyFront);
    this.backScene.add(this.jellyBack);
    const rtOpts = { type: THREE.HalfFloatType, depthBuffer: true } as const;
    this.rtScene = new THREE.WebGLRenderTarget(1, 1, rtOpts);
    this.rtBack = new THREE.WebGLRenderTarget(1, 1, rtOpts);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    this.renderer.setAnimationLoop(() => this.frame());
  }

  /** (Re)build the simulation and the splat buffer for a new count / backend. */
  async rebuild(count: number, backend: Backend) {
    const token = ++this.building;
    this.sim?.dispose();
    this.sim = null;

    let sim: BoidSim | null = null;
    if (backend !== "cpu") sim = await WebGpuBoidSim.create(count, this.params.bound);
    // The CPU fallback cannot keep up with GPU-scale flocks: cap it.
    if (!sim) sim = new CpuBoidSim(Math.min(count, CPU_MAX_BOIDS), this.params.bound);
    if (token !== this.building || this.disposed) {
      sim.dispose();
      return;
    }

    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.dispose();
    }
    // One gaussian per boid, written procedurally every time the sim produces a step.
    this.packed = new PackedSplats({ maxSplats: sim.count });
    this.packed.ensureSplats(sim.count);
    this.packed.numSplats = sim.count;
    this.mesh = new SplatMesh({ packedSplats: this.packed });
    this.scene.add(this.mesh);

    this.sim = sim;
    this.lastVersion = -1;
    this.writeSplats();
  }

  private resize() {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.getDrawingBufferSize(this.bufferSize);
    this.rtScene.setSize(this.bufferSize.x, this.bufferSize.y);
    this.rtBack.setSize(this.bufferSize.x, this.bufferSize.y);
  }

  /** Encode every boid as one anisotropic gaussian aligned to its velocity. */
  private writeSplats() {
    const sim = this.sim;
    const packed = this.packed;
    const mesh = this.mesh;
    if (!sim || !packed || !mesh || !packed.packedArray) return;
    if (sim.version === this.lastVersion) return;
    this.lastVersion = sim.version;

    const arr = packed.packedArray;
    const d = sim.data;
    const n = sim.count;
    const { splatScale, stretch, thickness, opacity, colorMode, showSplats } = this.render;
    const { maxSpeed, minSpeed, maxNeighbors } = this.params;

    // The jello listens to the same step: a coarse flow grid (blobs) or a density field (flock).
    const J = this.jelly;
    const flow = J.mode === "blobs" ? this.ensureFlow() : null;
    flow?.clear();
    const field = J.mode === "flock" ? this.ensureField() : null;
    const stride = Math.max(1, Math.ceil(n / FLOCK_FIELD_BOIDS));
    const ballR = 0.22 * J.blobbiness;
    const ballW = 0.5 * stride;
    if (field) {
      field.clear();
      this.fieldDirty = true;
    }
    const c = this.color;
    const invTau = 1 / (Math.PI * 2);
    const speedRange = Math.max(maxSpeed - minSpeed, 1e-3);

    for (let i = 0; i < n; i++) {
      const o = i * FLOATS_PER_BOID;
      const px = d[o], py = d[o + 1], pz = d[o + 2];
      const vx = d[o + 4], vy = d[o + 5], vz = d[o + 6];
      const sp = Math.hypot(vx, vy, vz) || 1e-6;
      const dx = vx / sp, dy = vy / sp, dz = vz / sp;

      // Shortest-arc rotation taking local +X onto the heading:
      // q = (cross(x, d), 1 + dot(x, d)) normalized.
      let qx = 0, qy = -dz, qz = dy, qw = 1 + dx;
      if (qw < 1e-5) {
        qx = 0; qy = 0; qz = 1; qw = 0; // heading == -X: rotate 180° about Z
      } else {
        const ql = Math.hypot(qy, qz, qw);
        qy /= ql; qz /= ql; qw /= ql;
      }

      const s01 = Math.min(Math.max((sp - minSpeed) / speedRange, 0), 1);
      const along = splatScale * (1 + stretch * s01);
      const across = splatScale * thickness;

      if (colorMode === "heading") {
        palette(Math.atan2(dz, dx) * invTau + 0.5 + dy * 0.15, c, colorMode);
      } else if (colorMode === "speed") {
        palette(s01, c, colorMode);
      } else {
        palette(Math.min(d[o + 3] / Math.max(maxNeighbors, 1), 1), c, colorMode);
      }

      if (showSplats) setPackedSplat(arr, i, px, py, pz, along, across, across, qx, qy, qz, qw, opacity, c.r, c.g, c.b);
      if (flow) flow.deposit(px, py, pz, vx, vy, vz, c.r, c.g, c.b);
      else if (field && i % stride === 0) field.addBall(px, py, pz, ballR, ballW, c.r, c.g, c.b);
    }

    if (flow) {
      let occupied = 0;
      for (let k = 0; k < flow.count.length; k++) if (flow.count[k] > 0) occupied++;
      this.boidsPerCell = n / Math.max(occupied, 1);
    }

    packed.numSplats = n;
    packed.needsUpdate = true;
    mesh.numSplats = n;
    mesh.updateVersion();
  }

  private frame() {
    if (this.disposed) return;
    this.clock.update();
    const dt = Math.min(this.clock.getDelta(), 0.1);
    this.time += dt;

    // Wandering attractor on a slow Lissajous curve keeps the flock exploring.
    const b = this.params.bound * 0.55;
    const t = this.time * 0.13;
    this.attractor = [b * Math.sin(t * 1.3), b * 0.6 * Math.sin(t * 1.7 + 1.0), b * Math.cos(t * 0.9)];
    this.attractorMarker.position.set(...this.attractor);
    this.attractorMarker.visible = this.render.showAttractor && this.params.attractor > 0;
    this.bounds.scale.setScalar(this.params.bound * 2);

    if (this.sim) {
      const t0 = performance.now();
      this.sim.tick(dt, this.time, this.params, this.attractor);
      this.writeSplats();
      const ms = performance.now() - t0;
      this.simMs = this.simMs * 0.9 + ms * 0.1;
    }

    if (this.mesh) this.mesh.visible = this.render.showSplats;
    this.bounds.visible = this.render.showBox;
    this.floor.visible = this.render.showBox;
    this.floor.scale.setScalar(this.params.bound * 2);
    this.floor.position.y = -this.params.bound;

    const tj = performance.now();
    const jellyVisible = this.updateJelly(dt);
    this.jellyMs = this.jellyMs * 0.9 + (performance.now() - tj) * 0.1;

    this.controls.autoRotate = this.render.autoRotate;
    this.controls.update(dt);
    this.draw(jellyVisible);

    this.frames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.5) {
      this.onStats?.({
        fps: this.frames / this.fpsAccum,
        simMs: this.simMs,
        backend: this.sim?.kind ?? "…",
        count: this.sim?.count ?? 0,
        jellyMs: this.jelly.mode === "off" ? 0 : this.jellyMs,
        triangles: this.jelly.mode === "off" ? 0 : this.jellyGeom.drawRange.count / 3,
      });
      this.frames = 0;
      this.fpsAccum = 0;
    }
  }

  private ensureField() {
    const span = this.params.bound * 2.2;
    const key = `${this.jelly.resolution}|${span}`;
    if (!this.field || key !== this.fieldKey) {
      this.field = new FieldGrid(Math.round(this.jelly.resolution), -span / 2, span);
      this.fieldKey = key;
    }
    return this.field;
  }

  private ensureFlow() {
    const span = this.params.bound * 2.2;
    const key = `${span}`;
    if (!this.flow || key !== this.flowKey) {
      this.flow = new FlowGrid(24, span);
      this.flowKey = key;
    }
    return this.flow;
  }

  /** Step the jello, rebuild its surface. Returns whether there is anything to draw. */
  private updateJelly(dt: number) {
    const J = this.jelly;
    if (J.mode === "off") {
      this.jellySim = null;
      this.jellyKey = "";
      return false;
    }
    const field = this.ensureField();

    if (J.mode === "blobs") {
      const key = `${Math.round(J.blobs)}|${J.blobSize}|${this.params.bound}`;
      if (!this.jellySim || key !== this.jellyKey) {
        this.jellySim = new JellySim(Math.round(J.blobs), J.blobSize, this.params.bound);
        this.jellyKey = key;
      }
      this.jellySim.step(dt, J, this.flow, this.boidsPerCell);
      field.clear();
      this.jellySim.writeField(field, J.blobbiness);
      this.fieldDirty = true;
    } else {
      this.jellySim = null;
      this.jellyKey = "";
    }

    if (this.fieldDirty) {
      this.fieldDirty = false;
      field.polygonize(J.threshold, MAX_JELLY_VERTICES);
      this.uploadJelly(field);
    }
    return this.jellyGeom.drawRange.count > 0;
  }

  private uploadJelly(field: FieldGrid) {
    const count = field.vertexCount;
    if (field.positions !== this.geomArrays) {
      // The mesher grew its buffers: wrap the new arrays in a fresh geometry.
      this.jellyGeom.dispose();
      this.jellyGeom = new THREE.BufferGeometry();
      const attr = (a: Float32Array) => new THREE.BufferAttribute(a, 3).setUsage(THREE.DynamicDrawUsage);
      this.jellyGeom.setAttribute("position", attr(field.positions));
      this.jellyGeom.setAttribute("normal", attr(field.normals));
      this.jellyGeom.setAttribute("color", attr(field.colors));
      this.jellyFront.geometry = this.jellyGeom;
      this.jellyBack.geometry = this.jellyGeom;
      this.geomArrays = field.positions;
    } else {
      for (const name of ["position", "normal", "color"]) {
        const a = this.jellyGeom.getAttribute(name) as THREE.BufferAttribute;
        a.clearUpdateRanges();
        a.addUpdateRange(0, count * 3);
        a.needsUpdate = true;
      }
    }
    this.jellyGeom.setDrawRange(0, count);
  }

  /**
   * Without jello: one plain pass. With jello:
   *   1. background + splats → rtScene (what the jello refracts)
   *   2. jello back faces → rtBack (linear depth, for thickness)
   *   3. screen: jello front faces (refracting rtScene), then the scene again,
   *      depth-tested against the jello so only splats in front of it draw on top.
   */
  private draw(jelly: boolean) {
    const r = this.renderer;
    if (!jelly) {
      r.setRenderTarget(null);
      r.clear();
      r.render(this.scene, this.camera);
      return;
    }
    const J = this.jelly;
    const u = this.jellyMat.uniforms;
    u.tScene.value = this.rtScene.texture;
    u.tBack.value = this.rtBack.texture;
    u.uProj.value.copy(this.camera.projectionMatrix);
    u.uResolution.value.copy(this.bufferSize);
    u.uIor.value = J.ior;
    u.uRefraction.value = J.refraction;
    u.uDispersion.value = J.dispersion;
    u.uAbsorption.value = J.absorption;
    u.uGlow.value = J.glow;
    u.uGloss.value = J.gloss;

    r.setRenderTarget(this.rtScene);
    r.clear();
    r.render(this.scene, this.camera);

    r.setRenderTarget(this.rtBack);
    r.setClearColor(0x000000, 0);
    r.clear();
    r.render(this.backScene, this.camera);
    r.setClearColor(0x05060a, 1);

    r.setRenderTarget(null);
    r.clear();
    r.render(this.jellyScene, this.camera);
    // Spark already sorted for this frame in pass 1; don't kick off a second update.
    this.spark.autoUpdate = false;
    r.render(this.scene, this.camera);
    this.spark.autoUpdate = true;
  }

  /** Throw the jello back into fresh blobs. */
  resetJelly() {
    this.jellyKey = "";
  }

  /** Force a re-encode (e.g. when only render params changed and the sim is paused). */
  invalidate() {
    this.lastVersion = -1;
  }

  resetCamera() {
    this.camera.position.set(14, 7, 16);
    this.controls.target.set(0, 0, 0);
  }

  dispose() {
    this.disposed = true;
    this.building++;
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.sim?.dispose();
    this.mesh?.dispose();
    this.jellyGeom.dispose();
    this.jellyMat.dispose();
    this.backMat.dispose();
    this.rtScene.dispose();
    this.rtBack.dispose();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
