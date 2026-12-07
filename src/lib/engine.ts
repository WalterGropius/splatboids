import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PackedSplats, SparkRenderer, SplatMesh, setPackedSplat } from "@sparkjsdev/spark";
import { CpuBoidSim } from "./sim/cpu";
import { type BoidParams, type BoidSim, FLOATS_PER_BOID } from "./sim/types";
import { WebGpuBoidSim } from "./sim/webgpu";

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
}

export const DEFAULT_RENDER: RenderParams = {
  splatScale: 0.045,
  stretch: 2.2,
  thickness: 0.55,
  opacity: 0.85,
  colorMode: "heading",
  autoRotate: true,
  showAttractor: false,
};

export interface EngineStats {
  fps: number;
  simMs: number;
  backend: "webgpu" | "cpu" | "…";
  count: number;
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

  params: BoidParams;
  render: RenderParams;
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
    const { splatScale, stretch, thickness, opacity, colorMode } = this.render;
    const { maxSpeed, minSpeed, maxNeighbors } = this.params;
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

      setPackedSplat(arr, i, px, py, pz, along, across, across, qx, qy, qz, qw, opacity, c.r, c.g, c.b);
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

    this.controls.autoRotate = this.render.autoRotate;
    this.controls.update(dt);
    this.renderer.render(this.scene, this.camera);

    this.frames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.5) {
      this.onStats?.({
        fps: this.frames / this.fpsAccum,
        simMs: this.simMs,
        backend: this.sim?.kind ?? "…",
        count: this.sim?.count ?? 0,
      });
      this.frames = 0;
      this.fpsAccum = 0;
    }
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
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
