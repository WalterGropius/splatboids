/** Tunable flocking parameters, shared by the WebGPU and CPU simulations. */
export interface BoidParams {
  /** Neighbor perception radius (world units). Also the spatial-grid cell size. */
  perception: number;
  /** Radius inside which separation kicks in. */
  separationRadius: number;
  separation: number;
  alignment: number;
  cohesion: number;
  /** Strength of the soft wall that keeps the flock inside the bounds. */
  boundForce: number;
  minSpeed: number;
  maxSpeed: number;
  /** Max steering acceleration per rule (units / s^2). */
  maxForce: number;
  /** Random wander acceleration. */
  noise: number;
  /** Pull toward the wandering attractor (0 disables it). */
  attractor: number;
  /** Max neighbors considered per boid; caps cost in dense clumps. */
  maxNeighbors: number;
  /** Half-extent of the cubic simulation volume. */
  bound: number;
}

export const DEFAULT_PARAMS: BoidParams = {
  perception: 0.9,
  separationRadius: 0.35,
  separation: 1.6,
  alignment: 1.0,
  cohesion: 0.75,
  boundForce: 2.5,
  minSpeed: 1.6,
  maxSpeed: 4.0,
  maxForce: 7.0,
  noise: 1.2,
  attractor: 0.35,
  maxNeighbors: 40,
  bound: 8,
};

/**
 * Boid state is packed as 8 floats per boid:
 *   [px, py, pz, neighborCount, vx, vy, vz, 0]
 * The same layout is used for the GPU storage buffer and the CPU arrays,
 * so the splat writer does not care which backend produced it.
 */
export const FLOATS_PER_BOID = 8;

export interface BoidSim {
  readonly kind: "webgpu" | "cpu";
  readonly count: number;
  /** Latest boid state available for rendering (see FLOATS_PER_BOID). */
  readonly data: Float32Array;
  /** Incremented every time `data` receives a new simulation step. */
  readonly version: number;
  /** True once the backend has died (GPU reset, driver crash) and `data` will never change again. */
  readonly lost?: boolean;
  /** Advance (or schedule an advance of) the simulation. Never blocks the frame. */
  tick(dt: number, time: number, params: BoidParams, attractorPos: [number, number, number]): void;
  dispose(): void;
}

/** Deterministic-ish initial flock: random positions in a ball, random headings. */
export function seedBoids(count: number, bound: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(count * FLOATS_PER_BOID);
  const r = bound * 0.7;
  for (let i = 0; i < count; i++) {
    let x, y, z;
    do {
      x = Math.random() * 2 - 1;
      y = Math.random() * 2 - 1;
      z = Math.random() * 2 - 1;
    } while (x * x + y * y + z * z > 1);
    const o = i * FLOATS_PER_BOID;
    out[o] = x * r;
    out[o + 1] = y * r;
    out[o + 2] = z * r;
    const th = Math.random() * Math.PI * 2;
    const ph = Math.acos(Math.random() * 2 - 1);
    const s = 2.5;
    out[o + 4] = Math.sin(ph) * Math.cos(th) * s;
    out[o + 5] = Math.cos(ph) * s * 0.4;
    out[o + 6] = Math.sin(ph) * Math.sin(th) * s;
  }
  return out;
}

/** Grid dimensions for a given bound/perception, capped so the GPU scan stays cheap. */
export function gridFor(params: BoidParams, maxDim = 48) {
  const span = params.bound * 2.2; // a little headroom past the soft walls
  const cellSize = Math.max(params.perception, span / maxDim);
  const dim = Math.max(1, Math.ceil(span / cellSize));
  return { cellSize, dim, numCells: dim * dim * dim, origin: -span / 2 };
}
