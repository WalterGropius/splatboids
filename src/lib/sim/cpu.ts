import { createNeighbourSearch } from "./neighbours";
import { type BoidParams, type BoidSim, FLOATS_PER_BOID, gridFor, seedBoids } from "./types";

/**
 * CPU fallback: the same algorithm as the WGSL kernels (uniform grid built with a
 * counting sort, 27-cell neighborhood, Reynolds steering). The neighborhood search, most of
 * the work, is WebAssembly SIMD where the browser has it (neighbours.ts).
 */
export class CpuBoidSim implements BoidSim {
  readonly kind = "cpu" as const;
  readonly count: number;
  data: Float32Array;
  version = 0;

  private next: Float32Array;
  /** Holds the boids in cell order, so a neighborhood is a few contiguous runs of memory. */
  private near: ReturnType<typeof createNeighbourSearch>;
  private cellOf: Uint32Array;
  private cursor = new Uint32Array(0);
  private sortedIdx: Uint32Array;
  private acc = new Float64Array(3);
  private seed = 1;

  constructor(count: number, bound: number, allowWasm = true) {
    this.count = count;
    this.data = seedBoids(count, bound);
    this.next = new Float32Array(this.data.length);
    this.near = createNeighbourSearch(count, allowWasm);
    this.cellOf = new Uint32Array(count);
    this.sortedIdx = new Uint32Array(count);
  }

  private rand() {
    // xorshift32, fast and good enough for wander noise
    let x = this.seed;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.seed = x >>> 0;
    return this.seed / 4294967296;
  }

  tick(dt: number, _time: number, P: BoidParams, att: [number, number, number]) {
    dt = Math.min(dt, 1 / 30);
    const n = this.count;
    const src = this.data;
    const dst = this.next;
    const { cellSize, dim, numCells, origin } = gridFor(P);
    if (this.cursor.length !== numCells) this.cursor = new Uint32Array(numCells);
    const { cursor, cellOf, sortedIdx, acc } = this;
    const { cellStart, limits, cap, out, crowd, scan, boids: [X, Y, Z, VX, VY, VZ] } = this.near;
    cursor.fill(0);

    const inv = 1 / cellSize;
    const cl = (v: number) => {
      const c = Math.floor((v - origin) * inv);
      return c < 0 ? 0 : c >= dim ? dim - 1 : c;
    };

    // 1) bin
    for (let i = 0; i < n; i++) {
      const o = i * FLOATS_PER_BOID;
      const c = (cl(src[o + 2]) * dim + cl(src[o + 1])) * dim + cl(src[o]);
      cellOf[i] = c;
      cursor[c]++;
    }
    // 2) exclusive scan
    let run = 0;
    for (let c = 0; c < numCells; c++) {
      cellStart[c] = run;
      run += cursor[c];
      cursor[c] = cellStart[c];
    }
    cellStart[numCells] = run;
    // 3) scatter into cell-sorted order
    for (let i = 0; i < n; i++) {
      const k = cursor[cellOf[i]]++;
      sortedIdx[k] = i;
      const o = i * FLOATS_PER_BOID;
      X[k] = src[o]; Y[k] = src[o + 1]; Z[k] = src[o + 2];
      VX[k] = src[o + 4]; VY[k] = src[o + 5]; VZ[k] = src[o + 6];
    }

    limits[0] = P.perception * P.perception;
    limits[1] = P.separationRadius * P.separationRadius;
    cap[0] = P.maxNeighbors;
    const { maxSpeed, minSpeed, maxForce } = P;

    // 4) update, in cell order
    for (let self = 0; self < n; self++) {
      const i = sortedIdx[self];
      const o = i * FLOATS_PER_BOID;
      const px = src[o], py = src[o + 1], pz = src[o + 2];
      let vx = src[o + 4], vy = src[o + 5], vz = src[o + 6];
      // maxNeighbors cuts the search short in a crowd, so where it starts matters: begin at
      // home and mirror the order per boid and step, or the whole flock leans to one corner.
      const cnt = scan(self, cl(px), cl(py), cl(pz), i + this.version, dim);

      acc[0] = acc[1] = acc[2] = 0;
      if (cnt > 0) {
        steer(acc, out[0], out[1], out[2], vx, vy, vz, maxSpeed, maxForce, P.alignment);
        steer(acc, out[4] / cnt - px, out[5] / cnt - py, out[6] / cnt - pz, vx, vy, vz, maxSpeed, maxForce, P.cohesion);
      }
      if (crowd[0] > 0) steer(acc, out[8], out[9], out[10], vx, vy, vz, maxSpeed, maxForce, P.separation);
      if (P.attractor > 0)
        steer(acc, att[0] - px, att[1] - py, att[2] - pz, vx, vy, vz, maxSpeed, maxForce, P.attractor);
      let ax = acc[0], ay = acc[1], az = acc[2];

      // soft walls
      const wall = P.bound * 0.8;
      const ex = Math.max(Math.abs(px) - wall, 0), ey = Math.max(Math.abs(py) - wall, 0), ez = Math.max(Math.abs(pz) - wall, 0);
      ax -= Math.sign(px) * ex * P.boundForce * maxSpeed;
      ay -= Math.sign(py) * ey * P.boundForce * maxSpeed;
      az -= Math.sign(pz) * ez * P.boundForce * maxSpeed;

      ax += (this.rand() - 0.5) * 2 * P.noise;
      ay += (this.rand() - 0.5) * 2 * P.noise;
      az += (this.rand() - 0.5) * 2 * P.noise;

      vx += ax * dt; vy += ay * dt; vz += az * dt;
      const sp = Math.sqrt(vx * vx + vy * vy + vz * vz) || 1e-6;
      const cs = Math.min(Math.max(sp, minSpeed), maxSpeed) / sp;
      vx *= cs; vy *= cs; vz *= cs;

      const lim = P.bound * 1.1;
      dst[o] = Math.min(Math.max(px + vx * dt, -lim), lim);
      dst[o + 1] = Math.min(Math.max(py + vy * dt, -lim), lim);
      dst[o + 2] = Math.min(Math.max(pz + vz * dt, -lim), lim);
      dst[o + 3] = cnt;
      dst[o + 4] = vx;
      dst[o + 5] = vy;
      dst[o + 6] = vz;
      dst[o + 7] = 0;
    }

    this.next = src;
    this.data = dst;
    this.version++;
  }

  dispose() {}
}

/** Reynolds steer: desired = normalize(x) * maxSpeed - v, limited to maxForce, added to `acc` with weight w. */
function steer(
  acc: Float64Array,
  x: number, y: number, z: number,
  vx: number, vy: number, vz: number,
  maxSpeed: number, maxForce: number, w: number,
) {
  // Math.sqrt, not Math.hypot: hypot guards against overflow and is many times slower.
  const l = Math.sqrt(x * x + y * y + z * z);
  if (l < 1e-6) return;
  const s = maxSpeed / l;
  const tx = x * s - vx, ty = y * s - vy, tz = z * s - vz;
  const tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
  const f = tl > maxForce ? (maxForce / tl) * w : w;
  acc[0] += tx * f; acc[1] += ty * f; acc[2] += tz * f;
}
