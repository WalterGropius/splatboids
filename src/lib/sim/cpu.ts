import { type BoidParams, type BoidSim, FLOATS_PER_BOID, gridFor, seedBoids } from "./types";

/**
 * CPU fallback: the same algorithm as the WGSL kernels (uniform grid built with a
 * counting sort, 27-cell neighborhood, Reynolds steering), in plain typed arrays.
 */
export class CpuBoidSim implements BoidSim {
  readonly kind = "cpu" as const;
  readonly count: number;
  data: Float32Array;
  version = 0;

  private next: Float32Array;
  /** Boid state in cell order, so a neighborhood is a few contiguous runs of memory. */
  private sorted: Float32Array;
  private cellOf: Uint32Array;
  private cellStart = new Uint32Array(0); // numCells + 1 entries
  private cursor = new Uint32Array(0);
  private sortedIdx: Uint32Array;
  private acc = new Float64Array(3);
  private seed = 1;

  constructor(count: number, bound: number) {
    this.count = count;
    this.data = seedBoids(count, bound);
    this.next = new Float32Array(this.data.length);
    this.sorted = new Float32Array(this.data.length);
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
    if (this.cursor.length !== numCells) {
      this.cellStart = new Uint32Array(numCells + 1);
      this.cursor = new Uint32Array(numCells);
    }
    const { cellStart, cursor, cellOf, sortedIdx, sorted, acc } = this;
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
      const o = i * FLOATS_PER_BOID, q = k * FLOATS_PER_BOID;
      sorted[q] = src[o]; sorted[q + 1] = src[o + 1]; sorted[q + 2] = src[o + 2];
      sorted[q + 4] = src[o + 4]; sorted[q + 5] = src[o + 5]; sorted[q + 6] = src[o + 6];
    }

    const perc2 = P.perception * P.perception;
    const sep2 = P.separationRadius * P.separationRadius;
    const maxN = P.maxNeighbors;
    const { maxSpeed, minSpeed, maxForce } = P;

    // 4) update, in cell order
    for (let self = 0; self < n; self++) {
      const i = sortedIdx[self];
      const o = i * FLOATS_PER_BOID;
      const px = src[o], py = src[o + 1], pz = src[o + 2];
      let vx = src[o + 4], vy = src[o + 5], vz = src[o + 6];
      let alx = 0, aly = 0, alz = 0, chx = 0, chy = 0, chz = 0, sx = 0, sy = 0, sz = 0;
      let cnt = 0, nSep = 0;
      const cx = cl(px), cy = cl(py), cz = cl(pz);

      // maxNeighbors cuts the search short in a crowd, so where it starts matters: begin at
      // home and mirror the order per boid and step, or the whole flock leans to one corner.
      const flip = i + this.version;
      const mx = flip & 1 ? 1 : -1, my = flip & 2 ? 1 : -1, mz = flip & 4 ? 1 : -1;
      const x0 = cx > 0 ? cx - 1 : 0, x1 = cx < dim - 1 ? cx + 1 : cx;

      outer: for (let a = 0; a < 3; a++) {
        const qz = cz + (a === 0 ? 0 : a === 1 ? mz : -mz);
        if (qz < 0 || qz >= dim) continue;
        for (let b = 0; b < 3; b++) {
          const qy = cy + (b === 0 ? 0 : b === 1 ? my : -my);
          if (qy < 0 || qy >= dim) continue;
          // Cells along x are neighbors in memory too: scan all three as one run.
          const row = (qz * dim + qy) * dim;
          const s = cellStart[row + x0], e = cellStart[row + x1 + 1];
          for (let k = mx > 0 ? s : e - 1; k >= s && k < e; k += mx) {
            const q = k * FLOATS_PER_BOID;
            const ddx = sorted[q] - px, ddy = sorted[q + 1] - py, ddz = sorted[q + 2] - pz;
            const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if (d2 >= perc2 || k === self) continue;
            alx += sorted[q + 4]; aly += sorted[q + 5]; alz += sorted[q + 6];
            chx += sorted[q]; chy += sorted[q + 1]; chz += sorted[q + 2];
            cnt++;
            if (d2 < sep2 && d2 > 1e-8) {
              sx -= ddx / d2; sy -= ddy / d2; sz -= ddz / d2;
              nSep++;
            }
            if (cnt >= maxN) break outer;
          }
        }
      }

      acc[0] = acc[1] = acc[2] = 0;
      if (cnt > 0) {
        steer(acc, alx, aly, alz, vx, vy, vz, maxSpeed, maxForce, P.alignment);
        steer(acc, chx / cnt - px, chy / cnt - py, chz / cnt - pz, vx, vy, vz, maxSpeed, maxForce, P.cohesion);
      }
      if (nSep > 0) steer(acc, sx, sy, sz, vx, vy, vz, maxSpeed, maxForce, P.separation);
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
