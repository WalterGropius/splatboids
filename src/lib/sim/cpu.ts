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
  private cellOf: Uint32Array;
  private cellStart = new Uint32Array(0);
  private cellCount = new Uint32Array(0);
  private sortedIdx: Uint32Array;
  private seed = 1;

  constructor(count: number, bound: number) {
    this.count = count;
    this.data = seedBoids(count, bound);
    this.next = new Float32Array(this.data.length);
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
    if (this.cellCount.length !== numCells) {
      this.cellCount = new Uint32Array(numCells);
      this.cellStart = new Uint32Array(numCells);
    }
    const cellCount = this.cellCount;
    const cellStart = this.cellStart;
    cellCount.fill(0);

    const inv = 1 / cellSize;
    const cl = (v: number) => {
      const c = Math.floor((v - origin) * inv);
      return c < 0 ? 0 : c >= dim ? dim - 1 : c;
    };

    // 1) bin
    for (let i = 0; i < n; i++) {
      const o = i * FLOATS_PER_BOID;
      const c = (cl(src[o + 2]) * dim + cl(src[o + 1])) * dim + cl(src[o]);
      this.cellOf[i] = c;
      cellCount[c]++;
    }
    // 2) exclusive scan
    let run = 0;
    for (let c = 0; c < numCells; c++) {
      cellStart[c] = run;
      run += cellCount[c];
    }
    // 3) scatter (reuse cellCount as a cursor, then restore)
    const cursor = new Uint32Array(cellStart);
    for (let i = 0; i < n; i++) this.sortedIdx[cursor[this.cellOf[i]]++] = i;

    const perc2 = P.perception * P.perception;
    const sep2 = P.separationRadius * P.separationRadius;
    const maxN = P.maxNeighbors;
    const { maxSpeed, minSpeed, maxForce } = P;

    // 4) update
    for (let i = 0; i < n; i++) {
      const o = i * FLOATS_PER_BOID;
      const px = src[o], py = src[o + 1], pz = src[o + 2];
      let vx = src[o + 4], vy = src[o + 5], vz = src[o + 6];
      let ax = 0, ay = 0, az = 0;
      let alx = 0, aly = 0, alz = 0, chx = 0, chy = 0, chz = 0, sx = 0, sy = 0, sz = 0;
      let cnt = 0, nSep = 0;
      const cx = cl(px), cy = cl(py), cz = cl(pz);

      outer: for (let dz = -1; dz <= 1; dz++) {
        const qz = cz + dz;
        if (qz < 0 || qz >= dim) continue;
        for (let dy = -1; dy <= 1; dy++) {
          const qy = cy + dy;
          if (qy < 0 || qy >= dim) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const qx = cx + dx;
            if (qx < 0 || qx >= dim) continue;
            const c = (qz * dim + qy) * dim + qx;
            const s = cellStart[c], e = s + cellCount[c];
            for (let k = s; k < e; k++) {
              const j = this.sortedIdx[k];
              if (j === i) continue;
              const q = j * FLOATS_PER_BOID;
              const ddx = src[q] - px, ddy = src[q + 1] - py, ddz = src[q + 2] - pz;
              const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
              if (d2 >= perc2) continue;
              alx += src[q + 4]; aly += src[q + 5]; alz += src[q + 6];
              chx += src[q]; chy += src[q + 1]; chz += src[q + 2];
              cnt++;
              if (d2 < sep2 && d2 > 1e-8) {
                sx -= ddx / d2; sy -= ddy / d2; sz -= ddz / d2;
                nSep++;
              }
              if (cnt >= maxN) break outer;
            }
          }
        }
      }

      // Reynolds steer: desired = normalize(x) * maxSpeed - v, limited to maxForce
      const steer = (x: number, y: number, z: number, w: number) => {
        const l = Math.hypot(x, y, z);
        if (l < 1e-6) return;
        let tx = (x / l) * maxSpeed - vx, ty = (y / l) * maxSpeed - vy, tz = (z / l) * maxSpeed - vz;
        const tl = Math.hypot(tx, ty, tz);
        if (tl > maxForce) {
          const f = maxForce / tl;
          tx *= f; ty *= f; tz *= f;
        }
        ax += tx * w; ay += ty * w; az += tz * w;
      };

      if (cnt > 0) {
        steer(alx, aly, alz, P.alignment);
        steer(chx / cnt - px, chy / cnt - py, chz / cnt - pz, P.cohesion);
      }
      if (nSep > 0) steer(sx, sy, sz, P.separation);
      if (P.attractor > 0) steer(att[0] - px, att[1] - py, att[2] - pz, P.attractor);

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
      const sp = Math.hypot(vx, vy, vz) || 1e-6;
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
