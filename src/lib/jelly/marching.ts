import { edgeTable, triTable } from "three/examples/jsm/objects/MarchingCubes.js";

// Corner offsets (Paul Bourke ordering, the same one three's tables use).
const CORNERS = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
] as const;
// Each edge as a pair of corners.
const EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
] as const;

/**
 * Scalar field on an n³ lattice that also carries a weighted RGB color, plus a
 * marching-cubes polygonizer. The output is a non-indexed triangle soup with
 * gradient normals (smooth shading without vertex welding) and per-vertex color.
 */
export class FieldGrid {
  readonly n: number;
  readonly origin: number;
  readonly cell: number;
  /** Density. The surface is where density == iso. */
  readonly field: Float32Array;
  /** Color accumulated with the same weights as `field`. */
  readonly r: Float32Array;
  readonly g: Float32Array;
  readonly b: Float32Array;

  positions = new Float32Array(0);
  normals = new Float32Array(0);
  colors = new Float32Array(0);
  /** Number of vertices produced by the last `polygonize`. */
  vertexCount = 0;

  // Bounding box of written samples (inclusive), so polygonize can skip empty space.
  minX = 0; minY = 0; minZ = 0; maxX = -1; maxY = -1; maxZ = -1;

  constructor(n: number, origin: number, span: number) {
    this.n = n;
    this.origin = origin;
    this.cell = span / (n - 1);
    const total = n * n * n;
    this.field = new Float32Array(total);
    this.r = new Float32Array(total);
    this.g = new Float32Array(total);
    this.b = new Float32Array(total);
    this.ensure(65536);
  }

  clear() {
    this.field.fill(0);
    this.r.fill(0);
    this.g.fill(0);
    this.b.fill(0);
    this.minX = this.minY = this.minZ = this.n;
    this.maxX = this.maxY = this.maxZ = -1;
  }

  /** Mark a sample-space box as written (so polygonize visits it). */
  touch(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) {
    if (x0 < this.minX) this.minX = x0;
    if (y0 < this.minY) this.minY = y0;
    if (z0 < this.minZ) this.minZ = z0;
    if (x1 > this.maxX) this.maxX = x1;
    if (y1 > this.maxY) this.maxY = y1;
    if (z1 > this.maxZ) this.maxZ = z1;
  }

  /**
   * Add a smooth ball: w = strength · (1 - d²/R²)³, colored (cr, cg, cb).
   * Coordinates are in world units.
   */
  addBall(px: number, py: number, pz: number, radius: number, strength: number, cr: number, cg: number, cb: number) {
    const { n, origin, cell, field, r, g, b } = this;
    const inv = 1 / cell;
    const gx = (px - origin) * inv, gy = (py - origin) * inv, gz = (pz - origin) * inv;
    const rc = radius * inv;
    const x0 = Math.max(0, Math.ceil(gx - rc)), x1 = Math.min(n - 1, Math.floor(gx + rc));
    const y0 = Math.max(0, Math.ceil(gy - rc)), y1 = Math.min(n - 1, Math.floor(gy + rc));
    const z0 = Math.max(0, Math.ceil(gz - rc)), z1 = Math.min(n - 1, Math.floor(gz + rc));
    if (x0 > x1 || y0 > y1 || z0 > z1) return;
    this.touch(x0, y0, z0, x1, y1, z1);
    const invR2 = 1 / (rc * rc);
    for (let z = z0; z <= z1; z++) {
      const dz = z - gz;
      const dz2 = dz * dz;
      for (let y = y0; y <= y1; y++) {
        const dy = y - gy;
        const dyz2 = dy * dy + dz2;
        let q = (z * n + y) * n + x0;
        for (let x = x0; x <= x1; x++, q++) {
          const dx = x - gx;
          const t = 1 - (dx * dx + dyz2) * invR2;
          if (t <= 0) continue;
          const w = strength * t * t * t;
          field[q] += w;
          r[q] += w * cr;
          g[q] += w * cg;
          b[q] += w * cb;
        }
      }
    }
  }

  private ensure(vertices: number) {
    if (this.positions.length >= vertices * 3) return;
    const size = Math.max(vertices * 3, this.positions.length * 2);
    const grow = (a: Float32Array) => {
      const b = new Float32Array(size);
      b.set(a.subarray(0, Math.min(a.length, this.vertexCount * 3)));
      return b;
    };
    this.positions = grow(this.positions);
    this.normals = grow(this.normals);
    this.colors = grow(this.colors);
  }

  /** Run marching cubes over the written region. Returns the vertex count. */
  polygonize(iso: number, maxVertices: number) {
    const { n, field, origin, cell, r, g, b } = this;
    this.vertexCount = 0;
    if (this.maxX < 0) return 0;
    // One sample of padding so the iso surface closes where it meets the region edge.
    const x0 = Math.max(0, this.minX - 1), x1 = Math.min(n - 2, this.maxX);
    const y0 = Math.max(0, this.minY - 1), y1 = Math.min(n - 2, this.maxY);
    const z0 = Math.max(0, this.minZ - 1), z1 = Math.min(n - 2, this.maxZ);
    const sy = n, sz = n * n;
    const corner = new Int32Array(8);
    for (let c = 0; c < 8; c++) corner[c] = CORNERS[c][0] + CORNERS[c][1] * sy + CORNERS[c][2] * sz;
    const val = new Float32Array(8);
    // 12 candidate edge vertices: position, normal, color.
    const ev = new Float32Array(12 * 9);

    // Gradient by central differences, clamped at the borders.
    const grad = (q: number, x: number, y: number, z: number, out: Float32Array, o: number) => {
      out[o] = field[x > 0 ? q - 1 : q] - field[x < n - 1 ? q + 1 : q];
      out[o + 1] = field[y > 0 ? q - sy : q] - field[y < n - 1 ? q + sy : q];
      out[o + 2] = field[z > 0 ? q - sz : q] - field[z < n - 1 ? q + sz : q];
    };
    const ga = new Float32Array(3), gb = new Float32Array(3);

    for (let z = z0; z <= z1; z++) {
      for (let y = y0; y <= y1; y++) {
        let q = (z * n + y) * n + x0;
        for (let x = x0; x <= x1; x++, q++) {
          let idx = 0;
          for (let c = 0; c < 8; c++) {
            const v = field[q + corner[c]];
            val[c] = v;
            if (v < iso) idx |= 1 << c;
          }
          const bits = edgeTable[idx];
          if (bits === 0) continue;

          for (let e = 0; e < 12; e++) {
            if (!(bits & (1 << e))) continue;
            const ca = EDGES[e][0], cb = EDGES[e][1];
            const va = val[ca], vb = val[cb];
            const t = Math.abs(vb - va) > 1e-9 ? (iso - va) / (vb - va) : 0.5;
            const A = CORNERS[ca], B = CORNERS[cb];
            const o = e * 9;
            ev[o] = origin + (x + A[0] + (B[0] - A[0]) * t) * cell;
            ev[o + 1] = origin + (y + A[1] + (B[1] - A[1]) * t) * cell;
            ev[o + 2] = origin + (z + A[2] + (B[2] - A[2]) * t) * cell;
            const qa = q + corner[ca], qb = q + corner[cb];
            grad(qa, x + A[0], y + A[1], z + A[2], ga, 0);
            grad(qb, x + B[0], y + B[1], z + B[2], gb, 0);
            let nx = ga[0] + (gb[0] - ga[0]) * t;
            let ny = ga[1] + (gb[1] - ga[1]) * t;
            let nz = ga[2] + (gb[2] - ga[2]) * t;
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
            ev[o + 3] = nx; ev[o + 4] = ny; ev[o + 5] = nz;
            // Color = weighted average of the accumulated color at both ends.
            const wa = Math.max(va, 1e-6), wb = Math.max(vb, 1e-6);
            ev[o + 6] = (r[qa] / wa) * (1 - t) + (r[qb] / wb) * t;
            ev[o + 7] = (g[qa] / wa) * (1 - t) + (g[qb] / wb) * t;
            ev[o + 8] = (b[qa] / wa) * (1 - t) + (b[qb] / wb) * t;
          }

          const base = idx * 16;
          for (let i = 0; triTable[base + i] !== -1; i += 3) {
            if (this.vertexCount + 3 > maxVertices) return this.vertexCount;
            this.ensure(this.vertexCount + 3);
            const P = this.positions, N = this.normals, C = this.colors;
            for (let k = 0; k < 3; k++) {
              const o = triTable[base + i + k] * 9;
              const w = (this.vertexCount + k) * 3;
              P[w] = ev[o]; P[w + 1] = ev[o + 1]; P[w + 2] = ev[o + 2];
              N[w] = ev[o + 3]; N[w + 1] = ev[o + 4]; N[w + 2] = ev[o + 5];
              C[w] = ev[o + 6]; C[w + 1] = ev[o + 7]; C[w + 2] = ev[o + 8];
            }
            this.vertexCount += 3;
          }
        }
      }
    }
    return this.vertexCount;
  }
}
