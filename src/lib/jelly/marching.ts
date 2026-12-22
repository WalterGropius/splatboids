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

// Sample offsets of each edge's two corners, flattened for the hot loop.
const EDGE_A = new Uint8Array(EDGES.map((e) => e[0]));
const EDGE_B = new Uint8Array(EDGES.map((e) => e[1]));
const CX = new Uint8Array(CORNERS.map((c) => c[0]));
const CY = new Uint8Array(CORNERS.map((c) => c[1]));
const CZ = new Uint8Array(CORNERS.map((c) => c[2]));
// An edge on a cell's -x face is the same edge as one on the previous cell's +x face.
const FROM_PREV = new Int8Array(12).fill(-1);
FROM_PREV[3] = 1; FROM_PREV[7] = 5; FROM_PREV[8] = 9; FROM_PREV[11] = 10;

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

  private corner = new Int32Array(8);
  private val = new Float32Array(8);
  /** 12 candidate edge vertices of the current cell: position, normal, color. */
  private ev = new Float32Array(12 * 9);

  constructor(n: number, origin: number, span: number) {
    this.n = n;
    this.origin = origin;
    this.cell = span / (n - 1);
    const total = n * n * n;
    this.field = new Float32Array(total);
    this.r = new Float32Array(total);
    this.g = new Float32Array(total);
    this.b = new Float32Array(total);
    for (let c = 0; c < 8; c++) this.corner[c] = CORNERS[c][0] + CORNERS[c][1] * n + CORNERS[c][2] * n * n;
    this.ensure(65536);
  }

  clear() {
    // Everything outside the written box is still zero.
    const { n, minX, maxX } = this;
    for (let z = this.minZ; z <= this.maxZ; z++) {
      for (let y = this.minY; y <= this.maxY; y++) {
        const row = (z * n + y) * n;
        const a = row + minX, e = row + maxX + 1;
        this.field.fill(0, a, e);
        this.r.fill(0, a, e);
        this.g.fill(0, a, e);
        this.b.fill(0, a, e);
      }
    }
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

  /**
   * Zero the written samples on the grid's outermost faces, so jello pressed against
   * the edge of the grid gets a cap there instead of an open hole.
   */
  private sealBorder() {
    const { n, field, minX, minY, minZ, maxX, maxY, maxZ } = this;
    const last = n - 1;
    if (minX > 0 && minY > 0 && minZ > 0 && maxX < last && maxY < last && maxZ < last) return;
    for (let z = minZ; z <= maxZ; z++) {
      for (let y = minY; y <= maxY; y++) {
        const row = (z * n + y) * n;
        if (z === 0 || z === last || y === 0 || y === last) field.fill(0, row + minX, row + maxX + 1);
        if (minX === 0) field[row] = 0;
        if (maxX === last) field[row + last] = 0;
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
    const { n, field, origin, cell, r, g, b, corner, val, ev } = this;
    this.vertexCount = 0;
    if (this.maxX < 0) return 0;
    this.sealBorder();
    // One sample of padding so the iso surface closes where it meets the region edge.
    const x0 = Math.max(0, this.minX - 1), x1 = Math.min(n - 2, this.maxX);
    const y0 = Math.max(0, this.minY - 1), y1 = Math.min(n - 2, this.maxY);
    const z0 = Math.max(0, this.minZ - 1), z1 = Math.min(n - 2, this.maxZ);
    const sy = n, sz = n * n;

    for (let z = z0; z <= z1; z++) {
      for (let y = y0; y <= y1; y++) {
        const row = (z * n + y) * n;
        // The corners on this cell's -x face are the previous cell's +x face: carry their bits.
        let right = faceBits(field, row + x0, sy, sz, iso);
        let prevBits = 0;
        for (let x = x0, q = row + x0; x <= x1; x++, q++) {
          const left = right;
          right = faceBits(field, q + 1, sy, sz, iso);
          // left holds corners 0,3,4,7 as bits 0,3,4,7; right holds 1,2,5,6 shifted the same way.
          const idx = left | ((right & 0x11) << 1) | ((right & 0x88) >> 1);
          const bits = edgeTable[idx];
          const fromPrev = prevBits;
          prevBits = bits;
          if (bits === 0) continue;

          for (let c = 0; c < 8; c++) val[c] = field[q + corner[c]];
          // Reuse before computing: the previous cell's vertices are about to be overwritten.
          for (let e = 0; e < 12; e++) {
            const p = FROM_PREV[e];
            if (p >= 0 && fromPrev & (1 << p)) for (let k = 0; k < 9; k++) ev[e * 9 + k] = ev[p * 9 + k];
          }
          for (let e = 0; e < 12; e++) {
            if (!(bits & (1 << e))) continue;
            if (FROM_PREV[e] >= 0 && fromPrev & (1 << FROM_PREV[e])) continue;
            const ca = EDGE_A[e], cb = EDGE_B[e];
            const va = val[ca], vb = val[cb];
            const t = Math.abs(vb - va) > 1e-9 ? (iso - va) / (vb - va) : 0.5;
            const xa = x + CX[ca], ya = y + CY[ca], za = z + CZ[ca];
            const xb = x + CX[cb], yb = y + CY[cb], zb = z + CZ[cb];
            const o = e * 9;
            ev[o] = origin + (xa + (xb - xa) * t) * cell;
            ev[o + 1] = origin + (ya + (yb - ya) * t) * cell;
            ev[o + 2] = origin + (za + (zb - za) * t) * cell;
            // Normal = minus the density gradient, interpolated between both ends.
            const qa = q + corner[ca], qb = q + corner[cb];
            const s = 1 - t;
            const nx = slope(field, qa, xa, n, 1) * s + slope(field, qb, xb, n, 1) * t;
            const ny = slope(field, qa, ya, n, sy) * s + slope(field, qb, yb, n, sy) * t;
            const nz = slope(field, qa, za, n, sz) * s + slope(field, qb, zb, n, sz) * t;
            const nl = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
            ev[o + 3] = nx * nl; ev[o + 4] = ny * nl; ev[o + 5] = nz * nl;
            // Color = accumulated color / accumulated weight, both taken at the vertex. (Dividing
            // at each end first would blend in black from a corner that no ball reached.)
            const w = 1 / Math.max(va * s + vb * t, 1e-6);
            ev[o + 6] = (r[qa] * s + r[qb] * t) * w;
            ev[o + 7] = (g[qa] * s + g[qb] * t) * w;
            ev[o + 8] = (b[qa] * s + b[qb] * t) * w;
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

/** Which of the four samples on a cell's x face are below iso, as marching-cubes bits 0, 3, 4, 7. */
function faceBits(f: Float32Array, q: number, sy: number, sz: number, iso: number) {
  return (
    (f[q] < iso ? 1 : 0) | (f[q + sy] < iso ? 8 : 0) | (f[q + sz] < iso ? 16 : 0) | (f[q + sy + sz] < iso ? 128 : 0)
  );
}

/** Falling central difference along one axis (`stride` apart), clamped at the borders. */
function slope(f: Float32Array, q: number, i: number, n: number, stride: number) {
  return f[i > 0 ? q - stride : q] - f[i < n - 1 ? q + stride : q];
}
