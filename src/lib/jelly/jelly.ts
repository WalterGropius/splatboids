import { FieldGrid } from "./marching";

export type JellyMode = "off" | "blobs" | "flock";

/** Everything about the jello layer: physics, surface extraction and optics. */
export interface JellyParams {
  /** off · blobs (soft bodies pushed by the flock) · flock (the flock itself as liquid). */
  mode: JellyMode;
  // --- soft bodies (rebuild on change: blobs, blobSize)
  blobs: number;
  blobSize: number;
  /** Shape-matching stiffness: 0 = goo, 1 = gummy bear. */
  stiffness: number;
  /** How much the shape may squash and shear (volume-preserving linear part). */
  squish: number;
  /** How hard the flock's flow drags the jello along. */
  push: number;
  gravity: number;
  /** How fast boids paint their color into the jello. */
  paint: number;
  damping: number;
  // --- surface
  /** Marching cubes lattice samples per axis (rebuild on change). */
  resolution: number;
  /** Metaball radius, relative to particle spacing / boid size. */
  blobbiness: number;
  /** Iso level of the surface. */
  threshold: number;
  // --- optics
  ior: number;
  /** Scales how far refracted rays travel through the jello. */
  refraction: number;
  /** Per-channel IOR spread (chromatic aberration). */
  dispersion: number;
  /** Beer–Lambert absorption: how deeply colored thick jello gets. */
  absorption: number;
  /** Inner glow in the jello's own color. */
  glow: number;
  /** Strength of fresnel reflections and highlights. */
  gloss: number;
}

export const DEFAULT_JELLY: JellyParams = {
  mode: "blobs",
  blobs: 3,
  blobSize: 2.2,
  stiffness: 0.25,
  squish: 0.35,
  push: 2.5,
  gravity: 0,
  paint: 0.6,
  damping: 0.6,
  resolution: 64,
  blobbiness: 1.7,
  threshold: 0.6,
  ior: 1.33,
  refraction: 1.0,
  dispersion: 0.03,
  absorption: 0.6,
  glow: 0.25,
  gloss: 1.0,
};

/**
 * Coarse grid the flock is deposited into every boid step: boid count, summed
 * velocity and summed color per cell. Jello particles sample it to feel the flow.
 */
export class FlowGrid {
  readonly dim: number;
  readonly origin: number;
  readonly cell: number;
  readonly count: Float32Array;
  readonly vel: Float32Array; // xyz per cell
  readonly col: Float32Array; // rgb per cell

  constructor(dim: number, span: number) {
    this.dim = dim;
    this.cell = span / dim;
    this.origin = -span / 2;
    const n = dim * dim * dim;
    this.count = new Float32Array(n);
    this.vel = new Float32Array(n * 3);
    this.col = new Float32Array(n * 3);
  }

  clear() {
    this.count.fill(0);
    this.vel.fill(0);
    this.col.fill(0);
  }

  index(x: number, y: number, z: number) {
    const { dim, origin, cell } = this;
    const cx = Math.min(dim - 1, Math.max(0, Math.floor((x - origin) / cell)));
    const cy = Math.min(dim - 1, Math.max(0, Math.floor((y - origin) / cell)));
    const cz = Math.min(dim - 1, Math.max(0, Math.floor((z - origin) / cell)));
    return (cz * dim + cy) * dim + cx;
  }

  deposit(px: number, py: number, pz: number, vx: number, vy: number, vz: number, r: number, g: number, b: number) {
    const i = this.index(px, py, pz);
    this.count[i] += 1;
    const o = i * 3;
    this.vel[o] += vx; this.vel[o + 1] += vy; this.vel[o + 2] += vz;
    this.col[o] += r; this.col[o + 1] += g; this.col[o + 2] += b;
  }
}

function hsl(h: number, s: number, l: number): [number, number, number] {
  const f = (n: number) => {
    const k = (n + h * 12) % 12;
    const a = s * Math.min(l, 1 - l);
    return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [f(0), f(8), f(4)];
}

interface Blob {
  start: number;
  end: number;
  /** Rest offsets from the rest center of mass (xyz per particle). */
  rest: Float32Array;
  /** Inverse of Σ q qᵀ (3x3, column-major). */
  aqqInv: Float64Array;
  /** Warm-started rotation quaternion (x, y, z, w). */
  q: [number, number, number, number];
  base: [number, number, number];
}

/**
 * Soft-body jello: lattices of particles held together by shape matching
 * (Müller et al. 2005), integrated position-based. The flock pushes them through
 * a coarse flow grid and paints them with its colors.
 */
export class JellySim {
  readonly count: number;
  readonly spacing: number;
  readonly x: Float32Array;
  readonly v: Float32Array;
  readonly color: Float32Array;
  private xp: Float32Array;
  private blobOf: Uint16Array;
  private blobs: Blob[] = [];
  private bound: number;

  // particle hash grid for blob–blob contacts
  private hashDim = 1;
  private hashCell = 1;
  private hashCount = new Uint32Array(1);
  private hashStart = new Uint32Array(1);
  private hashCursor = new Uint32Array(1);
  private hashIdx: Uint32Array;
  private cellOf: Uint32Array;

  constructor(numBlobs: number, size: number, bound: number) {
    this.bound = bound;
    const spacing = size / 4.5;
    this.spacing = spacing;
    const xs: number[] = [];
    const placed: [number, number, number, number][] = [];

    for (let b = 0; b < numBlobs; b++) {
      const radius = size * (0.8 + 0.4 * ((b * 0.618) % 1));
      const cube = b % 2 === 1;
      // Find a spot that doesn't overlap the other blobs (best effort).
      let cx = 0, cy = 0, cz = 0;
      for (let tries = 0; tries < 40; tries++) {
        const lim = Math.max(bound - radius * 1.2, 0.1);
        cx = (Math.random() * 2 - 1) * lim;
        cy = (Math.random() * 2 - 1) * lim;
        cz = (Math.random() * 2 - 1) * lim;
        if (placed.every(([px, py, pz, pr]) => Math.hypot(px - cx, py - cy, pz - cz) > pr + radius + spacing)) break;
      }
      placed.push([cx, cy, cz, radius]);

      const start = xs.length / 3;
      const steps = Math.ceil(radius / spacing);
      const half = radius * 0.8; // cube half extent
      for (let k = -steps; k <= steps; k++) {
        for (let j = -steps; j <= steps; j++) {
          for (let i = -steps; i <= steps; i++) {
            const ox = i * spacing, oy = j * spacing, oz = k * spacing;
            const inside = cube
              ? Math.abs(ox) <= half && Math.abs(oy) <= half && Math.abs(oz) <= half
              : ox * ox + oy * oy + oz * oz <= radius * radius;
            if (inside) xs.push(cx + ox, cy + oy, cz + oz);
          }
        }
      }
      const end = xs.length / 3;
      this.blobs.push({
        start,
        end,
        rest: new Float32Array(0),
        aqqInv: new Float64Array(9),
        q: [0, 0, 0, 1],
        base: hsl((b * 0.27 + Math.random() * 0.12) % 1, 0.85, 0.6),
      });
    }

    this.count = xs.length / 3;
    this.x = new Float32Array(xs);
    this.xp = new Float32Array(this.x);
    this.v = new Float32Array(this.x.length);
    this.color = new Float32Array(this.x.length);
    this.blobOf = new Uint16Array(this.count);
    this.hashIdx = new Uint32Array(this.count);
    this.cellOf = new Uint32Array(this.count);

    this.blobs.forEach((blob, bi) => {
      const n = blob.end - blob.start;
      let mx = 0, my = 0, mz = 0;
      for (let i = blob.start; i < blob.end; i++) {
        mx += this.x[i * 3]; my += this.x[i * 3 + 1]; mz += this.x[i * 3 + 2];
        this.blobOf[i] = bi;
        this.color.set(blob.base, i * 3);
      }
      mx /= n; my /= n; mz /= n;
      blob.rest = new Float32Array(n * 3);
      const aqq = new Float64Array(9);
      for (let i = 0; i < n; i++) {
        const p = (blob.start + i) * 3;
        const q0 = this.x[p] - mx, q1 = this.x[p + 1] - my, q2 = this.x[p + 2] - mz;
        blob.rest[i * 3] = q0; blob.rest[i * 3 + 1] = q1; blob.rest[i * 3 + 2] = q2;
        const qq = [q0, q1, q2];
        for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) aqq[c * 3 + r] += qq[r] * qq[c];
      }
      invert3(aqq, blob.aqqInv);
    });
  }

  /** Advance the jello by dt, dragged by the flock flow in `flow`. */
  step(dt: number, P: JellyParams, flow: FlowGrid | null, boidsPerCell: number) {
    // Coarse clocks can report a zero-length frame; velocities are divided by dt below.
    if (!(dt > 0)) return;
    dt = Math.min(dt, 1 / 30);
    const SUB = 2;
    const h = dt / SUB;
    for (let s = 0; s < SUB; s++) this.substep(h, P, flow, boidsPerCell);
  }

  private substep(dt: number, P: JellyParams, flow: FlowGrid | null, boidsPerCell: number) {
    const { x, v, xp, color } = this;
    const n = this.count;
    const damp = Math.exp(-P.damping * dt);
    const relax = 1 - Math.exp(-0.08 * dt);
    const norm = 1 / Math.max(boidsPerCell, 0.5);

    // 1) external forces: gravity + drag toward the local flock velocity
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      let vx = v[o], vy = v[o + 1] - P.gravity * dt, vz = v[o + 2];
      if (flow) {
        const c = flow.index(x[o], x[o + 1], x[o + 2]);
        const cnt = flow.count[c];
        if (cnt > 0) {
          // w → 1 as the local boid density climbs past the average
          const w = 1 - Math.exp(-cnt * norm * 0.7);
          const k = 1 - Math.exp(-P.push * w * dt);
          const inv = 1 / cnt;
          const c3 = c * 3;
          vx += (flow.vel[c3] * inv - vx) * k;
          vy += (flow.vel[c3 + 1] * inv - vy) * k;
          vz += (flow.vel[c3 + 2] * inv - vz) * k;
          const pk = 1 - Math.exp(-P.paint * w * dt * 2);
          color[o] += (flow.col[c3] * inv - color[o]) * pk;
          color[o + 1] += (flow.col[c3 + 1] * inv - color[o + 1]) * pk;
          color[o + 2] += (flow.col[c3 + 2] * inv - color[o + 2]) * pk;
        }
      }
      v[o] = vx * damp; v[o + 1] = vy * damp; v[o + 2] = vz * damp;
      xp[o] = x[o] + v[o] * dt;
      xp[o + 1] = x[o + 1] + v[o + 1] * dt;
      xp[o + 2] = x[o + 2] + v[o + 2] * dt;
    }
    // Paint slowly fades back to each blob's own color.
    for (const blob of this.blobs) {
      for (let i = blob.start; i < blob.end; i++) {
        const o = i * 3;
        color[o] += (blob.base[0] - color[o]) * relax;
        color[o + 1] += (blob.base[1] - color[o + 1]) * relax;
        color[o + 2] += (blob.base[2] - color[o + 2]) * relax;
      }
    }

    // 2) shape matching per blob
    const alpha = Math.min(Math.max(P.stiffness, 0.002), 1);
    for (const blob of this.blobs) this.shapeMatch(blob, alpha, P.squish);

    // 3) contacts between different blobs, then the box
    this.collideBlobs();
    const lim = this.bound - this.spacing * 0.5;
    for (let i = 0; i < n * 3; i++) {
      if (xp[i] > lim) xp[i] = lim;
      else if (xp[i] < -lim) xp[i] = -lim;
    }

    // 4) velocities from positions
    const inv = 1 / dt;
    for (let i = 0; i < n * 3; i++) {
      v[i] = (xp[i] - x[i]) * inv;
      x[i] = xp[i];
    }
  }

  private shapeMatch(blob: Blob, alpha: number, beta: number) {
    const { xp } = this;
    const { start, end, rest } = blob;
    const n = end - start;
    let cx = 0, cy = 0, cz = 0;
    for (let i = start; i < end; i++) {
      cx += xp[i * 3]; cy += xp[i * 3 + 1]; cz += xp[i * 3 + 2];
    }
    cx /= n; cy /= n; cz /= n;

    // Apq = Σ p qᵀ (column-major)
    const A = scratchA;
    A.fill(0);
    for (let i = 0; i < n; i++) {
      const o = (start + i) * 3;
      const px = xp[o] - cx, py = xp[o + 1] - cy, pz = xp[o + 2] - cz;
      const q0 = rest[i * 3], q1 = rest[i * 3 + 1], q2 = rest[i * 3 + 2];
      A[0] += px * q0; A[1] += py * q0; A[2] += pz * q0;
      A[3] += px * q1; A[4] += py * q1; A[5] += pz * q1;
      A[6] += px * q2; A[7] += py * q2; A[8] += pz * q2;
    }

    const R = extractRotation(A, blob.q);
    // Volume-preserving linear part: Apq · Aqq⁻¹ / cbrt(det)
    const L = mul3(A, blob.aqqInv, scratchL);
    const det = det3(L);
    const M = scratchM;
    if (det > 1e-8 && beta > 0) {
      const s = 1 / Math.cbrt(det);
      for (let k = 0; k < 9; k++) M[k] = beta * L[k] * s + (1 - beta) * R[k];
    } else {
      M.set(R);
    }

    for (let i = 0; i < n; i++) {
      const o = (start + i) * 3;
      const q0 = rest[i * 3], q1 = rest[i * 3 + 1], q2 = rest[i * 3 + 2];
      const gx = M[0] * q0 + M[3] * q1 + M[6] * q2 + cx;
      const gy = M[1] * q0 + M[4] * q1 + M[7] * q2 + cy;
      const gz = M[2] * q0 + M[5] * q1 + M[8] * q2 + cz;
      xp[o] += (gx - xp[o]) * alpha;
      xp[o + 1] += (gy - xp[o + 1]) * alpha;
      xp[o + 2] += (gz - xp[o + 2]) * alpha;
    }
  }

  /** Push apart particles of different blobs that come closer than d0. */
  private collideBlobs() {
    if (this.blobs.length < 2) return;
    const { xp, blobOf } = this;
    const n = this.count;
    const d0 = this.spacing * 1.4;
    const span = this.bound * 2.2;
    const dim = Math.min(64, Math.max(1, Math.floor(span / d0)));
    const cell = span / dim;
    if (dim !== this.hashDim) {
      this.hashDim = dim;
      this.hashCount = new Uint32Array(dim * dim * dim);
      this.hashStart = new Uint32Array(dim * dim * dim);
      this.hashCursor = new Uint32Array(dim * dim * dim);
    }
    this.hashCell = cell;
    const org = -span / 2;
    const cl = (p: number) => Math.min(dim - 1, Math.max(0, Math.floor((p - org) / cell)));
    const cnt = this.hashCount, st = this.hashStart;
    cnt.fill(0);
    for (let i = 0; i < n; i++) {
      const c = (cl(xp[i * 3 + 2]) * dim + cl(xp[i * 3 + 1])) * dim + cl(xp[i * 3]);
      this.cellOf[i] = c;
      cnt[c]++;
    }
    let run = 0;
    for (let c = 0; c < cnt.length; c++) {
      st[c] = run;
      run += cnt[c];
    }
    const cursor = this.hashCursor;
    cursor.set(st);
    for (let i = 0; i < n; i++) this.hashIdx[cursor[this.cellOf[i]]++] = i;

    const d02 = d0 * d0;
    for (let i = 0; i < n; i++) {
      const o = i * 3;
      const cx = cl(xp[o]), cy = cl(xp[o + 1]), cz = cl(xp[o + 2]);
      const bi = blobOf[i];
      for (let dz = -1; dz <= 1; dz++) {
        const qz = cz + dz;
        if (qz < 0 || qz >= dim) continue;
        for (let dy = -1; dy <= 1; dy++) {
          const qy = cy + dy;
          if (qy < 0 || qy >= dim) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const qx = cx + dx;
            if (qx < 0 || qx >= dim) continue;
            const c = (qz * dim + qy) * dim + qx;
            for (let k = st[c], e = st[c] + cnt[c]; k < e; k++) {
              const j = this.hashIdx[k];
              if (j <= i || blobOf[j] === bi) continue;
              const p = j * 3;
              const ex = xp[p] - xp[o], ey = xp[p + 1] - xp[o + 1], ez = xp[p + 2] - xp[o + 2];
              const d2 = ex * ex + ey * ey + ez * ez;
              if (d2 >= d02 || d2 < 1e-12) continue;
              const d = Math.sqrt(d2);
              const corr = ((d0 - d) / d) * 0.5;
              xp[o] -= ex * corr; xp[o + 1] -= ey * corr; xp[o + 2] -= ez * corr;
              xp[p] += ex * corr; xp[p + 1] += ey * corr; xp[p + 2] += ez * corr;
            }
          }
        }
      }
    }
  }

  /** Splat every particle into the field as a colored metaball. */
  writeField(grid: FieldGrid, blobbiness: number) {
    const r = this.spacing * blobbiness;
    const { x, color } = this;
    for (let i = 0; i < this.count; i++) {
      const o = i * 3;
      grid.addBall(x[o], x[o + 1], x[o + 2], r, 1, color[o], color[o + 1], color[o + 2]);
    }
  }
}

// ---------- small 3x3 helpers (column-major Float64Array(9))

// Reused every substep, so stepping the jello allocates nothing.
const scratchA = new Float64Array(9);
const scratchL = new Float64Array(9);
const scratchM = new Float64Array(9);
const scratchR = new Float64Array(9);

function mul3(a: Float64Array, b: Float64Array, o: Float64Array) {
  for (let c = 0; c < 3; c++)
    for (let r = 0; r < 3; r++) o[c * 3 + r] = a[r] * b[c * 3] + a[3 + r] * b[c * 3 + 1] + a[6 + r] * b[c * 3 + 2];
  return o;
}

function det3(m: Float64Array) {
  return (
    m[0] * (m[4] * m[8] - m[7] * m[5]) - m[3] * (m[1] * m[8] - m[7] * m[2]) + m[6] * (m[1] * m[5] - m[4] * m[2])
  );
}

function invert3(m: Float64Array, out: Float64Array) {
  const d = det3(m);
  if (Math.abs(d) < 1e-12) {
    out.fill(0);
    out[0] = out[4] = out[8] = 1;
    return;
  }
  const i = 1 / d;
  out[0] = (m[4] * m[8] - m[7] * m[5]) * i;
  out[1] = (m[7] * m[2] - m[1] * m[8]) * i;
  out[2] = (m[1] * m[5] - m[4] * m[2]) * i;
  out[3] = (m[6] * m[5] - m[3] * m[8]) * i;
  out[4] = (m[0] * m[8] - m[6] * m[2]) * i;
  out[5] = (m[3] * m[2] - m[0] * m[5]) * i;
  out[6] = (m[3] * m[7] - m[6] * m[4]) * i;
  out[7] = (m[6] * m[1] - m[0] * m[7]) * i;
  out[8] = (m[0] * m[4] - m[3] * m[1]) * i;
}

function quatToMat(q: [number, number, number, number], out: Float64Array) {
  const [x, y, z, w] = q;
  out[0] = 1 - 2 * (y * y + z * z); out[1] = 2 * (x * y + z * w); out[2] = 2 * (x * z - y * w);
  out[3] = 2 * (x * y - z * w); out[4] = 1 - 2 * (x * x + z * z); out[5] = 2 * (y * z + x * w);
  out[6] = 2 * (x * z + y * w); out[7] = 2 * (y * z - x * w); out[8] = 1 - 2 * (x * x + y * y);
}

/**
 * Rotational part of A, by the iterative method of Müller et al. 2016
 * ("A Robust Method to Extract the Rotational Part of Deformations").
 * Warm-started from (and writes back to) q. The result is only valid until the next call.
 */
function extractRotation(A: Float64Array, q: [number, number, number, number]) {
  const R = scratchR;
  for (let it = 0; it < 8; it++) {
    quatToMat(q, R);
    // ω = Σ r_i × a_i / |Σ r_i · a_i|
    let ox = 0, oy = 0, oz = 0, dot = 0;
    for (let c = 0; c < 3; c++) {
      const rx = R[c * 3], ry = R[c * 3 + 1], rz = R[c * 3 + 2];
      const ax = A[c * 3], ay = A[c * 3 + 1], az = A[c * 3 + 2];
      ox += ry * az - rz * ay;
      oy += rz * ax - rx * az;
      oz += rx * ay - ry * ax;
      dot += rx * ax + ry * ay + rz * az;
    }
    const s = 1 / (Math.abs(dot) + 1e-9);
    ox *= s; oy *= s; oz *= s;
    const w = Math.hypot(ox, oy, oz);
    if (w < 1e-9) break;
    const half = w * 0.5;
    const sn = Math.sin(half) / w;
    const dx = ox * sn, dy = oy * sn, dz = oz * sn, dw = Math.cos(half);
    // q = dq * q
    const [x, y, z, ww] = q;
    q[0] = dw * x + dx * ww + dy * z - dz * y;
    q[1] = dw * y - dx * z + dy * ww + dz * x;
    q[2] = dw * z + dx * y - dy * x + dz * ww;
    q[3] = dw * ww - dx * x - dy * y - dz * z;
    const l = Math.hypot(q[0], q[1], q[2], q[3]);
    q[0] /= l; q[1] /= l; q[2] /= l; q[3] /= l;
  }
  quatToMat(q, R);
  return R;
}
