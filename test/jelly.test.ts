import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_JELLY, FlowGrid, type JellyParams, JellySim } from "@/lib/jelly/jelly";
import { FieldGrid } from "@/lib/jelly/marching";
import { BUILTIN_PRESETS } from "@/lib/presets";
import { seedRandom } from "./util";

beforeEach(() => void seedRandom(7));
afterEach(() => void vi.restoreAllMocks());

const BOUND = 8;

/** A flow that blows every cell in a different, fast direction. */
function storm() {
  const flow = new FlowGrid(24, BOUND * 2.2);
  for (let i = 0; i < flow.count.length; i++) {
    flow.count[i] = 5;
    for (let k = 0; k < 3; k++) {
      flow.vel[i * 3 + k] = (Math.random() - 0.5) * 100;
      flow.col[i * 3 + k] = Math.random() * 5;
    }
  }
  return flow;
}

const spread = (s: JellySim) => {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < s.count; i++) {
    lo = Math.min(lo, s.x[i * 3 + 1]);
    hi = Math.max(hi, s.x[i * 3 + 1]);
  }
  return hi - lo;
};

describe("JellySim", () => {
  it("survives a zero-length frame", () => {
    // Coarse browser clocks (Firefox fingerprinting protection, Safari) can report dt = 0.
    const s = new JellySim(2, 1.5, BOUND);
    s.step(1 / 60, DEFAULT_JELLY, null, 1);
    s.step(0, DEFAULT_JELLY, null, 1);
    s.step(1 / 60, DEFAULT_JELLY, null, 1);
    expect(s.x.every(Number.isFinite)).toBe(true);
    expect(s.v.every(Number.isFinite)).toBe(true);
  });

  it("holds its shape when nothing pushes it", () => {
    const s = new JellySim(1, 2, BOUND);
    const before = s.x.slice();
    for (let i = 0; i < 60; i++) s.step(1 / 60, DEFAULT_JELLY, null, 1);
    s.x.forEach((v, i) => expect(v).toBeCloseTo(before[i], 2));
  });

  it("falls, lands on the floor and does not go flat", () => {
    const P: JellyParams = { ...DEFAULT_JELLY, gravity: 6 };
    const s = new JellySim(1, 2, BOUND);
    const tall = spread(s);
    for (let i = 0; i < 400; i++) s.step(1 / 60, P, null, 1);
    let low = Infinity;
    for (let i = 0; i < s.count; i++) low = Math.min(low, s.x[i * 3 + 1]);
    expect(low).toBeCloseTo(-(BOUND - s.spacing * 0.5), 1);
    expect(spread(s)).toBeGreaterThan(tall * 0.5);
  });

  it("stays finite and in the box in a storm, for every preset", () => {
    const flow = storm();
    for (const { settings } of BUILTIN_PRESETS) {
      const J = { ...settings.jelly, push: 10, gravity: 12, squish: 1 };
      const s = new JellySim(J.blobs, J.blobSize, BOUND);
      for (let i = 0; i < 90; i++) s.step(1 / 30, J, flow, 5);
      expect(s.x.every((v) => Math.abs(v) <= BOUND)).toBe(true);
      expect(s.color.every(Number.isFinite)).toBe(true);
    }
  });
});

/** Every triangle edge of a closed surface is shared by exactly two triangles. */
function openEdges(f: FieldGrid) {
  const id = (v: number) => [0, 1, 2].map((k) => Math.round(f.positions[v * 3 + k] * 1e4)).join();
  const uses = new Map<string, number>();
  for (let t = 0; t < f.vertexCount; t += 3) {
    const v = [id(t), id(t + 1), id(t + 2)];
    if (v[0] === v[1] || v[1] === v[2] || v[2] === v[0]) continue; // sliver
    for (let k = 0; k < 3; k++) {
      const a = v[k], b = v[(k + 1) % 3];
      const key = a < b ? `${a}|${b}` : `${b}|${a}`;
      uses.set(key, (uses.get(key) ?? 0) + 1);
    }
  }
  return [...uses.values()].filter((n) => n % 2).length;
}

describe("FieldGrid", () => {
  const grid = (n = 32) => {
    const f = new FieldGrid(n, -4, 8);
    f.clear();
    return f;
  };

  it("meshes a ball as a closed surface at the right radius, normals outward", () => {
    const f = grid(48);
    f.addBall(0.1, -0.2, 0.3, 2, 1, 1, 1, 1);
    expect(f.polygonize(0.5, 1e6)).toBeGreaterThan(300);
    expect(openEdges(f)).toBe(0);
    const r = 2 * Math.sqrt(1 - Math.cbrt(0.5));
    for (let v = 0; v < f.vertexCount; v++) {
      const p = [f.positions[v * 3] - 0.1, f.positions[v * 3 + 1] + 0.2, f.positions[v * 3 + 2] - 0.3];
      const l = Math.hypot(...p);
      expect(Math.abs(l - r)).toBeLessThan(0.03);
      const dot = p.reduce((s, c, k) => s + (c / l) * f.normals[v * 3 + k], 0);
      expect(dot).toBeGreaterThan(0.95);
    }
  });

  it("keeps the ball's own color on the surface", () => {
    const f = grid();
    f.addBall(0, 0, 0, 0.6, 1, 1, 0.5, 0.25); // small ball: neighbors just outside it are empty
    expect(f.polygonize(0.1, 1e6)).toBeGreaterThan(0);
    for (let v = 0; v < f.vertexCount; v++) {
      expect(f.colors[v * 3]).toBeCloseTo(1, 3);
      expect(f.colors[v * 3 + 1]).toBeCloseTo(0.5, 3);
      expect(f.colors[v * 3 + 2]).toBeCloseTo(0.25, 3);
    }
  });

  it("closes the surface where it meets the edge of the grid", () => {
    const f = grid();
    f.addBall(3.9, 0, -3.9, 1.5, 1, 1, 1, 1);
    expect(f.polygonize(0.4, 1e6)).toBeGreaterThan(0);
    expect(openEdges(f)).toBe(0);
  });

  it("respects the vertex cap, and an empty field has no surface", () => {
    const f = grid();
    expect(f.polygonize(0.5, 1e6)).toBe(0);
    f.addBall(0, 0, 0, 2, 1, 1, 1, 1);
    expect(f.polygonize(0.5, 100)).toBe(99);
  });

  it("clear() forgets everything that was written", () => {
    const f = grid();
    f.addBall(3.5, 3.5, 3.5, 2, 1, 1, 1, 1);
    f.polygonize(0.5, 1e6);
    f.clear();
    f.addBall(-3, -3, -3, 1, 1, 1, 1, 1);
    f.clear();
    for (const a of [f.field, f.r, f.g, f.b]) expect(a.every((v) => v === 0)).toBe(true);
    expect(f.polygonize(0.5, 1e6)).toBe(0);
  });
});
