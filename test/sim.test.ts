import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CpuBoidSim } from "@/lib/sim/cpu";
import { type BoidParams, DEFAULT_PARAMS, FLOATS_PER_BOID as F, gridFor } from "@/lib/sim/types";
import { seedRandom } from "./util";

beforeEach(() => void seedRandom(1));
afterEach(() => void vi.restoreAllMocks());

const CENTER: [number, number, number] = [0, 0, 0];
const quiet: BoidParams = { ...DEFAULT_PARAMS, noise: 0, attractor: 0 };

/** Put boids at the given positions, all with velocity `v`. */
function place(sim: CpuBoidSim, at: number[][], v: number[]) {
  at.forEach((p, i) => {
    sim.data.set(p, i * F);
    sim.data.set(v, i * F + 4);
  });
}

describe("CpuBoidSim", () => {
  it("keeps every boid finite, inside the box and within the speed limits", () => {
    const sim = new CpuBoidSim(1500, DEFAULT_PARAMS.bound);
    for (let s = 0; s < 120; s++) sim.tick(1 / 60, s / 60, DEFAULT_PARAMS, CENTER);
    const lim = DEFAULT_PARAMS.bound * 1.1 + 1e-4;
    for (let i = 0; i < sim.count; i++) {
      const [x, y, z, , vx, vy, vz] = sim.data.subarray(i * F, i * F + F);
      expect(Math.max(Math.abs(x), Math.abs(y), Math.abs(z))).toBeLessThanOrEqual(lim);
      const sp = Math.hypot(vx, vy, vz);
      expect(sp).toBeGreaterThan(DEFAULT_PARAMS.minSpeed - 1e-3);
      expect(sp).toBeLessThan(DEFAULT_PARAMS.maxSpeed + 1e-3);
    }
  });

  it("counts the same neighbors as brute force", () => {
    const P = { ...DEFAULT_PARAMS, maxNeighbors: 1e9 };
    const sim = new CpuBoidSim(800, P.bound);
    const before = sim.data.slice();
    sim.tick(1 / 60, 0, P, CENTER);
    for (let i = 0; i < sim.count; i++) {
      let n = 0;
      for (let j = 0; j < sim.count; j++) {
        if (i === j) continue;
        const dx = before[j * F] - before[i * F];
        const dy = before[j * F + 1] - before[i * F + 1];
        const dz = before[j * F + 2] - before[i * F + 2];
        if (dx * dx + dy * dy + dz * dz < P.perception * P.perception) n++;
      }
      expect(sim.data[i * F + 3]).toBe(n);
    }
  });

  it("separation pushes a close pair apart, cohesion pulls a distant pair together", () => {
    const only = { ...quiet, separation: 0, alignment: 0, cohesion: 0, minSpeed: 0 };
    const gap = (P: BoidParams, d: number) => {
      const sim = new CpuBoidSim(2, P.bound);
      place(sim, [[-d / 2, 0, 0], [d / 2, 0, 0]], [0, 0, 0]);
      for (let s = 0; s < 5; s++) sim.tick(1 / 60, 0, P, CENTER);
      return sim.data[F] - sim.data[0];
    };
    expect(gap({ ...only, separation: 1 }, 0.2)).toBeGreaterThan(0.2);
    expect(gap({ ...only, cohesion: 1 }, 0.8)).toBeLessThan(0.8);
  });

  it("does not drift toward one corner when crowds hit maxNeighbors", () => {
    // A uniform, dense ball at rest in the middle of the box. Every rule is symmetric,
    // so the mean velocity it picks up has to stay near zero.
    const P = { ...quiet, separation: 0, alignment: 0, minSpeed: 0, maxNeighbors: 12 };
    const n = 6000;
    const sim = new CpuBoidSim(n, P.bound);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) sim.data[i * F + k] *= 0.4;
      sim.data.fill(0, i * F + 4, i * F + 7);
    }
    sim.tick(1 / 60, 0, P, CENTER);
    const mean = [0, 0, 0];
    let speed = 0;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) mean[k] += sim.data[i * F + 4 + k] / n;
      speed += Math.hypot(sim.data[i * F + 4], sim.data[i * F + 5], sim.data[i * F + 6]) / n;
    }
    expect(Math.hypot(...mean) / speed).toBeLessThan(0.05);
  });

  it("survives a zero-length step", () => {
    const sim = new CpuBoidSim(200, DEFAULT_PARAMS.bound);
    sim.tick(0, 0, DEFAULT_PARAMS, CENTER);
    expect(sim.data.every(Number.isFinite)).toBe(true);
  });
});

describe("gridFor", () => {
  it("covers the box, never uses cells smaller than perception, and caps the size", () => {
    for (const perception of [0.05, 0.3, 0.9, 2.5]) {
      const g = gridFor({ ...DEFAULT_PARAMS, perception });
      expect(g.cellSize).toBeGreaterThanOrEqual(perception);
      expect(g.dim).toBeLessThanOrEqual(48);
      expect(g.origin + g.dim * g.cellSize).toBeGreaterThanOrEqual(DEFAULT_PARAMS.bound * 1.1 - 1e-9);
    }
  });
});
