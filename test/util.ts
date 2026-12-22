import { vi } from "vitest";

/** Swap Math.random for a seeded mulberry32, so a flock (or a blob) is the same on every run. */
export function seedRandom(seed: number) {
  let a = seed >>> 0;
  return vi.spyOn(Math, "random").mockImplementation(() => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  });
}
