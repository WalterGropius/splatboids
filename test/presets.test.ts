import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  BUILTIN_PRESETS,
  decodeSettings,
  encodeSettings,
  FLOCK_SLIDERS,
  JELLY_OPTIC_SLIDERS,
  JELLY_PHYSICS_SLIDERS,
  JELLY_SURFACE_SLIDERS,
  normalize,
  randomize,
  type Settings,
  SPLAT_SLIDERS,
} from "@/lib/presets";
import { seedRandom } from "./util";

beforeEach(() => void seedRandom(3));
afterEach(() => void vi.restoreAllMocks());

const link = (o: unknown) => encodeSettings(o as Settings);

function expectInRange(s: Settings) {
  const check = (specs: { key: string; min: number; max: number }[], values: object) => {
    for (const { key, min, max } of specs) {
      const v = (values as Record<string, number>)[key];
      expect(v, key).toBeGreaterThanOrEqual(min);
      expect(v, key).toBeLessThanOrEqual(max);
    }
  };
  check(FLOCK_SLIDERS, s.params);
  check(SPLAT_SLIDERS, s.render);
  check([...JELLY_PHYSICS_SLIDERS, ...JELLY_SURFACE_SLIDERS, ...JELLY_OPTIC_SLIDERS], s.jelly);
}

describe("share links", () => {
  it("round-trip every built-in preset unchanged", () => {
    for (const { settings } of BUILTIN_PRESETS) expect(decodeSettings(encodeSettings(settings))).toEqual(settings);
  });

  it("round-trip randomized settings unchanged, all within the sliders", () => {
    for (let i = 0; i < 200; i++) {
      const s = randomize(BUILTIN_PRESETS[0].settings);
      expectInRange(s);
      expect(decodeSettings(encodeSettings(s))).toEqual(s);
    }
  });

  it("return null for garbage", () => {
    expect(decodeSettings("%%%")).toBeNull();
    expect(decodeSettings("bm90IGpzb24")).toBeNull();
  });

  it("cannot smuggle in values the sliders would not allow", () => {
    // resolution 5000 would allocate 4 × 500 GB; a null slider value crashes the panel.
    const s = decodeSettings(
      link({
        params: { maxSpeed: null, perception: "wide", bound: -1, maxNeighbors: 1e9 },
        render: { opacity: 7, colorMode: "plaid", autoRotate: "yes" },
        jelly: { mode: "lava", resolution: 5000, blobs: 1e6 },
      }),
    )!;
    expectInRange(s);
    expect(s.params.bound).toBeGreaterThan(0);
    expect(s.render.colorMode).toBe("heading");
    expect(s.render.autoRotate).toBe(true);
    expect(s.jelly.mode).toBe("blobs");
  });
});

describe("normalize", () => {
  it("fills in whatever an old preset is missing", () => {
    expect(normalize(null)).toEqual(BUILTIN_PRESETS[0].settings);
    expect(normalize({ params: { cohesion: 2 } } as never).params).toEqual({
      ...BUILTIN_PRESETS[0].settings.params,
      cohesion: 2,
    });
  });
});

describe("randomize", () => {
  it("only touches the groups it was asked to", () => {
    const base = BUILTIN_PRESETS[0].settings;
    const s = randomize(base, ["flock"]);
    expect(s.params).not.toEqual(base.params);
    expect(s.render).toEqual(base.render);
    expect(s.jelly).toEqual(base.jelly);
  });
});
