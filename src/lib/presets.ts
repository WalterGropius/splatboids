import { type ColorMode, DEFAULT_RENDER, type RenderParams } from "./engine";
import { DEFAULT_JELLY, type JellyMode, type JellyParams } from "./jelly/jelly";
import { type BoidParams, DEFAULT_PARAMS } from "./sim/types";

/** One complete look: flock rules, gaussians and jello. */
export interface Settings {
  params: BoidParams;
  render: RenderParams;
  jelly: JellyParams;
}

export interface SliderSpec<K extends string> {
  key: K;
  label: string;
  min: number;
  max: number;
  step: number;
  digits?: number;
  /** Range used by "randomize", when narrower than the slider's. */
  rand?: [number, number];
}

type NumKeys<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T] & string;

// Slider ranges live here so the UI and the randomizer agree.
export const FLOCK_SLIDERS: SliderSpec<NumKeys<BoidParams>>[] = [
  { key: "separation", label: "Separation", min: 0, max: 4, step: 0.05, rand: [0.3, 3] },
  { key: "alignment", label: "Alignment", min: 0, max: 4, step: 0.05, rand: [0.1, 3] },
  { key: "cohesion", label: "Cohesion", min: 0, max: 4, step: 0.05, rand: [0.1, 2.5] },
  { key: "perception", label: "Perception", min: 0.3, max: 2.5, step: 0.05, rand: [0.5, 1.8] },
  { key: "separationRadius", label: "Personal space", min: 0.05, max: 1, step: 0.01, rand: [0.1, 0.6] },
  { key: "maxSpeed", label: "Max speed", min: 1, max: 10, step: 0.1, rand: [2.5, 8] },
  { key: "minSpeed", label: "Min speed", min: 0, max: 5, step: 0.1, rand: [0.5, 2.5] },
  { key: "maxForce", label: "Turn force", min: 1, max: 20, step: 0.5, rand: [3, 15] },
  { key: "noise", label: "Wander", min: 0, max: 6, step: 0.1, rand: [0, 3] },
  { key: "attractor", label: "Attractor", min: 0, max: 2, step: 0.05, rand: [0, 1] },
  { key: "maxNeighbors", label: "Max neighbors", min: 4, max: 128, step: 1, digits: 0, rand: [12, 64] },
];

export const SPLAT_SLIDERS: SliderSpec<NumKeys<RenderParams>>[] = [
  { key: "splatScale", label: "Size", min: 0.01, max: 0.2, step: 0.005, digits: 3, rand: [0.02, 0.1] },
  { key: "stretch", label: "Stretch", min: 0, max: 6, step: 0.1, rand: [0, 4.5] },
  { key: "thickness", label: "Thickness", min: 0.1, max: 1.5, step: 0.05, rand: [0.25, 1.1] },
  { key: "opacity", label: "Opacity", min: 0.05, max: 1, step: 0.01, rand: [0.35, 1] },
];

/** Changing these rebuilds the jello (re-lattices the blobs or re-allocates the field). */
export const JELLY_PHYSICS_SLIDERS: SliderSpec<NumKeys<JellyParams>>[] = [
  { key: "blobs", label: "Blobs", min: 1, max: 8, step: 1, digits: 0, rand: [1, 5] },
  { key: "blobSize", label: "Blob size", min: 0.8, max: 4, step: 0.1, rand: [1.4, 3] },
  { key: "stiffness", label: "Stiffness", min: 0.01, max: 1, step: 0.01, rand: [0.05, 0.6] },
  { key: "squish", label: "Squish", min: 0, max: 1, step: 0.01, rand: [0, 0.8] },
  { key: "push", label: "Flock push", min: 0, max: 10, step: 0.1, rand: [0.8, 6] },
  { key: "gravity", label: "Gravity", min: 0, max: 12, step: 0.1, rand: [0, 6] },
  { key: "damping", label: "Damping", min: 0, max: 4, step: 0.05, rand: [0.2, 1.5] },
  { key: "paint", label: "Paint", min: 0, max: 3, step: 0.05, rand: [0, 2] },
];

export const JELLY_SURFACE_SLIDERS: SliderSpec<NumKeys<JellyParams>>[] = [
  { key: "resolution", label: "Resolution", min: 32, max: 112, step: 8, digits: 0 },
  { key: "blobbiness", label: "Blobbiness", min: 1, max: 3, step: 0.05, rand: [1.3, 2.4] },
  { key: "threshold", label: "Threshold", min: 0.1, max: 2, step: 0.02, rand: [0.35, 1] },
];

export const JELLY_OPTIC_SLIDERS: SliderSpec<NumKeys<JellyParams>>[] = [
  { key: "ior", label: "IOR", min: 1, max: 2.4, step: 0.01, rand: [1.15, 1.8] },
  { key: "refraction", label: "Refraction", min: 0, max: 4, step: 0.05, rand: [0.4, 2.5] },
  { key: "dispersion", label: "Dispersion", min: 0, max: 0.25, step: 0.005, digits: 3, rand: [0, 0.12] },
  { key: "absorption", label: "Absorption", min: 0, max: 3, step: 0.05, rand: [0.1, 1.6] },
  { key: "glow", label: "Inner glow", min: 0, max: 1.5, step: 0.05, rand: [0, 0.8] },
  { key: "gloss", label: "Gloss", min: 0, max: 2, step: 0.05, rand: [0.5, 1.6] },
];

const COLOR_MODES: ColorMode[] = ["heading", "speed", "density"];

function roll<K extends string>(specs: SliderSpec<K>[], into: Record<K, number>) {
  for (const s of specs) {
    const [lo, hi] = s.rand ?? [s.min, s.max];
    const v = lo + Math.random() * (hi - lo);
    into[s.key] = Math.min(s.max, Math.max(s.min, Math.round(v / s.step) * s.step));
  }
}

export type RandomizeGroup = "flock" | "splats" | "jelly";

/** Fresh random settings for the given groups. Boid count and jello resolution stay put. */
export function randomize(base: Settings, groups: RandomizeGroup[] = ["flock", "splats", "jelly"]): Settings {
  const out: Settings = { params: { ...base.params }, render: { ...base.render }, jelly: { ...base.jelly } };
  if (groups.includes("flock")) {
    roll(FLOCK_SLIDERS, out.params as unknown as Record<string, number>);
    if (out.params.minSpeed > out.params.maxSpeed * 0.7) out.params.minSpeed = +(out.params.maxSpeed * 0.4).toFixed(1);
    if (out.params.separationRadius > out.params.perception * 0.8)
      out.params.separationRadius = +(out.params.perception * 0.4).toFixed(2);
  }
  if (groups.includes("splats")) {
    roll(SPLAT_SLIDERS, out.render as unknown as Record<string, number>);
    out.render.colorMode = COLOR_MODES[Math.floor(Math.random() * COLOR_MODES.length)];
  }
  if (groups.includes("jelly")) {
    const keep = out.jelly.resolution;
    roll(JELLY_PHYSICS_SLIDERS, out.jelly as unknown as Record<string, number>);
    roll(JELLY_SURFACE_SLIDERS, out.jelly as unknown as Record<string, number>);
    roll(JELLY_OPTIC_SLIDERS, out.jelly as unknown as Record<string, number>);
    out.jelly.resolution = keep;
    if (out.jelly.mode === "off") out.jelly.mode = "blobs";
  }
  return out;
}

const D: Settings = { params: DEFAULT_PARAMS, render: DEFAULT_RENDER, jelly: DEFAULT_JELLY };
const make = (p: Partial<BoidParams>, r: Partial<RenderParams>, j: Partial<JellyParams>): Settings => ({
  params: { ...D.params, ...p },
  render: { ...D.render, ...r },
  jelly: { ...D.jelly, ...j },
});

export const BUILTIN_PRESETS: { name: string; settings: Settings }[] = [
  { name: "Jello playground", settings: make({}, {}, {}) },
  { name: "Splats only", settings: make({}, {}, { mode: "off" }) },
  {
    name: "Liquid flock",
    settings: make(
      { cohesion: 1.6, alignment: 1.4, separation: 1.0 },
      { opacity: 0.5, splatScale: 0.03 },
      { mode: "flock", blobbiness: 1.6, threshold: 0.6, ior: 1.45, absorption: 0.35, glow: 0.35, dispersion: 0.05 },
    ),
  },
  {
    name: "Jello on the floor",
    settings: make(
      { attractor: 0.6, maxSpeed: 6, maxForce: 10 },
      {},
      { blobs: 4, blobSize: 1.8, gravity: 6, stiffness: 0.18, squish: 0.5, push: 4, damping: 0.4 },
    ),
  },
  {
    name: "Glass marbles",
    settings: make(
      {},
      { colorMode: "speed" },
      { blobs: 6, blobSize: 1.2, stiffness: 0.9, squish: 0, ior: 1.9, refraction: 2, dispersion: 0.12, absorption: 0.15, glow: 0, gloss: 1.5, paint: 0.2 },
    ),
  },
  {
    name: "Goo",
    settings: make(
      { noise: 2.5 },
      { colorMode: "density" },
      { blobs: 2, blobSize: 3, stiffness: 0.03, squish: 0.9, push: 6, paint: 2, absorption: 1.2, glow: 0.5, blobbiness: 2.2 },
    ),
  },
  {
    name: "Murmuration",
    settings: make(
      { separation: 2.2, alignment: 2.6, cohesion: 1.2, perception: 1.3, maxSpeed: 6.5, minSpeed: 3, noise: 0.4 },
      { splatScale: 0.03, stretch: 3.5, thickness: 0.4, opacity: 0.9 },
      { mode: "off" },
    ),
  },
  {
    name: "Swarm",
    settings: make(
      { separation: 0.6, alignment: 0.2, cohesion: 2.2, perception: 0.7, maxSpeed: 7, maxForce: 16, noise: 4, attractor: 1.2 },
      { splatScale: 0.06, stretch: 0.8, thickness: 0.9, opacity: 0.7, colorMode: "speed" },
      { blobs: 1, blobSize: 3.2, stiffness: 0.12, push: 8 },
    ),
  },
];

// ---- saved presets (localStorage) and share links (#s=...)

const STORAGE_KEY = "splatboids.presets.v1";

type Range = Pick<SliderSpec<string>, "key" | "min" | "max">;

/** Numbers without a slider still need limits: they size the simulation grid. */
const HIDDEN_RANGES: Range[] = [
  { key: "bound", min: 1, max: 40 },
  { key: "boundForce", min: 0, max: 20 },
];

/** Take what `given` has for each default, if it is the right type, clamped to its slider. */
function clean<T extends object>(defaults: T, given: unknown, ranges: Range[] = []): T {
  const out = { ...defaults } as Record<string, unknown>;
  const src = (given ?? {}) as Record<string, unknown>;
  for (const key of Object.keys(out)) {
    const v = src[key];
    if (typeof v !== typeof out[key] || Number.isNaN(v)) continue;
    const range = ranges.find((r) => r.key === key);
    out[key] = range ? Math.min(range.max, Math.max(range.min, v as number)) : v;
  }
  return out as T;
}

/**
 * Fill in anything a saved preset is missing (older versions, hand-edited JSON) and pull the
 * rest into range: share links come from strangers, and a huge lattice would hang the tab.
 */
export function normalize(s: Partial<Settings> | null | undefined): Settings {
  const jelly = clean(D.jelly, s?.jelly, [...JELLY_PHYSICS_SLIDERS, ...JELLY_SURFACE_SLIDERS, ...JELLY_OPTIC_SLIDERS]);
  if (!(["off", "blobs", "flock"] as JellyMode[]).includes(jelly.mode)) jelly.mode = D.jelly.mode;
  const render = clean(D.render, s?.render, SPLAT_SLIDERS);
  if (!COLOR_MODES.includes(render.colorMode)) render.colorMode = D.render.colorMode;
  return { params: clean(D.params, s?.params, [...FLOCK_SLIDERS, ...HIDDEN_RANGES]), render, jelly };
}

export function loadUserPresets(): { name: string; settings: Settings }[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const list = JSON.parse(raw) as { name: string; settings: Partial<Settings> }[];
    return list.filter((p) => typeof p?.name === "string").map((p) => ({ name: p.name, settings: normalize(p.settings) }));
  } catch {
    return [];
  }
}

export function saveUserPresets(list: { name: string; settings: Settings }[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
  } catch {
    // storage full or blocked: presets just won't persist
  }
}

export function encodeSettings(s: Settings) {
  const bytes = new TextEncoder().encode(JSON.stringify(s));
  let bin = "";
  bytes.forEach((b) => (bin += String.fromCharCode(b)));
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function decodeSettings(code: string): Settings | null {
  try {
    const bin = atob(code.replace(/-/g, "+").replace(/_/g, "/"));
    const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
    return normalize(JSON.parse(new TextDecoder().decode(bytes)));
  } catch {
    return null;
  }
}
