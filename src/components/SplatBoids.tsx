"use client";

import { useEffect, useRef, useState } from "react";
import {
  type Backend,
  type ColorMode,
  CPU_MAX_BOIDS,
  type EngineStats,
  type RenderParams,
  SplatBoidsEngine,
} from "@/lib/engine";
import type { JellyMode, JellyParams } from "@/lib/jelly/jelly";
import {
  BUILTIN_PRESETS,
  decodeSettings,
  encodeSettings,
  FLOCK_SLIDERS,
  JELLY_OPTIC_SLIDERS,
  JELLY_PHYSICS_SLIDERS,
  JELLY_SURFACE_SLIDERS,
  loadUserPresets,
  randomize,
  type RandomizeGroup,
  type Settings,
  type SliderSpec,
  saveUserPresets,
  SPLAT_SLIDERS,
} from "@/lib/presets";
import type { BoidParams } from "@/lib/sim/types";
import styles from "./SplatBoids.module.css";

const hasWebGpu = () => typeof navigator !== "undefined" && "gpu" in navigator;

interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  digits?: number;
  onChange: (v: number) => void;
  onCommit?: (v: number) => void;
}

function Slider({ label, value, min, max, step, digits = 2, onChange, onCommit }: SliderProps) {
  return (
    <label className={styles.row}>
      <span className={styles.label}>{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        onPointerUp={(e) => onCommit?.(Number((e.target as HTMLInputElement).value))}
        onKeyUp={(e) => onCommit?.(Number((e.target as HTMLInputElement).value))}
      />
      <span className={styles.value}>{value.toFixed(digits)}</span>
    </label>
  );
}

function Sliders<T extends object, K extends string>({
  specs,
  values,
  onChange,
}: {
  specs: SliderSpec<K>[];
  values: T;
  onChange: (k: K, v: number) => void;
}) {
  return (
    <>
      {specs.map((s) => (
        <Slider
          key={s.key}
          label={s.label}
          value={(values as Record<string, number>)[s.key]}
          min={s.min}
          max={s.max}
          step={s.step}
          digits={s.digits}
          onChange={(v) => onChange(s.key, v)}
        />
      ))}
    </>
  );
}

function Section({
  title,
  onDice,
  defaultOpen = true,
  children,
}: {
  title: string;
  onDice?: () => void;
  defaultOpen?: boolean;
  children: React.ReactNode;
}) {
  return (
    <details className={styles.section} open={defaultOpen}>
      <summary>
        <h2>{title}</h2>
        {onDice && (
          <button
            className={styles.dice}
            title={`Randomize ${title.toLowerCase()}`}
            aria-label={`Randomize ${title.toLowerCase()}`}
            onClick={(e) => {
              e.preventDefault();
              onDice();
            }}
          >
            ⚄
          </button>
        )}
      </summary>
      {children}
    </details>
  );
}

const BUILTIN_PREFIX = "builtin:";
const USER_PREFIX = "user:";

/** Settings carried by the page's share link, if there is one. */
function linkSettings(): Settings | null {
  if (typeof location === "undefined" || !location.hash.startsWith("#s=")) return null;
  return decodeSettings(location.hash.slice(3));
}

export default function SplatBoids() {
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SplatBoidsEngine | null>(null);

  const [linked] = useState(linkSettings);
  const [initial] = useState(linked ?? BUILTIN_PRESETS[0].settings);
  const [params, setParams] = useState<BoidParams>(initial.params);
  const [render, setRender] = useState<RenderParams>(initial.render);
  const [jelly, setJelly] = useState<JellyParams>(initial.jelly);
  const [backend, setBackend] = useState<Backend>("auto");
  const [count, setCount] = useState(() => (hasWebGpu() ? 30000 : 8000));
  const [pendingCount, setPendingCount] = useState(count);
  const [stats, setStats] = useState<EngineStats>({ fps: 0, simMs: 0, backend: "…", count: 0, jellyMs: 0, triangles: 0 });
  const [open, setOpen] = useState(true);
  const [seed, setSeed] = useState(0);

  const [userPresets, setUserPresets] = useState(loadUserPresets);
  const [presetId, setPresetId] = useState(linked ? "" : `${BUILTIN_PREFIX}0`);
  const [presetName, setPresetName] = useState("");
  const [toast, setToast] = useState("");

  // Create the engine once.
  useEffect(() => {
    if (!hostRef.current) return;
    const engine = new SplatBoidsEngine(hostRef.current, { ...initial.params }, { ...initial.render });
    engine.jelly = { ...initial.jelly };
    engine.onStats = setStats;
    engineRef.current = engine;
    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, [initial]);

  // Rebuild the sim when count, backend or "reset" changes.
  useEffect(() => {
    engineRef.current?.rebuild(count, backend);
  }, [count, backend, seed]);

  // Live parameter updates: the engine reads these objects every frame.
  useEffect(() => {
    if (engineRef.current) engineRef.current.params = params;
  }, [params]);
  useEffect(() => {
    if (engineRef.current) {
      engineRef.current.render = render;
      engineRef.current.invalidate();
    }
  }, [render]);
  useEffect(() => {
    if (engineRef.current) {
      engineRef.current.jelly = jelly;
      engineRef.current.invalidate();
    }
  }, [jelly]);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(""), 1800);
    return () => clearTimeout(t);
  }, [toast]);

  // A share link pasted into this tab only changes the hash: the page doesn't reload.
  useEffect(() => {
    const onHash = () => {
      const s = linkSettings();
      if (!s) return;
      setParams(s.params);
      setRender(s.render);
      setJelly(s.jelly);
      setPresetId("");
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const maxCount = stats.backend === "cpu" ? CPU_MAX_BOIDS : 150000;

  const p = (k: keyof BoidParams, v: number) => setParams((s) => ({ ...s, [k]: v }));
  const r = <K extends keyof RenderParams>(k: K, v: RenderParams[K]) => setRender((s) => ({ ...s, [k]: v }));
  const j = <K extends keyof JellyParams>(k: K, v: JellyParams[K]) => setJelly((s) => ({ ...s, [k]: v }));

  const current = (): Settings => ({ params, render, jelly });
  const apply = (s: Settings) => {
    setParams({ ...s.params });
    setRender({ ...s.render });
    setJelly({ ...s.jelly });
  };
  const roll = (groups?: RandomizeGroup[]) => {
    apply(randomize(current(), groups));
    setPresetId("");
  };

  const selectPreset = (id: string) => {
    setPresetId(id);
    const list = id.startsWith(BUILTIN_PREFIX) ? BUILTIN_PRESETS : userPresets;
    const idx = Number(id.slice(id.indexOf(":") + 1));
    const preset = list[idx];
    if (!preset) return;
    apply(preset.settings);
    if (id.startsWith(USER_PREFIX)) setPresetName(preset.name);
    engineRef.current?.resetJelly();
  };

  const savePreset = () => {
    const name = presetName.trim() || `Preset ${userPresets.length + 1}`;
    const existing = userPresets.findIndex((x) => x.name === name);
    const next = [...userPresets];
    const entry = { name, settings: current() };
    if (existing >= 0) next[existing] = entry;
    else next.push(entry);
    setUserPresets(next);
    saveUserPresets(next);
    setPresetId(`${USER_PREFIX}${existing >= 0 ? existing : next.length - 1}`);
    setPresetName(name);
    setToast(existing >= 0 ? `Updated “${name}”` : `Saved “${name}”`);
  };

  const deletePreset = () => {
    if (!presetId.startsWith(USER_PREFIX)) return;
    const idx = Number(presetId.slice(USER_PREFIX.length));
    const name = userPresets[idx]?.name;
    const next = userPresets.filter((_, i) => i !== idx);
    setUserPresets(next);
    saveUserPresets(next);
    setPresetId("");
    setToast(`Deleted “${name}”`);
  };

  const shareLink = async () => {
    const url = `${location.origin}${location.pathname}#s=${encodeSettings(current())}`;
    history.replaceState(null, "", url);
    try {
      await navigator.clipboard.writeText(url);
      setToast("Link copied");
    } catch {
      setToast("Link is in the address bar");
    }
  };

  const jellyOn = jelly.mode !== "off";

  return (
    <main className={styles.root}>
      <div ref={hostRef} className={styles.canvas} />

      <header className={styles.title}>
        <h1>splatboids</h1>
        <p>every boid is one anisotropic 3D gaussian{jellyOn ? ", pushing refractive jello around" : ""}</p>
      </header>

      <div className={styles.hud}>
        <span>{stats.fps.toFixed(0)} fps</span>
        <span>{stats.count.toLocaleString()} splats</span>
        <span className={stats.backend === "webgpu" ? styles.gpu : styles.cpu}>
          {stats.backend === "webgpu" ? "WebGPU compute" : stats.backend === "cpu" ? "CPU sim" : "starting…"}
        </span>
        <span>{stats.simMs.toFixed(1)} ms/frame sim+encode</span>
        {jellyOn && (
          <span>
            jello {stats.jellyMs.toFixed(1)} ms · {Math.round(stats.triangles).toLocaleString()} tris
          </span>
        )}
      </div>

      {toast && <div className={styles.toast}>{toast}</div>}

      <aside className={`${styles.panel} ${open ? "" : styles.collapsed}`}>
        <button className={styles.toggle} onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          {open ? "Hide controls" : "Controls"}
        </button>

        {open && (
          <div className={styles.body}>
            <Section title="Presets">
              <label className={styles.row}>
                <span className={styles.label}>Preset</span>
                <select value={presetId} onChange={(e) => selectPreset(e.target.value)}>
                  <option value="" disabled>
                    (custom)
                  </option>
                  <optgroup label="Built-in">
                    {BUILTIN_PRESETS.map((x, i) => (
                      <option key={x.name} value={`${BUILTIN_PREFIX}${i}`}>
                        {x.name}
                      </option>
                    ))}
                  </optgroup>
                  {userPresets.length > 0 && (
                    <optgroup label="Saved">
                      {userPresets.map((x, i) => (
                        <option key={`${x.name}-${i}`} value={`${USER_PREFIX}${i}`}>
                          {x.name}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </label>
              <div className={styles.saveRow}>
                <input
                  type="text"
                  placeholder="Preset name"
                  value={presetName}
                  maxLength={40}
                  onChange={(e) => setPresetName(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && savePreset()}
                />
                <button onClick={savePreset}>Save</button>
              </div>
              <div className={styles.buttons}>
                <button className={styles.primary} onClick={() => roll()}>
                  ⚄ Randomize all
                </button>
                <button onClick={shareLink}>Copy link</button>
                <button onClick={deletePreset} disabled={!presetId.startsWith(USER_PREFIX)}>
                  Delete
                </button>
              </div>
            </Section>

            <Section title="Flock" onDice={() => roll(["flock"])}>
              <Slider
                label="Boids"
                value={Math.min(pendingCount, maxCount)}
                min={500}
                max={maxCount}
                step={500}
                digits={0}
                onChange={setPendingCount}
                onCommit={setCount}
              />
              <label className={styles.row}>
                <span className={styles.label}>Simulation</span>
                <select value={backend} onChange={(e) => setBackend(e.target.value as Backend)}>
                  <option value="auto">Auto (WebGPU → CPU)</option>
                  <option value="webgpu" disabled={!hasWebGpu()}>
                    WebGPU compute
                  </option>
                  <option value="cpu">CPU</option>
                </select>
              </label>
              <Sliders specs={FLOCK_SLIDERS} values={params} onChange={p} />
            </Section>

            <Section title="Gaussians" onDice={() => roll(["splats"])}>
              <label className={styles.check}>
                <input type="checkbox" checked={render.showSplats} onChange={(e) => r("showSplats", e.target.checked)} />
                Show splats
              </label>
              <Sliders specs={SPLAT_SLIDERS} values={render} onChange={(k, v) => r(k, v)} />
              <label className={styles.row}>
                <span className={styles.label}>Color by</span>
                <select value={render.colorMode} onChange={(e) => r("colorMode", e.target.value as ColorMode)}>
                  <option value="heading">Heading</option>
                  <option value="speed">Speed</option>
                  <option value="density">Neighbor density</option>
                </select>
              </label>
            </Section>

            <Section title="Jello" onDice={() => roll(["jelly"])}>
              <label className={styles.row}>
                <span className={styles.label}>Mode</span>
                <select value={jelly.mode} onChange={(e) => j("mode", e.target.value as JellyMode)}>
                  <option value="off">Off</option>
                  <option value="blobs">Jello blobs</option>
                  <option value="flock">Flock as liquid</option>
                </select>
              </label>
              {jelly.mode === "blobs" && (
                <>
                  <Sliders specs={JELLY_PHYSICS_SLIDERS} values={jelly} onChange={(k, v) => j(k, v)} />
                  <div className={styles.buttons}>
                    <button onClick={() => engineRef.current?.resetJelly()}>Reset jello</button>
                  </div>
                </>
              )}
              {jellyOn && (
                <>
                  <h3 className={styles.sub}>Surface</h3>
                  <Sliders specs={JELLY_SURFACE_SLIDERS} values={jelly} onChange={(k, v) => j(k, v)} />
                  <h3 className={styles.sub}>Optics</h3>
                  <Sliders specs={JELLY_OPTIC_SLIDERS} values={jelly} onChange={(k, v) => j(k, v)} />
                </>
              )}
            </Section>

            <Section title="View" defaultOpen={false}>
              <label className={styles.check}>
                <input type="checkbox" checked={render.autoRotate} onChange={(e) => r("autoRotate", e.target.checked)} />
                Auto-rotate camera
              </label>
              <label className={styles.check}>
                <input type="checkbox" checked={render.showBox} onChange={(e) => r("showBox", e.target.checked)} />
                Show box and floor
              </label>
              <label className={styles.check}>
                <input
                  type="checkbox"
                  checked={render.showAttractor}
                  onChange={(e) => r("showAttractor", e.target.checked)}
                />
                Show attractor
              </label>
            </Section>

            <div className={styles.buttons}>
              <button onClick={() => setSeed((s) => s + 1)}>Re-seed flock</button>
              <button onClick={() => selectPreset(`${BUILTIN_PREFIX}0`)}>Defaults</button>
              <button onClick={() => engineRef.current?.resetCamera()}>Reset camera</button>
            </div>
          </div>
        )}
      </aside>
    </main>
  );
}
