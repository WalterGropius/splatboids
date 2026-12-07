"use client";

import { useEffect, useRef, useState } from "react";
import {
  type Backend,
  type ColorMode,
  CPU_MAX_BOIDS,
  DEFAULT_RENDER,
  type EngineStats,
  type RenderParams,
  SplatBoidsEngine,
} from "@/lib/engine";
import { type BoidParams, DEFAULT_PARAMS } from "@/lib/sim/types";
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

export default function SplatBoids() {
  const hostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<SplatBoidsEngine | null>(null);

  const [params, setParams] = useState<BoidParams>(DEFAULT_PARAMS);
  const [render, setRender] = useState<RenderParams>(DEFAULT_RENDER);
  const [backend, setBackend] = useState<Backend>("auto");
  const [count, setCount] = useState(() => (hasWebGpu() ? 30000 : 8000));
  const [pendingCount, setPendingCount] = useState(count);
  const [stats, setStats] = useState<EngineStats>({ fps: 0, simMs: 0, backend: "…", count: 0 });
  const [open, setOpen] = useState(true);
  const [seed, setSeed] = useState(0);

  // Create the engine once.
  useEffect(() => {
    if (!hostRef.current) return;
    const engine = new SplatBoidsEngine(hostRef.current, { ...DEFAULT_PARAMS }, { ...DEFAULT_RENDER });
    engine.onStats = setStats;
    engineRef.current = engine;
    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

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

  const maxCount = stats.backend === "cpu" ? CPU_MAX_BOIDS : 150000;

  const p = <K extends keyof BoidParams>(k: K) => (v: number) => setParams((s) => ({ ...s, [k]: v }));
  const r = <K extends keyof RenderParams>(k: K) => (v: RenderParams[K]) => setRender((s) => ({ ...s, [k]: v }));

  return (
    <main className={styles.root}>
      <div ref={hostRef} className={styles.canvas} />

      <header className={styles.title}>
        <h1>splatboids</h1>
        <p>every boid is one anisotropic 3D gaussian</p>
      </header>

      <div className={styles.hud}>
        <span>{stats.fps.toFixed(0)} fps</span>
        <span>{stats.count.toLocaleString()} splats</span>
        <span className={stats.backend === "webgpu" ? styles.gpu : styles.cpu}>
          {stats.backend === "webgpu" ? "WebGPU compute" : stats.backend === "cpu" ? "CPU sim" : "starting…"}
        </span>
        <span>{stats.simMs.toFixed(1)} ms/frame sim+encode</span>
      </div>

      <aside className={`${styles.panel} ${open ? "" : styles.collapsed}`}>
        <button className={styles.toggle} onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          {open ? "Hide controls" : "Controls"}
        </button>

        {open && (
          <div className={styles.body}>
            <section>
              <h2>Flock</h2>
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
              <Slider label="Separation" value={params.separation} min={0} max={4} step={0.05} onChange={p("separation")} />
              <Slider label="Alignment" value={params.alignment} min={0} max={4} step={0.05} onChange={p("alignment")} />
              <Slider label="Cohesion" value={params.cohesion} min={0} max={4} step={0.05} onChange={p("cohesion")} />
              <Slider label="Perception" value={params.perception} min={0.3} max={2.5} step={0.05} onChange={p("perception")} />
              <Slider
                label="Personal space"
                value={params.separationRadius}
                min={0.05}
                max={1}
                step={0.01}
                onChange={p("separationRadius")}
              />
              <Slider label="Max speed" value={params.maxSpeed} min={1} max={10} step={0.1} onChange={p("maxSpeed")} />
              <Slider label="Min speed" value={params.minSpeed} min={0} max={5} step={0.1} onChange={p("minSpeed")} />
              <Slider label="Turn force" value={params.maxForce} min={1} max={20} step={0.5} onChange={p("maxForce")} />
              <Slider label="Wander" value={params.noise} min={0} max={6} step={0.1} onChange={p("noise")} />
              <Slider label="Attractor" value={params.attractor} min={0} max={2} step={0.05} onChange={p("attractor")} />
              <Slider
                label="Max neighbors"
                value={params.maxNeighbors}
                min={4}
                max={128}
                step={1}
                digits={0}
                onChange={p("maxNeighbors")}
              />
            </section>

            <section>
              <h2>Gaussians</h2>
              <Slider label="Size" value={render.splatScale} min={0.01} max={0.2} step={0.005} digits={3} onChange={r("splatScale")} />
              <Slider label="Stretch" value={render.stretch} min={0} max={6} step={0.1} onChange={r("stretch")} />
              <Slider label="Thickness" value={render.thickness} min={0.1} max={1.5} step={0.05} onChange={r("thickness")} />
              <Slider label="Opacity" value={render.opacity} min={0.05} max={1} step={0.01} onChange={r("opacity")} />
              <label className={styles.row}>
                <span className={styles.label}>Color by</span>
                <select value={render.colorMode} onChange={(e) => r("colorMode")(e.target.value as ColorMode)}>
                  <option value="heading">Heading</option>
                  <option value="speed">Speed</option>
                  <option value="density">Neighbor density</option>
                </select>
              </label>
              <label className={styles.check}>
                <input type="checkbox" checked={render.autoRotate} onChange={(e) => r("autoRotate")(e.target.checked)} />
                Auto-rotate camera
              </label>
              <label className={styles.check}>
                <input
                  type="checkbox"
                  checked={render.showAttractor}
                  onChange={(e) => r("showAttractor")(e.target.checked)}
                />
                Show attractor
              </label>
            </section>

            <div className={styles.buttons}>
              <button onClick={() => setSeed((s) => s + 1)}>Re-seed flock</button>
              <button
                onClick={() => {
                  setParams(DEFAULT_PARAMS);
                  setRender(DEFAULT_RENDER);
                }}
              >
                Defaults
              </button>
              <button onClick={() => engineRef.current?.resetCamera()}>Reset camera</button>
            </div>
          </div>
        )}
      </aside>
    </main>
  );
}
