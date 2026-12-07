# splatboids

A 3D boids flock where **every boid is a single procedural gaussian splat**: one anisotropic 3D gaussian per boid, stretched along its velocity. It's built with Next.js, Three.js and [Spark](https://sparkjs.dev).

## Pipeline

```
WebGPU compute (or CPU fallback)        Spark (Three.js / WebGL2)
┌───────────────────────────────┐       ┌──────────────────────────────────┐
│ clear → count → scan → scatter│ map   │ PackedSplats: 1 gaussian / boid  │
│ → update (27-cell grid search)│ ────► │ center = position                │
│ boid = {pos+neighbors, vel}   │ async │ quat   = rotate +X onto velocity │
└───────────────────────────────┘       │ scale  = (len·(1+stretch·speed), │
                                        │           w, w)                  │
                                        │ → Spark sorts + splats them      │
                                        └──────────────────────────────────┘
```

- **Simulation** (`src/lib/sim/webgpu.ts`): five WGSL compute passes build a uniform spatial grid with a counting sort (atomics, then a single-workgroup prefix scan, then a scatter into cell-sorted order). Each boid then applies Reynolds separation, alignment and cohesion over its 27 neighboring cells. It also feels a soft wall, a wandering attractor and noise. The result is read back asynchronously with one step in flight, so the render loop never blocks.
- **Fallback** (`src/lib/sim/cpu.ts`): the same algorithm on typed arrays. It's used automatically when WebGPU isn't available and is capped at 15k boids.
- **Rendering** (`src/lib/engine.ts`): every new step is encoded straight into Spark's `PackedSplats` buffer with `setPackedSplat`. Spark handles the projection of each 3D covariance to a screen-space ellipse, the depth sort and the blending.

## Run

```bash
npm install
npm run dev     # http://localhost:3000
```

WebGPU needs a recent Chrome, Edge or Safari. Other browsers fall back to the CPU sim.

## Controls

- **Flock:** boid count, separation, alignment, cohesion, perception, personal space, speed, turn force, wander, attractor and max neighbors.
- **Gaussians:** size, stretch along velocity, thickness, opacity, and color by heading, speed or neighbor density.
- **Camera:** drag to orbit, scroll to zoom, right-drag to pan. Auto-rotate is optional.
