# splatboids

A 3D boids flock where **every boid is a single procedural gaussian splat**: one anisotropic 3D gaussian per boid, stretched along its velocity. Alongside the splats, the flock can push **refractive marching-cubes jello** around, or become a liquid itself. It's built with Next.js, Three.js and [Spark](https://sparkjs.dev).

![A flock of colored gaussian splats chasing the cursor around refractive jello blobs](docs/demo.gif)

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
- **Fallback** (`src/lib/sim/cpu.ts`): the same algorithm on typed arrays. It's used automatically when WebGPU isn't available and is capped at 15k boids. The neighbor search is a 1.4 kB WebAssembly SIMD module, about twice as fast per step as the plain JS it falls back to. Its source is machine code, one commented instruction group per line (`src/lib/sim/neighbours.hex`), checked with [zerolang](https://github.com/vercel-labs/zerolang) 0.20: `zero pack --file neighbours.hex --out neighbours.wasm`, `zero verify-wasm-leaf --wasm neighbours.wasm --target wasm32-browser`, then paste the base64 into `neighbours.ts`. A test fails if the two differ.
- **Rendering** (`src/lib/engine.ts`): every new step is encoded straight into Spark's `PackedSplats` buffer with `setPackedSplat`. Spark handles the projection of each 3D covariance to a screen-space ellipse, the depth sort and the blending.

## Jello layer

The jello runs beside the splats and has three modes: **Off**, **Jello blobs** and **Flock as liquid**.

- **Jello blobs** (`src/lib/jelly/jelly.ts`): each blob is a lattice of particles held together by shape matching (Müller et al. 2005), with a volume-preserving linear term for squash and stretch. They're integrated position-based, collide with each other and the box, and can fall under gravity. Every boid step is deposited into a coarse flow grid (count, velocity and color per cell). The jello is dragged toward the local flock velocity and slowly takes on the colors of the boids that hit it.
- **Flock as liquid**: the boids themselves are splatted into the density field, so dense parts of the flock merge into colored goo.
- **Surface** (`src/lib/jelly/marching.ts`): the particles or boids are added to a colored metaball field. Marching cubes then runs over only the region that was written. Normals come from the field gradient, and vertex colors come from the color accumulated with the same weights.
- **Renderer** (`src/lib/engine.ts` and `src/lib/jelly/materials.ts`), which uses several passes:
  1. The backdrop and splats are rendered into a half-float target. This is what the jello refracts.
  2. The jello's back faces write linear depth into a second target, which gives the thickness at each pixel.
  3. On screen, the jello's front faces bend the view ray with Snell's law (one IOR per color channel, for dispersion), follow it through the local thickness, and sample pass 1 where it exits. Beer–Lambert absorption, an inner glow, fresnel reflections of a procedural studio environment and highlights are added. The scene is then drawn again, depth-tested against the jello, so splats in front of it stay sharp and splats inside or behind it are only seen through it.

## Presets

- **Built-in presets:** Jello playground, Splats only, Liquid flock, Jello on the floor, Glass marbles, Goo, Murmuration and Swarm.
- **Randomize all** rolls every slider within a sensible range. The ⚄ button in each section rolls only that section. Boid count and jello resolution are left as they are.
- **Save** stores the current settings by name in `localStorage`. **Copy link** encodes them in the URL (`#s=…`), and opening that link restores them (values outside the sliders' ranges are clamped).

## Run

```bash
npm install
npm run dev     # http://localhost:3000
```

Needs Node 20.19 or newer. WebGPU needs a recent Chrome, Edge or Safari. Other browsers fall back to the CPU sim.

```bash
npm run build && npm start   # production build
npm test                     # simulation, jello, mesher and preset tests
npm run bench                # time the per-frame hot paths
npm run lint
```

## Controls

- **Hold Shift:** the flock chases your cursor.
- **Flock:** boid count, separation, alignment, cohesion, perception, personal space, speed, turn force, wander, attractor and max neighbors.
- **Gaussians:** show or hide the splats, size, stretch along velocity, thickness, opacity, and color by heading, speed or neighbor density.
- **Jello:** mode, blob count and size, stiffness, squish, flock push, gravity, damping, paint, surface resolution, blobbiness and threshold, IOR, refraction, dispersion, absorption, inner glow and gloss.
- **Camera:** drag to orbit, scroll to zoom, right-drag to pan. Auto-rotate is optional.
