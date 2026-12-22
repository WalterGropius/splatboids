import { type BoidParams, type BoidSim, FLOATS_PER_BOID, gridFor, seedBoids } from "./types";

const WG = 128;
const PARAMS_BYTES = 96;
const MAX_GRID_DIM = 48;

const WGSL = /* wgsl */ `
struct Boid { pos: vec4f, vel: vec4f }   // pos.w = neighbor count, vel.w unused

struct Params {
  count: u32, gridDim: u32, numCells: u32, maxNeighbors: u32,
  origin: f32, cellSize: f32, dt: f32, time: f32,
  perception: f32, sepRadius: f32, wSep: f32, wAli: f32,
  wCoh: f32, wBound: f32, minSpeed: f32, maxSpeed: f32,
  maxForce: f32, noise: f32, attractor: f32, bound: f32,
  attractorPos: vec4f,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> boids: array<Boid>;
@group(0) @binding(2) var<storage, read_write> sorted: array<Boid>;
@group(0) @binding(3) var<storage, read_write> cellCount: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> cellStart: array<u32>;
@group(0) @binding(5) var<storage, read_write> boidCell: array<u32>;
@group(0) @binding(6) var<storage, read_write> boidOffset: array<u32>;

fn cellCoord(p: vec3f) -> vec3i {
  let c = vec3i(floor((p - vec3f(P.origin)) / P.cellSize));
  return clamp(c, vec3i(0), vec3i(i32(P.gridDim) - 1));
}
fn cellIndex(c: vec3i) -> u32 {
  let g = P.gridDim;
  return (u32(c.z) * g + u32(c.y)) * g + u32(c.x);
}

// ---- pass 1: clear cell counts
@compute @workgroup_size(${WG})
fn clearCells(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < P.numCells) { atomicStore(&cellCount[id.x], 0u); }
}

// ---- pass 2: bin boids into cells, remember the slot inside the cell
@compute @workgroup_size(${WG})
fn countCells(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= P.count) { return; }
  let c = cellIndex(cellCoord(boids[i].pos.xyz));
  boidCell[i] = c;
  boidOffset[i] = atomicAdd(&cellCount[c], 1u);
}

// ---- pass 3: exclusive prefix sum over cells (one 256-wide workgroup)
var<workgroup> partial: array<u32, 256>;
@compute @workgroup_size(256)
fn scanCells(@builtin(local_invocation_index) t: u32) {
  let n = P.numCells;
  let chunk = (n + 255u) / 256u;
  let s = t * chunk;
  let e = min(s + chunk, n);
  var sum = 0u;
  for (var i = s; i < e; i++) { sum += atomicLoad(&cellCount[i]); }
  partial[t] = sum;
  workgroupBarrier();
  for (var off = 1u; off < 256u; off = off * 2u) {
    var v = 0u;
    if (t >= off) { v = partial[t - off]; }
    workgroupBarrier();
    partial[t] += v;
    workgroupBarrier();
  }
  var run = partial[t] - sum;
  for (var i = s; i < e; i++) {
    cellStart[i] = run;
    run += atomicLoad(&cellCount[i]);
  }
}

// ---- pass 4: scatter into cell-sorted order (coherent neighbor reads)
@compute @workgroup_size(${WG})
fn scatter(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= P.count) { return; }
  sorted[cellStart[boidCell[i]] + boidOffset[i]] = boids[i];
}

fn hash3(n: u32) -> vec3f {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  let y = x * 1664525u + 1013904223u;
  let z = y * 1664525u + 1013904223u;
  return vec3f(f32(x), f32(y), f32(z)) / 4294967295.0;
}

fn steer(x: vec3f, v: vec3f) -> vec3f {
  let l = length(x);
  if (l < 1e-6) { return vec3f(0.0); }
  let t = x / l * P.maxSpeed - v;
  let tl = length(t);
  if (tl > P.maxForce) { return t * (P.maxForce / tl); }
  return t;
}

// ---- pass 5: flocking rules over the 27-cell neighborhood, written back to boids[]
@compute @workgroup_size(${WG})
fn update(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= P.count) { return; }
  let b = sorted[j];
  let p = b.pos.xyz;
  var v = b.vel.xyz;

  let perc2 = P.perception * P.perception;
  let sep2 = P.sepRadius * P.sepRadius;
  var ali = vec3f(0.0);
  var coh = vec3f(0.0);
  var sep = vec3f(0.0);
  var n = 0u;
  var nSep = 0u;
  var done = false;

  // maxNeighbors cuts the search short in a crowd, so where it starts matters: begin at
  // home and mirror the order per boid and step, or the whole flock leans to one corner.
  let seed = j * 9781u + bitcast<u32>(P.time) * 6271u;
  let flip = select(vec3i(-1), vec3i(1), hash3(seed ^ 0x9e3779b9u) > vec3f(0.5));

  let cc = cellCoord(p);
  let g = i32(P.gridDim);
  for (var iz = 0; iz < 3 && !done; iz++) {
    for (var iy = 0; iy < 3 && !done; iy++) {
      for (var ix = 0; ix < 3 && !done; ix++) {
        // 0, 1, 2 -> 0, +1, -1
        let q = cc + (vec3i(ix, iy, iz) - 3 * (vec3i(ix, iy, iz) / 2)) * flip;
        if (any(q < vec3i(0)) || any(q >= vec3i(g))) { continue; }
        let c = cellIndex(q);
        let s = cellStart[c];
        let e = s + atomicLoad(&cellCount[c]);
        for (var k = s; k < e; k++) {
          if (k == j) { continue; }
          let o = sorted[k];
          let d = o.pos.xyz - p;
          let d2 = dot(d, d);
          if (d2 >= perc2) { continue; }
          ali += o.vel.xyz;
          coh += o.pos.xyz;
          n++;
          if (d2 < sep2 && d2 > 1e-8) { sep -= d / d2; nSep++; }
          if (n >= P.maxNeighbors) { done = true; break; }
        }
      }
    }
  }

  var acc = vec3f(0.0);
  if (n > 0u) {
    acc += steer(ali, v) * P.wAli;
    acc += steer(coh / f32(n) - p, v) * P.wCoh;
  }
  if (nSep > 0u) { acc += steer(sep, v) * P.wSep; }
  if (P.attractor > 0.0) { acc += steer(P.attractorPos.xyz - p, v) * P.attractor; }

  let edge = max(abs(p) - vec3f(P.bound * 0.8), vec3f(0.0));
  acc -= sign(p) * edge * P.wBound * P.maxSpeed;

  acc += (hash3(seed) - vec3f(0.5)) * 2.0 * P.noise;

  v += acc * P.dt;
  let sp = max(length(v), 1e-6);
  v *= clamp(sp, P.minSpeed, P.maxSpeed) / sp;
  let lim = vec3f(P.bound * 1.1);
  let np = clamp(p + v * P.dt, -lim, lim);

  boids[j] = Boid(vec4f(np, f32(n)), vec4f(v, 0.0));
}
`;

/**
 * WebGPU compute boids. Each tick submits 5 compute passes and copies the result
 * into a staging buffer; the readback resolves asynchronously and lands in `data`.
 * Only one step is in flight at a time, so the GPU never queues up behind rendering.
 */
export class WebGpuBoidSim implements BoidSim {
  readonly kind = "webgpu" as const;
  readonly count: number;
  data: Float32Array<ArrayBuffer>;
  version = 0;

  private device: GPUDevice;
  private pipelines!: Record<"clearCells" | "countCells" | "scanCells" | "scatter" | "update", GPUComputePipeline>;
  private layout!: GPUBindGroupLayout;
  private bindGroup: GPUBindGroup | null = null;
  private params: GPUBuffer;
  private boids: GPUBuffer;
  private sorted: GPUBuffer;
  private boidCell: GPUBuffer;
  private boidOffset: GPUBuffer;
  private cellCount: GPUBuffer | null = null;
  private cellStart: GPUBuffer | null = null;
  private numCells = 0;
  private staging: GPUBuffer;
  private inFlight = false;
  private disposed = false;
  private pendingDt = 0;
  private paramBytes = new ArrayBuffer(PARAMS_BYTES);
  lost = false;

  static async create(count: number, bound: number): Promise<WebGpuBoidSim | null> {
    if (typeof navigator === "undefined" || !navigator.gpu) return null;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return null;
      const device = await adapter.requestDevice();
      const sim = new WebGpuBoidSim(device, count, bound);
      await sim.compile();
      return sim;
    } catch (err) {
      console.warn("[splatboids] WebGPU unavailable, falling back to CPU:", err);
      return null;
    }
  }

  private constructor(device: GPUDevice, count: number, bound: number) {
    this.device = device;
    this.count = count;
    device.lost.then((info) => {
      this.lost = true;
      if (!this.disposed) console.warn("[splatboids] WebGPU device lost:", info.message);
    });
    const bytes = count * FLOATS_PER_BOID * 4;
    const S = GPUBufferUsage.STORAGE;
    this.data = seedBoids(count, bound);
    this.params = device.createBuffer({ size: PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.boids = device.createBuffer({ size: bytes, usage: S | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.sorted = device.createBuffer({ size: bytes, usage: S });
    this.boidCell = device.createBuffer({ size: count * 4, usage: S });
    this.boidOffset = device.createBuffer({ size: count * 4, usage: S });
    this.staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.boids, 0, this.data);
  }

  private async compile() {
    const d = this.device;
    const shader = d.createShaderModule({ code: WGSL });
    const info = await shader.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error(errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));

    const storage = (binding: number): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: "storage" },
    });
    this.layout = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        storage(1), storage(2), storage(3), storage(4), storage(5), storage(6),
      ],
    });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const make = (entryPoint: string) => d.createComputePipelineAsync({ layout, compute: { module: shader, entryPoint } });
    const [clearCells, countCells, scanCells, scatter, update] = await Promise.all(
      ["clearCells", "countCells", "scanCells", "scatter", "update"].map(make),
    );
    this.pipelines = { clearCells, countCells, scanCells, scatter, update };
  }

  private ensureGrid(numCells: number) {
    if (numCells === this.numCells && this.bindGroup) return;
    this.cellCount?.destroy();
    this.cellStart?.destroy();
    this.numCells = numCells;
    this.cellCount = this.device.createBuffer({ size: numCells * 4, usage: GPUBufferUsage.STORAGE });
    this.cellStart = this.device.createBuffer({ size: numCells * 4, usage: GPUBufferUsage.STORAGE });
    const buf = (binding: number, buffer: GPUBuffer) => ({ binding, resource: { buffer } });
    this.bindGroup = this.device.createBindGroup({
      layout: this.layout,
      entries: [
        buf(0, this.params), buf(1, this.boids), buf(2, this.sorted), buf(3, this.cellCount),
        buf(4, this.cellStart), buf(5, this.boidCell), buf(6, this.boidOffset),
      ],
    });
  }

  tick(dt: number, time: number, P: BoidParams, att: [number, number, number]) {
    if (this.disposed || this.lost) return;
    // Accumulate frame time while a step is in flight, then catch up in one (clamped) step.
    this.pendingDt += dt;
    if (this.inFlight) return;
    const stepDt = Math.min(this.pendingDt, 1 / 30);
    this.pendingDt = 0;

    const grid = gridFor(P, MAX_GRID_DIM);
    this.ensureGrid(grid.numCells);

    const u = new Uint32Array(this.paramBytes);
    const f = new Float32Array(this.paramBytes);
    u[0] = this.count; u[1] = grid.dim; u[2] = grid.numCells; u[3] = Math.max(1, Math.round(P.maxNeighbors));
    f[4] = grid.origin; f[5] = grid.cellSize; f[6] = stepDt; f[7] = time;
    f[8] = P.perception; f[9] = P.separationRadius; f[10] = P.separation; f[11] = P.alignment;
    f[12] = P.cohesion; f[13] = P.boundForce; f[14] = P.minSpeed; f[15] = P.maxSpeed;
    f[16] = P.maxForce; f[17] = P.noise; f[18] = P.attractor; f[19] = P.bound;
    f[20] = att[0]; f[21] = att[1]; f[22] = att[2]; f[23] = 0;
    this.device.queue.writeBuffer(this.params, 0, this.paramBytes);

    const enc = this.device.createCommandEncoder();
    const groups = (n: number) => Math.ceil(n / WG);
    const run = (name: keyof typeof this.pipelines, x: number) => {
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines[name]);
      pass.setBindGroup(0, this.bindGroup!);
      pass.dispatchWorkgroups(x);
      pass.end();
    };
    run("clearCells", groups(grid.numCells));
    run("countCells", groups(this.count));
    run("scanCells", 1);
    run("scatter", groups(this.count));
    run("update", groups(this.count));
    enc.copyBufferToBuffer(this.boids, 0, this.staging, 0, this.staging.size);
    this.device.queue.submit([enc.finish()]);

    this.inFlight = true;
    this.staging
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.disposed) return;
        this.data.set(new Float32Array(this.staging.getMappedRange()));
        this.staging.unmap();
        this.version++;
      })
      .catch((err) => {
        if (!this.disposed) console.warn("[splatboids] readback failed:", err);
      })
      .finally(() => {
        this.inFlight = false;
      });
  }

  dispose() {
    this.disposed = true;
    this.device.destroy();
  }
}
