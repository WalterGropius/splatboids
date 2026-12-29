/**
 * The CPU flock's neighbor search, twice over the same memory: hand-written WebAssembly SIMD, four boids at a time,
 * and plain JS for browsers without it. The source of the bytes is neighbours.hex, checked with `zero`
 * (zerolang.ai); see the README. A test keeps the two files and the two searches in step.
 */
export const NEIGHBOURS_WASM =
  "AGFzbQEAAAABCwFgBn9/f39/fwF/AwIBAAUEAQEUFAcRAgZtZW1vcnkCAARzY2FuAAAKmgoBlwoCGH8aeyAAQf//AUsEQEF/DwsgBUEwSwRAQX8PCyAAQQJ0/QkCgIAcIR4gAEECdP0JAoCgJCEfIABBAnT9CQKAwCwhIEEA/QkCACEhQQD9CQIEISIgAP0RISP9DAAAAAABAAAAAgAAAAMAAAAhN0EAKAIIIR0gBEEBcSEGIARBAnFBAWshCSAEQQRxQQF2QQFrIQogASABQQBLayEPIAEgAUEBaiAFSWohEAJAA0AgAyAIaiIOIAVJBEBBACEMQQAhBwNAIAIgB2oiDSAFSQRAIA4gBWwgDWogBWwhESARIA9qQQJ0IhJBgIAbSwRAQX8PCyASKAKAASESIBEgEGpBAWpBAnQiE0GAgBtLBEBBfw8LIBMoAoABIRMgE0GAgAJLBEBBfw8LIBMgEmsiFEGAgAJLBEBBfw8LIBQEQEEAIRUDQEEEIBQgFWsiFiAWQQRLGyEWIBIgFWogEyAVayAWayAGGyEXIBdBAnQiHEH8/wdLBEBBfw8LIBz9AAKAgBwhLSAc/QACgKAkIS4gHP0AAoDALCEvIC0gHv3lASEwIC4gH/3lASExIC8gIP3lASEyIDAgMP3mASAxIDH95gH95AEgMiAy/eYB/eQBITMgMyAh/UMgF/0RIDf9rgEgI/03/U8gNyAW/RH9Of1OITQgNP2kASIYBEAgGGkhGSAaIBlqIB1KBEBBACERA0AgGiAZaiAdSgRAIBhBgICAgHggGGd2cyAYIBhBAWtxIAYbIRggGUEBayEZCyARQQFqIhFBBEkNAAsgNCAY/RH9DAEAAAACAAAABAAAAAgAAAAiNv1OIDb9N/1OITQLICQgNCAc/QACgOA0/U795AEhJCAlIDQgHP0AAoCAPf1O/eQBISUgJiA0IBz9AAKAoEX9Tv3kASEmICcgNCAt/U795AEhJyAoIDQgLv1O/eQBISggKSA0IC/9Tv3kASEpIBogGWohGiA0IDMgIv1D/U4gM0N3zCsy/RP9RP1OIjX9pAEiGARAIBsgGGlqIRsgNUMAAIA//RMgM/3nAf1OITYgKiAwIDb95gH95QEhKiArIDEgNv3mAf3lASErICwgMiA2/eYB/eUBISwLIBogHU4NBwsgFUEEaiIVIBRJDQALCwsgCUEAIAdrIAdFGyEHIAxBAWoiDEEDSQ0ACwsgCkEAIAhrIAhFGyEIIAtBAWoiC0EDSQ0ACwsgJCAl/Q0AAQIDBAUGBxAREhMUFRYXICQgJf0NCAkKCwwNDg8YGRobHB0eH/3kASEtICYgJiAm/Q0ICQoLDA0ODwABAgMEBQYH/eQBIS5BACAtIC79DQABAgMICQoLEBESExAREhMgLSAu/Q0EBQYHDA0ODxQVFhcUFRYX/eQB/QsEECAnICj9DQABAgMEBQYHEBESExQVFhcgJyAo/Q0ICQoLDA0ODxgZGhscHR4f/eQBIS0gKSApICn9DQgJCgsMDQ4PAAECAwQFBgf95AEhLkEAIC0gLv0NAAECAwgJCgsQERITEBESEyAtIC79DQQFBgcMDQ4PFBUWFxQVFhf95AH9CwQgICogK/0NAAECAwQFBgcQERITFBUWFyAqICv9DQgJCgsMDQ4PGBkaGxwdHh/95AEhLSAsICwgLP0NCAkKCwwNDg8AAQIDBAUGB/3kASEuQQAgLSAu/Q0AAQIDCAkKCxAREhMQERITIC0gLv0NBAUGBwwNDg8UFRYXFBUWF/3kAf0LBDBBACAbNgJAIBoL";

/** Most boids the WebAssembly memory holds. */
export const WASM_MAX_BOIDS = 32768;
/** Floats from one coordinate's array to the next in the WebAssembly memory. */
const STRIDE = 33792;
const CELLS = 48 ** 3 + 1; // gridFor() never makes more than 48 cells a side
const CELLS_AT = 128, BOIDS_AT = 458752; // bytes

/**
 * Count the neighbors of the boid in slot `self`, which sits in cell (cx, cy, cz). The search starts in its own cell
 * and mirrors by the bits of `flip`, stopping after `cap` neighbors. The sums are left in `out`.
 */
export type Scan = (self: number, cx: number, cy: number, cz: number, flip: number, dim: number) => number;

export interface NeighbourSearch {
  readonly wasm: boolean;
  /** [0] perception², [1] separation radius². */
  readonly limits: Float32Array;
  /** [0] most neighbors counted. */
  readonly cap: Int32Array;
  /** Per axis: velocities summed at 0..2, positions at 4..6, the push away from close boids at 8..10. */
  readonly out: Float32Array;
  /** [0] how many of the neighbors were inside the separation radius. */
  readonly crowd: Int32Array;
  /** First slot of each cell, and one entry past the last. */
  readonly cellStart: Uint32Array;
  /** x, y, z, vx, vy, vz in cell order. */
  readonly boids: readonly Float32Array[];
  readonly scan: Scan;
}

let compiled: WebAssembly.Module | null | undefined;
function compile(): WebAssembly.Module | null {
  try {
    return new WebAssembly.Module(Uint8Array.from(atob(NEIGHBOURS_WASM), (c) => c.charCodeAt(0)));
  } catch {
    return null; // no WebAssembly, or no SIMD in it
  }
}

export function createNeighbourSearch(count: number, allowWasm = true): NeighbourSearch {
  const mod = allowWasm && count <= WASM_MAX_BOIDS ? (compiled ??= compile()) : null;
  const wasm = mod && (new WebAssembly.Instance(mod).exports as { memory: WebAssembly.Memory; scan: Scan });
  const stride = wasm ? STRIDE : count;
  const buf = wasm ? wasm.memory.buffer : new ArrayBuffer(BOIDS_AT + 6 * 4 * stride);
  const s = {
    limits: new Float32Array(buf, 0, 2),
    cap: new Int32Array(buf, 8, 1),
    out: new Float32Array(buf, 16, 12),
    crowd: new Int32Array(buf, 64, 1),
    cellStart: new Uint32Array(buf, CELLS_AT, CELLS),
    boids: Array.from({ length: 6 }, (_, k) => new Float32Array(buf, BOIDS_AT + k * 4 * stride, count)),
  };
  return { ...s, wasm: !!wasm, scan: wasm ? wasm.scan : scanJs(s) };
}

function scanJs({ limits, cap, out, crowd, cellStart, boids }: Omit<NeighbourSearch, "wasm" | "scan">): Scan {
  const [X, Y, Z, VX, VY, VZ] = boids;
  return (self, cx, cy, cz, flip, dim) => {
    const perc2 = limits[0], sep2 = limits[1], maxN = cap[0];
    const px = X[self], py = Y[self], pz = Z[self];
    let alx = 0, aly = 0, alz = 0, chx = 0, chy = 0, chz = 0, sx = 0, sy = 0, sz = 0;
    let cnt = 0, nSep = 0;
    const mx = flip & 1 ? 1 : -1, my = flip & 2 ? 1 : -1, mz = flip & 4 ? 1 : -1;
    const x0 = cx > 0 ? cx - 1 : 0, x1 = cx < dim - 1 ? cx + 1 : cx;

    outer: for (let a = 0; a < 3; a++) {
      const qz = cz + (a === 0 ? 0 : a === 1 ? mz : -mz);
      if (qz < 0 || qz >= dim) continue;
      for (let b = 0; b < 3; b++) {
        const qy = cy + (b === 0 ? 0 : b === 1 ? my : -my);
        if (qy < 0 || qy >= dim) continue;
        // Cells along x are neighbors in memory too: scan all three as one run.
        const row = (qz * dim + qy) * dim;
        const s = cellStart[row + x0], e = cellStart[row + x1 + 1];
        for (let k = mx > 0 ? s : e - 1; k >= s && k < e; k += mx) {
          const ddx = X[k] - px, ddy = Y[k] - py, ddz = Z[k] - pz;
          const d2 = ddx * ddx + ddy * ddy + ddz * ddz;
          if (d2 >= perc2 || k === self) continue;
          alx += VX[k]; aly += VY[k]; alz += VZ[k];
          chx += X[k]; chy += Y[k]; chz += Z[k];
          cnt++;
          if (d2 < sep2 && d2 > 1e-8) {
            sx -= ddx / d2; sy -= ddy / d2; sz -= ddz / d2;
            nSep++;
          }
          if (cnt >= maxN) break outer;
        }
      }
    }
    out[0] = alx; out[1] = aly; out[2] = alz;
    out[4] = chx; out[5] = chy; out[6] = chz;
    out[8] = sx; out[9] = sy; out[10] = sz;
    crowd[0] = nSep;
    return cnt;
  };
}
