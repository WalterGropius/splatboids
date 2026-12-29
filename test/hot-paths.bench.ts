import { bench, describe } from "vitest";
import { JellySim } from "@/lib/jelly/jelly";
import { FieldGrid } from "@/lib/jelly/marching";
import { BUILTIN_PRESETS } from "@/lib/presets";
import { CpuBoidSim } from "@/lib/sim/cpu";
import { DEFAULT_PARAMS } from "@/lib/sim/types";
import { seedRandom } from "./util";

// What the main thread does every frame. A 60 fps frame is 16.7 ms.
describe("per frame", () => {
  seedRandom(1);
  const sim = new CpuBoidSim(15000, DEFAULT_PARAMS.bound);
  const start = sim.data.slice();
  bench("CPU sim, 15k boids", () => {
    sim.data.set(start); // always the same flock, so runs compare
    sim.tick(1 / 60, 0, DEFAULT_PARAMS, [0, 0, 0]);
  });
  const plain = new CpuBoidSim(15000, DEFAULT_PARAMS.bound, false);
  bench("CPU sim, 15k boids, no WebAssembly", () => {
    plain.data.set(start);
    plain.tick(1 / 60, 0, DEFAULT_PARAMS, [0, 0, 0]);
  });

  const J = BUILTIN_PRESETS[0].settings.jelly;
  const jelly = new JellySim(J.blobs, J.blobSize, DEFAULT_PARAMS.bound);
  const field = new FieldGrid(J.resolution, -8.8, 17.6);
  bench("jello physics", () => jelly.step(1 / 60, J, null, 1));
  bench("jello field + marching cubes", () => {
    field.clear();
    jelly.writeField(field, J.blobbiness);
    field.polygonize(J.threshold, 1_500_000);
  });
});
