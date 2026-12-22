import * as THREE from "three";

/** How hard the flock chases the cursor, compared to the attractor slider's 0 … 2. */
export const LURE_STRENGTH = 1.5;

/** Hold Shift and the flock chases your cursor: it takes over the wandering attractor. */
export class Lure {
  active = false;
  private pointer = new THREE.Vector2();
  private ray = new THREE.Raycaster();
  private plane = new THREE.Plane();
  private normal = new THREE.Vector3();
  private hit = new THREE.Vector3();
  private off = new AbortController();

  constructor(private canvas: HTMLElement) {
    const on = { signal: this.off.signal };
    window.addEventListener("pointermove", (e) => {
      const r = this.canvas.getBoundingClientRect();
      this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
    }, on);
    window.addEventListener("keydown", (e) => {
      const typing = e.target instanceof HTMLInputElement && e.target.type === "text";
      if (e.key === "Shift" && !typing) this.active = true;
    }, on);
    window.addEventListener("keyup", (e) => {
      if (e.key === "Shift") this.active = false;
    }, on);
    window.addEventListener("blur", () => (this.active = false), on);
  }

  /** The point under the cursor at the depth of `target`, kept inside the box. */
  place(camera: THREE.Camera, target: THREE.Vector3, bound: number, out: [number, number, number]) {
    camera.getWorldDirection(this.normal);
    this.plane.setFromNormalAndCoplanarPoint(this.normal, target);
    this.ray.setFromCamera(this.pointer, camera);
    if (!this.ray.ray.intersectPlane(this.plane, this.hit)) return;
    const lim = bound * 0.8;
    out[0] = Math.min(Math.max(this.hit.x, -lim), lim);
    out[1] = Math.min(Math.max(this.hit.y, -lim), lim);
    out[2] = Math.min(Math.max(this.hit.z, -lim), lim);
  }

  dispose() {
    this.off.abort();
  }
}
