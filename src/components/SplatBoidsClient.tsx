"use client";

import dynamic from "next/dynamic";

// Three.js, Spark and WebGPU are browser-only: never render on the server.
const SplatBoids = dynamic(() => import("./SplatBoids"), {
  ssr: false,
  loading: () => <div style={{ padding: 24, opacity: 0.6 }}>Loading splats…</div>,
});

export default function SplatBoidsClient() {
  return <SplatBoids />;
}
