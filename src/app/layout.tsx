import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Splatboids — boids as procedural gaussian splats",
  description:
    "A 3D boids flock where every boid is a single anisotropic gaussian splat, simulated on WebGPU compute and rendered with Spark.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
