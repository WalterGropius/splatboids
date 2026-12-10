import * as THREE from "three";

/** Writes linear view depth of back faces, so the front pass knows how thick the jello is. */
export function createBackDepthMaterial() {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: /* glsl */ `
      varying float vDepth;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vDepth = -mv.z;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      varying float vDepth;
      void main() { gl_FragColor = vec4(vDepth, 0.0, 0.0, 1.0); }`,
  });
}

/**
 * Screen-space refractive jello. The scene behind (background + splats) is
 * rendered to tScene first; each fragment bends the view ray with Snell's law,
 * travels the local thickness, and samples tScene where the ray exits, once per
 * color channel with a slightly different IOR for dispersion. Thick jello
 * absorbs the complement of its own color (Beer–Lambert) and glows from inside.
 */
export function createJellyMaterial() {
  return new THREE.ShaderMaterial({
    vertexColors: true,
    uniforms: {
      tScene: { value: null },
      tBack: { value: null },
      uProj: { value: new THREE.Matrix4() },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uIor: { value: 1.33 },
      uRefraction: { value: 1 },
      uDispersion: { value: 0.03 },
      uAbsorption: { value: 0.6 },
      uGlow: { value: 0.25 },
      uGloss: { value: 1 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vViewPos;
      varying vec3 vViewNormal;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vec4 mv = viewMatrix * wp;
        vViewPos = mv.xyz;
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vViewNormal = normalize(normalMatrix * normal);
        vColor = color;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D tScene;
      uniform sampler2D tBack;
      uniform mat4 uProj;
      uniform vec2 uResolution;
      uniform float uIor, uRefraction, uDispersion, uAbsorption, uGlow, uGloss;
      varying vec3 vViewPos;
      varying vec3 vViewNormal;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vColor;

      vec2 toScreen(vec3 viewPos) {
        vec4 c = uProj * vec4(viewPos, 1.0);
        return c.xy / c.w * 0.5 + 0.5;
      }

      // Soft studio environment: dim floor, cool sky, two softboxes and a rim ring.
      vec3 env(vec3 r) {
        vec3 col = mix(vec3(0.015, 0.016, 0.03), vec3(0.10, 0.12, 0.22), smoothstep(-0.4, 0.8, r.y));
        col += vec3(1.0, 0.92, 0.85) * 2.2 * smoothstep(0.92, 0.985, dot(r, normalize(vec3(0.5, 0.8, 0.35))));
        col += vec3(0.55, 0.7, 1.0) * 1.2 * smoothstep(0.95, 0.99, dot(r, normalize(vec3(-0.7, 0.3, -0.6))));
        col += vec3(0.9, 0.5, 1.0) * 0.25 * smoothstep(0.08, 0.0, abs(r.y - 0.05));
        return col;
      }

      void main() {
        vec3 N = normalize(vViewNormal);
        vec3 V = normalize(-vViewPos);
        vec2 uv = gl_FragCoord.xy / uResolution;

        float front = -vViewPos.z;
        float back = texture2D(tBack, uv).r;
        float thick = back > front ? back - front : 0.25;

        // Chromatic refraction: one ray per channel.
        float travel = thick * uRefraction;
        vec3 refr;
        for (int k = 0; k < 3; k++) {
          float ior = uIor + (float(k) - 1.0) * uDispersion;
          vec3 rd = refract(-V, N, 1.0 / max(ior, 1.0001));
          vec2 suv = clamp(toScreen(vViewPos + rd * travel), vec2(0.001), vec2(0.999));
          refr[k] = texture2D(tScene, suv)[k];
        }

        vec3 tint = clamp(vColor, 0.0, 1.0);
        vec3 absorb = (1.0 - tint) * uAbsorption;
        vec3 col = refr * exp(-absorb * thick);

        // World-space lighting.
        vec3 Nw = normalize(vWorldNormal);
        if (!gl_FrontFacing) Nw = -Nw;
        vec3 Vw = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(vec3(0.5, 0.8, 0.35));
        float wrap = 0.5 + 0.5 * dot(Nw, L);
        col += tint * uGlow * (1.0 - exp(-thick * 0.9)) * (0.4 + 0.8 * wrap);

        float ndv = max(dot(Nw, Vw), 0.0);
        float F = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * uGloss;
        vec3 R = reflect(-Vw, Nw);
        col = mix(col, env(R), clamp(F, 0.0, 1.0));
        vec3 H = normalize(L + Vw);
        col += vec3(1.0, 0.95, 0.9) * pow(max(dot(Nw, H), 0.0), 220.0) * 2.5 * uGloss;
        vec3 H2 = normalize(normalize(vec3(-0.7, 0.3, -0.6)) + Vw);
        col += vec3(0.6, 0.75, 1.0) * pow(max(dot(Nw, H2), 0.0), 120.0) * 0.8 * uGloss;

        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

/** Big inside-out sphere with a soft vertical gradient, so refraction has something to bend. */
export function createBackdrop() {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        float y = vDir.y;
        vec3 col = mix(vec3(0.010, 0.011, 0.020), vec3(0.030, 0.036, 0.075), smoothstep(-0.6, 0.7, y));
        // faint horizon band and latitude lines for refraction to distort
        col += vec3(0.03, 0.022, 0.055) * smoothstep(0.12, 0.0, abs(y));
        float lat = abs(fract(asin(clamp(y, -1.0, 1.0)) * 6.0) - 0.5);
        col += vec3(0.006, 0.007, 0.016) * smoothstep(0.03, 0.0, lat);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(90, 48, 24), mat);
  mesh.renderOrder = -1;
  return mesh;
}
