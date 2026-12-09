import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

const vertexShader = /* glsl */ `
  uniform sampler2D depthMap;
  uniform float strength;
  varying vec2 vUv;
  varying float vDepth;
  void main() {
    vUv = uv;
    // Depth rows run top-down; plane UVs run bottom-up.
    vDepth = texture2D(depthMap, vec2(uv.x, 1.0 - uv.y)).r;
    vec3 p = position + vec3(0.0, 0.0, vDepth * strength);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }
`;

const fragmentShader = /* glsl */ `
  uniform sampler2D colorMap;
  varying vec2 vUv;
  varying float vDepth;
  void main() {
    // Darken the far background slightly so the relief reads better.
    vec3 c = texture2D(colorMap, vUv).rgb * mix(0.55, 1.0, smoothstep(0.0, 0.35, vDepth));
    gl_FragColor = vec4(c, 1.0);
  }
`;

// The camera frame draped over a mesh displaced by the depth map.
export class ReliefView {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
  private controls: OrbitControls;
  private mesh?: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private depthTex?: THREE.DataTexture;
  private colorTex: THREE.CanvasTexture;
  private gridKey = "";
  private running = false;
  strength = 0.35;
  sway = true;

  constructor(private canvas: HTMLCanvasElement, colorSource: HTMLCanvasElement) {
    // Transparent, so the canvas's themed CSS background shows through.
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    this.colorTex = new THREE.CanvasTexture(colorSource);
    this.colorTex.colorSpace = THREE.SRGBColorSpace;
    this.camera.position.set(0, 0, 2.2);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  update(depth: Float32Array, width: number, height: number) {
    const key = `${width}x${height}`;
    if (key !== this.gridKey) this.rebuild(width, height);
    this.depthTex!.image.data!.set(depth);
    this.depthTex!.needsUpdate = true;
    this.colorTex.needsUpdate = true;
    this.mesh!.material.uniforms.strength.value = this.strength;
  }

  start() {
    if (this.running) return;
    this.running = true;
    const tick = () => {
      if (!this.running) return;
      // Gentle side-to-side sway so the 3D effect is visible without dragging.
      if (this.mesh) this.mesh.rotation.y = this.sway ? Math.sin(performance.now() / 1400) * 0.35 : 0;
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      requestAnimationFrame(tick);
    };
    this.resize();
    tick();
  }

  stop() {
    this.running = false;
  }

  private rebuild(width: number, height: number) {
    this.gridKey = `${width}x${height}`;
    this.mesh?.geometry.dispose();
    this.depthTex?.dispose();
    this.depthTex = new THREE.DataTexture(new Float32Array(width * height), width, height, THREE.RedFormat, THREE.FloatType);
    this.depthTex.magFilter = this.depthTex.minFilter = THREE.LinearFilter;

    const aspect = width / height;
    const geometry = new THREE.PlaneGeometry(aspect, 1, width - 1, height - 1);
    if (!this.mesh) {
      const material = new THREE.ShaderMaterial({
        vertexShader,
        fragmentShader,
        uniforms: { depthMap: { value: null }, colorMap: { value: this.colorTex }, strength: { value: this.strength } },
      });
      this.mesh = new THREE.Mesh(geometry, material);
      this.scene.add(this.mesh);
    } else this.mesh.geometry = geometry;
    this.mesh.material.uniforms.depthMap.value = this.depthTex;
    this.mesh.position.z = -this.strength / 2;
    this.camera.position.set(0, 0, Math.max(1.6, aspect * 1.4));
    this.controls.target.set(0, 0, 0);
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }
}
