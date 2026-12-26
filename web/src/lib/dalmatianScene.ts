/**
 * Real-time Three.js 3D WebGL scene featuring a sculpted articulated Dalmatian
 * in concert bow-tie performing on an 88-key Concert Grand Piano.
 *
 * All 88 keys and all 10 articulated fingertip pads share `pianoGeometry.ts`
 * so every finger press matches the exact sounding MIDI pitch with zero drift.
 */

import * as THREE from "three";
import {
  KEYBOARD_HALF_WIDTH,
  KEY_BACK_Z,
  PIANO_KEYS,
  type PianoKeyGeometry,
} from "./pianoGeometry";
import type { HandSide, PianistFrame } from "./pianoFingering";
import type { ThemeMode } from "../types";

export type CameraPreset = "stage" | "hands" | "overhead" | "profile";

export interface DalmatianSceneCallbacks {
  onKeyDown?: (midi: number, velocity: number) => void;
  onKeyUp?: (midi: number) => void;
  onManualOrbitChange?: (isManual: boolean) => void;
}

interface FingerRig {
  knuckleLocal: THREE.Vector3;
  baseLen1: number;
  baseLen2: number;
  proximal: THREE.Mesh;
  pipJoint: THREE.Mesh;
  distal: THREE.Mesh;
  tipPad: THREE.Mesh;
}

interface ArmRig {
  side: HandSide;
  shoulderLocal: THREE.Vector3;
  upperArm: THREE.Mesh;
  elbowJoint: THREE.Mesh;
  forearm: THREE.Mesh;
  wristJoint: THREE.Mesh;
  palmGroup: THREE.Group;
  fingers: FingerRig[];
}

interface KeyVisual {
  spec: PianoKeyGeometry;
  pivot: THREE.Group;
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
  baseColor: THREE.Color;
  ring: THREE.Mesh;
  ringMat: THREE.MeshBasicMaterial;
}

interface ThemePalette {
  bg: number;
  floor: number;
  fogColor: number;
  ambient: number;
  hemiSky: number;
  hemiGround: number;
  hemiIntensity: number;
  keyLight: number;
  keyLightIntensity: number;
  rimLight: number;
  rimIntensity: number;
  fillLight: number;
  fillIntensity: number;
  whiteKey: number;
  blackKey: number;
  rhWhite: number;
  rhBlack: number;
  lhWhite: number;
  lhBlack: number;
  userKey: number;
  rhRing: number;
  lhRing: number;
  pianoCase: number;
  pianoCaseRough: number;
  benchLeather: number;
  ringOpacity: number;
}

const PALETTES: Record<ThemeMode, ThemePalette> = {
  light: {
    bg: 0xf1eee7,
    floor: 0xe6e1d7,
    fogColor: 0xf1eee7,
    ambient: 0.42,
    hemiSky: 0xfffdf8,
    hemiGround: 0x8f887b,
    hemiIntensity: 0.72,
    keyLight: 0xfff6e8,
    keyLightIntensity: 1.85,
    rimLight: 0xdde5f0,
    rimIntensity: 0.7,
    fillLight: 0xf7eee0,
    fillIntensity: 0.55,
    whiteKey: 0xfcfaf4,
    blackKey: 0x171716,
    rhWhite: 0xd8a84a, // warm concert champagne-gold
    rhBlack: 0xe8c16c,
    lhWhite: 0x6f7e8d, // slate silver
    lhBlack: 0x8da0b2,
    userKey: 0x141413,
    rhRing: 0xc9932c,
    lhRing: 0x4f6172,
    pianoCase: 0x161615,
    pianoCaseRough: 0.24,
    benchLeather: 0x1b1a18,
    ringOpacity: 0.9,
  },
  dark: {
    bg: 0x0c0c0b,
    floor: 0x131312,
    fogColor: 0x0c0c0b,
    ambient: 0.28,
    hemiSky: 0xf5efe6,
    hemiGround: 0x1e1d1b,
    hemiIntensity: 0.55,
    keyLight: 0xfff1dc,
    keyLightIntensity: 2.35,
    rimLight: 0xcad6e8,
    rimIntensity: 1.1,
    fillLight: 0xd8ccb9,
    fillIntensity: 0.45,
    whiteKey: 0xeeeae1,
    blackKey: 0x141413,
    rhWhite: 0xf0c263, // luminous champagne-gold
    rhBlack: 0xf6d383,
    lhWhite: 0x889cb0, // cool silver-slate
    lhBlack: 0xa4b8cc,
    userKey: 0xf7f5ef,
    rhRing: 0xffcf6e,
    lhRing: 0x99b3cb,
    pianoCase: 0x181817,
    pianoCaseRough: 0.2,
    benchLeather: 0x1e1e1c,
    ringOpacity: 0.95,
  },
};

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function drawOrganicSpot(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  rot: number,
  rng: () => number,
  alpha = 1.0,
): void {
  const lobes = 10 + Math.floor(rng() * 5);
  const pts: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < lobes; i++) {
    const a = (i / lobes) * Math.PI * 2;
    const jitter = 0.78 + rng() * 0.36;
    const lx = Math.cos(a) * rx * jitter;
    const ly = Math.sin(a) * ry * jitter;
    pts.push({
      x: cx + lx * Math.cos(rot) - ly * Math.sin(rot),
      y: cy + lx * Math.sin(rot) + ly * Math.cos(rot),
    });
  }

  ctx.save();
  ctx.fillStyle = `rgba(17, 17, 16, ${alpha.toFixed(3)})`;
  ctx.beginPath();
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const p0 = pts[(i - 1 + n) % n];
    const p1 = pts[i];
    const p2 = pts[(i + 1) % n];
    const mx1 = (p0.x + p1.x) * 0.5;
    const my1 = (p0.y + p1.y) * 0.5;
    const mx2 = (p1.x + p2.x) * 0.5;
    const my2 = (p1.y + p2.y) * 0.5;
    if (i === 0) ctx.moveTo(mx1, my1);
    ctx.quadraticCurveTo(p1.x, p1.y, mx2, my2);
  }
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function addFurGrain(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  rng: () => number,
  strokes: number,
): void {
  ctx.save();
  ctx.lineCap = "round";
  for (let i = 0; i < strokes; i++) {
    const x = rng() * w;
    const y = rng() * h;
    const len = 4 + rng() * 9;
    const ang = Math.PI * 0.5 + (rng() - 0.5) * 0.55;
    const shade = rng() > 0.5 ? "rgba(255,255,255,0.22)" : "rgba(180,174,162,0.14)";
    ctx.strokeStyle = shade;
    ctx.lineWidth = 0.8 + rng() * 1.1;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
    ctx.stroke();
  }
  ctx.restore();
}

function createCoatTexture(): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const rng = makeSeededRng(101_2026);

  ctx.fillStyle = "#faf8f4";
  ctx.fillRect(0, 0, size, size);
  addFurGrain(ctx, size, size, rng, 1800);

  // Varied organic Dalmatian spot clusters
  for (let i = 0; i < 62; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 16 + Math.pow(rng(), 1.35) * 44;
    const ry = r * (0.72 + rng() * 0.42);
    const rot = rng() * Math.PI;
    drawOrganicSpot(ctx, cx, cy, r, ry, rot, rng, 0.96);
    // Wrap horizontally so spherical UVs never clip awkwardly
    if (cx < r * 1.4) drawOrganicSpot(ctx, cx + size, cy, r, ry, rot, rng, 0.96);
    if (cx > size - r * 1.4) drawOrganicSpot(ctx, cx - size, cy, r, ry, rot, rng, 0.96);
    // Small satellite flecks for natural coat realism
    if (rng() > 0.55) {
      drawOrganicSpot(
        ctx,
        cx + (rng() - 0.5) * r * 2.1,
        cy + (rng() - 0.5) * ry * 2.1,
        6 + rng() * 11,
        5 + rng() * 10,
        rng() * Math.PI,
        rng,
        0.93,
      );
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function createHeadTexture(): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const rng = makeSeededRng(77_404);

  ctx.fillStyle = "#faf8f4";
  ctx.fillRect(0, 0, size, size);
  addFurGrain(ctx, size, size, rng, 1400);

  // Iconic asymmetric Dalmatian eye patch (side of face, keeping muzzle bright)
  drawOrganicSpot(ctx, size * 0.34, size * 0.44, 68, 56, -0.35, rng, 0.96);
  // Subtle forehead & crown spots
  const spots: Array<[number, number, number, number]> = [
    [0.53, 0.24, 34, 28],
    [0.44, 0.19, 26, 22],
    [0.64, 0.33, 38, 30],
    [0.72, 0.47, 42, 34],
    [0.24, 0.52, 46, 38],
    [0.16, 0.36, 40, 32],
    [0.82, 0.34, 48, 38],
    [0.88, 0.58, 36, 32],
    [0.12, 0.62, 34, 28],
    [0.56, 0.72, 30, 24],
    [0.39, 0.78, 28, 22],
    [0.68, 0.66, 22, 18],
    [0.47, 0.31, 18, 15],
  ];
  for (const [fx, fy, rx, ry] of spots) {
    drawOrganicSpot(ctx, size * fx, size * fy, rx, ry, rng() * Math.PI, rng, 0.96);
  }
  // Scattered smaller flecks across back/sides of cranium
  for (let i = 0; i < 22; i++) {
    const u = rng();
    // Keep front-lower face clean around snout center
    if (u > 0.38 && u < 0.62) continue;
    drawOrganicSpot(
      ctx,
      u * size,
      (0.15 + rng() * 0.7) * size,
      10 + rng() * 20,
      9 + rng() * 17,
      rng() * Math.PI,
      rng,
      0.95,
    );
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createLimbTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const rng = makeSeededRng(409_123);

  ctx.fillStyle = "#faf8f4";
  ctx.fillRect(0, 0, size, size);
  addFurGrain(ctx, size, size, rng, 700);

  for (let i = 0; i < 24; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 10 + Math.pow(rng(), 1.3) * 20;
    const ry = r * (0.75 + rng() * 0.35);
    const rot = rng() * Math.PI;
    drawOrganicSpot(ctx, cx, cy, r, ry, rot, rng, 0.94);
    if (cx < r * 1.4) drawOrganicSpot(ctx, cx + size, cy, r, ry, rot, rng, 0.94);
    if (cx > size - r * 1.4) drawOrganicSpot(ctx, cx - size, cy, r, ry, rot, rng, 0.94);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function createEarTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const rng = makeSeededRng(33_999);

  ctx.fillStyle = "#f7f4ee";
  ctx.fillRect(0, 0, size, size);
  addFurGrain(ctx, size, size, rng, 700);

  // Classic spotted velvety Dalmatian ears
  for (let i = 0; i < 18; i++) {
    const rx = 28 + rng() * 44;
    const ry = 26 + rng() * 40;
    drawOrganicSpot(ctx, rng() * size, rng() * size, rx, ry, rng() * Math.PI, rng, 0.96);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createScoreTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 360;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const rng = makeSeededRng(888);

  ctx.fillStyle = "#fbfaf6";
  ctx.fillRect(0, 0, w, h);

  // Subtle center spine fold
  const grad = ctx.createLinearGradient(w * 0.46, 0, w * 0.54, 0);
  grad.addColorStop(0, "rgba(0,0,0,0)");
  grad.addColorStop(0.5, "rgba(0,0,0,0.14)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(w * 0.46, 0, w * 0.08, h);

  const drawPage = (offsetX: number, pageW: number) => {
    ctx.fillStyle = "#1a1a18";
    ctx.fillRect(offsetX + pageW * 0.25, 22, pageW * 0.5, 4);
    for (let sys = 0; sys < 4; sys++) {
      const topY = 46 + sys * 76;
      for (const staffOff of [0, 30]) {
        const sy = topY + staffOff;
        ctx.strokeStyle = "rgba(25,25,22,0.72)";
        ctx.lineWidth = 1;
        for (let ln = 0; ln < 5; ln++) {
          ctx.beginPath();
          ctx.moveTo(offsetX + 18, sy + ln * 4.5);
          ctx.lineTo(offsetX + pageW - 18, sy + ln * 4.5);
          ctx.stroke();
        }
        // Notes
        ctx.fillStyle = "#171716";
        for (let nx = 28; nx < pageW - 24; nx += 11 + Math.floor(rng() * 10)) {
          const ny = sy + Math.floor(rng() * 5) * 4.5 - 2;
          ctx.beginPath();
          ctx.ellipse(offsetX + nx, ny, 2.7, 1.9, -0.35, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillRect(offsetX + nx + 2, ny - 13, 0.9, 13);
        }
      }
      ctx.strokeStyle = "rgba(20,20,18,0.85)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(offsetX + 18, topY);
      ctx.lineTo(offsetX + 18, topY + 48);
      ctx.stroke();
    }
  };

  drawPage(0, w * 0.5);
  drawPage(w * 0.5, w * 0.5);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const _tmpA = new THREE.Vector3();
const _tmpB = new THREE.Vector3();
const _tmpDir = new THREE.Vector3();
const _tmpSide = new THREE.Vector3();
const _tmpBend = new THREE.Vector3();
const _upY = new THREE.Vector3(0, 1, 0);
const _tmpMid = new THREE.Vector3();
const _tmpQuat = new THREE.Quaternion();

/**
 * Analytical 2-bone inverse kinematics solver: finds exact middle joint `outJoint`
 * so `root -> outJoint` has length `l1` and `outJoint -> target` has length `l2`.
 * When `dist > l1 + l2`, smoothly stretches segments proportionally so the tip
 * still reaches `target` with zero drift.
 */
function solveTwoBoneIK(
  root: THREE.Vector3,
  target: THREE.Vector3,
  pole: THREE.Vector3,
  l1: number,
  l2: number,
  outJoint: THREE.Vector3,
): void {
  _tmpDir.subVectors(target, root);
  const rawDist = _tmpDir.length();
  if (rawDist < 1e-4) {
    outJoint.copy(root).addScaledVector(pole, l1 * 0.5);
    return;
  }

  let seg1 = l1;
  let seg2 = l2;
  const maxReach = (l1 + l2) * 0.992;
  const minReach = Math.abs(l1 - l2) + 0.05;
  let dist = rawDist;

  if (rawDist > maxReach) {
    const scale = rawDist / maxReach;
    seg1 = l1 * scale;
    seg2 = l2 * scale;
    dist = rawDist;
  } else if (rawDist < minReach) {
    dist = minReach;
  }

  _tmpDir.multiplyScalar(1.0 / rawDist);
  const cosAngle = Math.max(
    -1,
    Math.min(1, (seg1 * seg1 + dist * dist - seg2 * seg2) / (2 * seg1 * dist)),
  );
  const sinAngle = Math.sqrt(Math.max(0, 1 - cosAngle * cosAngle));

  // Project pole onto plane perpendicular to dir
  const poleDot = pole.dot(_tmpDir);
  _tmpBend.copy(pole).addScaledVector(_tmpDir, -poleDot);
  if (_tmpBend.lengthSq() < 1e-6) {
    _tmpSide.set(0, 1, 0);
    if (Math.abs(_tmpDir.dot(_tmpSide)) > 0.9) _tmpSide.set(0, 0, 1);
    _tmpBend.crossVectors(_tmpDir, _tmpSide);
  }
  _tmpBend.normalize();

  outJoint
    .copy(root)
    .addScaledVector(_tmpDir, seg1 * cosAngle)
    .addScaledVector(_tmpBend, seg1 * sinAngle);
}

/** Orient and stretch a cylinder-like bone mesh strictly between `start` and `end`. */
function placeBoneMesh(mesh: THREE.Mesh, start: THREE.Vector3, end: THREE.Vector3): void {
  _tmpMid.addVectors(start, end).multiplyScalar(0.5);
  _tmpDir.subVectors(end, start);
  const len = _tmpDir.length();
  mesh.position.copy(_tmpMid);
  if (len > 1e-4) {
    _tmpDir.multiplyScalar(1.0 / len);
    _tmpQuat.setFromUnitVectors(_upY, _tmpDir);
    mesh.quaternion.copy(_tmpQuat);
    mesh.scale.set(1, len, 1);
  } else {
    mesh.scale.set(1, 0.01, 1);
  }
}

export class DalmatianPianoScene {
  private readonly container: HTMLElement;
  private readonly callbacks: DalmatianSceneCallbacks;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly resizeObserver: ResizeObserver;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly textures: THREE.Texture[] = [];

  private theme: ThemeMode;
  private preset: CameraPreset = "stage";
  private manualOrbit = false;
  private orbitTheta = 1.52;
  private orbitPhi = 1.05;
  private orbitRadius = 33.5;
  private camPos = new THREE.Vector3(30.5, 16.5, 1.5);
  private camTarget = new THREE.Vector3(-1.0, 2.5, 6.2);
  private desiredCamPos = new THREE.Vector3(30.5, 16.5, 1.5);
  private desiredCamTarget = new THREE.Vector3(-1.0, 2.5, 6.2);

  private isPointerDown = false;
  private pointerMoved = false;
  private pointerStartX = 0;
  private pointerStartY = 0;
  private activePointerId: number | null = null;
  private pressedMidi: number | null = null;
  private disposed = false;

  // Lighting & themeable materials
  private readonly ambientLight: THREE.AmbientLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly fillLight: THREE.DirectionalLight;
  private readonly floorMat: THREE.MeshStandardMaterial;
  private readonly pianoCaseMat: THREE.MeshStandardMaterial;
  private readonly benchMat: THREE.MeshStandardMaterial;
  private readonly coatMat: THREE.MeshStandardMaterial;
  private readonly limbMat: THREE.MeshStandardMaterial;
  private readonly headMat: THREE.MeshStandardMaterial;
  private readonly earMat: THREE.MeshStandardMaterial;

  // Articulated rig references
  private readonly keyVisuals: KeyVisual[] = [];
  private readonly keyMeshes: THREE.Mesh[] = [];
  private readonly sustainPedalMesh: THREE.Mesh;
  private readonly torsoGroup = new THREE.Group();
  private readonly headGroup = new THREE.Group();
  private readonly earPivotL = new THREE.Group();
  private readonly earPivotR = new THREE.Group();
  private readonly eyelidL: THREE.Mesh;
  private readonly eyelidR: THREE.Mesh;
  private readonly tailPivot = new THREE.Group();
  private readonly rightHindLegGroup = new THREE.Group();
  private readonly arms: Record<HandSide, ArmRig>;

  // Scratch vectors to avoid per-frame allocations
  private readonly _rootWorld = new THREE.Vector3();
  private readonly _targetWorld = new THREE.Vector3();
  private readonly _jointWorld = new THREE.Vector3();
  private readonly _poleVec = new THREE.Vector3();
  private readonly _knuckleWorld = new THREE.Vector3();
  private readonly _fingerPole = new THREE.Vector3();
  private readonly _palmPos = new THREE.Vector3();
  private readonly _colorTmp = new THREE.Color();

  constructor(
    container: HTMLElement,
    initialTheme: ThemeMode,
    callbacks: DalmatianSceneCallbacks = {},
  ) {
    this.container = container;
    this.callbacks = callbacks;
    this.theme = initialTheme;

    const palette = PALETTES[initialTheme];
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(palette.bg);
    this.scene.fog = new THREE.Fog(palette.fogColor, 62, 138);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(39, w / h, 0.5, 220);
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camTarget);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;

    const dom = this.renderer.domElement;
    dom.className = "dalmatian-canvas";
    dom.setAttribute("aria-label", "3D Dalmatian playing an 88-key concert grand piano");
    container.appendChild(dom);

    // Lighting
    this.ambientLight = new THREE.AmbientLight(0xffffff, palette.ambient);
    this.scene.add(this.ambientLight);

    this.hemiLight = new THREE.HemisphereLight(
      palette.hemiSky,
      palette.hemiGround,
      palette.hemiIntensity,
    );
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(palette.keyLight, palette.keyLightIntensity);
    this.keyLight.position.set(18, 38, 22);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 5;
    this.keyLight.shadow.camera.far = 110;
    const sc = 36;
    this.keyLight.shadow.camera.left = -sc;
    this.keyLight.shadow.camera.right = sc;
    this.keyLight.shadow.camera.top = sc;
    this.keyLight.shadow.camera.bottom = -sc;
    this.keyLight.shadow.bias = -0.0005;
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight(palette.rimLight, palette.rimIntensity);
    this.rimLight.position.set(-28, 24, -22);
    this.scene.add(this.rimLight);

    this.fillLight = new THREE.DirectionalLight(palette.fillLight, palette.fillIntensity);
    this.fillLight.position.set(-20, 14, 28);
    this.scene.add(this.fillLight);

    // Textures
    const coatTex = createCoatTexture();
    const limbTex = createLimbTexture();
    const headTex = createHeadTexture();
    const earTex = createEarTexture();
    const scoreTex = createScoreTexture();
    this.textures.push(coatTex, limbTex, headTex, earTex, scoreTex);

    // Shared materials
    this.floorMat = new THREE.MeshStandardMaterial({
      color: palette.floor,
      roughness: 0.92,
      metalness: 0.02,
    });
    this.pianoCaseMat = new THREE.MeshStandardMaterial({
      color: palette.pianoCase,
      roughness: palette.pianoCaseRough,
      metalness: 0.14,
    });
    this.benchMat = new THREE.MeshStandardMaterial({
      color: palette.benchLeather,
      roughness: 0.62,
      metalness: 0.08,
    });
    this.coatMat = new THREE.MeshStandardMaterial({
      map: coatTex,
      roughness: 0.78,
      metalness: 0.0,
    });
    this.limbMat = new THREE.MeshStandardMaterial({
      map: limbTex,
      roughness: 0.78,
      metalness: 0.0,
    });
    this.headMat = new THREE.MeshStandardMaterial({
      map: headTex,
      roughness: 0.76,
      metalness: 0.0,
    });
    this.earMat = new THREE.MeshStandardMaterial({
      map: earTex,
      roughness: 0.82,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });

    // Build studio floor
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(240, 240), this.floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -21.2;
    floor.receiveShadow = true;
    this.scene.add(floor);

    // Build Concert Grand Piano & 88 individually pivoting keys
    this.sustainPedalMesh = this.buildGrandPiano(scoreTex, palette);

    // Build articulated Dalmatian pianist
    const builtDog = this.buildDalmatian();
    this.eyelidL = builtDog.eyelidL;
    this.eyelidR = builtDog.eyelidR;
    this.arms = builtDog.arms;

    // Bind pointer/wheel/resize listeners
    dom.addEventListener("pointerdown", this.handlePointerDown);
    window.addEventListener("pointermove", this.handlePointerMove);
    window.addEventListener("pointerup", this.handlePointerUp);
    window.addEventListener("pointercancel", this.handlePointerUp);
    dom.addEventListener("wheel", this.handleWheel, { passive: false });

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private buildGrandPiano(scoreTex: THREE.CanvasTexture, palette: ThemePalette): THREE.Mesh {
    const piano = new THREE.Group();
    this.scene.add(piano);

    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xc9a85c,
      roughness: 0.3,
      metalness: 0.82,
    });
    const spruceMat = new THREE.MeshStandardMaterial({
      color: 0xc6985e,
      roughness: 0.65,
      metalness: 0.04,
    });
    const feltMat = new THREE.MeshStandardMaterial({
      color: 0x7d2326,
      roughness: 0.96,
      metalness: 0.0,
    });

    // Curved grand piano rim (in XZ plane, extruded upward)
    const rimShape = new THREE.Shape();
    rimShape.moveTo(-27.8, -3.5);
    rimShape.lineTo(27.8, -3.5);
    rimShape.lineTo(27.8, -15.5);
    // Authentic treble bentside S-curve
    rimShape.bezierCurveTo(27.8, -22.5, 19.5, -24.0, 14.0, -30.5);
    rimShape.bezierCurveTo(8.0, -37.5, -3.0, -42.5, -14.0, -41.5);
    rimShape.bezierCurveTo(-24.0, -40.5, -27.8, -33.0, -27.8, -22.0);
    rimShape.closePath();

    // Note: rotateX(-PI/2) maps shape (x, y) -> world (x, 0, -y) so y=-30.5 -> z=-30.5? No!
    // rotateX(PI/2) maps shape (x, y) -> world (x, 0, +y) so negative y extends toward -Z (away from player)!
    const rimGeo = new THREE.ExtrudeGeometry(rimShape, {
      depth: 7.4,
      bevelEnabled: true,
      bevelThickness: 0.25,
      bevelSize: 0.22,
      bevelSegments: 2,
    });
    rimGeo.rotateX(Math.PI / 2);
    const rimMesh = new THREE.Mesh(rimGeo, this.pianoCaseMat);
    rimMesh.position.y = 3.2;
    rimMesh.castShadow = true;
    rimMesh.receiveShadow = true;
    piano.add(rimMesh);

    // Inner spruce soundboard recessed inside rim
    const boardGeo = new THREE.ExtrudeGeometry(rimShape, { depth: 0.4, bevelEnabled: false });
    boardGeo.rotateX(Math.PI / 2);
    boardGeo.scale(0.92, 1.0, 0.92);
    const soundboard = new THREE.Mesh(boardGeo, spruceMat);
    soundboard.position.set(0, 1.8, -1.2);
    soundboard.receiveShadow = true;
    piano.add(soundboard);

    // Gold cast-iron harp frame & brass string courses
    const harpPlate = new THREE.Mesh(
      new THREE.BoxGeometry(40, 0.25, 22),
      new THREE.MeshStandardMaterial({
        color: 0xb9974d,
        roughness: 0.42,
        metalness: 0.72,
      }),
    );
    harpPlate.position.set(-2.5, 2.05, -17.5);
    harpPlate.rotation.y = 0.08;
    piano.add(harpPlate);

    const stringGeo = new THREE.CylinderGeometry(0.045, 0.045, 28, 6);
    stringGeo.rotateX(Math.PI / 2);
    for (let i = 0; i < 16; i++) {
      const s = new THREE.Mesh(stringGeo, brassMat);
      s.position.set(-20.5 + i * 2.55, 2.35, -18.5 + i * 0.28);
      s.scale.z = 1.0 - (i / 18) * 0.42;
      s.rotation.y = -0.06;
      piano.add(s);
    }

    // Open raised concert grand lid hinged on the left (bass) side
    const lidPivot = new THREE.Group();
    lidPivot.position.set(-27.6, 3.35, 0);
    lidPivot.rotation.z = 0.56; // ~32 deg open toward camera
    const lidGeo = new THREE.ExtrudeGeometry(rimShape, {
      depth: 0.65,
      bevelEnabled: true,
      bevelThickness: 0.14,
      bevelSize: 0.14,
      bevelSegments: 2,
    });
    lidGeo.rotateX(Math.PI / 2);
    lidGeo.translate(27.6, 0, 0);
    const lidMesh = new THREE.Mesh(lidGeo, this.pianoCaseMat);
    lidMesh.castShadow = true;
    lidMesh.receiveShadow = true;
    lidPivot.add(lidMesh);
    piano.add(lidPivot);

    // Brass prop stick supporting right side of open lid
    const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.2, 29.0, 12), brassMat);
    stick.position.set(17.5, 16.5, -16.0);
    stick.rotation.z = 0.34;
    stick.castShadow = true;
    piano.add(stick);

    // Keybed, cheek blocks, front keyslip, and red felt strip behind keys
    const keybed = new THREE.Mesh(new THREE.BoxGeometry(56.0, 2.2, 11.4), this.pianoCaseMat);
    keybed.position.set(0, -1.78, -0.4);
    keybed.castShadow = true;
    keybed.receiveShadow = true;
    piano.add(keybed);

    const cheekGeo = new THREE.BoxGeometry(2.1, 3.2, 8.2);
    const cheekL = new THREE.Mesh(cheekGeo, this.pianoCaseMat);
    cheekL.position.set(-KEYBOARD_HALF_WIDTH - 1.12, 0.35, -0.45);
    cheekL.castShadow = true;
    const cheekR = new THREE.Mesh(cheekGeo, this.pianoCaseMat);
    cheekR.position.set(KEYBOARD_HALF_WIDTH + 1.12, 0.35, -0.45);
    cheekR.castShadow = true;
    piano.add(cheekL, cheekR);

    const keyslip = new THREE.Mesh(new THREE.BoxGeometry(52.8, 0.85, 0.65), this.pianoCaseMat);
    keyslip.position.set(0, -0.85, 3.4);
    piano.add(keyslip);

    const nameboard = new THREE.Mesh(new THREE.BoxGeometry(52.8, 2.6, 1.3), this.pianoCaseMat);
    nameboard.position.set(0, 1.25, -3.75);
    piano.add(nameboard);

    const feltStrip = new THREE.Mesh(new THREE.BoxGeometry(52.2, 0.24, 0.28), feltMat);
    feltStrip.position.set(0, 0.14, -3.14);
    piano.add(feltStrip);

    // Music desk + miniature engraved sheet music
    const desk = new THREE.Mesh(new THREE.BoxGeometry(21.0, 7.6, 0.45), this.pianoCaseMat);
    desk.position.set(0, 6.2, -5.2);
    desk.rotation.x = -0.22;
    desk.castShadow = true;
    piano.add(desk);

    const scoreSheet = new THREE.Mesh(
      new THREE.PlaneGeometry(16.8, 6.2),
      new THREE.MeshStandardMaterial({
        map: scoreTex,
        roughness: 0.88,
        metalness: 0.0,
      }),
    );
    scoreSheet.position.set(0, 6.28, -4.92);
    scoreSheet.rotation.x = -0.22;
    piano.add(scoreSheet);

    // Brass piano logo strip on fallboard
    const logo = new THREE.Mesh(new THREE.BoxGeometry(6.2, 0.34, 0.08), brassMat);
    logo.position.set(0, 1.4, -3.08);
    piano.add(logo);

    // Tapered legs with brass casters
    const legCoords: Array<[number, number]> = [
      [-23.0, 0.8],
      [23.0, 0.8],
      [-10.0, -34.0],
    ];
    for (const [lx, lz] of legCoords) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(1.45, 0.9, 17.8, 12), this.pianoCaseMat);
      leg.position.set(lx, -11.6, lz);
      leg.castShadow = true;
      piano.add(leg);
      const caster = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 0.95, 0.9, 12), brassMat);
      caster.position.set(lx, -20.75, lz);
      piano.add(caster);
    }

    // 3-pedal brass lyre
    const lyreBox = new THREE.Mesh(new THREE.BoxGeometry(9.2, 1.8, 1.9), this.pianoCaseMat);
    lyreBox.position.set(0, -18.8, -1.8);
    piano.add(lyreBox);
    for (const rx of [-2.9, 2.9]) {
      const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.36, 15.8, 10), this.pianoCaseMat);
      pillar.position.set(rx, -10.5, -1.8);
      piano.add(pillar);
    }
    for (const rodX of [-1.2, 0.0, 1.2]) {
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 15.8, 8), brassMat);
      rod.position.set(rodX, -10.5, -1.8);
      piano.add(rod);
    }

    const pedalGeo = new THREE.BoxGeometry(0.95, 0.28, 3.2);
    const softPedal = new THREE.Mesh(pedalGeo, brassMat);
    softPedal.position.set(-2.3, -18.7, 0.2);
    const sostPedal = new THREE.Mesh(pedalGeo, brassMat);
    sostPedal.position.set(0.0, -18.7, 0.2);
    const sustainPedal = new THREE.Mesh(pedalGeo, brassMat);
    sustainPedal.position.set(2.3, -18.7, 0.2);
    piano.add(softPedal, sostPedal, sustainPedal);

    // Tufted concert piano bench
    const bench = new THREE.Group();
    const benchSeat = new THREE.Mesh(new THREE.BoxGeometry(27.0, 1.9, 10.6), this.benchMat);
    benchSeat.position.set(0, -8.2, 15.6);
    benchSeat.castShadow = true;
    benchSeat.receiveShadow = true;
    bench.add(benchSeat);
    const benchFrame = new THREE.Mesh(new THREE.BoxGeometry(25.2, 1.4, 9.2), this.pianoCaseMat);
    benchFrame.position.set(0, -9.8, 15.6);
    bench.add(benchFrame);
    for (const [bx, bz] of [
      [-11.2, 12.2],
      [11.2, 12.2],
      [-11.2, 19.0],
      [11.2, 19.0],
    ]) {
      const bLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.45, 10.8, 10), this.pianoCaseMat);
      bLeg.position.set(bx, -15.8, bz);
      bLeg.castShadow = true;
      bench.add(bLeg);
    }
    piano.add(bench);

    // 88 individually pivoting 3D keys derived strictly from `PIANO_KEYS`
    const ringGeo = new THREE.RingGeometry(0.18, 0.34, 18);
    ringGeo.rotateX(-Math.PI / 2);

    for (const spec of PIANO_KEYS) {
      const pivot = new THREE.Group();
      pivot.position.set(spec.centerX, spec.topY, KEY_BACK_Z);

      const baseColor = new THREE.Color(spec.isBlack ? palette.blackKey : palette.whiteKey);
      const material = new THREE.MeshStandardMaterial({
        color: baseColor.clone(),
        roughness: spec.isBlack ? 0.38 : 0.28,
        metalness: spec.isBlack ? 0.08 : 0.02,
      });

      const keyGeo = new THREE.BoxGeometry(spec.width, spec.height, spec.length);
      const mesh = new THREE.Mesh(keyGeo, material);
      mesh.position.set(0, -spec.height / 2, spec.centerZ - KEY_BACK_Z);
      mesh.castShadow = spec.isBlack;
      mesh.receiveShadow = true;
      mesh.userData = { midi: spec.midi };
      pivot.add(mesh);

      const ringMat = new THREE.MeshBasicMaterial({
        color: palette.rhRing,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.set(0, 0.032, spec.strikeZ - KEY_BACK_Z);
      pivot.add(ring);

      piano.add(pivot);
      this.keyVisuals.push({ spec, pivot, mesh, material, baseColor, ring, ringMat });
      this.keyMeshes.push(mesh);
    }

    return sustainPedal;
  }

  private buildDalmatian(): {
    eyelidL: THREE.Mesh;
    eyelidR: THREE.Mesh;
    arms: Record<HandSide, ArmRig>;
  } {
    const blackMat = new THREE.MeshStandardMaterial({
      color: 0x141413,
      roughness: 0.42,
      metalness: 0.06,
    });
    const noseMat = new THREE.MeshStandardMaterial({
      color: 0x0e0e0d,
      roughness: 0.14,
      metalness: 0.18,
    });
    const eyeMat = new THREE.MeshStandardMaterial({
      color: 0x161210,
      roughness: 0.06,
      metalness: 0.1,
    });
    const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const collarMat = new THREE.MeshStandardMaterial({
      color: 0x181817,
      roughness: 0.48,
      metalness: 0.1,
    });
    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xd0af62,
      roughness: 0.25,
      metalness: 0.85,
    });
    const padMat = new THREE.MeshStandardMaterial({
      color: 0x262220,
      roughness: 0.72,
      metalness: 0.04,
    });
    const fingerMat = new THREE.MeshStandardMaterial({
      color: 0xfaf8f4,
      roughness: 0.72,
      metalness: 0.0,
    });
    const tongueMat = new THREE.MeshStandardMaterial({
      color: 0xc97b82,
      roughness: 0.65,
      metalness: 0.0,
    });

    // Root torso group sits cleanly on the concert bench
    this.torsoGroup.position.set(0, -4.5, 15.2);
    this.scene.add(this.torsoGroup);

    // Sculpted upright torso using smooth LatheGeometry
    const torsoProfile = [
      new THREE.Vector2(0.0, -2.9),
      new THREE.Vector2(3.6, -2.75),
      new THREE.Vector2(4.45, -1.1),
      new THREE.Vector2(4.2, 1.8),
      new THREE.Vector2(4.75, 4.9),
      new THREE.Vector2(4.25, 7.6),
      new THREE.Vector2(2.8, 9.2),
      new THREE.Vector2(0.0, 9.4),
    ];
    const torsoGeo = new THREE.LatheGeometry(torsoProfile, 28);
    torsoGeo.scale(1.06, 1.0, 0.84);
    const torsoMesh = new THREE.Mesh(torsoGeo, this.coatMat);
    torsoMesh.castShadow = true;
    torsoMesh.receiveShadow = true;
    this.torsoGroup.add(torsoMesh);

    // Broad sculpted shoulders tucked smoothly into upper torso
    for (const sx of [-3.75, 3.75]) {
      const sh = new THREE.Mesh(new THREE.SphereGeometry(2.15, 20, 18), this.coatMat);
      sh.position.set(sx, 6.05, -0.35);
      sh.scale.set(0.95, 1.02, 0.94);
      sh.castShadow = true;
      this.torsoGroup.add(sh);
    }

    // Tapered muscular neck
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(2.05, 2.55, 3.6, 20), this.coatMat);
    neck.position.set(0, 9.8, -0.55);
    neck.rotation.x = 0.12;
    neck.castShadow = true;
    this.torsoGroup.add(neck);

    // Tailored concert collar + silk bow-tie + brass tag
    const collar = new THREE.Mesh(new THREE.TorusGeometry(2.35, 0.42, 12, 28), collarMat);
    collar.position.set(0, 8.75, -0.45);
    collar.rotation.x = Math.PI / 2 + 0.12;
    this.torsoGroup.add(collar);

    // Classic bright concert bow-tie with brass tag clearly visible from 3/4 front camera
    const bowGroup = new THREE.Group();
    bowGroup.position.set(0, 8.25, -3.15);
    const bowKnot = new THREE.Mesh(new THREE.BoxGeometry(1.05, 1.05, 0.8), collarMat);
    bowGroup.add(bowKnot);
    const wingGeo = new THREE.ConeGeometry(1.05, 2.25, 4);
    const wingL = new THREE.Mesh(wingGeo, collarMat);
    wingL.rotation.z = -Math.PI / 2;
    wingL.scale.set(1, 1, 0.56);
    wingL.position.x = -1.25;
    const wingR = new THREE.Mesh(wingGeo, collarMat);
    wingR.rotation.z = Math.PI / 2;
    wingR.scale.set(1, 1, 0.56);
    wingR.position.x = 1.25;
    bowGroup.add(wingL, wingR);

    const tag = new THREE.Mesh(new THREE.CylinderGeometry(0.52, 0.52, 0.14, 18), brassMat);
    tag.rotation.x = Math.PI / 2;
    tag.position.set(0, -1.15, -0.22);
    bowGroup.add(tag);
    this.torsoGroup.add(bowGroup);

    // Seated hind legs on bench (right leg slightly extended toward brass sustain pedal)
    for (const side of [-1, 1] as const) {
      const hip = new THREE.Group();
      hip.position.set(side * 3.1, -1.8, -0.4);
      const thigh = new THREE.Mesh(new THREE.SphereGeometry(2.25, 16, 14), this.coatMat);
      thigh.scale.set(0.88, 0.85, 1.55);
      thigh.position.set(0, -0.4, -2.2);
      thigh.castShadow = true;
      hip.add(thigh);
      const shin = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 0.72, 10.5, 12), this.coatMat);
      shin.position.set(0, -5.8, -5.4);
      shin.rotation.x = side === 1 ? -0.42 : -0.16;
      shin.castShadow = true;
      hip.add(shin);
      const hindPaw = new THREE.Mesh(new THREE.SphereGeometry(1.15, 14, 12), this.coatMat);
      hindPaw.scale.set(0.92, 0.62, 1.45);
      hindPaw.position.set(0, side === 1 ? -11.4 : -11.6, side === 1 ? -8.6 : -6.6);
      hip.add(hindPaw);
      this.torsoGroup.add(hip);
      if (side === 1) {
        this.rightHindLegGroup.position.copy(hip.position);
      }
    }

    // Wagging spotted Dalmatian tail behind the bench
    this.tailPivot.position.set(0, -1.8, 3.6);
    const tailCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0.6, 3.1),
      new THREE.Vector3(0, 2.7, 5.4),
      new THREE.Vector3(0, 5.8, 6.2),
    ]);
    const tailMesh = new THREE.Mesh(new THREE.TubeGeometry(tailCurve, 18, 0.62, 10, false), this.coatMat);
    tailMesh.castShadow = true;
    this.tailPivot.add(tailMesh);
    const tailTip = new THREE.Mesh(new THREE.SphereGeometry(0.55, 10, 10), this.coatMat);
    tailTip.position.set(0, 5.85, 6.2);
    this.tailPivot.add(tailTip);
    this.torsoGroup.add(this.tailPivot);

    // Sculpted Head Group (facing -Z toward the piano keyboard!)
    this.headGroup.position.set(0, 12.1, -1.05);
    this.torsoGroup.add(this.headGroup);

    const cranium = new THREE.Mesh(new THREE.SphereGeometry(3.45, 28, 24), this.headMat);
    cranium.scale.set(0.97, 0.96, 1.06);
    cranium.castShadow = true;
    cranium.receiveShadow = true;
    this.headGroup.add(cranium);

    // Smooth sculpted Dalmatian muzzle (rounded LatheGeometry along -Z — no flat cylinder cap!)
    const snoutProfile = [
      new THREE.Vector2(2.0, 0.0),
      new THREE.Vector2(1.48, 1.1),
      new THREE.Vector2(1.28, 2.2),
      new THREE.Vector2(1.05, 3.15),
      new THREE.Vector2(0.68, 3.72),
      new THREE.Vector2(0.0, 3.92),
    ];
    const snoutGeo = new THREE.LatheGeometry(snoutProfile, 24);
    // Rotate +Y profile axis onto -Z (pointing forward from the cranium)
    snoutGeo.rotateX(-Math.PI / 2);
    const snout = new THREE.Mesh(snoutGeo, this.headMat);
    snout.position.set(0, -0.52, -2.18);
    snout.scale.set(1.06, 0.86, 1.0);
    snout.castShadow = true;
    this.headGroup.add(snout);

    // Soft rounded upper-lip cheek puffs tucked smoothly under the nose
    const puffGeo = new THREE.SphereGeometry(0.74, 16, 14);
    for (const side of [-1, 1] as const) {
      const puff = new THREE.Mesh(puffGeo, fingerMat);
      puff.position.set(side * 0.58, -0.84, -4.95);
      puff.scale.set(1.05, 0.78, 1.15);
      puff.castShadow = true;
      this.headGroup.add(puff);
    }

    // Lower jaw & hint of happy smile
    const jaw = new THREE.Mesh(new THREE.SphereGeometry(1.05, 16, 12), this.coatMat);
    jaw.position.set(0, -1.38, -4.35);
    jaw.scale.set(1.02, 0.56, 1.45);
    this.headGroup.add(jaw);

    const tongue = new THREE.Mesh(new THREE.SphereGeometry(0.46, 12, 10), tongueMat);
    tongue.position.set(0, -1.16, -5.2);
    tongue.scale.set(0.9, 0.35, 1.15);
    this.headGroup.add(tongue);

    // Glossy sculpted black nose
    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.76, 18, 16), noseMat);
    nose.position.set(0, -0.1, -6.05);
    nose.scale.set(1.22, 0.84, 0.82);
    nose.castShadow = true;
    this.headGroup.add(nose);

    // Friendly glossy dark eyes with crisp white catchlights + natural hemisphere upper eyelids
    const createEye = (side: -1 | 1): THREE.Mesh => {
      const ex = side * 1.48;
      const ey = 0.95;
      const ez = -2.86;
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.56, 16, 16), eyeMat);
      eye.position.set(ex, ey, ez);
      eye.scale.set(1.0, 1.04, 0.88);
      this.headGroup.add(eye);

      const glint = new THREE.Mesh(new THREE.SphereGeometry(0.16, 10, 10), glintMat);
      glint.position.set(ex + side * 0.14, ey + 0.2, ez - 0.42);
      this.headGroup.add(glint);

      const lid = new THREE.Mesh(
        new THREE.SphereGeometry(0.61, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.54),
        this.headMat,
      );
      lid.position.set(ex, ey, ez);
      lid.rotation.x = -0.85;
      lid.visible = false;
      this.headGroup.add(lid);
      return lid;
    };
    const eyelidL = createEye(-1);
    const eyelidR = createEye(1);

    // Custom teardrop floppy Dalmatian ears
    const earShape = new THREE.Shape();
    earShape.moveTo(0, 0);
    earShape.bezierCurveTo(1.25, -0.35, 1.85, -2.1, 1.55, -4.1);
    earShape.bezierCurveTo(1.3, -5.65, 0.35, -6.15, -0.35, -5.85);
    earShape.bezierCurveTo(-1.1, -5.5, -1.5, -3.7, -1.35, -1.9);
    earShape.bezierCurveTo(-1.2, -0.5, -0.6, 0.1, 0, 0);

    const earGeo = new THREE.ExtrudeGeometry(earShape, {
      depth: 0.36,
      bevelEnabled: true,
      bevelThickness: 0.18,
      bevelSize: 0.16,
      bevelSegments: 2,
    });
    earGeo.center();
    // Apply smooth planar XY UV projection across front/back/bevel so edges never stripe
    earGeo.computeBoundingBox();
    const bb = earGeo.boundingBox!;
    const posAttr = earGeo.attributes.position;
    const uvAttr = earGeo.attributes.uv;
    const spanX = Math.max(1e-4, bb.max.x - bb.min.x);
    const spanY = Math.max(1e-4, bb.max.y - bb.min.y);
    for (let i = 0; i < posAttr.count; i++) {
      uvAttr.setXY(
        i,
        (posAttr.getX(i) - bb.min.x) / spanX,
        (posAttr.getY(i) - bb.min.y) / spanY,
      );
    }
    uvAttr.needsUpdate = true;
    earGeo.translate(0, -2.35, 0);

    const earL = new THREE.Mesh(earGeo, this.earMat);
    earL.rotation.set(0.16, -Math.PI * 0.28, -0.26);
    earL.castShadow = true;
    this.earPivotL.position.set(-2.95, 2.0, -0.15);
    this.earPivotL.add(earL);

    const earR = new THREE.Mesh(earGeo, this.earMat);
    earR.rotation.set(0.16, Math.PI * 0.28, 0.26);
    earR.castShadow = true;
    this.earPivotR.position.set(2.95, 2.0, -0.15);
    this.earPivotR.add(earR);

    this.headGroup.add(this.earPivotL, this.earPivotR);

    // Left & Right articulated arms + paws + 5 individually IK-solved fingers each
    const buildArm = (side: HandSide): ArmRig => {
      const sign = side === "LH" ? -1 : 1;
      const upperArm = new THREE.Mesh(new THREE.CylinderGeometry(1.22, 1.52, 1.0, 18), this.limbMat);
      upperArm.castShadow = true;
      const elbowJoint = new THREE.Mesh(new THREE.SphereGeometry(1.22, 16, 16), this.limbMat);
      elbowJoint.castShadow = true;
      const forearm = new THREE.Mesh(new THREE.CylinderGeometry(0.98, 1.22, 1.0, 18), this.limbMat);
      forearm.castShadow = true;
      const wristJoint = new THREE.Mesh(new THREE.SphereGeometry(0.98, 16, 16), this.limbMat);
      wristJoint.castShadow = true;
      this.scene.add(upperArm, elbowJoint, forearm, wristJoint);

      const palmGroup = new THREE.Group();
      const palmMesh = new THREE.Mesh(new THREE.SphereGeometry(1.38, 20, 16), this.limbMat);
      palmMesh.scale.set(1.5, 0.48, 1.15);
      palmMesh.castShadow = true;
      palmGroup.add(palmMesh);
      this.scene.add(palmGroup);

      // Knuckles ordered strictly left->right (low pitch -> high pitch) on BOTH hands
      const knuckleXs = [-1.62, -0.82, 0.0, 0.82, 1.62];
      const knuckleZs = side === "RH" ? [-0.62, -1.16, -1.28, -1.16, -0.92] : [-0.92, -1.16, -1.28, -1.16, -0.62];
      const lengths1 = side === "RH" ? [1.72, 2.02, 2.15, 2.02, 1.78] : [1.78, 2.02, 2.15, 2.02, 1.72];
      const lengths2 = side === "RH" ? [1.46, 1.7, 1.82, 1.7, 1.48] : [1.48, 1.7, 1.82, 1.7, 1.46];
      const radii = [0.27, 0.29, 0.3, 0.29, 0.26];

      const fingers: FingerRig[] = [];
      for (let i = 0; i < 5; i++) {
        const r = radii[i];
        const proximal = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.88, r * 1.02, 1.0, 12), fingerMat);
        proximal.castShadow = true;
        const pipJoint = new THREE.Mesh(new THREE.SphereGeometry(r * 0.9, 10, 10), fingerMat);
        const distal = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.72, r * 0.88, 1.0, 12), fingerMat);
        distal.castShadow = true;
        const tipPad = new THREE.Mesh(new THREE.SphereGeometry(r * 0.98, 12, 10), padMat);
        tipPad.scale.set(1.06, 0.78, 1.12);
        tipPad.castShadow = true;
        if ((side === "RH" && i === 1) || (side === "LH" && i === 3)) {
          const spot = new THREE.Mesh(new THREE.SphereGeometry(r * 0.65, 8, 8), blackMat);
          spot.position.set(0, 0.14, 0);
          pipJoint.add(spot);
        }
        this.scene.add(proximal, pipJoint, distal, tipPad);

        fingers.push({
          knuckleLocal: new THREE.Vector3(knuckleXs[i], -0.05, knuckleZs[i]),
          baseLen1: lengths1[i],
          baseLen2: lengths2[i],
          proximal,
          pipJoint,
          distal,
          tipPad,
        });
      }

      return {
        side,
        shoulderLocal: new THREE.Vector3(sign * 3.95, 6.0, -0.35),
        upperArm,
        elbowJoint,
        forearm,
        wristJoint,
        palmGroup,
        fingers,
      };
    };

    const arms: Record<HandSide, ArmRig> = {
      LH: buildArm("LH"),
      RH: buildArm("RH"),
    };

    return { eyelidL, eyelidR, arms };
  }

  public setTheme(theme: ThemeMode): void {
    this.theme = theme;
    const p = PALETTES[theme];
    (this.scene.background as THREE.Color).setHex(p.bg);
    if (this.scene.fog instanceof THREE.Fog) {
      this.scene.fog.color.setHex(p.fogColor);
    }
    this.ambientLight.intensity = p.ambient;
    this.hemiLight.color.setHex(p.hemiSky);
    this.hemiLight.groundColor.setHex(p.hemiGround);
    this.hemiLight.intensity = p.hemiIntensity;
    this.keyLight.color.setHex(p.keyLight);
    this.keyLight.intensity = p.keyLightIntensity;
    this.rimLight.color.setHex(p.rimLight);
    this.rimLight.intensity = p.rimIntensity;
    this.fillLight.color.setHex(p.fillLight);
    this.fillLight.intensity = p.fillIntensity;
    this.floorMat.color.setHex(p.floor);
    this.pianoCaseMat.color.setHex(p.pianoCase);
    this.pianoCaseMat.roughness = p.pianoCaseRough;
    this.benchMat.color.setHex(p.benchLeather);

    for (const kv of this.keyVisuals) {
      kv.baseColor.setHex(kv.spec.isBlack ? p.blackKey : p.whiteKey);
    }
  }

  public setCameraPreset(preset: CameraPreset): void {
    this.preset = preset;
    this.manualOrbit = false;
    this.callbacks.onManualOrbitChange?.(false);
    this.updateCameraTargets(0, 1);
  }

  public resetCamera(): void {
    this.manualOrbit = false;
    this.callbacks.onManualOrbitChange?.(false);
    this.updateCameraTargets(0, 1);
  }

  public snapCameraNow(): void {
    this.updateCameraTargets(0, 1);
    this.camPos.copy(this.desiredCamPos);
    this.camTarget.copy(this.desiredCamTarget);
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camTarget);
  }

  private updateCameraTargets(handCenterX: number, dt: number): void {
    if (this.manualOrbit) {
      const sinPhi = Math.sin(this.orbitPhi);
      this.desiredCamPos.set(
        this.desiredCamTarget.x + this.orbitRadius * sinPhi * Math.sin(this.orbitTheta),
        Math.max(-2.0, this.desiredCamTarget.y + this.orbitRadius * Math.cos(this.orbitPhi)),
        this.desiredCamTarget.z + this.orbitRadius * sinPhi * Math.cos(this.orbitTheta),
      );
      return;
    }

    switch (this.preset) {
      case "hands": {
        const hx = Math.max(-18, Math.min(18, handCenterX));
        this.desiredCamPos.set(hx * 0.48, 17.5, 11.4);
        this.desiredCamTarget.set(hx * 0.68, 0.25, 0.2);
        break;
      }
      case "overhead": {
        this.desiredCamPos.set(0, 41.5, 3.0);
        this.desiredCamTarget.set(0, 0.0, 2.2);
        break;
      }
      case "profile": {
        this.desiredCamPos.set(-34.5, 13.8, 10.5);
        this.desiredCamTarget.set(0, 4.0, 4.2);
        break;
      }
      case "stage":
      default: {
        // 3/4 front-treble hero shot showcasing the Dalmatian's face, ears, bow-tie, both paws & keys
        this.desiredCamPos.set(30.5, 16.5, 1.5);
        this.desiredCamTarget.set(-1.0, 2.5, 6.2);
        break;
      }
    }

    const rate = dt >= 1 ? 1 : 1 - Math.exp(-dt * 5.2);
    this.camPos.lerp(this.desiredCamPos, rate);
    this.camTarget.lerp(this.desiredCamTarget, rate);
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camTarget);
  }

  public render(frame: PianistFrame, dt: number): void {
    if (this.disposed) return;
    const p = PALETTES[this.theme];

    // 1. Update all 88 pivoting 3D keys & subtle active contact rings
    for (let i = 0; i < this.keyVisuals.length; i++) {
      const kv = this.keyVisuals[i];
      const dep = frame.keyDepressions[i];
      const owner = frame.keyHandOwner[i];
      kv.pivot.rotation.x = dep * kv.spec.maxDipRad;

      if (owner === 1) {
        this._colorTmp.setHex(kv.spec.isBlack ? p.rhBlack : p.rhWhite);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.15));
        kv.ringMat.color.setHex(p.rhRing);
        kv.ringMat.opacity = Math.min(1, dep * 1.1) * p.ringOpacity;
      } else if (owner === 2) {
        this._colorTmp.setHex(kv.spec.isBlack ? p.lhBlack : p.lhWhite);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.15));
        kv.ringMat.color.setHex(p.lhRing);
        kv.ringMat.opacity = Math.min(1, dep * 1.1) * p.ringOpacity;
      } else if (owner === 3) {
        this._colorTmp.setHex(p.userKey);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.15));
        kv.ringMat.color.setHex(p.rhRing);
        kv.ringMat.opacity = Math.min(1, dep * 1.1) * p.ringOpacity;
      } else {
        kv.material.color.copy(kv.baseColor);
        kv.ringMat.opacity = 0;
      }
    }

    // 2. Sustain pedal tilt
    this.sustainPedalMesh.rotation.x = frame.sustainPedal * 0.24;

    // 3. Dalmatian torso, head, blinking eyelids, ears, and wagging tail
    this.torsoGroup.position.set(frame.torsoX, -4.5, 15.2);
    this.torsoGroup.rotation.set(-frame.torsoLean, frame.torsoYaw, 0);

    this.headGroup.rotation.set(-frame.headPitch, frame.headYaw, frame.headTilt);

    const showLid = frame.blink > 0.03;
    const lidRotX = -0.85 + frame.blink * 1.45;
    this.eyelidL.visible = showLid;
    this.eyelidR.visible = showLid;
    this.eyelidL.rotation.x = lidRotX;
    this.eyelidR.rotation.x = lidRotX;

    this.earPivotL.rotation.z = frame.earSwingL;
    this.earPivotR.rotation.z = frame.earSwingR;
    this.earPivotL.rotation.x = Math.abs(frame.earSwingL) * 0.25;
    this.earPivotR.rotation.x = Math.abs(frame.earSwingR) * 0.25;

    this.tailPivot.rotation.z = frame.tailWag;
    this.torsoGroup.updateMatrixWorld(true);

    // 4. Both articulated arms + paws + 10 exact IK-locked fingers
    this.updateArm(this.arms.LH, frame.hands.LH);
    this.updateArm(this.arms.RH, frame.hands.RH);

    // 5. Camera update
    const hx = (frame.hands.LH.palmPos.x + frame.hands.RH.palmPos.x) * 0.5;
    if (this.manualOrbit) {
      this.updateCameraTargets(hx, dt);
      const rate = 1 - Math.exp(-Math.min(0.1, dt) * 14);
      this.camPos.lerp(this.desiredCamPos, rate);
      this.camera.position.copy(this.camPos);
      this.camera.lookAt(this.camTarget);
    } else {
      this.updateCameraTargets(hx, dt);
    }

    this.renderer.render(this.scene, this.camera);
  }

  private updateArm(arm: ArmRig, pose: PianistFrame["hands"]["LH"]): void {
    const sign = arm.side === "LH" ? -1 : 1;

    // Shoulder world position from animated torso
    this._rootWorld.copy(arm.shoulderLocal).applyMatrix4(this.torsoGroup.matrixWorld);

    // Wrist anchor sits right at palm position
    this._palmPos.set(pose.palmPos.x, pose.palmPos.y, pose.palmPos.z);
    this._targetWorld.copy(this._palmPos);

    // Natural outward + downward elbow pole
    this._poleVec.set(sign * 0.72, -0.58, 0.42).normalize();
    solveTwoBoneIK(
      this._rootWorld,
      this._targetWorld,
      this._poleVec,
      8.5,
      8.9,
      this._jointWorld,
    );

    placeBoneMesh(arm.upperArm, this._rootWorld, this._jointWorld);
    arm.elbowJoint.position.copy(this._jointWorld);
    placeBoneMesh(arm.forearm, this._jointWorld, this._targetWorld);
    arm.wristJoint.position.copy(this._targetWorld);

    // Orient palm above keyboard
    arm.palmGroup.position.copy(this._palmPos);
    arm.palmGroup.rotation.set(pose.palmPitch, 0, pose.palmRoll);
    arm.palmGroup.updateMatrixWorld(true);

    // 5 individually IK-solved arched pianist fingers
    for (let i = 0; i < 5; i++) {
      const rig = arm.fingers[i];
      const fTarget = pose.fingers[i];

      this._knuckleWorld
        .set(
          rig.knuckleLocal.x * pose.knuckleSpread,
          rig.knuckleLocal.y,
          rig.knuckleLocal.z,
        )
        .applyMatrix4(arm.palmGroup.matrixWorld);

      _tmpA.set(fTarget.tip.x, fTarget.tip.y, fTarget.tip.z);
      // Upward arch pole gives authentic curved classical-pianist finger posture
      this._fingerPole.set(0, 1.0, 0.16).normalize();
      solveTwoBoneIK(
        this._knuckleWorld,
        _tmpA,
        this._fingerPole,
        rig.baseLen1,
        rig.baseLen2,
        _tmpB,
      );

      placeBoneMesh(rig.proximal, this._knuckleWorld, _tmpB);
      rig.pipJoint.position.copy(_tmpB);
      placeBoneMesh(rig.distal, _tmpB, _tmpA);
      // Fingertip pad center sits slightly above surface so its bottom kisses the exact key point
      rig.tipPad.position.set(_tmpA.x, _tmpA.y + 0.14, _tmpA.z);
    }
  }

  private raycastKey(clientX: number, clientY: number): { midi: number; velocity: number } | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const hits = this.raycaster.intersectObjects(this.keyMeshes, false);
    if (hits.length === 0) return null;
    const midi = hits[0].object.userData?.midi;
    if (typeof midi !== "number") return null;
    return { midi, velocity: 0.78 };
  }

  private handlePointerDown = (e: PointerEvent): void => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    this.isPointerDown = true;
    this.pointerMoved = false;
    this.pointerStartX = e.clientX;
    this.pointerStartY = e.clientY;
    this.activePointerId = e.pointerId;

    const hit = this.raycastKey(e.clientX, e.clientY);
    if (hit) {
      this.pressedMidi = hit.midi;
    } else {
      this.pressedMidi = null;
    }
  };

  private handlePointerMove = (e: PointerEvent): void => {
    if (!this.isPointerDown || e.pointerId !== this.activePointerId) return;
    const dx = e.clientX - this.pointerStartX;
    const dy = e.clientY - this.pointerStartY;
    if (!this.pointerMoved && Math.hypot(dx, dy) > 6) {
      this.pointerMoved = true;
      this.pressedMidi = null;
      if (!this.manualOrbit) {
        // Initialize spherical coordinates from current camera angle cleanly
        const off = new THREE.Vector3().subVectors(this.camPos, this.camTarget);
        this.orbitRadius = Math.max(16, Math.min(72, off.length()));
        this.orbitPhi = Math.acos(Math.max(-0.98, Math.min(0.98, off.y / this.orbitRadius)));
        this.orbitTheta = Math.atan2(off.x, off.z);
        this.desiredCamTarget.copy(this.camTarget);
        this.manualOrbit = true;
        this.callbacks.onManualOrbitChange?.(true);
      }
    }
    if (this.pointerMoved && this.manualOrbit) {
      this.orbitTheta -= dx * 0.0065;
      this.orbitPhi = Math.max(0.24, Math.min(1.42, this.orbitPhi - dy * 0.0065));
      this.pointerStartX = e.clientX;
      this.pointerStartY = e.clientY;
    }
  };

  private handlePointerUp = (e: PointerEvent): void => {
    if (!this.isPointerDown || e.pointerId !== this.activePointerId) return;
    this.isPointerDown = false;
    this.activePointerId = null;
    if (!this.pointerMoved && this.pressedMidi !== null) {
      const midi = this.pressedMidi;
      this.pressedMidi = null;
      this.callbacks.onKeyDown?.(midi, 0.78);
      window.setTimeout(() => {
        if (!this.disposed) this.callbacks.onKeyUp?.(midi);
      }, 280);
    } else {
      this.pressedMidi = null;
    }
  };

  private handleWheel = (e: WheelEvent): void => {
    if (!e.ctrlKey && Math.abs(e.deltaY) < 4) return;
    e.preventDefault();
    if (!this.manualOrbit) {
      const off = new THREE.Vector3().subVectors(this.camPos, this.camTarget);
      this.orbitRadius = Math.max(16, Math.min(72, off.length()));
      this.orbitPhi = Math.acos(Math.max(-0.98, Math.min(0.98, off.y / this.orbitRadius)));
      this.orbitTheta = Math.atan2(off.x, off.z);
      this.desiredCamTarget.copy(this.camTarget);
      this.manualOrbit = true;
      this.callbacks.onManualOrbitChange?.(true);
    }
    this.orbitRadius = Math.max(16, Math.min(72, this.orbitRadius + e.deltaY * 0.04));
  };

  private handleResize(): void {
    if (this.disposed) return;
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  public dispose(): void {
    this.disposed = true;
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener("pointerdown", this.handlePointerDown);
    window.removeEventListener("pointermove", this.handlePointerMove);
    window.removeEventListener("pointerup", this.handlePointerUp);
    window.removeEventListener("pointercancel", this.handlePointerUp);
    dom.removeEventListener("wheel", this.handleWheel);

    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry?.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) m?.dispose();
      }
    });
    for (const tex of this.textures) tex.dispose();
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}
