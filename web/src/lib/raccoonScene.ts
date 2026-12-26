/**
 * Real-time Three.js 3D WebGL scene combining:
 * 1. Lush painterly Nano Banana backdrops on curved panoramic cyclorama (`raccoonEnvironments.ts`)
 * 2. Plush vertex-sculpted raccoon head, cupped ears & ringed tail wrapped in
 *    multi-shell fluffy 3D fur + tailored tuxedo with curved ribbon bow-tie
 * 3. Seamless continuous spline-deformed tuxedo sleeves (zero ball-joint seams!)
 * 4. Real weight-painted MIT-licensed WebXR `SkinnedMesh` human hands
 *    (`/stage/hands/{left,right}.glb`, 25 real bones each, 5 anatomical fingers)
 *    driven with strict rigid zero-stretch 4-phase piano keystroke kinematics.
 */

import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  KEYBOARD_HALF_WIDTH,
  KEY_BACK_Z,
  PIANO_KEYS,
  type PianoKeyGeometry,
} from "./pianoGeometry";
import {
  FINGER_SPECS_BY_HAND,
  WEBXR_HAND_SCALE,
  computeDistalAndDip,
  type FingerGeomSpec,
  type HandSide,
  type PianistFrame,
} from "./pianoFingering";
import {
  RaccoonEnvironmentManager,
  type BackdropId,
  type CameraAngle,
} from "./raccoonEnvironments";
import type { ThemeMode } from "../types";

export interface RaccoonSceneCallbacks {
  onKeyDown?: (midi: number, velocity: number) => void;
  onKeyUp?: (midi: number) => void;
  onManualOrbitChange?: (isManual: boolean) => void;
}

interface WebXrHandRig {
  root: THREE.Group;
  bones: Map<string, THREE.Object3D>;
  ready: boolean;
}

const FINGER_NAMES_BY_HAND: Record<HandSide, readonly [string, string, string, string, string]> = {
  LH: ["pinky-finger", "ring-finger", "middle-finger", "index-finger", "thumb"],
  RH: ["thumb", "index-finger", "middle-finger", "ring-finger", "pinky-finger"],
};

/**
 * Continuous parallel-transport spline-deformed tailored tuxedo sleeve.
 * Replaces rigid shoulder spheres + elbow spheres + cylinders with ONE unbroken
 * organic cloth mesh from inside the torso straight into the French shirt cuff.
 */
class SmoothSleeveMesh {
  public readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly positions: Float32Array;
  private readonly rings = 22;
  private readonly radial = 16;
  private readonly p0 = new THREE.Vector3();
  private readonly p1 = new THREE.Vector3();
  private readonly p2 = new THREE.Vector3();
  private readonly p3 = new THREE.Vector3();
  private readonly curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ]);
  private readonly pt = new THREE.Vector3();
  private readonly tan = new THREE.Vector3();
  private readonly norm = new THREE.Vector3();
  private readonly binorm = new THREE.Vector3();
  private readonly prevTan = new THREE.Vector3();
  private readonly rotQ = new THREE.Quaternion();

  constructor(material: THREE.Material) {
    const vertCount = (this.rings + 1) * (this.radial + 1);
    this.positions = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const indices: number[] = [];

    for (let i = 0; i <= this.rings; i++) {
      for (let j = 0; j <= this.radial; j++) {
        const idx = i * (this.radial + 1) + j;
        uvs[idx * 2] = j / this.radial;
        uvs[idx * 2 + 1] = i / this.rings;
      }
    }
    for (let i = 0; i < this.rings; i++) {
      for (let j = 0; j < this.radial; j++) {
        const a = i * (this.radial + 1) + j;
        const b = a + this.radial + 1;
        indices.push(a, a + 1, b);
        indices.push(a + 1, b + 1, b);
      }
    }

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geometry.setIndex(indices);
    this.mesh = new THREE.Mesh(this.geometry, material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;
  }

  public update(
    chestInside: THREE.Vector3,
    shoulderWorld: THREE.Vector3,
    elbowWorld: THREE.Vector3,
    cuffStart: THREE.Vector3,
  ): void {
    this.p0.copy(chestInside);
    this.p1.copy(shoulderWorld);
    this.p2.copy(elbowWorld);
    this.p3.copy(cuffStart);
    this.curve.points[0].copy(this.p0);
    this.curve.points[1].copy(this.p1);
    this.curve.points[2].copy(this.p2);
    this.curve.points[3].copy(this.p3);

    // Initialize parallel transport frame
    this.curve.getTangentAt(0, this.tan).normalize();
    this.prevTan.copy(this.tan);
    const ref = Math.abs(this.tan.y) > 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0);
    this.norm.crossVectors(this.tan, ref).normalize();
    this.binorm.crossVectors(this.tan, this.norm).normalize();

    for (let i = 0; i <= this.rings; i++) {
      const t = i / this.rings;
      this.curve.getPointAt(t, this.pt);
      this.curve.getTangentAt(t, this.tan).normalize();

      if (i > 0) {
        this.rotQ.setFromUnitVectors(this.prevTan, this.tan);
        this.norm.applyQuaternion(this.rotQ).normalize();
        this.binorm.crossVectors(this.tan, this.norm).normalize();
        this.prevTan.copy(this.tan);
      }

      // Smooth tailored wool taper: plush oval shoulder -> soft elbow -> crisp sleeve cuff
      let rX: number;
      let rY: number;
      if (t < 0.28) {
        const u = t / 0.28;
        const s = u * u * (3 - 2 * u);
        rX = 1.78 + (1.5 - 1.78) * s;
        rY = 1.95 + (1.56 - 1.95) * s;
      } else {
        const u = (t - 0.28) / 0.72;
        const s = u * u * (3 - 2 * u);
        rX = 1.5 + (1.32 - 1.5) * s;
        rY = 1.56 + (1.32 - 1.56) * s;
      }

      for (let j = 0; j <= this.radial; j++) {
        const a = (j / this.radial) * Math.PI * 2;
        const ca = Math.cos(a) * rX;
        const sa = Math.sin(a) * rY;
        const off = (i * (this.radial + 1) + j) * 3;
        this.positions[off] = this.pt.x + this.norm.x * ca + this.binorm.x * sa;
        this.positions[off + 1] = this.pt.y + this.norm.y * ca + this.binorm.y * sa;
        this.positions[off + 2] = this.pt.z + this.norm.z * ca + this.binorm.z * sa;
      }
    }

    (this.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    this.geometry.computeVertexNormals();
  }

  public dispose(): void {
    this.geometry.dispose();
  }
}

interface ArmRig {
  side: HandSide;
  chestInsideLocal: THREE.Vector3;
  shoulderLocal: THREE.Vector3;
  sleeve: SmoothSleeveMesh;
  wristCuff: THREE.Group;
  palmGroup: THREE.Group;
  hand: WebXrHandRig;
}

interface KeyVisual {
  spec: PianoKeyGeometry;
  pivot: THREE.Group;
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
  baseColor: THREE.Color;
  glow: THREE.Mesh;
  glowMat: THREE.MeshBasicMaterial;
}

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function addFurStrokes(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  rng: () => number,
  count: number,
  colors: readonly string[],
  maxLen = 14,
  alpha = 0.22,
): void {
  ctx.save();
  ctx.lineCap = "round";
  ctx.globalAlpha = alpha;
  for (let i = 0; i < count; i++) {
    const x = rng() * w;
    const y = rng() * h;
    const len = 4 + rng() * maxLen;
    const ang = -0.35 + rng() * 0.7 + Math.PI * 0.5;
    ctx.strokeStyle = colors[Math.floor(rng() * colors.length)];
    ctx.lineWidth = 0.8 + rng() * 1.3;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
    ctx.stroke();
  }
  ctx.restore();
}

function gauss(d2: number, sigma: number): number {
  return Math.exp(-d2 / (2 * sigma * sigma));
}

/**
 * Procedural soft hair-strand fur alpha density texture for multi-shell fur.
 * Outer shells progressively thin into delicate fuzzy tufts!
 */
function createFurAlphaTexture(layerNorm: number, seed: number): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(seed + Math.round(layerNorm * 997));

  ctx.clearRect(0, 0, size, size);
  const density = Math.floor(6800 * Math.pow(1.0 - layerNorm * 0.78, 1.35));
  for (let i = 0; i < density; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const r = 1.0 + rng() * (2.6 - layerNorm * 1.2);
    const alpha = (0.62 - layerNorm * 0.34) * (0.6 + rng() * 0.4);
    ctx.fillStyle = `rgba(255,255,255,${alpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(0.55, r), 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}

/**
 * Add fluffy multi-shell extruded fur layers wrapping a sculpted geometry.
 * Adds slight downward gravity droop so the raccoon silhouette feels ultra-soft!
 */
function addPlushFurShells(
  parent: THREE.Object3D,
  sourceGeo: THREE.BufferGeometry,
  colorTex: THREE.CanvasTexture,
  alphaTextures: readonly THREE.CanvasTexture[],
  maxOffset: number,
  tintBase: number,
  tintTip: number,
  droopAmount = 0.05,
): THREE.Mesh[] {
  const meshes: THREE.Mesh[] = [];
  const srcPos = sourceGeo.attributes.position;
  const srcNorm = sourceGeo.attributes.normal;
  const cBase = new THREE.Color(tintBase);
  const cTip = new THREE.Color(tintTip);
  const shellCount = alphaTextures.length;

  for (let s = 1; s <= shellCount; s++) {
    const t = s / shellCount;
    const geo = sourceGeo.clone();
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const off = t * maxOffset;
      pos.setXYZ(
        i,
        srcPos.getX(i) + srcNorm.getX(i) * off,
        srcPos.getY(i) + srcNorm.getY(i) * off - droopAmount * t * t,
        srcPos.getZ(i) + srcNorm.getZ(i) * off,
      );
    }
    pos.needsUpdate = true;

    const col = cBase.clone().lerp(cTip, t);
    const mat = new THREE.MeshStandardMaterial({
      map: colorTex,
      alphaMap: alphaTextures[s - 1],
      color: col,
      roughness: 0.94,
      metalness: 0.0,
      transparent: true,
      alphaTest: 0.06,
      depthWrite: s <= 2,
      opacity: 0.92 - t * 0.34,
    });
    const m = new THREE.Mesh(geo, mat);
    m.receiveShadow = true;
    parent.add(m);
    meshes.push(m);
  }
  return meshes;
}

/** Single continuous vertex-sculpted plush raccoon head facing `-Z` (`u = 0.5` on `-Z`). */
function createSculptedRaccoonHeadGeometry(): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(3.38, 48, 36);
  geo.rotateY(Math.PI / 2);

  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    x *= 1.15;
    y *= 0.94;
    z *= 0.96;

    const cheekDistL = (x + 2.55) ** 2 + (y + 0.95) ** 2 + (z + 1.0) ** 2;
    const cheekDistR = (x - 2.55) ** 2 + (y + 0.95) ** 2 + (z + 1.0) ** 2;
    const cL = gauss(cheekDistL, 1.55);
    const cR = gauss(cheekDistR, 1.55);
    x += (cR - cL) * 0.72;
    y -= (cL + cR) * 0.24;
    z -= (cL + cR) * 0.28;

    const dome = gauss(x * x + (y - 2.05) ** 2 + (z + 1.65) ** 2, 1.9);
    y += dome * 0.25;
    z -= dome * 0.14;

    const eyeSockL = gauss((x + 1.48) ** 2 + (y - 0.36) ** 2 + (z + 2.85) ** 2, 0.85);
    const eyeSockR = gauss((x - 1.48) ** 2 + (y - 0.36) ** 2 + (z + 2.85) ** 2, 0.85);
    z += (eyeSockL + eyeSockR) * 0.26;

    const snoutW = gauss(x * x * 1.1 + (y + 0.82) ** 2 * 1.45 + (z + 2.95) ** 2 * 0.7, 1.32);
    z -= snoutW * 1.36;
    y += snoutW * 0.22;

    const puffL = gauss((x + 0.56) ** 2 + (y + 1.05) ** 2 + (z + 3.85) ** 2, 0.65);
    const puffR = gauss((x - 0.56) ** 2 + (y + 1.05) ** 2 + (z + 3.85) ** 2, 0.65);
    z -= (puffL + puffR) * 0.22;
    y -= (puffL + puffR) * 0.06;

    const chinTaper = gauss(x * x * 0.8 + (y + 2.45) ** 2 + (z + 1.8) ** 2, 1.4);
    z += chinTaper * 0.28;
    y += chinTaper * 0.18;

    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

/** Smooth cupped 3D raccoon shell ear. */
function createCuppedEarGeometry(): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(1.38, 22, 16);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    y = (y + 1.15) * 1.06 - 0.6;
    const hNorm = Math.max(0, Math.min(1, (y + 0.8) / 2.9));
    const widthScale = 1.06 - Math.pow(hNorm, 1.35) * 0.52;
    x *= widthScale;
    z *= 0.34 * (1.0 - hNorm * 0.25);

    const edgeDist = Math.min(
      1,
      (Math.abs(x) / Math.max(0.2, widthScale * 1.3)) ** 2 + (hNorm - 0.42) ** 2 * 1.4,
    );
    if (z < 0) z += (1.0 - edgeDist) * 0.36;
    else z += (1.0 - edgeDist) * 0.18;
    z -= hNorm * hNorm * 0.22;

    pos.setXYZ(i, x, y, z);
  }
  geo.computeVertexNormals();
  return geo;
}

function createRaccoonHeadTexture(): THREE.CanvasTexture {
  const w = 1024;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(7007);

  const baseGrad = ctx.createLinearGradient(0, 0, 0, h);
  baseGrad.addColorStop(0.0, "#686058");
  baseGrad.addColorStop(0.28, "#8e8579");
  baseGrad.addColorStop(0.56, "#aea598");
  baseGrad.addColorStop(1.0, "#756d63");
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, w, h);

  const radialGlow = (
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    a0: string,
    a1: string,
    a2: string,
  ) => {
    const g = ctx.createRadialGradient(cx, cy, rx * 0.12, cx, cy, rx);
    g.addColorStop(0, a0);
    g.addColorStop(0.65, a1);
    g.addColorStop(1, a2);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  radialGlow(w * 0.5, h * 0.62, 165, 110, "rgba(248,243,233,0.96)", "rgba(232,225,212,0.72)", "rgba(232,225,212,0)");
  radialGlow(w * 0.37, h * 0.59, 108, 76, "rgba(244,238,226,0.92)", "rgba(222,214,200,0.58)", "rgba(222,214,200,0)");
  radialGlow(w * 0.63, h * 0.59, 108, 76, "rgba(244,238,226,0.92)", "rgba(222,214,200,0.58)", "rgba(222,214,200,0)");
  radialGlow(w * 0.43, h * 0.35, 62, 28, "rgba(250,245,235,0.92)", "rgba(234,226,214,0.5)", "rgba(234,226,214,0)");
  radialGlow(w * 0.57, h * 0.35, 62, 28, "rgba(250,245,235,0.92)", "rgba(234,226,214,0.5)", "rgba(234,226,214,0)");
  radialGlow(w * 0.365, h * 0.565, 42, 22, "rgba(218,142,134,0.34)", "rgba(218,142,134,0.12)", "rgba(218,142,134,0)");
  radialGlow(w * 0.635, h * 0.565, 42, 22, "rgba(218,142,134,0.34)", "rgba(218,142,134,0.12)", "rgba(218,142,134,0)");

  const maskPatch = (cx: number, cy: number, rx: number, ry: number, rot: number) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rot);
    ctx.scale(1, ry / rx);
    const g = ctx.createRadialGradient(0, 0, rx * 0.25, 0, 0, rx);
    g.addColorStop(0.0, "rgba(22, 18, 17, 0.98)");
    g.addColorStop(0.7, "rgba(32, 26, 24, 0.94)");
    g.addColorStop(0.92, "rgba(52, 44, 39, 0.45)");
    g.addColorStop(1.0, "rgba(52, 44, 39, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };
  maskPatch(w * 0.425, h * 0.465, 82, 50, -0.14);
  maskPatch(w * 0.575, h * 0.465, 82, 50, 0.14);
  maskPatch(w * 0.5, h * 0.485, 50, 28, 0);

  const stripe = ctx.createLinearGradient(0, h * 0.15, 0, h * 0.52);
  stripe.addColorStop(0, "rgba(42, 36, 32, 0)");
  stripe.addColorStop(0.4, "rgba(34, 29, 26, 0.72)");
  stripe.addColorStop(1, "rgba(24, 20, 18, 0.9)");
  ctx.fillStyle = stripe;
  ctx.beginPath();
  ctx.moveTo(w * 0.482, h * 0.16);
  ctx.lineTo(w * 0.518, h * 0.16);
  ctx.lineTo(w * 0.528, h * 0.52);
  ctx.lineTo(w * 0.472, h * 0.52);
  ctx.closePath();
  ctx.fill();

  addFurStrokes(ctx, w, h, rng, 3400, ["#5c544b", "#c8bfb2", "#3a332e", "#e2dacd"], 12, 0.2);
  addFurStrokes(ctx, w, h, rng, 500, ["#1f1a18", "#312925"], 10, 0.14);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRaccoonFurTexture(baseHex: string, lightHex: string, darkHex: string, seed: number): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(seed);
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);
  addFurStrokes(ctx, size, size, rng, 2400, [lightHex, darkHex, baseHex], 14, 0.26);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRaccoonTailTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(9123);

  const bands = 10;
  for (let i = 0; i < bands; i++) {
    const x0 = (i / bands) * w;
    const bw = w / bands;
    const isDark = i % 2 === 1 || i === bands - 1;
    const grad = ctx.createLinearGradient(x0, 0, x0 + bw, 0);
    if (isDark) {
      grad.addColorStop(0, "#24201e");
      grad.addColorStop(0.5, "#161413");
      grad.addColorStop(1, "#24201e");
    } else {
      grad.addColorStop(0, "#938b80");
      grad.addColorStop(0.5, "#bfb7aa");
      grad.addColorStop(1, "#938b80");
    }
    ctx.fillStyle = grad;
    ctx.fillRect(x0 - 2, 0, bw + 4, h);
  }
  addFurStrokes(ctx, w, h, rng, 2600, ["#181615", "#ccc4b7", "#70695f"], 18, 0.24);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createTuxedoWoolTexture(): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(411);

  ctx.fillStyle = "#292c36";
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = "rgba(255,255,255,0.032)";
  ctx.lineWidth = 1;
  for (let i = -size; i < size * 2; i += 6) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + size, size);
    ctx.stroke();
  }
  for (let i = 0; i < 1600; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(255,255,255,0.024)" : "rgba(0,0,0,0.08)";
    ctx.fillRect(rng() * size, rng() * size, 3, 2);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}

function createScoreTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 360;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(888);

  ctx.fillStyle = "#fbfaf6";
  ctx.fillRect(0, 0, w, h);

  const grad = ctx.createLinearGradient(w * 0.46, 0, w * 0.54, 0);
  grad.addColorStop(0, "rgba(0,0,0,0)");
  grad.addColorStop(0.5, "rgba(0,0,0,0.16)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(w * 0.46, 0, w * 0.08, h);

  const drawPage = (offsetX: number, pageW: number) => {
    ctx.fillStyle = "#1a1a18";
    ctx.fillRect(offsetX + pageW * 0.24, 22, pageW * 0.52, 4);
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
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createSoftKeyGlowTexture(): THREE.CanvasTexture {
  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, "rgba(255,255,255,0.95)");
  g.addColorStop(0.5, "rgba(255,255,255,0.42)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHumanSkinTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(31415);

  ctx.fillStyle = "#c98c6b";
  ctx.fillRect(0, 0, size, size);

  // Subtle seamless organic tonal mottling & micro-grain (±4%)
  for (let i = 0; i < 420; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const r = 6 + rng() * 20;
    const warm = rng() > 0.5;
    const color = warm ? "rgba(218, 156, 122, 0.04)" : "rgba(176, 118, 89, 0.04)";
    for (const ox of [-size, 0, size]) {
      for (const oy of [-size, 0, size]) {
        if (x + ox + r < 0 || x + ox - r > size || y + oy + r < 0 || y + oy - r > size) continue;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x + ox, y + oy, r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  for (let i = 0; i < 1800; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(232, 174, 140, 0.035)" : "rgba(148, 96, 70, 0.035)";
    ctx.fillRect(rng() * size, rng() * size, 2, 2);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  return tex;
}

function createRibbonWingGeometry(side: -1 | 1): THREE.ExtrudeGeometry {
  const s = new THREE.Shape();
  s.moveTo(0, -0.24);
  s.bezierCurveTo(side * 0.72, -0.55, side * 1.65, -0.92, side * 2.02, -0.62);
  s.bezierCurveTo(side * 2.25, -0.35, side * 2.22, 0.42, side * 1.98, 0.68);
  s.bezierCurveTo(side * 1.58, 0.95, side * 0.7, 0.55, 0, 0.24);
  s.closePath();
  const g = new THREE.ExtrudeGeometry(s, {
    depth: 0.34,
    bevelEnabled: true,
    bevelSize: 0.12,
    bevelThickness: 0.12,
    bevelSegments: 3,
  });
  g.center();
  return g;
}

function createFluffyTailGeometry(): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, -0.35, 3.0),
    new THREE.Vector3(0, 1.35, 6.2),
    new THREE.Vector3(0, 4.35, 8.2),
    new THREE.Vector3(0, 7.6, 8.4),
  ]);
  const tubularSegs = 28;
  const radialSegs = 16;
  const geo = new THREE.TubeGeometry(curve, tubularSegs, 1.0, radialSegs, false);

  const pos = geo.attributes.position;
  const v = new THREE.Vector3();
  const center = new THREE.Vector3();
  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    curve.getPointAt(t, center);
    const r =
      t > 0.92
        ? (1.0 - (t - 0.92) / 0.08) * 1.42
        : 1.05 + Math.sin(t * Math.PI * 0.92) * 1.12;
    for (let j = 0; j <= radialSegs; j++) {
      const idx = i * (radialSegs + 1) + j;
      v.fromBufferAttribute(pos, idx).sub(center).multiplyScalar(Math.max(0.08, r)).add(center);
      pos.setXYZ(idx, v.x, v.y, v.z);
    }
  }
  geo.computeVertexNormals();
  return geo;
}

// Reusable scratch vectors (zero per-frame allocations)
const _tmpTipCenter = new THREE.Vector3();
const _tmpDipWorld = new THREE.Vector3();
const _tmpPipWorld = new THREE.Vector3();
const _tmpMetaPos = new THREE.Vector3();
const _tmpDir = new THREE.Vector3();
const _tmpSide = new THREE.Vector3();
const _tmpBend = new THREE.Vector3();
const _tmpX = new THREE.Vector3();
const _tmpY = new THREE.Vector3();
const _tmpZ = new THREE.Vector3();
const _tmpMat4 = new THREE.Matrix4();

/** STRICT rigid zero-stretch 2-bone IK solver (`l1`, `l2` NEVER scaled!). */
function solveRigidTwoBoneIK(
  root: THREE.Vector3,
  target: THREE.Vector3,
  pole: THREE.Vector3,
  l1: number,
  l2: number,
  outJoint: THREE.Vector3,
  outBend: THREE.Vector3,
): void {
  _tmpDir.subVectors(target, root);
  const rawDist = _tmpDir.length();
  if (rawDist < 1e-4) {
    outBend.copy(pole).normalize();
    outJoint.copy(root).addScaledVector(outBend, l1 * 0.65);
    return;
  }

  const maxReach = (l1 + l2) * 0.992;
  const minReach = Math.abs(l1 - l2) + 0.05;
  const dist = Math.max(minReach, Math.min(maxReach, rawDist));

  _tmpDir.multiplyScalar(1.0 / rawDist);
  const cosAngle = Math.max(
    -1,
    Math.min(1, (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)),
  );
  const sinAngle = Math.sqrt(Math.max(0, 1 - cosAngle * cosAngle));

  const poleDot = pole.dot(_tmpDir);
  outBend.copy(pole).addScaledVector(_tmpDir, -poleDot);
  if (outBend.lengthSq() < 1e-6) {
    _tmpSide.set(0, 1, 0);
    if (Math.abs(_tmpDir.dot(_tmpSide)) > 0.9) _tmpSide.set(0, 0, 1);
    outBend.crossVectors(_tmpDir, _tmpSide);
  }
  outBend.normalize();

  outJoint
    .copy(root)
    .addScaledVector(_tmpDir, l1 * cosAngle)
    .addScaledVector(outBend, l1 * sinAngle);
}

/**
 * Orient a real WebXR `SkinnedMesh` hand bone:
 * Verified on both `left.glb` and `right.glb`:
 * - `-Z` points forward from parent joint -> child joint
 * - `+Y` points dorsal (top/back of hand)
 * - `+X` completes right-handed basis (`+X` piano rightward on BOTH hands!)
 */
function orientWebXrBone(
  bone: THREE.Object3D | undefined,
  posWorld: THREE.Vector3,
  childWorld: THREE.Vector3,
  dorsalRef: THREE.Vector3,
  scale: number,
): void {
  if (!bone) return;
  _tmpZ.subVectors(posWorld, childWorld);
  if (_tmpZ.lengthSq() < 1e-8) return;
  _tmpZ.normalize();

  _tmpY.copy(dorsalRef).addScaledVector(_tmpZ, -dorsalRef.dot(_tmpZ));
  if (_tmpY.lengthSq() < 1e-6) {
    _tmpY.set(0, 1, 0);
    if (Math.abs(_tmpZ.dot(_tmpY)) > 0.92) _tmpY.set(0, 0, 1);
    _tmpY.addScaledVector(_tmpZ, -_tmpZ.dot(_tmpY));
  }
  _tmpY.normalize();
  _tmpX.crossVectors(_tmpY, _tmpZ).normalize();
  _tmpY.crossVectors(_tmpZ, _tmpX).normalize();

  _tmpMat4.makeBasis(_tmpX, _tmpY, _tmpZ);
  bone.position.copy(posWorld).divideScalar(scale);
  bone.quaternion.setFromRotationMatrix(_tmpMat4);
}

export class RaccoonPianoScene {
  private readonly container: HTMLElement;
  private readonly callbacks: RaccoonSceneCallbacks;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly envRT: THREE.WebGLRenderTarget;
  private readonly resizeObserver: ResizeObserver;
  private readonly envManager: RaccoonEnvironmentManager;
  private readonly gltfLoader = new GLTFLoader();

  private readonly ambientLight: THREE.AmbientLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly fillLight: THREE.DirectionalLight;

  private readonly pianoCaseMat: THREE.MeshPhysicalMaterial;
  private readonly benchMat: THREE.MeshStandardMaterial;
  private readonly keyVisuals: KeyVisual[] = [];
  private readonly keyMeshes: THREE.Mesh[] = [];
  private readonly sustainPedalMesh: THREE.Mesh;
  private readonly rightHindLegPivot = new THREE.Group();
  private readonly rightHindPawPivot = new THREE.Group();

  private readonly torsoGroup = new THREE.Group();
  private readonly headGroup = new THREE.Group();
  private readonly earPivotL = new THREE.Group();
  private readonly earPivotR = new THREE.Group();
  private readonly tailPivot = new THREE.Group();
  private readonly eyelidL: THREE.Mesh;
  private readonly eyelidR: THREE.Mesh;
  private readonly arms: Record<HandSide, ArmRig>;
  private readonly textures: THREE.Texture[] = [];
  private readonly humanSkinMat: THREE.MeshPhysicalMaterial;

  private angle: CameraAngle = "stage";
  private manualOrbit = false;
  private orbitTheta = 0;
  private orbitPhi = 1.1;
  private orbitRadius = 35;
  private readonly camPos = new THREE.Vector3(32.8, 16.8, 2.2);
  private readonly camTarget = new THREE.Vector3(-1.5, 2.2, 6.2);
  private readonly desiredCamPos = new THREE.Vector3(32.8, 16.8, 2.2);
  private readonly desiredCamTarget = new THREE.Vector3(-1.5, 2.2, 6.2);

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private isPointerDown = false;
  private pointerMoved = false;
  private pointerStartX = 0;
  private pointerStartY = 0;
  private activePointerId: number | null = null;
  private pressedMidi: number | null = null;

  private disposed = false;

  private readonly _chestWorld = new THREE.Vector3();
  private readonly _shoulderWorld = new THREE.Vector3();
  private readonly _wristWorld = new THREE.Vector3();
  private readonly _elbowWorld = new THREE.Vector3();
  private readonly _cuffStart = new THREE.Vector3();
  private readonly _poleVec = new THREE.Vector3();
  private readonly _palmPos = new THREE.Vector3();
  private readonly _palmUp = new THREE.Vector3();
  private readonly _thumbDorsal = new THREE.Vector3();
  private readonly _knuckleWorld = new THREE.Vector3();
  private readonly _midKnuckleWorld = new THREE.Vector3();
  private readonly _fingerPole = new THREE.Vector3();
  private readonly _colorTmp = new THREE.Color();

  constructor(
    container: HTMLElement,
    initialTheme: ThemeMode,
    initialBackdrop: BackdropId,
    callbacks: RaccoonSceneCallbacks = {},
  ) {
    this.container = container;
    this.callbacks = callbacks;

    this.scene = new THREE.Scene();
    this.envManager = new RaccoonEnvironmentManager(this.scene);
    this.envManager.setTheme(initialTheme);
    this.envManager.setBackdrop(initialBackdrop);
    const lc = this.envManager.getLightingConfig();

    this.scene.background = new THREE.Color(lc.bg);
    this.scene.fog = new THREE.Fog(lc.fogColor, lc.fogNear, lc.fogFar);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(39, w / h, 0.5, 280);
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
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = lc.exposure;

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRT = pmrem.fromScene(roomEnv, 0.04);
    roomEnv.dispose();
    pmrem.dispose();
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = lc.envIntensity;

    const dom = this.renderer.domElement;
    dom.className = "raccoon-canvas";
    dom.setAttribute("aria-label", "3D suited raccoon playing an 88-key concert grand piano");
    container.appendChild(dom);

    this.ambientLight = new THREE.AmbientLight(0xffffff, lc.ambient);
    this.scene.add(this.ambientLight);

    this.hemiLight = new THREE.HemisphereLight(lc.hemiSky, lc.hemiGround, lc.hemiIntensity);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(lc.keyColor, lc.keyIntensity);
    this.keyLight.position.set(18, 38, 22);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 5;
    this.keyLight.shadow.camera.far = 140;
    const sc = 42;
    this.keyLight.shadow.camera.left = -sc;
    this.keyLight.shadow.camera.right = sc;
    this.keyLight.shadow.camera.top = sc;
    this.keyLight.shadow.camera.bottom = -sc;
    this.keyLight.shadow.bias = -0.0004;
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight(lc.rimColor, lc.rimIntensity);
    this.rimLight.position.set(-28, 24, -22);
    this.scene.add(this.rimLight);

    this.fillLight = new THREE.DirectionalLight(lc.fillColor, lc.fillIntensity);
    this.fillLight.position.set(-18, 14, 28);
    this.scene.add(this.fillLight);

    const scoreTex = createScoreTexture();
    const glowTex = createSoftKeyGlowTexture();
    const headTex = createRaccoonHeadTexture();
    const cheekFurTex = createRaccoonFurTexture("#cfc7b9", "#f4eee2", "#9e9587", 1421);
    const earRimTex = createRaccoonFurTexture("#ebe4d8", "#fbf7ef", "#c2b9aa", 2203);
    const tailTex = createRaccoonTailTexture();
    const suitTex = createTuxedoWoolTexture();
    const skinTex = createHumanSkinTexture();
    const furAlphas = [
      createFurAlphaTexture(0.18, 11),
      createFurAlphaTexture(0.36, 22),
      createFurAlphaTexture(0.55, 33),
      createFurAlphaTexture(0.74, 44),
      createFurAlphaTexture(0.9, 55),
    ];
    this.textures.push(scoreTex, glowTex, headTex, cheekFurTex, earRimTex, tailTex, suitTex, skinTex, ...furAlphas);

    this.pianoCaseMat = new THREE.MeshPhysicalMaterial({
      color: lc.pianoCase,
      roughness: lc.pianoCaseRough,
      metalness: 0.1,
      clearcoat: 0.92,
      clearcoatRoughness: 0.12,
    });
    this.benchMat = new THREE.MeshStandardMaterial({
      color: lc.benchLeather,
      roughness: 0.62,
      metalness: 0.08,
    });
    this.humanSkinMat = new THREE.MeshPhysicalMaterial({
      map: skinTex,
      color: new THREE.Color(0xffffff),
      roughness: 0.56,
      metalness: 0.0,
      sheen: 0.22,
      sheenRoughness: 0.62,
      sheenColor: new THREE.Color(0xe6a686),
      clearcoat: 0.06,
      clearcoatRoughness: 0.45,
    });

    this.sustainPedalMesh = this.buildGrandPiano(scoreTex, glowTex, lc);

    const built = this.buildRaccoonAndRig({
      headTex,
      cheekFurTex,
      earRimTex,
      tailTex,
      suitTex,
      furAlphas,
    });
    this.eyelidL = built.eyelidL;
    this.eyelidR = built.eyelidR;
    this.arms = built.arms;

    // Load genuine MIT-licensed WebXR SkinnedMesh human hands asynchronously
    this.loadWebXrHand("LH", "/stage/hands/left.glb");
    this.loadWebXrHand("RH", "/stage/hands/right.glb");

    dom.addEventListener("pointerdown", this.handlePointerDown);
    window.addEventListener("pointermove", this.handlePointerMove);
    window.addEventListener("pointerup", this.handlePointerUp);
    window.addEventListener("pointercancel", this.handlePointerUp);
    dom.addEventListener("wheel", this.handleWheel, { passive: false });

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private loadWebXrHand(side: HandSide, url: string): void {
    this.gltfLoader.load(
      url,
      (gltf) => {
        if (this.disposed) return;
        const rig = this.arms[side].hand;
        const sceneRoot = gltf.scene;
        rig.root.scale.setScalar(WEBXR_HAND_SCALE);

        sceneRoot.traverse((obj) => {
          if (obj.name) {
            rig.bones.set(obj.name, obj);
          }
          if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
            const sm = obj as THREE.SkinnedMesh;
            sm.material = this.humanSkinMat;
            sm.castShadow = true;
            sm.receiveShadow = true;
            sm.frustumCulled = false;
          }
        });

        rig.root.add(sceneRoot);
        rig.ready = rig.bones.has("wrist") && rig.bones.has("middle-finger-tip");
        this.syncReadyAttr();
      },
      undefined,
      (err) => {
        console.error(`Failed to load WebXR hand ${side} (${url}):`, err);
      },
    );
  }

  private syncReadyAttr(): void {
    const ready =
      this.arms.LH.hand.ready &&
      this.arms.RH.hand.ready &&
      this.envManager.isReady();
    this.renderer.domElement.dataset.assetsReady = ready ? "true" : "false";
  }

  private buildGrandPiano(
    scoreTex: THREE.CanvasTexture,
    glowTex: THREE.CanvasTexture,
    lc: ReturnType<RaccoonEnvironmentManager["getLightingConfig"]>,
  ): THREE.Mesh {
    const piano = new THREE.Group();
    this.scene.add(piano);

    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xd4b264,
      roughness: 0.24,
      metalness: 0.86,
    });
    const spruceMat = new THREE.MeshStandardMaterial({
      color: 0xc29e68,
      roughness: 0.68,
      metalness: 0.02,
    });
    const feltMat = new THREE.MeshStandardMaterial({
      color: 0x7b1a1f,
      roughness: 0.92,
      metalness: 0.0,
    });

    const rimShape = new THREE.Shape();
    rimShape.moveTo(-27.8, -3.5);
    rimShape.lineTo(27.8, -3.5);
    rimShape.lineTo(27.8, -15.5);
    rimShape.bezierCurveTo(27.8, -22.5, 19.5, -24.0, 14.0, -30.5);
    rimShape.bezierCurveTo(8.0, -37.5, -3.0, -42.5, -14.0, -41.5);
    rimShape.bezierCurveTo(-24.0, -40.5, -27.8, -33.0, -27.8, -22.0);
    rimShape.closePath();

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

    const boardGeo = new THREE.ExtrudeGeometry(rimShape, { depth: 0.4, bevelEnabled: false });
    boardGeo.rotateX(Math.PI / 2);
    boardGeo.scale(0.92, 1.0, 0.92);
    const soundboard = new THREE.Mesh(boardGeo, spruceMat);
    soundboard.position.set(0, 1.8, -1.2);
    soundboard.receiveShadow = true;
    piano.add(soundboard);

    const harpPlate = new THREE.Mesh(
      new THREE.BoxGeometry(40, 0.25, 22),
      new THREE.MeshStandardMaterial({ color: 0xb9974d, roughness: 0.42, metalness: 0.72 }),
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

    const lidPivot = new THREE.Group();
    lidPivot.position.set(-27.6, 3.35, 0);
    lidPivot.rotation.z = 0.56;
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

    const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.2, 29.0, 12), brassMat);
    stick.position.set(17.5, 16.5, -16.0);
    stick.rotation.z = 0.34;
    stick.castShadow = true;
    piano.add(stick);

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

    const desk = new THREE.Mesh(new THREE.BoxGeometry(21.0, 7.6, 0.45), this.pianoCaseMat);
    desk.position.set(0, 6.2, -5.2);
    desk.rotation.x = -0.22;
    desk.castShadow = true;
    piano.add(desk);

    const scoreSheet = new THREE.Mesh(
      new THREE.PlaneGeometry(16.8, 6.2),
      new THREE.MeshStandardMaterial({ map: scoreTex, roughness: 0.88 }),
    );
    scoreSheet.position.set(0, 6.28, -4.92);
    scoreSheet.rotation.x = -0.22;
    piano.add(scoreSheet);

    const logo = new THREE.Mesh(new THREE.BoxGeometry(6.2, 0.34, 0.08), brassMat);
    logo.position.set(0, 1.4, -3.08);
    piano.add(logo);

    for (const [lx, lz] of [
      [-23.0, 0.8],
      [23.0, 0.8],
      [-10.0, -34.0],
    ]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(1.45, 0.9, 17.8, 12), this.pianoCaseMat);
      leg.position.set(lx, -11.6, lz);
      leg.castShadow = true;
      const caster = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 0.95, 0.9, 12), brassMat);
      caster.position.set(lx, -20.75, lz);
      piano.add(leg, caster);
    }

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

    const bench = new THREE.Group();
    const benchSeat = new THREE.Mesh(new THREE.BoxGeometry(27.0, 1.9, 10.6), this.benchMat);
    benchSeat.position.set(0, -8.2, 15.6);
    benchSeat.castShadow = true;
    benchSeat.receiveShadow = true;
    const benchFrame = new THREE.Mesh(new THREE.BoxGeometry(25.2, 1.4, 9.2), this.pianoCaseMat);
    benchFrame.position.set(0, -9.8, 15.6);
    bench.add(benchSeat, benchFrame);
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

    const glowGeo = new THREE.PlaneGeometry(0.92, 1.25);
    glowGeo.rotateX(-Math.PI / 2);

    for (const spec of PIANO_KEYS) {
      const pivot = new THREE.Group();
      pivot.position.set(spec.centerX, spec.topY, KEY_BACK_Z);

      const baseColor = new THREE.Color(spec.isBlack ? lc.blackKey : lc.whiteKey);
      const material = new THREE.MeshStandardMaterial({
        color: baseColor.clone(),
        roughness: spec.isBlack ? 0.34 : 0.22,
        metalness: spec.isBlack ? 0.08 : 0.02,
      });

      const mesh = new THREE.Mesh(new THREE.BoxGeometry(spec.width, spec.height, spec.length), material);
      mesh.position.set(0, -spec.height / 2, spec.centerZ - KEY_BACK_Z);
      mesh.castShadow = spec.isBlack;
      mesh.receiveShadow = true;
      mesh.userData = { midi: spec.midi };
      pivot.add(mesh);

      const glowMat = new THREE.MeshBasicMaterial({
        map: glowTex,
        color: lc.rhRing,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const glow = new THREE.Mesh(glowGeo, glowMat);
      glow.position.set(0, 0.026, spec.strikeZ - KEY_BACK_Z);
      pivot.add(glow);

      piano.add(pivot);
      this.keyVisuals.push({ spec, pivot, mesh, material, baseColor, glow, glowMat });
      this.keyMeshes.push(mesh);
    }

    return sustainPedal;
  }

  private buildRaccoonAndRig(tex: {
    headTex: THREE.CanvasTexture;
    cheekFurTex: THREE.CanvasTexture;
    earRimTex: THREE.CanvasTexture;
    tailTex: THREE.CanvasTexture;
    suitTex: THREE.CanvasTexture;
    furAlphas: readonly THREE.CanvasTexture[];
  }): {
    eyelidL: THREE.Mesh;
    eyelidR: THREE.Mesh;
    arms: Record<HandSide, ArmRig>;
  } {
    const suitMat = new THREE.MeshPhysicalMaterial({
      map: tex.suitTex,
      roughness: 0.72,
      metalness: 0.04,
      sheen: 0.45,
      sheenRoughness: 0.8,
      sheenColor: new THREE.Color(0x5b6175),
    });
    const trouserMat = new THREE.MeshPhysicalMaterial({
      color: 0x1c1e26,
      roughness: 0.74,
      sheen: 0.35,
      sheenColor: new THREE.Color(0x4a4f5e),
    });
    const satinMat = new THREE.MeshPhysicalMaterial({
      color: 0x111216,
      roughness: 0.28,
      metalness: 0.18,
      clearcoat: 0.55,
      clearcoatRoughness: 0.26,
    });
    const shirtMat = new THREE.MeshStandardMaterial({
      color: 0xf7f3ea,
      roughness: 0.58,
      metalness: 0.0,
    });
    const bowTieMat = new THREE.MeshPhysicalMaterial({
      color: 0x8a2230,
      roughness: 0.34,
      sheen: 0.85,
      sheenRoughness: 0.38,
      sheenColor: new THREE.Color(0xd96674),
    });
    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xd9b86c,
      roughness: 0.22,
      metalness: 0.88,
    });
    const headMat = new THREE.MeshPhysicalMaterial({
      map: tex.headTex,
      roughness: 0.84,
      sheen: 0.74,
      sheenRoughness: 0.76,
      sheenColor: new THREE.Color(0xded7cb),
    });
    const cheekFurMat = new THREE.MeshPhysicalMaterial({
      map: tex.cheekFurTex,
      roughness: 0.86,
      sheen: 0.72,
      sheenRoughness: 0.78,
      sheenColor: new THREE.Color(0xf4eee2),
    });
    const earOuterMat = new THREE.MeshPhysicalMaterial({
      map: tex.earRimTex,
      roughness: 0.84,
      sheen: 0.7,
      sheenColor: new THREE.Color(0xfbf6ec),
    });
    const earBackMat = new THREE.MeshPhysicalMaterial({
      color: 0x2b2523,
      roughness: 0.86,
      sheen: 0.55,
      sheenColor: new THREE.Color(0x6e625a),
    });
    const earInnerMat = new THREE.MeshStandardMaterial({
      color: 0xc2938c,
      roughness: 0.82,
    });
    const tailMat = new THREE.MeshPhysicalMaterial({
      map: tex.tailTex,
      roughness: 0.86,
      sheen: 0.68,
      sheenRoughness: 0.8,
      sheenColor: new THREE.Color(0xcfc7b8),
    });
    const eyeIrisMat = new THREE.MeshPhysicalMaterial({
      color: 0x6e4226,
      roughness: 0.08,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
    });
    const eyePupilMat = new THREE.MeshPhysicalMaterial({
      color: 0x0e0a08,
      roughness: 0.05,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
    });
    const noseMat = new THREE.MeshPhysicalMaterial({
      color: 0x100e0d,
      roughness: 0.16,
      clearcoat: 1.0,
      clearcoatRoughness: 0.06,
    });
    const lidMat = new THREE.MeshStandardMaterial({
      color: 0x231d1a,
      roughness: 0.85,
    });
    const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const whiskerMat = new THREE.MeshStandardMaterial({ color: 0xf4eee4, roughness: 0.52 });
    const darkFurMat = new THREE.MeshPhysicalMaterial({
      color: 0x38322e,
      roughness: 0.86,
      sheen: 0.6,
      sheenColor: new THREE.Color(0x887d73),
    });

    // Seated firmly on the player's side of the grand piano, facing -Z!
    this.torsoGroup.position.set(0, -4.5, 14.8);
    this.scene.add(this.torsoGroup);

    const torsoProfile = [
      new THREE.Vector2(0.0, -3.0),
      new THREE.Vector2(3.9, -2.85),
      new THREE.Vector2(4.75, -1.0),
      new THREE.Vector2(4.45, 1.85),
      new THREE.Vector2(4.95, 4.9),
      new THREE.Vector2(4.45, 7.65),
      new THREE.Vector2(2.85, 9.2),
      new THREE.Vector2(0.0, 9.35),
    ];
    const torsoGeo = new THREE.LatheGeometry(torsoProfile, 28);
    torsoGeo.scale(1.06, 1.0, 0.86);
    const torsoMesh = new THREE.Mesh(torsoGeo, suitMat);
    torsoMesh.castShadow = true;
    torsoMesh.receiveShadow = true;
    this.torsoGroup.add(torsoMesh);

    const shirtShape = new THREE.Shape();
    shirtShape.moveTo(0, 1.8);
    shirtShape.lineTo(-1.85, 8.85);
    shirtShape.lineTo(1.85, 8.85);
    shirtShape.closePath();
    const shirtFront = new THREE.Mesh(
      new THREE.ExtrudeGeometry(shirtShape, {
        depth: 0.45,
        bevelEnabled: true,
        bevelSize: 0.1,
        bevelThickness: 0.08,
        bevelSegments: 2,
      }),
      shirtMat,
    );
    shirtFront.position.set(0, -0.2, -3.95);
    shirtFront.rotation.x = 0.2;
    this.torsoGroup.add(shirtFront);

    for (const py of [5.1, 3.85]) {
      const stud = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 8), brassMat);
      stud.position.set(0, py, -4.08 + (py - 3.85) * 0.16);
      this.torsoGroup.add(stud);
    }
    const jacketBtn = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.16, 14), brassMat);
    jacketBtn.rotation.x = Math.PI / 2;
    jacketBtn.position.set(0, 1.55, -4.22);
    this.torsoGroup.add(jacketBtn);

    for (const side of [-1, 1] as const) {
      const lapelShape = new THREE.Shape();
      lapelShape.moveTo(0, 1.75);
      lapelShape.lineTo(side * 1.9, 8.95);
      lapelShape.lineTo(side * 3.15, 7.65);
      lapelShape.lineTo(side * 2.15, 5.2);
      lapelShape.lineTo(side * 2.6, 4.9);
      lapelShape.lineTo(side * 0.35, 1.5);
      lapelShape.closePath();
      const lapel = new THREE.Mesh(
        new THREE.ExtrudeGeometry(lapelShape, {
          depth: 0.38,
          bevelEnabled: true,
          bevelSize: 0.08,
          bevelThickness: 0.06,
          bevelSegments: 2,
        }),
        satinMat,
      );
      lapel.position.set(0, -0.2, -4.02);
      lapel.rotation.x = 0.19;
      lapel.castShadow = true;
      this.torsoGroup.add(lapel);
    }

    const sqShape = new THREE.Shape();
    sqShape.moveTo(-0.75, 0);
    sqShape.lineTo(0.75, 0);
    sqShape.lineTo(0.5, 0.68);
    sqShape.lineTo(0.05, 0.42);
    sqShape.lineTo(-0.4, 0.8);
    sqShape.closePath();
    const pocketSq = new THREE.Mesh(
      new THREE.ExtrudeGeometry(sqShape, { depth: 0.12, bevelEnabled: false }),
      shirtMat,
    );
    pocketSq.position.set(2.3, 4.95, -3.96);
    pocketSq.rotation.y = -0.35;
    this.torsoGroup.add(pocketSq);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(2.1, 2.55, 2.9, 20), cheekFurMat);
    neck.position.set(0, 9.65, -0.45);
    neck.rotation.x = 0.12;
    this.torsoGroup.add(neck);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(2.25, 0.42, 14, 28), shirtMat);
    collar.position.set(0, 8.78, -0.52);
    collar.rotation.x = Math.PI / 2 + 0.14;
    this.torsoGroup.add(collar);

    const bowGroup = new THREE.Group();
    bowGroup.position.set(0, 8.22, -3.12);
    bowGroup.rotation.x = -0.18;
    const knot = new THREE.Mesh(new THREE.SphereGeometry(0.52, 14, 12), bowTieMat);
    knot.scale.set(0.92, 1.04, 0.82);
    const wingL = new THREE.Mesh(createRibbonWingGeometry(-1), bowTieMat);
    wingL.position.set(-1.12, 0, 0.08);
    wingL.rotation.y = -0.18;
    const wingR = new THREE.Mesh(createRibbonWingGeometry(1), bowTieMat);
    wingR.position.set(1.12, 0, 0.08);
    wingR.rotation.y = 0.18;
    bowGroup.add(knot, wingL, wingR);
    this.torsoGroup.add(bowGroup);

    for (const side of [-1, 1] as const) {
      const tailCoat = new THREE.Shape();
      tailCoat.moveTo(side * 0.25, 0);
      tailCoat.lineTo(side * 3.2, -0.2);
      tailCoat.bezierCurveTo(side * 3.6, -3.4, side * 3.0, -7.8, side * 1.4, -8.8);
      tailCoat.bezierCurveTo(side * 0.4, -8.4, side * 0.2, -4.4, side * 0.25, 0);
      const tc = new THREE.Mesh(
        new THREE.ExtrudeGeometry(tailCoat, {
          depth: 0.42,
          bevelEnabled: true,
          bevelSize: 0.12,
          bevelThickness: 0.1,
          bevelSegments: 2,
        }),
        suitMat,
      );
      tc.position.set(0, -1.6, 3.65);
      tc.rotation.x = 0.26;
      tc.castShadow = true;
      this.torsoGroup.add(tc);
    }

    for (const side of [-1, 1] as const) {
      const hip = side === 1 ? this.rightHindLegPivot : new THREE.Group();
      hip.position.set(side * 3.0, -1.8, -0.4);
      const thigh = new THREE.Mesh(new THREE.SphereGeometry(2.25, 16, 14), trouserMat);
      thigh.scale.set(0.9, 0.85, 1.55);
      thigh.position.set(0, -0.4, -2.2);
      thigh.castShadow = true;
      hip.add(thigh);
      const knee = new THREE.Mesh(new THREE.SphereGeometry(1.12, 14, 12), trouserMat);
      knee.position.set(0, -0.75, -4.65);
      knee.castShadow = true;
      hip.add(knee);
      const shin = new THREE.Mesh(
        new THREE.CylinderGeometry(1.06, 0.82, side === 1 ? 11.0 : 10.7, 12),
        trouserMat,
      );
      shin.position.set(0, side === 1 ? -5.88 : -6.02, side === 1 ? -6.52 : -5.52);
      shin.rotation.x = side === 1 ? 0.35 : 0.16;
      shin.castShadow = true;
      hip.add(shin);

      const pawContainer = side === 1 ? this.rightHindPawPivot : new THREE.Group();
      pawContainer.position.set(0, side === 1 ? -11.3 : -11.6, side === 1 ? -8.7 : -6.6);
      const hindPaw = new THREE.Mesh(new THREE.SphereGeometry(1.22, 14, 12), darkFurMat);
      hindPaw.scale.set(0.96, 0.58, 1.55);
      pawContainer.add(hindPaw);
      for (let ti = -1; ti <= 1; ti++) {
        const toe = new THREE.Mesh(new THREE.SphereGeometry(0.32, 8, 8), darkFurMat);
        toe.position.set(ti * 0.42, -0.12, -1.62);
        pawContainer.add(toe);
      }
      hip.add(pawContainer);
      this.torsoGroup.add(hip);
    }

    // Fluffy plush 5-ring raccoon tail WITH multi-shell soft fur halo!
    this.tailPivot.position.set(0, -2.2, 4.1);
    const tailGeo = createFluffyTailGeometry();
    const tailMesh = new THREE.Mesh(tailGeo, tailMat);
    tailMesh.castShadow = true;
    this.tailPivot.add(tailMesh);
    addPlushFurShells(this.tailPivot, tailGeo, tex.tailTex, tex.furAlphas, 0.34, 0xbab3a6, 0xf2ebe0, 0.08);
    this.torsoGroup.add(this.tailPivot);

    // SINGLE CONTINUOUS VERTEX-SCULPTED RACCOON HEAD + MULTI-SHELL SOFT FLUFFY FUR!
    this.headGroup.position.set(0, 11.95, -0.95);
    this.torsoGroup.add(this.headGroup);

    const headGeo = createSculptedRaccoonHeadGeometry();
    const cranium = new THREE.Mesh(headGeo, headMat);
    cranium.castShadow = true;
    cranium.receiveShadow = true;
    this.headGroup.add(cranium);
    addPlushFurShells(this.headGroup, headGeo, tex.headTex, tex.furAlphas, 0.28, 0xcac3b6, 0xfffaf2, 0.05);

    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.54, 18, 14), noseMat);
    nose.position.set(0, -0.46, -4.46);
    nose.scale.set(1.24, 0.86, 0.82);
    nose.castShadow = true;
    this.headGroup.add(nose);

    for (const side of [-1, 1] as const) {
      for (let wi = 0; wi < 3; wi++) {
        const yOff = -0.78 - wi * 0.24;
        const spreadY = (wi - 1) * -0.26;
        const wCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(side * 0.85, yOff, -3.72),
          new THREE.Vector3(side * 2.18, yOff + spreadY * 0.35, -3.56),
          new THREE.Vector3(side * 3.22, yOff + spreadY - 0.14, -3.08),
        ]);
        this.headGroup.add(new THREE.Mesh(new THREE.TubeGeometry(wCurve, 10, 0.032, 5, false), whiskerMat));
      }
    }

    const createEye = (side: -1 | 1): THREE.Mesh => {
      const ex = side * 1.44;
      const ey = 0.42;
      const ez = -2.84;
      const iris = new THREE.Mesh(new THREE.SphereGeometry(0.74, 20, 16), eyeIrisMat);
      iris.position.set(ex, ey, ez);
      iris.scale.set(1.0, 1.08, 0.84);
      this.headGroup.add(iris);

      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.53, 16, 14), eyePupilMat);
      pupil.position.set(ex, ey, ez - 0.17);
      pupil.scale.set(1.0, 1.06, 0.84);
      this.headGroup.add(pupil);

      const glint1 = new THREE.Mesh(new THREE.SphereGeometry(0.24, 12, 10), glintMat);
      glint1.position.set(ex + side * 0.17, ey + 0.26, ez - 0.58);
      const glint2 = new THREE.Mesh(new THREE.SphereGeometry(0.11, 10, 8), glintMat);
      glint2.position.set(ex - side * 0.17, ey - 0.18, ez - 0.58);
      this.headGroup.add(glint1, glint2);

      const lid = new THREE.Mesh(
        new THREE.SphereGeometry(0.78, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.56),
        lidMat,
      );
      lid.position.set(ex, ey, ez);
      lid.rotation.x = -0.92;
      lid.visible = false;
      this.headGroup.add(lid);
      return lid;
    };
    const eyelidL = createEye(-1);
    const eyelidR = createEye(1);

    // Cupped 3D shell ears WITH fluffy fur halo!
    const cuppedEarGeo = createCuppedEarGeometry();
    const buildEar = (side: -1 | 1): THREE.Group => {
      const g = new THREE.Group();
      const shell = new THREE.Mesh(cuppedEarGeo, earOuterMat);
      shell.castShadow = true;
      g.add(shell);
      addPlushFurShells(g, cuppedEarGeo, tex.earRimTex, tex.furAlphas.slice(0, 4), 0.19, 0xd8d0c4, 0xfffbf4, 0.03);
      const backCup = new THREE.Mesh(cuppedEarGeo, earBackMat);
      backCup.scale.set(0.84, 0.84, 0.72);
      backCup.position.set(0, -0.06, 0.18);
      const innerHollow = new THREE.Mesh(cuppedEarGeo, earInnerMat);
      innerHollow.scale.set(0.68, 0.72, 0.55);
      innerHollow.position.set(0, -0.08, -0.18);
      g.add(backCup, innerHollow);
      g.rotation.set(0.08, side * 0.36, side * -0.36);
      return g;
    };
    this.earPivotL.position.set(-2.35, 2.55, 0.25);
    this.earPivotL.add(buildEar(-1));
    this.earPivotR.position.set(2.35, 2.55, 0.25);
    this.earPivotR.add(buildEar(1));
    this.headGroup.add(this.earPivotL, this.earPivotR);

    // Seamless Spline-Deformed Tuxedo Sleeves + Crisp French Cuffs + Real WebXR SkinnedMesh Hands!
    const buildArmRig = (side: HandSide): ArmRig => {
      const sign = side === "LH" ? -1 : 1;
      const sleeve = new SmoothSleeveMesh(suitMat);
      this.scene.add(sleeve.mesh);

      const wristCuff = new THREE.Group();
      const sleeveCap = new THREE.Mesh(new THREE.CylinderGeometry(1.0, 1.0, 0.68, 24), suitMat);
      sleeveCap.rotation.x = Math.PI / 2;
      sleeveCap.scale.set(1.44, 1.36, 1.0);
      sleeveCap.position.set(0, -0.1, 1.96);
      const cuffBand = new THREE.Mesh(new THREE.CylinderGeometry(1.0, 1.0, 1.46, 24), shirtMat);
      cuffBand.rotation.x = Math.PI / 2;
      cuffBand.scale.set(1.34, 0.96, 1.0);
      cuffBand.position.set(0, -0.12, 1.04);
      const cufflink = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.22, 14), brassMat);
      cufflink.rotation.z = Math.PI / 2;
      cufflink.position.set(sign * 1.36, -0.12, 1.08);
      wristCuff.add(sleeveCap, cuffBand, cufflink);
      this.scene.add(wristCuff);

      const palmGroup = new THREE.Group();
      this.scene.add(palmGroup);

      const handRoot = new THREE.Group();
      this.scene.add(handRoot);

      return {
        side,
        chestInsideLocal: new THREE.Vector3(sign * 2.1, 6.0, -0.3),
        shoulderLocal: new THREE.Vector3(sign * 4.55, 6.1, -0.45),
        sleeve,
        wristCuff,
        palmGroup,
        hand: { root: handRoot, bones: new Map(), ready: false },
      };
    };

    const arms: Record<HandSide, ArmRig> = {
      LH: buildArmRig("LH"),
      RH: buildArmRig("RH"),
    };

    return { eyelidL, eyelidR, arms };
  }

  private applyLightingConfig(): void {
    const lc = this.envManager.getLightingConfig();
    (this.scene.background as THREE.Color).setHex(lc.bg);
    if (this.scene.fog instanceof THREE.Fog) {
      this.scene.fog.color.setHex(lc.fogColor);
      this.scene.fog.near = lc.fogNear;
      this.scene.fog.far = lc.fogFar;
    }
    this.ambientLight.intensity = lc.ambient;
    this.hemiLight.color.setHex(lc.hemiSky);
    this.hemiLight.groundColor.setHex(lc.hemiGround);
    this.hemiLight.intensity = lc.hemiIntensity;
    this.keyLight.color.setHex(lc.keyColor);
    this.keyLight.intensity = lc.keyIntensity;
    this.rimLight.color.setHex(lc.rimColor);
    this.rimLight.intensity = lc.rimIntensity;
    this.fillLight.color.setHex(lc.fillColor);
    this.fillLight.intensity = lc.fillIntensity;
    this.renderer.toneMappingExposure = lc.exposure;
    this.scene.environmentIntensity = lc.envIntensity;
    this.pianoCaseMat.color.setHex(lc.pianoCase);
    this.benchMat.color.setHex(lc.benchLeather);

    for (const kv of this.keyVisuals) {
      kv.baseColor.setHex(kv.spec.isBlack ? lc.blackKey : lc.whiteKey);
    }
  }

  public setTheme(theme: ThemeMode): void {
    this.envManager.setTheme(theme);
    this.applyLightingConfig();
  }

  public setBackdrop(backdrop: BackdropId): void {
    this.envManager.setBackdrop(backdrop);
    this.applyLightingConfig();
  }

  public setCameraPreset(angle: CameraAngle): void {
    this.angle = angle;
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

    switch (this.angle) {
      case "hands": {
        const hx = Math.max(-18, Math.min(18, handCenterX));
        this.desiredCamPos.set(hx * 0.45, 17.6, 12.2);
        this.desiredCamTarget.set(hx * 0.65, 0.35, 0.45);
        break;
      }
      case "overhead": {
        this.desiredCamPos.set(0, 41.5, 3.0);
        this.desiredCamTarget.set(0, 0.0, 2.2);
        break;
      }
      case "side": {
        this.desiredCamPos.set(-34.5, 13.8, 10.5);
        this.desiredCamTarget.set(-1.5, 1.2, 4.5);
        break;
      }
      case "stage":
      default: {
        this.desiredCamPos.set(32.8, 16.8, 2.2);
        this.desiredCamTarget.set(-1.5, 2.2, 6.2);
        break;
      }
    }

    const rate = dt >= 1 ? 1 : 1 - Math.exp(-dt * 5.2);
    this.camPos.lerp(this.desiredCamPos, rate);
    this.camTarget.lerp(this.desiredCamTarget, rate);
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camTarget);
  }

  public render(frame: PianistFrame, dt: number, timeSec: number, reducedMotion: boolean): void {
    if (this.disposed) return;
    const lc = this.envManager.getLightingConfig();

    this.envManager.update(timeSec, frame.energy, reducedMotion);
    if (this.renderer.domElement.dataset.assetsReady !== "true") {
      this.syncReadyAttr();
    }

    for (let i = 0; i < this.keyVisuals.length; i++) {
      const kv = this.keyVisuals[i];
      const dep = frame.keyDepressions[i];
      const owner = frame.keyHandOwner[i];
      kv.pivot.rotation.x = dep * kv.spec.maxDipRad;

      if (owner === 1) {
        this._colorTmp.setHex(kv.spec.isBlack ? lc.rhBlack : lc.rhWhite);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.18));
        kv.glowMat.color.setHex(lc.rhRing);
        kv.glowMat.opacity = Math.min(1, dep * 1.15) * lc.ringOpacity * 0.72;
      } else if (owner === 2) {
        this._colorTmp.setHex(kv.spec.isBlack ? lc.lhBlack : lc.lhWhite);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.18));
        kv.glowMat.color.setHex(lc.lhRing);
        kv.glowMat.opacity = Math.min(1, dep * 1.15) * lc.ringOpacity * 0.72;
      } else if (owner === 3) {
        this._colorTmp.setHex(lc.userKey);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.18));
        kv.glowMat.color.setHex(lc.rhRing);
        kv.glowMat.opacity = Math.min(1, dep * 1.15) * lc.ringOpacity * 0.72;
      } else {
        kv.material.color.copy(kv.baseColor);
        kv.glowMat.opacity = 0;
      }
    }

    this.sustainPedalMesh.rotation.x = frame.sustainPedal * 0.24;
    this.rightHindPawPivot.rotation.x = frame.sustainPedal * 0.22;
    this.rightHindPawPivot.position.y = -11.3 - frame.sustainPedal * 0.65;

    this.torsoGroup.position.set(frame.torsoX, -4.5, 14.8);
    this.torsoGroup.rotation.set(-frame.torsoLean, frame.torsoYaw, 0);
    this.headGroup.rotation.set(-frame.headPitch, frame.headYaw, frame.headTilt);

    const showLid = frame.blink > 0.03;
    const lidRotX = -0.92 + frame.blink * 1.5;
    this.eyelidL.visible = showLid;
    this.eyelidR.visible = showLid;
    this.eyelidL.rotation.x = lidRotX;
    this.eyelidR.rotation.x = lidRotX;

    this.earPivotL.rotation.z = frame.earSwingL;
    this.earPivotR.rotation.z = frame.earSwingR;
    this.earPivotL.rotation.x = Math.abs(frame.earSwingL) * 0.22;
    this.earPivotR.rotation.x = Math.abs(frame.earSwingR) * 0.22;

    this.tailPivot.rotation.z = frame.tailWag;
    this.torsoGroup.updateMatrixWorld(true);

    this.updateArm(this.arms.LH, frame.hands.LH);
    this.updateArm(this.arms.RH, frame.hands.RH);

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
    const specs = FINGER_SPECS_BY_HAND[arm.side];
    const fingerNames = FINGER_NAMES_BY_HAND[arm.side];

    this._chestWorld.copy(arm.chestInsideLocal).applyMatrix4(this.torsoGroup.matrixWorld);
    this._shoulderWorld.copy(arm.shoulderLocal).applyMatrix4(this.torsoGroup.matrixWorld);
    this._palmPos.set(pose.palmPos.x, pose.palmPos.y, pose.palmPos.z);

    arm.palmGroup.position.copy(this._palmPos);
    arm.palmGroup.rotation.set(pose.palmPitch, 0, pose.palmRoll);
    arm.palmGroup.updateMatrixWorld(true);

    // Exact WebXR wrist position matched to middle MCP offset (`4.12` total distance!)
    this._wristWorld.set(0.0, 0.08, 2.8).applyMatrix4(arm.palmGroup.matrixWorld);

    this._poleVec.set(sign * 0.72, -0.58, 0.42).normalize();
    solveRigidTwoBoneIK(
      this._shoulderWorld,
      this._wristWorld,
      this._poleVec,
      8.6,
      8.9,
      this._elbowWorld,
      _tmpBend,
    );

    // Seamless continuous tuxedo sleeve from inside chest -> shoulder -> elbow -> cuff!
    _tmpDir.subVectors(this._elbowWorld, this._wristWorld).normalize();
    this._cuffStart.copy(this._wristWorld).addScaledVector(_tmpDir, 1.96);
    arm.sleeve.update(this._chestWorld, this._shoulderWorld, this._elbowWorld, this._cuffStart);

    // Crisp white French shirt cuff + gold cufflink aligned directly around real human wrist
    arm.wristCuff.position.copy(this._wristWorld);
    arm.wristCuff.lookAt(this._elbowWorld);

    if (!arm.hand.ready) return;

    const bones = arm.hand.bones;
    const scale = WEBXR_HAND_SCALE;
    const thumbSign = arm.side === "RH" ? -1 : 1;

    this._palmUp.set(0, 1, 0).applyQuaternion(arm.palmGroup.quaternion).normalize();
    this._thumbDorsal
      .set(thumbSign * 0.48, 0.85, -0.18)
      .applyQuaternion(arm.palmGroup.quaternion)
      .normalize();

    // Pose wrist root pointing toward middle knuckle
    const midSpec = specs[2];
    this._midKnuckleWorld
      .set(midSpec.knuckleX * pose.knuckleSpread, midSpec.knuckleY, midSpec.knuckleZ)
      .applyMatrix4(arm.palmGroup.matrixWorld);
    orientWebXrBone(bones.get("wrist"), this._wristWorld, this._midKnuckleWorld, this._palmUp, scale);

    // Pose all 5 real WebXR SkinnedMesh human digits (25 flat bones total!)
    for (let i = 0; i < 5; i++) {
      const fName = fingerNames[i];
      const sp: FingerGeomSpec = specs[i];
      const fTarget = pose.fingers[i];

      this._knuckleWorld
        .set(sp.knuckleX * pose.knuckleSpread, sp.knuckleY, sp.knuckleZ)
        .applyMatrix4(arm.palmGroup.matrixWorld);

      const rTip = sp.radius * 0.68;
      // Zero-gap contact: fleshy tip center kisses exact key surface!
      _tmpTipCenter.set(fTarget.tip.x, fTarget.tip.y + rTip * 0.65, fTarget.tip.z);

      const { dip } = computeDistalAndDip(
        { x: _tmpTipCenter.x, y: _tmpTipCenter.y, z: _tmpTipCenter.z },
        { x: this._knuckleWorld.x, y: this._knuckleWorld.y, z: this._knuckleWorld.z },
        sp,
        fTarget.pressBlend,
        fTarget.strikeImpulse,
      );
      _tmpDipWorld.set(dip.x, dip.y, dip.z);

      if (sp.isThumb) {
        this._fingerPole.set(thumbSign * 0.62, 0.72, -0.32).normalize();
      } else {
        this._fingerPole.set(0.0, 0.88, -0.47).normalize();
      }

      solveRigidTwoBoneIK(
        this._knuckleWorld,
        _tmpDipWorld,
        this._fingerPole,
        sp.len1,
        sp.len2,
        _tmpPipWorld,
        _tmpBend,
      );

      if (sp.isThumb) {
        // Thumb bones: CMC (knuckleWorld) -> MCP (pipWorld) -> IP (dipWorld) -> tip
        orientWebXrBone(bones.get("thumb-metacarpal"), this._knuckleWorld, _tmpPipWorld, this._thumbDorsal, scale);
        orientWebXrBone(bones.get("thumb-phalanx-proximal"), _tmpPipWorld, _tmpDipWorld, this._thumbDorsal, scale);
        orientWebXrBone(bones.get("thumb-phalanx-distal"), _tmpDipWorld, _tmpTipCenter, this._thumbDorsal, scale);
        const tipBone = bones.get("thumb-tip");
        if (tipBone) {
          tipBone.position.copy(_tmpTipCenter).divideScalar(scale);
          tipBone.quaternion.copy(bones.get("thumb-phalanx-distal")!.quaternion);
        }
      } else {
        // Non-thumb metacarpal sits ~33% along ray from wrist -> MCP knuckle
        _tmpMetaPos.copy(this._wristWorld).lerp(this._knuckleWorld, 0.33);
        orientWebXrBone(bones.get(`${fName}-metacarpal`), _tmpMetaPos, this._knuckleWorld, this._palmUp, scale);
        orientWebXrBone(bones.get(`${fName}-phalanx-proximal`), this._knuckleWorld, _tmpPipWorld, this._palmUp, scale);
        orientWebXrBone(bones.get(`${fName}-phalanx-intermediate`), _tmpPipWorld, _tmpDipWorld, this._palmUp, scale);
        orientWebXrBone(bones.get(`${fName}-phalanx-distal`), _tmpDipWorld, _tmpTipCenter, this._palmUp, scale);
        const tipBone = bones.get(`${fName}-tip`);
        if (tipBone) {
          tipBone.position.copy(_tmpTipCenter).divideScalar(scale);
          tipBone.quaternion.copy(bones.get(`${fName}-phalanx-distal`)!.quaternion);
        }
      }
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
    this.pressedMidi = hit ? hit.midi : null;
  };

  private handlePointerMove = (e: PointerEvent): void => {
    if (!this.isPointerDown || e.pointerId !== this.activePointerId) return;
    const dx = e.clientX - this.pointerStartX;
    const dy = e.clientY - this.pointerStartY;
    if (!this.pointerMoved && Math.hypot(dx, dy) > 6) {
      this.pointerMoved = true;
      this.pressedMidi = null;
      if (!this.manualOrbit) {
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

    this.arms.LH.sleeve.dispose();
    this.arms.RH.sleeve.dispose();
    this.envManager.dispose();
    this.envRT.dispose();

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
