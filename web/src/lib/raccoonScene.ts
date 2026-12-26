/**
 * Real-time Three.js 3D WebGL scene featuring a charming stylized raccoon in a
 * tailored tuxedo performing on an 88-key Concert Grand Piano.
 *
 * All 88 keys, all 10 articulated rigid-bone raccoon fingers (with plush furry
 * pads & curved ivory claws), and `pianoFingering.ts` share the exact same
 * geometry single source of truth — zero rubber stretching, zero key drift.
 */

import * as THREE from "three";
import {
  KEYBOARD_HALF_WIDTH,
  KEY_BACK_Z,
  PIANO_KEYS,
  type PianoKeyGeometry,
} from "./pianoGeometry";
import {
  FINGER_SPECS_BY_HAND,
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

interface FingerRig {
  spec: FingerGeomSpec;
  knuckleLocal: THREE.Vector3;
  proximal: THREE.Mesh;
  pipJoint: THREE.Mesh;
  distalGroup: THREE.Group;
}

interface ArmRig {
  side: HandSide;
  shoulderLocal: THREE.Vector3;
  upperArm: THREE.Mesh;
  elbowJoint: THREE.Mesh;
  forearm: THREE.Mesh;
  wristCuff: THREE.Group;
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
    ctx.lineWidth = 0.9 + rng() * 1.4;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * SphereGeometry with `rotation.y = +PI/2` places u = 0.5 dead-center on `-Z`
 * (front face toward the piano) and hides the UV seam at `+Z` (back of head).
 */
function createRaccoonHeadTexture(): THREE.CanvasTexture {
  const w = 1024;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(7007);

  // Soft warm silver-taupe base fur
  const baseGrad = ctx.createLinearGradient(0, 0, 0, h);
  baseGrad.addColorStop(0.0, "#756e65");
  baseGrad.addColorStop(0.28, "#8c8478");
  baseGrad.addColorStop(0.56, "#a49c90");
  baseGrad.addColorStop(1.0, "#6c655c");
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, w, h);

  // Lighter silver-cream cheeks & muzzle frame centered at u = 0.5
  const cheek = (cx: number, cy: number, rx: number, ry: number, alpha: number) => {
    const g = ctx.createRadialGradient(cx, cy, rx * 0.1, cx, cy, rx);
    g.addColorStop(0, `rgba(242, 236, 224, ${alpha})`);
    g.addColorStop(0.68, `rgba(222, 214, 200, ${alpha * 0.65})`);
    g.addColorStop(1, "rgba(222, 214, 200, 0)");
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  // Bright creamy cheek ruffs & forehead highlight brow arcs framing the bandit mask
  cheek(w * 0.5, h * 0.64, 175, 118, 0.92);
  cheek(w * 0.38, h * 0.6, 95, 76, 0.85);
  cheek(w * 0.62, h * 0.6, 95, 76, 0.85);
  cheek(w * 0.43, h * 0.33, 66, 32, 0.9);
  cheek(w * 0.57, h * 0.33, 66, 32, 0.9);

  // Signature espresso-black bandit eye mask (soft feathered oval patches)
  const maskPatch = (cx: number, cy: number, rx: number, ry: number, rot: number) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rot);
    ctx.scale(1, ry / rx);
    const g = ctx.createRadialGradient(0, 0, rx * 0.25, 0, 0, rx);
    g.addColorStop(0.0, "rgba(22, 19, 18, 0.98)");
    g.addColorStop(0.72, "rgba(28, 24, 22, 0.95)");
    g.addColorStop(0.92, "rgba(44, 38, 34, 0.52)");
    g.addColorStop(1.0, "rgba(44, 38, 34, 0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  // Left & right eye mask lobes connected gently across nose bridge
  maskPatch(w * 0.425, h * 0.455, 86, 56, -0.18);
  maskPatch(w * 0.575, h * 0.455, 86, 56, 0.18);
  maskPatch(w * 0.5, h * 0.485, 56, 34, 0);

  // Dark central forehead stripe running upward between the cream eyebrows
  const stripe = ctx.createLinearGradient(0, h * 0.14, 0, h * 0.52);
  stripe.addColorStop(0, "rgba(38, 33, 30, 0)");
  stripe.addColorStop(0.35, "rgba(32, 28, 25, 0.78)");
  stripe.addColorStop(1, "rgba(22, 19, 18, 0.95)");
  ctx.fillStyle = stripe;
  ctx.beginPath();
  ctx.moveTo(w * 0.48, h * 0.15);
  ctx.lineTo(w * 0.52, h * 0.15);
  ctx.lineTo(w * 0.532, h * 0.52);
  ctx.lineTo(w * 0.468, h * 0.52);
  ctx.closePath();
  ctx.fill();

  // Tactile dappled fur strokes across entire head
  addFurStrokes(ctx, w, h, rng, 2800, ["#5e574e", "#b8afa2", "#3a342f", "#d7cfc2"], 13, 0.19);
  // Subtle dark fur sheen right over mask edges so it looks painted in fur, not stickers
  addFurStrokes(ctx, w, h, rng, 420, ["#1d1917", "#2b2522"], 11, 0.14);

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
  addFurStrokes(ctx, size, size, rng, 2200, [lightHex, darkHex, baseHex], 15, 0.25);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createRaccoonPawTexture(): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(3311);

  // Soft velvety charcoal-brown raccoon paw fur with frosty silver guard hairs
  const g = ctx.createLinearGradient(0, 0, 0, size);
  g.addColorStop(0.0, "#2f2a27");
  g.addColorStop(0.45, "#423b36");
  g.addColorStop(0.82, "#544c45");
  g.addColorStop(1.0, "#6b6258");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);

  addFurStrokes(ctx, size, size, rng, 3200, ["#221e1b", "#6e645b", "#92877a"], 14, 0.3);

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

  // TubeGeometry runs U = 0 (tail base) -> U = 1 (tail tip): paint 5 crisp alternating rings
  const bands = 10;
  for (let i = 0; i < bands; i++) {
    const x0 = (i / bands) * w;
    const bw = w / bands;
    const isDark = i % 2 === 1 || i === bands - 1;
    const grad = ctx.createLinearGradient(x0, 0, x0 + bw, 0);
    if (isDark) {
      grad.addColorStop(0, "#24201e");
      grad.addColorStop(0.5, "#171514");
      grad.addColorStop(1, "#24201e");
    } else {
      grad.addColorStop(0, "#8f887d");
      grad.addColorStop(0.5, "#b7afa2");
      grad.addColorStop(1, "#8f887d");
    }
    ctx.fillStyle = grad;
    ctx.fillRect(x0 - 2, 0, bw + 4, h);
  }
  addFurStrokes(ctx, w, h, rng, 2400, ["#181615", "#c8c0b3", "#6d665d"], 18, 0.22);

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

  // Fine diagonal twill worsted-wool weave
  ctx.strokeStyle = "rgba(255,255,255,0.035)";
  ctx.lineWidth = 1;
  for (let i = -size; i < size * 2; i += 6) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + size, size);
    ctx.stroke();
  }
  for (let i = 0; i < 1600; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(255,255,255,0.025)" : "rgba(0,0,0,0.08)";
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

/**
 * Smooth organic tapered phalanx segment extending along +Y from y=0 to y=length.
 * Zero harsh cylinder caps!
 */
function createTaperedPhalanxGeometry(
  length: number,
  rBase: number,
  rTip: number,
  isDistal: boolean,
): THREE.LatheGeometry {
  const pts: THREE.Vector2[] = isDistal
    ? [
        new THREE.Vector2(0.0, 0.0),
        new THREE.Vector2(rBase * 0.88, length * 0.04),
        new THREE.Vector2(rBase * 1.0, length * 0.2),
        new THREE.Vector2(rBase * 0.96, length * 0.45),
        new THREE.Vector2(rTip * 1.05, length * 0.72), // soft plump fleshy tip bulb
        new THREE.Vector2(rTip * 0.96, length * 0.88),
        new THREE.Vector2(rTip * 0.62, length * 0.97),
        new THREE.Vector2(0.0, length * 1.03),
      ]
    : [
        new THREE.Vector2(0.0, -rBase * 0.14),
        new THREE.Vector2(rBase * 0.92, length * 0.03),
        new THREE.Vector2(rBase * 1.12, length * 0.2),
        new THREE.Vector2(rBase * 1.04, length * 0.5),
        new THREE.Vector2(rTip * 1.02, length * 0.82),
        new THREE.Vector2(rTip * 0.92, length * 0.98),
        new THREE.Vector2(0.0, length * 1.06),
      ];
  return new THREE.LatheGeometry(pts, 14);
}

/**
 * Sculpted curved ivory-horn raccoon nail/claw tapered smoothly from base to neat tip.
 * Built along +Y (forward past fingertip) curling gently toward -Z (palmar/downward).
 */
function createCurvedClawGeometry(baseR: number, clawLen: number): THREE.BufferGeometry {
  const segs = 12;
  const radial = 10;
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, clawLen * 0.36, baseR * 0.16),
    new THREE.Vector3(0, clawLen * 0.72, -clawLen * 0.08),
    new THREE.Vector3(0, clawLen * 1.0, -clawLen * 0.34),
  ]);
  const geo = new THREE.BufferGeometry();
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const center = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const right = new THREE.Vector3(1, 0, 0);
  const up = new THREE.Vector3();

  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    curve.getPointAt(t, center);
    curve.getTangentAt(t, tan).normalize();
    up.crossVectors(right, tan).normalize();

    const taper = Math.max(0.06, Math.pow(1 - t * 0.88, 0.65));
    const rx = baseR * taper * 1.05;
    const rz = baseR * taper * 0.74;

    for (let j = 0; j <= radial; j++) {
      const a = (j / radial) * Math.PI * 2;
      const cx = Math.cos(a) * rx;
      const cz = Math.sin(a) * rz;
      positions.push(
        center.x + right.x * cx + up.x * cz,
        center.y + right.y * cx + up.y * cz,
        center.z + right.z * cx + up.z * cz,
      );
      uvs.push(t, j / radial);
    }
  }

  for (let i = 0; i < segs; i++) {
    for (let j = 0; j < radial; j++) {
      const a = i * (radial + 1) + j;
      const b = a + radial + 1;
      indices.push(a, b, a + 1);
      indices.push(a + 1, b, b + 1);
    }
  }

  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Smooth tapered wool sleeve extending along +Y from -0.5 to +0.5 (scales by segment length). */
function createTaperedSleeveGeometry(rBottom: number, rTop: number): THREE.LatheGeometry {
  const pts = [
    new THREE.Vector2(0.0, -0.52),
    new THREE.Vector2(rBottom * 0.92, -0.5),
    new THREE.Vector2(rBottom * 1.02, -0.25),
    new THREE.Vector2((rBottom + rTop) * 0.5, 0.05),
    new THREE.Vector2(rTop * 1.02, 0.42),
    new THREE.Vector2(rTop * 0.9, 0.5),
    new THREE.Vector2(0.0, 0.52),
  ];
  return new THREE.LatheGeometry(pts, 20);
}

/** Smooth tapered fluffy raccoon tail TubeGeometry along a CatmullRomCurve3. */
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
    // Classic plump raccoon tail silhouette: slender base, big fluffy mid, soft tapered round tip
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

// Reusable scratch math objects (zero per-frame heap allocations!)
const _tmpA = new THREE.Vector3();
const _tmpDir = new THREE.Vector3();
const _tmpSide = new THREE.Vector3();
const _tmpBend = new THREE.Vector3();
const _tmpX = new THREE.Vector3();
const _tmpY = new THREE.Vector3();
const _tmpZ = new THREE.Vector3();
const _tmpMid = new THREE.Vector3();
const _tmpQuat = new THREE.Quaternion();
const _tmpMat4 = new THREE.Matrix4();
const _upY = new THREE.Vector3(0, 1, 0);

/**
 * STRICT RIGID zero-stretch 2-bone IK solver:
 * NEVER alters `l1` or `l2`! Clamps distance inside [|l1-l2|+0.05, (l1+l2)*0.992]
 * so fingers keep a graceful curved arch without ever stretching.
 */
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

/** Place sleeve segment strictly between `a` and `b` (for arms/forearms). */
function placeSleeveMesh(mesh: THREE.Mesh, a: THREE.Vector3, b: THREE.Vector3): void {
  const len = a.distanceTo(b);
  if (len < 1e-4) return;
  _tmpMid.addVectors(a, b).multiplyScalar(0.5);
  _tmpDir.subVectors(b, a).multiplyScalar(1.0 / len);
  _tmpQuat.setFromUnitVectors(_upY, _tmpDir);
  mesh.position.copy(_tmpMid);
  mesh.quaternion.copy(_tmpQuat);
  mesh.scale.set(1, len, 1);
}

/**
 * Orient a rigid bone object starting at `start` along `+Y = normalize(end - start)`,
 * with `+Z` aligned to the dorsal bend direction (`dorsalRef`).
 * Guarantees `scale` stays `(1, 1, 1)` forever AND curved claws always stay on top!
 */
function orientRigidDorsalBone(
  obj: THREE.Object3D,
  start: THREE.Vector3,
  end: THREE.Vector3,
  dorsalRef: THREE.Vector3,
): void {
  _tmpY.subVectors(end, start);
  if (_tmpY.lengthSq() < 1e-6) return;
  _tmpY.normalize();

  const dot = dorsalRef.dot(_tmpY);
  _tmpZ.copy(dorsalRef).addScaledVector(_tmpY, -dot);
  if (_tmpZ.lengthSq() < 1e-6) {
    _tmpZ.set(0, 1, 0);
    if (Math.abs(_tmpY.dot(_tmpZ)) > 0.92) _tmpZ.set(0, 0, -1);
    _tmpZ.addScaledVector(_tmpY, -_tmpZ.dot(_tmpY));
  }
  _tmpZ.normalize();
  _tmpX.crossVectors(_tmpY, _tmpZ).normalize();
  _tmpZ.crossVectors(_tmpX, _tmpY).normalize();

  _tmpMat4.makeBasis(_tmpX, _tmpY, _tmpZ);
  obj.position.copy(start);
  obj.quaternion.setFromRotationMatrix(_tmpMat4);
  obj.scale.set(1, 1, 1);
}

export class RaccoonPianoScene {
  private readonly container: HTMLElement;
  private readonly callbacks: RaccoonSceneCallbacks;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly resizeObserver: ResizeObserver;
  private readonly envManager: RaccoonEnvironmentManager;

  private readonly ambientLight: THREE.AmbientLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly fillLight: THREE.DirectionalLight;

  private readonly pianoCaseMat: THREE.MeshStandardMaterial;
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

  private readonly _rootWorld = new THREE.Vector3();
  private readonly _targetWorld = new THREE.Vector3();
  private readonly _jointWorld = new THREE.Vector3();
  private readonly _poleVec = new THREE.Vector3();
  private readonly _palmPos = new THREE.Vector3();
  private readonly _knuckleWorld = new THREE.Vector3();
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

    const dom = this.renderer.domElement;
    dom.className = "raccoon-canvas";
    dom.setAttribute("aria-label", "3D suited raccoon playing an 88-key concert grand piano");
    container.appendChild(dom);

    // Three-point + hemisphere studio concert lighting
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

    // Shared textures & materials
    const scoreTex = createScoreTexture();
    const headTex = createRaccoonHeadTexture();
    const cheekFurTex = createRaccoonFurTexture("#c9c0b2", "#eee7da", "#9a9183", 1421);
    const earRimTex = createRaccoonFurTexture("#eae3d6", "#faf6ee", "#beb5a6", 2203);
    const pawTex = createRaccoonPawTexture();
    const tailTex = createRaccoonTailTexture();
    const suitTex = createTuxedoWoolTexture();
    this.textures.push(scoreTex, headTex, cheekFurTex, earRimTex, pawTex, tailTex, suitTex);

    this.pianoCaseMat = new THREE.MeshStandardMaterial({
      color: lc.pianoCase,
      roughness: lc.pianoCaseRough,
      metalness: 0.16,
    });
    this.benchMat = new THREE.MeshStandardMaterial({
      color: lc.benchLeather,
      roughness: 0.62,
      metalness: 0.08,
    });

    // Build 88-key Concert Grand Piano
    this.sustainPedalMesh = this.buildGrandPiano(scoreTex, lc);

    // Build charming stylized 3D Raccoon in a tailored tuxedo
    const built = this.buildRaccoon({
      headTex,
      cheekFurTex,
      earRimTex,
      pawTex,
      tailTex,
      suitTex,
    });
    this.eyelidL = built.eyelidL;
    this.eyelidR = built.eyelidR;
    this.arms = built.arms;

    dom.addEventListener("pointerdown", this.handlePointerDown);
    window.addEventListener("pointermove", this.handlePointerMove);
    window.addEventListener("pointerup", this.handlePointerUp);
    window.addEventListener("pointercancel", this.handlePointerUp);
    dom.addEventListener("wheel", this.handleWheel, { passive: false });

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private buildGrandPiano(
    scoreTex: THREE.CanvasTexture,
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

    // Authentic curved grand piano rim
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

    // Open raised lid hinged along bass side (-X)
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

    // Keybed, cheek blocks, nameboard, red felt strip, music desk + score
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

    // Tapered legs with brass casters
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

    // 88 individually pivoting 3D keys derived strictly from `PIANO_KEYS`
    const ringGeo = new THREE.RingGeometry(0.18, 0.34, 18);
    ringGeo.rotateX(-Math.PI / 2);

    for (const spec of PIANO_KEYS) {
      const pivot = new THREE.Group();
      pivot.position.set(spec.centerX, spec.topY, KEY_BACK_Z);

      const baseColor = new THREE.Color(spec.isBlack ? lc.blackKey : lc.whiteKey);
      const material = new THREE.MeshStandardMaterial({
        color: baseColor.clone(),
        roughness: spec.isBlack ? 0.36 : 0.26,
        metalness: spec.isBlack ? 0.08 : 0.02,
      });

      const mesh = new THREE.Mesh(new THREE.BoxGeometry(spec.width, spec.height, spec.length), material);
      mesh.position.set(0, -spec.height / 2, spec.centerZ - KEY_BACK_Z);
      mesh.castShadow = spec.isBlack;
      mesh.receiveShadow = true;
      mesh.userData = { midi: spec.midi };
      pivot.add(mesh);

      const ringMat = new THREE.MeshBasicMaterial({
        color: lc.rhRing,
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

  private buildRaccoon(tex: {
    headTex: THREE.CanvasTexture;
    cheekFurTex: THREE.CanvasTexture;
    earRimTex: THREE.CanvasTexture;
    pawTex: THREE.CanvasTexture;
    tailTex: THREE.CanvasTexture;
    suitTex: THREE.CanvasTexture;
  }): {
    eyelidL: THREE.Mesh;
    eyelidR: THREE.Mesh;
    arms: Record<HandSide, ArmRig>;
  } {
    const suitMat = new THREE.MeshStandardMaterial({
      map: tex.suitTex,
      roughness: 0.72,
      metalness: 0.05,
    });
    const trouserMat = new THREE.MeshStandardMaterial({
      color: 0x191b22,
      roughness: 0.74,
      metalness: 0.04,
    });
    const satinMat = new THREE.MeshStandardMaterial({
      color: 0x111216,
      roughness: 0.28,
      metalness: 0.24,
    });
    const shirtMat = new THREE.MeshStandardMaterial({
      color: 0xf6f2e9,
      roughness: 0.62,
      metalness: 0.0,
    });
    const bowTieMat = new THREE.MeshStandardMaterial({
      color: 0x7d222e,
      roughness: 0.34,
      metalness: 0.14,
    });
    const brassMat = new THREE.MeshStandardMaterial({
      color: 0xd9b86c,
      roughness: 0.24,
      metalness: 0.88,
    });
    const headMat = new THREE.MeshStandardMaterial({
      map: tex.headTex,
      roughness: 0.82,
      metalness: 0.0,
    });
    const cheekFurMat = new THREE.MeshStandardMaterial({
      map: tex.cheekFurTex,
      roughness: 0.86,
      metalness: 0.0,
    });
    const earRimMat = new THREE.MeshStandardMaterial({
      map: tex.earRimTex,
      roughness: 0.84,
      metalness: 0.0,
    });
    const earBackMat = new THREE.MeshStandardMaterial({
      color: 0x2a2523,
      roughness: 0.86,
    });
    const earInnerMat = new THREE.MeshStandardMaterial({
      color: 0xb78e86,
      roughness: 0.82,
    });
    const pawFurMat = new THREE.MeshStandardMaterial({
      map: tex.pawTex,
      roughness: 0.84,
      metalness: 0.0,
    });
    const padLeatherMat = new THREE.MeshStandardMaterial({
      color: 0x191414,
      roughness: 0.44,
      metalness: 0.06,
    });
    const clawMat = new THREE.MeshStandardMaterial({
      color: 0xf1e7d0,
      roughness: 0.22,
      metalness: 0.08,
    });
    const tailMat = new THREE.MeshStandardMaterial({
      map: tex.tailTex,
      roughness: 0.88,
    });
    const irisMat = new THREE.MeshStandardMaterial({
      color: 0x5c3620,
      roughness: 0.14,
      metalness: 0.08,
    });
    const eyeMat = new THREE.MeshStandardMaterial({
      color: 0x110c0a,
      roughness: 0.05,
      metalness: 0.16,
    });
    const noseMat = new THREE.MeshStandardMaterial({
      color: 0x0d0c0c,
      roughness: 0.18,
      metalness: 0.16,
    });
    const lidMat = new THREE.MeshStandardMaterial({
      color: 0x241f1c,
      roughness: 0.85,
    });
    const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const whiskerMat = new THREE.MeshStandardMaterial({ color: 0xf1ece2, roughness: 0.55 });

    // Seated firmly on the player's side of the 88-key grand piano, facing -Z!
    this.torsoGroup.position.set(0, -4.5, 14.8);
    this.scene.add(this.torsoGroup);

    // Tailored charcoal wool tuxedo torso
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

    // Broad softly padded tuxedo shoulders
    for (const sx of [-4.0, 4.0]) {
      const sh = new THREE.Mesh(new THREE.SphereGeometry(2.15, 18, 16), suitMat);
      sh.position.set(sx, 6.0, -0.35);
      sh.scale.set(0.98, 0.94, 0.92);
      sh.castShadow = true;
      this.torsoGroup.add(sh);
    }

    // Crisp ivory pleated dress shirt V-front & standing shirt collar
    const shirtShape = new THREE.Shape();
    shirtShape.moveTo(0, 1.8);
    shirtShape.lineTo(-1.85, 8.85);
    shirtShape.lineTo(1.85, 8.85);
    shirtShape.closePath();
    const shirtGeo = new THREE.ExtrudeGeometry(shirtShape, {
      depth: 0.45,
      bevelEnabled: true,
      bevelSize: 0.1,
      bevelThickness: 0.08,
      bevelSegments: 2,
    });
    const shirtFront = new THREE.Mesh(shirtGeo, shirtMat);
    shirtFront.position.set(0, 0.0, -4.35);
    shirtFront.rotation.x = 0.08;
    this.torsoGroup.add(shirtFront);

    // Tiny vertical pleats & brushed-gold tuxedo studs on dress shirt
    for (const py of [5.1, 3.85]) {
      const stud = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 8), brassMat);
      stud.position.set(0, py, -4.5);
      this.torsoGroup.add(stud);
    }
    const jacketBtn = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.16, 14), brassMat);
    jacketBtn.rotation.x = Math.PI / 2;
    jacketBtn.position.set(0, 1.55, -4.45);
    this.torsoGroup.add(jacketBtn);

    // Glossy jet-black satin peak lapels framing the ivory shirt V-front
    for (const side of [-1, 1] as const) {
      const lapelShape = new THREE.Shape();
      lapelShape.moveTo(0, 1.75);
      lapelShape.lineTo(side * 1.9, 8.95);
      lapelShape.lineTo(side * 3.15, 7.65);
      lapelShape.lineTo(side * 2.15, 5.2);
      lapelShape.lineTo(side * 2.6, 4.9);
      lapelShape.lineTo(side * 0.35, 1.5);
      lapelShape.closePath();
      const lapelGeo = new THREE.ExtrudeGeometry(lapelShape, {
        depth: 0.38,
        bevelEnabled: true,
        bevelSize: 0.08,
        bevelThickness: 0.06,
        bevelSegments: 2,
      });
      const lapel = new THREE.Mesh(lapelGeo, satinMat);
      lapel.position.set(0, 0.0, -4.42);
      lapel.rotation.x = 0.06;
      lapel.castShadow = true;
      this.torsoGroup.add(lapel);
    }

    // Crisp folded ivory pocket square on left chest (+X side of viewer, raccoon's left!)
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

    // Classic ivory shirt collar + deep burgundy silk bow-tie
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(2.15, 2.55, 2.9, 18), cheekFurMat);
    neck.position.set(0, 9.65, -0.45);
    neck.rotation.x = 0.12;
    this.torsoGroup.add(neck);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(2.25, 0.42, 12, 26), shirtMat);
    collar.position.set(0, 8.75, -0.5);
    collar.rotation.x = Math.PI / 2 + 0.14;
    this.torsoGroup.add(collar);

    const bowGroup = new THREE.Group();
    bowGroup.position.set(0, 8.2, -3.72);
    bowGroup.rotation.x = -0.14;
    const knot = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.9, 0.68), bowTieMat);
    const wingGeo = new THREE.ConeGeometry(0.95, 2.05, 4);
    const wingL = new THREE.Mesh(wingGeo, bowTieMat);
    wingL.rotation.z = -Math.PI / 2;
    wingL.scale.set(1, 1, 0.48);
    wingL.position.x = -1.1;
    const wingR = new THREE.Mesh(wingGeo, bowTieMat);
    wingR.rotation.z = Math.PI / 2;
    wingR.scale.set(1, 1, 0.48);
    wingR.position.x = 1.1;
    bowGroup.add(knot, wingL, wingR);
    this.torsoGroup.add(bowGroup);

    // Graceful split tuxedo coat-tails draping down over the back of the piano bench
    for (const side of [-1, 1] as const) {
      const tailCoat = new THREE.Shape();
      tailCoat.moveTo(side * 0.25, 0);
      tailCoat.lineTo(side * 3.2, -0.2);
      tailCoat.bezierCurveTo(side * 3.6, -3.4, side * 3.0, -7.8, side * 1.4, -8.8);
      tailCoat.bezierCurveTo(side * 0.4, -8.4, side * 0.2, -4.4, side * 0.25, 0);
      const tcGeo = new THREE.ExtrudeGeometry(tailCoat, {
        depth: 0.42,
        bevelEnabled: true,
        bevelSize: 0.12,
        bevelThickness: 0.1,
        bevelSegments: 2,
      });
      const tc = new THREE.Mesh(tcGeo, suitMat);
      tc.position.set(0, -1.6, 3.65);
      tc.rotation.x = 0.26;
      tc.castShadow = true;
      this.torsoGroup.add(tc);
    }

    // Seated trousered hind legs (right leg pivots cleanly onto brass sustain pedal!)
    for (const side of [-1, 1] as const) {
      const hip = side === 1 ? this.rightHindLegPivot : new THREE.Group();
      hip.position.set(side * 3.0, -1.8, -0.4);
      const thigh = new THREE.Mesh(new THREE.SphereGeometry(2.25, 16, 14), trouserMat);
      thigh.scale.set(0.9, 0.85, 1.55);
      thigh.position.set(0, -0.4, -2.2);
      thigh.castShadow = true;
      hip.add(thigh);
      const shin = new THREE.Mesh(new THREE.CylinderGeometry(1.05, 0.82, 10.6, 12), trouserMat);
      shin.position.set(0, -5.8, -5.4);
      shin.rotation.x = side === 1 ? -0.42 : -0.16;
      shin.castShadow = true;
      hip.add(shin);

      const pawContainer = side === 1 ? this.rightHindPawPivot : new THREE.Group();
      pawContainer.position.set(0, side === 1 ? -11.3 : -11.6, side === 1 ? -8.7 : -6.6);
      const hindPaw = new THREE.Mesh(new THREE.SphereGeometry(1.22, 14, 12), pawFurMat);
      hindPaw.scale.set(0.96, 0.58, 1.55);
      pawContainer.add(hindPaw);
      // Cute dark front toes on hind paw
      for (let ti = -1; ti <= 1; ti++) {
        const toe = new THREE.Mesh(new THREE.SphereGeometry(0.32, 8, 8), pawFurMat);
        toe.position.set(ti * 0.42, -0.12, -1.62);
        pawContainer.add(toe);
      }
      hip.add(pawContainer);
      this.torsoGroup.add(hip);
    }

    // Fluffy plush 5-ring raccoon tail swaying gracefully behind the bench
    this.tailPivot.position.set(0, -2.2, 4.1);
    const tailMesh = new THREE.Mesh(createFluffyTailGeometry(), tailMat);
    tailMesh.castShadow = true;
    this.tailPivot.add(tailMesh);
    this.torsoGroup.add(this.tailPivot);

    // Adorable Pixar/Animal-Crossing-proportioned Raccoon Head (facing -Z!)
    this.headGroup.position.set(0, 11.95, -0.95);
    this.torsoGroup.add(this.headGroup);

    const cranium = new THREE.Mesh(new THREE.SphereGeometry(3.45, 32, 24), headMat);
    cranium.scale.set(1.14, 0.96, 0.98);
    // Rotate +PI/2 around Y so UV u = 0.5 sits dead-center on -Z (no seam on face!)
    cranium.rotation.y = Math.PI / 2;
    cranium.castShadow = true;
    cranium.receiveShadow = true;
    this.headGroup.add(cranium);

    // Soft rounded lower cheek fur tufts blending gently into jaw (no sharp spikes or earmuffs!)
    for (const side of [-1, 1] as const) {
      const ruff = new THREE.Mesh(new THREE.SphereGeometry(1.18, 16, 12), cheekFurMat);
      ruff.position.set(side * 2.55, -1.48, -0.95);
      ruff.scale.set(1.12, 0.56, 0.85);
      ruff.rotation.z = side * 0.16;
      ruff.castShadow = true;
      this.headGroup.add(ruff);

      const ruffLo = new THREE.Mesh(new THREE.SphereGeometry(1.02, 14, 12), cheekFurMat);
      ruffLo.position.set(side * 1.95, -1.62, -1.62);
      ruffLo.scale.set(1.1, 0.62, 0.88);
      ruffLo.castShadow = true;
      this.headGroup.add(ruffLo);
    }

    // Short, cute cream upturned raccoon snout (NOT a long dog muzzle!)
    const snoutProfile = [
      new THREE.Vector2(1.9, 0.0),
      new THREE.Vector2(1.52, 0.68),
      new THREE.Vector2(1.18, 1.48),
      new THREE.Vector2(0.84, 2.08),
      new THREE.Vector2(0.45, 2.34),
      new THREE.Vector2(0.0, 2.42),
    ];
    const snoutGeo = new THREE.LatheGeometry(snoutProfile, 22);
    snoutGeo.rotateX(-Math.PI / 2);
    const snout = new THREE.Mesh(snoutGeo, cheekFurMat);
    snout.position.set(0, -0.82, -2.18);
    snout.rotation.x = -0.09; // gentle cute upturned button profile
    snout.scale.set(1.08, 0.86, 1.0);
    snout.castShadow = true;
    this.headGroup.add(snout);

    // Soft muzzle cheek puffs & delicate smile line under nose
    for (const side of [-1, 1] as const) {
      const puff = new THREE.Mesh(new THREE.SphereGeometry(0.62, 14, 12), shirtMat);
      puff.position.set(side * 0.48, -1.08, -3.72);
      puff.scale.set(1.05, 0.78, 0.92);
      this.headGroup.add(puff);
    }
    const chin = new THREE.Mesh(new THREE.SphereGeometry(0.75, 14, 10), cheekFurMat);
    chin.position.set(0, -1.52, -3.28);
    chin.scale.set(1.0, 0.56, 1.15);
    this.headGroup.add(chin);

    // Glossy heart-oval obsidian button nose
    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.56, 18, 14), noseMat);
    nose.position.set(0, -0.52, -4.52);
    nose.scale.set(1.26, 0.88, 0.84);
    nose.castShadow = true;
    this.headGroup.add(nose);

    // Delicate curved ivory whiskers (3 per cheek)
    for (const side of [-1, 1] as const) {
      for (let wi = 0; wi < 3; wi++) {
        const yOff = -0.82 - wi * 0.24;
        const spreadY = (wi - 1) * -0.28;
        const wCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(side * 0.88, yOff, -3.65),
          new THREE.Vector3(side * 2.15, yOff + spreadY * 0.35, -3.55),
          new THREE.Vector3(side * 3.18, yOff + spreadY - 0.14, -3.1),
        ]);
        const whisker = new THREE.Mesh(
          new THREE.TubeGeometry(wCurve, 10, 0.032, 5, false),
          whiskerMat,
        );
        this.headGroup.add(whisker);
      }
    }

    // Large expressive glossy chestnut-dark eyes with vivid double catchlights
    const createEye = (side: -1 | 1): THREE.Mesh => {
      const ex = side * 1.48;
      const ey = 0.52;
      const ez = -2.86;
      const iris = new THREE.Mesh(new THREE.SphereGeometry(0.68, 18, 16), irisMat);
      iris.position.set(ex, ey, ez);
      iris.scale.set(1.0, 1.06, 0.84);
      this.headGroup.add(iris);

      const pupil = new THREE.Mesh(new THREE.SphereGeometry(0.5, 16, 14), eyeMat);
      pupil.position.set(ex, ey, ez - 0.14);
      pupil.scale.set(1.0, 1.05, 0.84);
      this.headGroup.add(pupil);

      const glint1 = new THREE.Mesh(new THREE.SphereGeometry(0.22, 10, 10), glintMat);
      glint1.position.set(ex + side * 0.16, ey + 0.25, ez - 0.52);
      const glint2 = new THREE.Mesh(new THREE.SphereGeometry(0.1, 8, 8), glintMat);
      glint2.position.set(ex - side * 0.16, ey - 0.16, ez - 0.54);
      this.headGroup.add(glint1, glint2);

      const lid = new THREE.Mesh(
        new THREE.SphereGeometry(0.72, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.56),
        lidMat,
      );
      lid.position.set(ex, ey, ez);
      lid.rotation.x = -0.9;
      lid.visible = false;
      this.headGroup.add(lid);
      return lid;
    };
    const eyelidL = createEye(-1);
    const eyelidR = createEye(1);

    // Upright rounded-triangular raccoon ears with creamy white rims & soft inner shell
    const earShape = new THREE.Shape();
    earShape.moveTo(-1.15, -0.3);
    earShape.quadraticCurveTo(-1.35, 1.45, -0.15, 2.45);
    earShape.quadraticCurveTo(0.25, 2.75, 0.65, 2.2);
    earShape.quadraticCurveTo(1.38, 1.25, 1.15, -0.3);
    earShape.closePath();

    const outerEarGeo = new THREE.ExtrudeGeometry(earShape, {
      depth: 0.48,
      bevelEnabled: true,
      bevelThickness: 0.2,
      bevelSize: 0.18,
      bevelSegments: 2,
    });
    outerEarGeo.center();

    const darkBackEarGeo = new THREE.ExtrudeGeometry(earShape, {
      depth: 0.36,
      bevelEnabled: true,
      bevelThickness: 0.14,
      bevelSize: 0.12,
      bevelSegments: 2,
    });
    darkBackEarGeo.center();
    darkBackEarGeo.scale(0.84, 0.86, 0.9);

    const innerEarShape = new THREE.Shape();
    innerEarShape.moveTo(-0.68, -0.2);
    innerEarShape.quadraticCurveTo(-0.78, 0.95, -0.05, 1.65);
    innerEarShape.quadraticCurveTo(0.22, 1.85, 0.48, 1.48);
    innerEarShape.quadraticCurveTo(0.82, 0.85, 0.68, -0.2);
    innerEarShape.closePath();
    const innerEarGeo = new THREE.ExtrudeGeometry(innerEarShape, {
      depth: 0.2,
      bevelEnabled: true,
      bevelThickness: 0.08,
      bevelSize: 0.06,
      bevelSegments: 2,
    });
    innerEarGeo.center();

    const buildEar = (side: -1 | 1): THREE.Group => {
      const g = new THREE.Group();
      const rim = new THREE.Mesh(outerEarGeo, earRimMat);
      rim.scale.set(0.95, 0.92, 0.52);
      rim.castShadow = true;
      const back = new THREE.Mesh(darkBackEarGeo, earBackMat);
      back.scale.set(0.98, 0.98, 0.65);
      back.position.set(0, -0.04, 0.2);
      const inner = new THREE.Mesh(innerEarGeo, earInnerMat);
      inner.scale.set(0.92, 0.92, 0.55);
      inner.position.set(0, -0.04, -0.2);
      g.add(rim, back, inner);
      g.rotation.set(0.06, side * 0.42, side * -0.34);
      return g;
    };
    this.earPivotL.position.set(-2.35, 2.75, 0.25);
    this.earPivotL.add(buildEar(-1));
    this.earPivotR.position.set(2.35, 2.75, 0.25);
    this.earPivotR.add(buildEar(1));
    this.headGroup.add(this.earPivotL, this.earPivotR);

    // Tailored Tuxedo Sleeves, French Cuffs & Sculpted 3D Raccoon Paws + Curved Claws
    const buildArm = (side: HandSide): ArmRig => {
      const sign = side === "LH" ? -1 : 1;
      const specs = FINGER_SPECS_BY_HAND[side];

      // Seamless tapered matte wool sleeves (matched joint radii, smooth LatheGeometry)
      const upperArm = new THREE.Mesh(createTaperedSleeveGeometry(1.56, 1.18), suitMat);
      upperArm.castShadow = true;
      const elbowJoint = new THREE.Mesh(new THREE.SphereGeometry(1.18, 16, 16), suitMat);
      elbowJoint.castShadow = true;
      const forearm = new THREE.Mesh(createTaperedSleeveGeometry(1.18, 0.94), suitMat);
      forearm.castShadow = true;
      this.scene.add(upperArm, elbowJoint, forearm);

      // Crisp ivory French shirt cuff cleanly wrapping forearm behind paw back (zero clipping!)
      const wristCuff = new THREE.Group();
      const cuffBand = new THREE.Mesh(new THREE.CylinderGeometry(0.98, 1.02, 0.95, 22), shirtMat);
      cuffBand.rotation.x = Math.PI / 2;
      cuffBand.position.set(0, 0.0, 1.62);
      const cufflink = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.22, 14), brassMat);
      cufflink.rotation.z = Math.PI / 2;
      cufflink.position.set(sign * 1.0, 0.0, 1.62);
      const furryWrist = new THREE.Mesh(new THREE.SphereGeometry(1.06, 16, 14), pawFurMat);
      furryWrist.scale.set(1.22, 0.66, 1.48);
      furryWrist.position.set(0, -0.02, 0.62);
      wristCuff.add(cuffBand, cufflink, furryWrist);
      this.scene.add(wristCuff);

      // Sculpted organic furry raccoon paw back (wider/flatter bridging smoothly to thumb!)
      const palmGroup = new THREE.Group();
      const pawCore = new THREE.Mesh(new THREE.SphereGeometry(1.55, 24, 18), pawFurMat);
      pawCore.scale.set(1.48, 0.44, 1.18);
      pawCore.position.set(0, 0.04, -0.35);
      pawCore.castShadow = true;
      pawCore.receiveShadow = true;
      palmGroup.add(pawCore);

      // Broad thumb-side thenar bridge so thumb blends organically into palm
      const thumbSpec = specs[side === "RH" ? 0 : 4];
      const thenar = new THREE.Mesh(new THREE.SphereGeometry(1.02, 16, 12), pawFurMat);
      thenar.scale.set(1.08, 0.56, 1.38);
      thenar.position.set(thumbSpec.knuckleX * 0.68, -0.08, -0.25);
      thenar.castShadow = true;
      palmGroup.add(thenar);

      // Soft webbed knuckle mounds blending seamlessly into each finger base
      for (let i = 0; i < 5; i++) {
        const sp = specs[i];
        const mound = new THREE.Mesh(
          new THREE.SphereGeometry(sp.radius * 1.48, 12, 10),
          pawFurMat,
        );
        mound.scale.set(1.12, 0.72, 1.32);
        mound.position.set(sp.knuckleX * 0.94, sp.knuckleY + 0.04, sp.knuckleZ + 0.26);
        mound.castShadow = true;
        palmGroup.add(mound);
      }

      // Dark satin-leather central palmar pad underneath paw
      const palmarPad = new THREE.Mesh(new THREE.SphereGeometry(0.98, 16, 12), padLeatherMat);
      palmarPad.scale.set(1.36, 0.32, 0.92);
      palmarPad.position.set(0, -0.32, -0.38);
      palmGroup.add(palmarPad);
      this.scene.add(palmGroup);

      // 5 rigid, plump, non-stretching sculpted raccoon digits + clearly visible curved ivory claws!
      const fingers: FingerRig[] = [];
      for (let i = 0; i < 5; i++) {
        const sp = specs[i];
        const r = sp.radius;

        const proximal = new THREE.Mesh(
          createTaperedPhalanxGeometry(sp.len1, r * 1.1, r * 0.9, false),
          pawFurMat,
        );
        proximal.castShadow = true;

        const pipJoint = new THREE.Mesh(new THREE.SphereGeometry(r * 0.87, 12, 10), pawFurMat);
        pipJoint.castShadow = true;

        const distalGroup = new THREE.Group();
        const distalMesh = new THREE.Mesh(
          createTaperedPhalanxGeometry(sp.len2, r * 0.9, r * 0.76, true),
          pawFurMat,
        );
        distalMesh.castShadow = true;
        distalGroup.add(distalMesh);

        // Soft glossy dark satin-leather underside fingertip pad (-Z is palmar side!)
        const tipPad = new THREE.Mesh(new THREE.SphereGeometry(r * 0.74, 12, 10), padLeatherMat);
        tipPad.scale.set(1.06, 1.1, 0.64);
        tipPad.position.set(0, sp.len2 - r * 0.32, -r * 0.36);
        tipPad.castShadow = true;
        distalGroup.add(tipPad);

        // Clearly visible curved glossy ivory raccoon nail/claw on dorsal (+Z) tip edge!
        const clawLen = sp.isThumb ? 0.62 : 0.72;
        const clawGeo = createCurvedClawGeometry(r * 0.56, clawLen);
        const clawMesh = new THREE.Mesh(clawGeo, clawMat);
        clawMesh.position.set(0, sp.len2 * 0.68, r * 0.5);
        clawMesh.castShadow = true;
        distalGroup.add(clawMesh);

        this.scene.add(proximal, pipJoint, distalGroup);

        fingers.push({
          spec: sp,
          knuckleLocal: new THREE.Vector3(sp.knuckleX, sp.knuckleY, sp.knuckleZ),
          proximal,
          pipJoint,
          distalGroup,
        });
      }

      return {
        side,
        shoulderLocal: new THREE.Vector3(sign * 4.15, 6.0, -0.35),
        upperArm,
        elbowJoint,
        forearm,
        wristCuff,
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
    this.pianoCaseMat.color.setHex(lc.pianoCase);
    this.pianoCaseMat.roughness = lc.pianoCaseRough;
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
        this.desiredCamPos.set(hx * 0.45, 18.8, 12.6);
        this.desiredCamTarget.set(hx * 0.65, 0.3, 0.4);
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
        // Beloved 3/4 side-stage framing showcasing suited raccoon, paws, keys & hero backdrop!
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

    // 1. Update all 88 pivoting 3D keys & subtle active contact rings
    for (let i = 0; i < this.keyVisuals.length; i++) {
      const kv = this.keyVisuals[i];
      const dep = frame.keyDepressions[i];
      const owner = frame.keyHandOwner[i];
      kv.pivot.rotation.x = dep * kv.spec.maxDipRad;

      if (owner === 1) {
        this._colorTmp.setHex(kv.spec.isBlack ? lc.rhBlack : lc.rhWhite);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.15));
        kv.ringMat.color.setHex(lc.rhRing);
        kv.ringMat.opacity = Math.min(1, dep * 1.1) * lc.ringOpacity;
      } else if (owner === 2) {
        this._colorTmp.setHex(kv.spec.isBlack ? lc.lhBlack : lc.lhWhite);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.15));
        kv.ringMat.color.setHex(lc.lhRing);
        kv.ringMat.opacity = Math.min(1, dep * 1.1) * lc.ringOpacity;
      } else if (owner === 3) {
        this._colorTmp.setHex(lc.userKey);
        kv.material.color.lerpColors(kv.baseColor, this._colorTmp, Math.min(1, dep * 1.15));
        kv.ringMat.color.setHex(lc.rhRing);
        kv.ringMat.opacity = Math.min(1, dep * 1.1) * lc.ringOpacity;
      } else {
        kv.material.color.copy(kv.baseColor);
        kv.ringMat.opacity = 0;
      }
    }

    // 2. Sustain pedal + right hind paw pressing cleanly in sync
    this.sustainPedalMesh.rotation.x = frame.sustainPedal * 0.24;
    this.rightHindPawPivot.rotation.x = frame.sustainPedal * 0.22;
    this.rightHindPawPivot.position.y = -11.3 - frame.sustainPedal * 0.65;

    // 3. Raccoon torso, head, blinking eyelids, ears & swaying ringed tail
    this.torsoGroup.position.set(frame.torsoX, -4.5, 14.8);
    this.torsoGroup.rotation.set(-frame.torsoLean, frame.torsoYaw, 0);

    this.headGroup.rotation.set(-frame.headPitch, frame.headYaw, frame.headTilt);

    const showLid = frame.blink > 0.03;
    const lidRotX = -0.9 + frame.blink * 1.5;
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

    // 4. Both tailored arms, French cuffs & 10 rigid non-stretching raccoon digits with curved claws
    this.updateArm(this.arms.LH, frame.hands.LH);
    this.updateArm(this.arms.RH, frame.hands.RH);

    // 5. Camera smoothing / manual orbit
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

    this._rootWorld.copy(arm.shoulderLocal).applyMatrix4(this.torsoGroup.matrixWorld);
    this._palmPos.set(pose.palmPos.x, pose.palmPos.y, pose.palmPos.z);
    this._targetWorld.copy(this._palmPos);

    this._poleVec.set(sign * 0.72, -0.58, 0.42).normalize();
    solveRigidTwoBoneIK(
      this._rootWorld,
      this._targetWorld,
      this._poleVec,
      8.6,
      8.9,
      this._jointWorld,
      _tmpBend,
    );

    placeSleeveMesh(arm.upperArm, this._rootWorld, this._jointWorld);
    arm.elbowJoint.position.copy(this._jointWorld);
    placeSleeveMesh(arm.forearm, this._jointWorld, this._targetWorld);

    // Align French shirt cuff seamlessly along forearm axis ending at wrist
    arm.wristCuff.position.copy(this._targetWorld);
    arm.wristCuff.lookAt(this._jointWorld);

    // Orient sculpted furry raccoon paw back above keys
    arm.palmGroup.position.copy(this._palmPos);
    arm.palmGroup.rotation.set(pose.palmPitch, 0, pose.palmRoll);
    arm.palmGroup.updateMatrixWorld(true);

    // 5 strictly rigid, non-stretching arched raccoon digits + dorsal curved ivory claws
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

      // Slight +0.16 Y lift places fleshy underside pad flush ON the exact key surface
      _tmpA.set(fTarget.tip.x, fTarget.tip.y + 0.16, fTarget.tip.z);

      if (rig.spec.isThumb) {
        this._fingerPole.set(arm.side === "RH" ? -0.34 : 0.34, 0.92, 0.22).normalize();
      } else {
        this._fingerPole.set(0.0, 1.0, 0.18).normalize();
      }

      solveRigidTwoBoneIK(
        this._knuckleWorld,
        _tmpA,
        this._fingerPole,
        rig.spec.len1,
        rig.spec.len2,
        this._jointWorld,
        _tmpBend,
      );

      orientRigidDorsalBone(rig.proximal, this._knuckleWorld, this._jointWorld, _tmpBend);
      rig.pipJoint.position.copy(this._jointWorld);
      orientRigidDorsalBone(rig.distalGroup, this._jointWorld, _tmpA, _tmpBend);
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

    this.envManager.dispose();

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
