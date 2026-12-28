/**
 * True 3D articulated bone-and-muscle suited raccoon rig for Three.js WebGL.
 *
 * Replaces flat 2D sprite cutouts & disconnected primitive shoulder balls with:
 * - 26-bone internal `THREE.Skeleton` (pelvis, spineLower/Upper, chest, neck, head,
 *   L/R clavicle, upperArm, forearm, forearmTwist, wristAnchor, thigh, shin, foot,
 *   and 4-bone S-wave ringed tail).
 * - Single unified continuous `THREE.SkinnedMesh` tuxedo & body geometry (anatomical
 *   jacket with open V-front cutaway, roped shoulder seams, vented concert tailcoat
 *   tails, welt pocket & pocket square, curved peaked silk-satin lapels & back collar,
 *   pleated marcella dress shirt bib, wing collar, studs, sculpted folded burgundy bow
 *   tie, muscular sleeves with deltoid/biceps/triceps/olecranon/forearm contours,
 *   continuous bifurcated seated trousers with silk-satin outer galon braid, and
 *   wholecut patent-leather Oxford dress shoes).
 * - 8 real GPU `morphAttributes.position` targets driven live from `PianistFrame`:
 *   chestBreath, deltoidL/R, bicepsElbowL/R (with inner elbow-crook wool creases),
 *   forearmFlexL/R (pronation/supination & strike effort), and pedalLegFlexR.
 * - Baked anatomical AO vertex colors + procedural wax-crayon wool twill, grosgrain
 *   silk, marcella cotton, velvet, and hand-stroked fur canvas textures + live-skinned
 *   welded-normal charcoal `BackSide` ink contours.
 * - Fluffy sculpted 3D raccoon head (layered cheek/crown fur tuft fins, cupped concave
 *   ears, glossy espresso eyes with catchlights, hinged blinking eyelids, wet nose,
 *   curved tapered whiskers) + 4-bone skinned plume ringed tail.
 */

import * as THREE from "three";
import type { PianistFrame } from "./pianoFingering";

const BENCH_TOP_Y = -7.65;
const FLOOR_Y = -21.2;
const SEAT_Z = 15.6;
const ARM_L1 = 8.0;
const ARM_L2 = 8.4;

const BONE_NAMES = [
  "pelvis",
  "spineLower",
  "spineUpper",
  "chest",
  "neck",
  "head",
  "clavicleL",
  "upperArmL",
  "forearmL",
  "forearmTwistL",
  "wristAnchorL",
  "clavicleR",
  "upperArmR",
  "forearmR",
  "forearmTwistR",
  "wristAnchorR",
  "thighL",
  "shinL",
  "footL",
  "thighR",
  "shinR",
  "footR",
  "tail0",
  "tail1",
  "tail2",
  "tail3",
] as const;

type BoneName = (typeof BONE_NAMES)[number];

const BONE_IDX: Record<BoneName, number> = Object.fromEntries(
  BONE_NAMES.map((n, i) => [n, i]),
) as Record<BoneName, number>;

const MORPH_NAMES = [
  "chestBreath",
  "deltoidL",
  "deltoidR",
  "bicepsElbowL",
  "bicepsElbowR",
  "forearmFlexL",
  "forearmFlexR",
  "pedalLegFlexR",
] as const;

const MORPH_COUNT = MORPH_NAMES.length;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / Math.max(1e-6, e1 - e0));
  return t * t * (3 - 2 * t);
}

function gauss(d2: number, sigma: number): number {
  return Math.exp(-d2 / (2 * sigma * sigma));
}

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function solveTwoBoneIK(
  root: THREE.Vector3,
  target: THREE.Vector3,
  pole: THREE.Vector3,
  l1: number,
  l2: number,
  outJoint: THREE.Vector3,
): void {
  const dir = _ikDir.subVectors(target, root);
  const rawD = dir.length();
  if (rawD < 1e-4) {
    outJoint.copy(root).addScaledVector(_ikBend.copy(pole).normalize(), l1 * 0.65);
    return;
  }
  const dist = Math.max(Math.abs(l1 - l2) + 0.05, Math.min((l1 + l2) * 0.992, rawD));
  dir.multiplyScalar(1 / rawD);
  const cosA = Math.max(-1, Math.min(1, (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)));
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  _ikBend.copy(pole).addScaledVector(dir, -pole.dot(dir));
  if (_ikBend.lengthSq() < 1e-6) {
    _ikSide.set(0, 1, 0);
    if (Math.abs(dir.dot(_ikSide)) > 0.9) _ikSide.set(0, 0, 1);
    _ikBend.crossVectors(dir, _ikSide);
  }
  _ikBend.normalize();
  outJoint
    .copy(root)
    .addScaledVector(dir, l1 * cosA)
    .addScaledVector(_ikBend, l1 * sinA);
}

// Reusable scratch objects (zero per-frame allocations)
const _ikDir = new THREE.Vector3();
const _ikBend = new THREE.Vector3();
const _ikSide = new THREE.Vector3();
const _fX = new THREE.Vector3();
const _fY = new THREE.Vector3();
const _fZ = new THREE.Vector3();
const _mTmp = new THREE.Matrix4();
const _mLocal = new THREE.Matrix4();
const _mInvParent = new THREE.Matrix4();
const _qTmp = new THREE.Quaternion();
const _qDelta = new THREE.Quaternion();
const _qTwist = new THREE.Quaternion();
const _vPos = new THREE.Vector3();
const _vScale = new THREE.Vector3();
const _vHead = new THREE.Vector3();
const _vTail = new THREE.Vector3();
const _vHint = new THREE.Vector3();
const _vUp = new THREE.Vector3(0, 1, 0);
const _vFwd = new THREE.Vector3(0, 0, -1);
const _vPel = new THREE.Vector3();
const _vPelT = new THREE.Vector3();
const _vSplT = new THREE.Vector3();
const _vSpuT = new THREE.Vector3();
const _vChT = new THREE.Vector3();
const _vNkT = new THREE.Vector3();
const _vClavH = new THREE.Vector3();
const _vClavT = new THREE.Vector3();
const _vMidFore = new THREE.Vector3();
const _vPole = new THREE.Vector3();
const _vUpperDir = new THREE.Vector3();
const _vForeDir = new THREE.Vector3();
const _vHip = new THREE.Vector3();
const _vAnkle = new THREE.Vector3();
const _vToe = new THREE.Vector3();
const _vKnee = new THREE.Vector3();
const _vLegPole = new THREE.Vector3();
const _vTailCur = new THREE.Vector3();
const _vTailNext = new THREE.Vector3();
const _qSpine = new THREE.Quaternion();
const _eSpine = new THREE.Euler(0, 0, 0, "YXZ");

function makeBasisQuat(dir: THREE.Vector3, hint: THREE.Vector3, out: THREE.Quaternion): THREE.Quaternion {
  _fY.copy(dir).normalize();
  _fZ.copy(hint).addScaledVector(_fY, -hint.dot(_fY));
  if (_fZ.lengthSq() < 1e-6) {
    _fZ.set(0, 0, 1);
    if (Math.abs(_fY.z) > 0.9) _fZ.set(1, 0, 0);
    _fZ.addScaledVector(_fY, -_fY.dot(_fZ));
  }
  _fZ.normalize();
  _fX.crossVectors(_fY, _fZ).normalize();
  _fZ.crossVectors(_fX, _fY).normalize();
  _mTmp.makeBasis(_fX, _fY, _fZ);
  return out.setFromRotationMatrix(_mTmp);
}

// ---------------------------------------------------------------------------
// Procedural Wax-Crayon Fabric & Fur Textures
// ---------------------------------------------------------------------------
function paintWoolCanvas(canvas: HTMLCanvasElement, ebonyImg: HTMLImageElement | null): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const s = canvas.width;
  if (ebonyImg) {
    ctx.globalCompositeOperation = "source-over";
    ctx.drawImage(ebonyImg, 0, 0, s, s);
    // Tint subtly through ebony wax tooth into rich storybook slate-indigo wool
    ctx.globalCompositeOperation = "screen";
    ctx.fillStyle = "#2b3d68";
    ctx.fillRect(0, 0, s, s);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "rgba(43, 61, 104, 0.56)";
    ctx.fillRect(0, 0, s, s);
  } else {
    ctx.fillStyle = "#2b3d68";
    ctx.fillRect(0, 0, s, s);
  }
  // Crisp diagonal barathea twill cross-hatch strokes matching raccoon_stage_body.webp
  ctx.strokeStyle = "rgba(62, 83, 132, 0.42)";
  ctx.lineWidth = 1.6;
  for (let i = -s; i < s * 2; i += 6) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + s, s);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(23, 33, 59, 0.45)";
  for (let i = -s; i < s * 2; i += 6) {
    ctx.beginPath();
    ctx.moveTo(i + 2, s);
    ctx.lineTo(i + s + 2, 0);
    ctx.stroke();
  }
  // Cold-press wax chalk speckle & subtle brushed wool grain
  const rng = makeSeededRng(7331);
  for (let i = 0; i < 950; i++) {
    ctx.fillStyle =
      rng() > 0.46 ? "rgba(182, 198, 232, 0.085)" : "rgba(23, 33, 59, 0.14)";
    ctx.fillRect(rng() * s, rng() * s, 5 + rng() * 14, 1.6 + rng() * 0.9);
  }
  for (let i = 0; i < 380; i++) {
    ctx.fillStyle = "rgba(238, 236, 228, 0.06)";
    ctx.fillRect(rng() * s, rng() * s, 2.2, 2.2);
  }
}

function makeSatinTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  // Warm charcoal-slate satin so peaked lapels & trouser braid pop against indigo wool
  ctx.fillStyle = "#30343e";
  ctx.fillRect(0, 0, 128, 128);
  for (let y = 0; y < 128; y += 3) {
    ctx.fillStyle = y % 6 === 0 ? "rgba(92, 99, 114, 0.42)" : "rgba(28, 31, 39, 0.46)";
    ctx.fillRect(0, y, 128, 1.5);
  }
  const rng = makeSeededRng(3141);
  for (let i = 0; i < 240; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(165, 174, 190, 0.12)" : "rgba(28, 31, 39, 0.16)";
    ctx.fillRect(rng() * 128, rng() * 128, 9 + rng() * 14, 1.4);
  }
  const grad = ctx.createLinearGradient(0, 0, 128, 128);
  grad.addColorStop(0, "rgba(162, 170, 188, 0.22)");
  grad.addColorStop(0.5, "rgba(28, 31, 39, 0.06)");
  grad.addColorStop(1, "rgba(138, 146, 166, 0.18)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function makeShirtTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  // Warm parchment-ivory shirt bib with delicate sepia pencil vertical pleat lines
  ctx.fillStyle = "#f6f0e4";
  ctx.fillRect(0, 0, 128, 128);
  for (let x = 0; x < 128; x += 8) {
    ctx.fillStyle = "rgba(132, 114, 92, 0.24)";
    ctx.fillRect(x, 0, 1.5, 128);
    ctx.fillStyle = "rgba(255, 252, 244, 0.36)";
    ctx.fillRect(x + 2, 0, 2.5, 128);
  }
  const rng = makeSeededRng(2027);
  for (let i = 0; i < 360; i++) {
    ctx.fillStyle = rng() > 0.5 ? "rgba(128, 108, 86, 0.065)" : "rgba(255, 253, 248, 0.09)";
    ctx.fillRect(rng() * 128, rng() * 128, 2.6, 2.2);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function makeBowtieTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  // Rich storybook velvet claret-burgundy
  ctx.fillStyle = "#922436";
  ctx.fillRect(0, 0, 128, 128);
  const rng = makeSeededRng(9911);
  for (let i = 0; i < 480; i++) {
    ctx.fillStyle = rng() > 0.48 ? "rgba(189, 76, 94, 0.28)" : "rgba(76, 16, 27, 0.30)";
    ctx.fillRect(rng() * 128, rng() * 128, 6 + rng() * 8, 1.8);
  }
  const grad = ctx.createLinearGradient(0, 0, 0, 128);
  grad.addColorStop(0, "rgba(76, 16, 27, 0.28)");
  grad.addColorStop(0.5, "rgba(189, 76, 94, 0.14)");
  grad.addColorStop(1, "rgba(76, 16, 27, 0.28)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function makeHeadFurTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const imgData = ctx.createImageData(w, h);
  const d = imgData.data;

  for (let iy = 0; iy < h; iy++) {
    const v = 1 - (iy + 0.5) / h; // top = +1 (+Y), bottom = 0 (-Y)
    const lat = (v - 0.5) * Math.PI;
    const dy = Math.sin(lat);
    const cosL = Math.cos(lat);
    for (let ix = 0; ix < w; ix++) {
      const u = (ix + 0.5) / w;
      const ang = (u - 0.5) * Math.PI * 2;
      const dx = Math.sin(ang) * cosL;
      const dz = Math.cos(ang) * cosL; // +1 = front of face
      const n = (Math.sin(ix * 12.9898 + iy * 78.233) * 43758.5453) % 1;
      const gn = (n - Math.floor(n) - 0.5) * 0.085;
      // Airy warm silver-parchment / stone-oatmeal crown & nape matching raccoon_stage_head.webp
      let r = 0.69 + gn * 0.85;
      let g = 0.64 + gn * 0.80;
      let b = 0.57 + gn * 0.72;
      // Subtle silver chalk crown highlight
      const crownHi = smoothstep(0.35, 0.85, dy) * 0.08;
      r += crownHi;
      g += crownHi;
      b += crownHi * 0.9;
      // Warm charcoal-sepia center forehead stripe running between the brows
      const foreStripe =
        gauss(dx * dx * 28.0, 0.34) *
        smoothstep(0.14, 0.32, dy) *
        (1 - smoothstep(0.58, 0.76, dy)) *
        smoothstep(0.28, 0.68, dz);
      r = r * (1 - foreStripe * 0.58) + 0.24 * foreStripe * 0.58;
      g = g * (1 - foreStripe * 0.58) + 0.20 * foreStripe * 0.58;
      b = b * (1 - foreStripe * 0.58) + 0.17 * foreStripe * 0.58;

      // Warm storybook ivory-cream muzzle, eyebrows, lower cheek ruffs & chin
      const muzzleW = smoothstep(0.24, 0.66, dz) * gauss(dx * dx * 2.5 + (dy + 0.30) ** 2 * 3.8, 0.62);
      const cheekW =
        smoothstep(-0.22, 0.44, dz) * smoothstep(-0.02, -0.34, dy) * smoothstep(0.12, 0.54, Math.abs(dx));
      const browW =
        smoothstep(0.30, 0.68, dz) * gauss((Math.abs(dx) - 0.32) ** 2 * 5.2 + (dy - 0.43) ** 2 * 14, 0.40);
      const cw = clamp01(Math.max(muzzleW * 1.28, cheekW * 1.18, browW * 1.22));
      r = r * (1 - cw) + (0.96 + gn * 0.28) * cw;
      g = g * (1 - cw) + (0.92 + gn * 0.26) * cw;
      b = b * (1 - cw) + (0.84 + gn * 0.24) * cw;

      // Soft feathered warm dark espresso-umber teardrop bandit mask
      const dropY = 0.08 - 0.11 * clamp01((Math.abs(dx) - 0.30) / 0.44);
      const feather = Math.sin(ang * 29 + dy * 17) * 0.035;
      const maskEye = gauss((Math.abs(dx) - 0.38) ** 2 * 2.6 + (dy - dropY) ** 2 * 8.4, 0.44);
      const maskBridge =
        gauss(dx * dx * 7.5 + (dy - 0.08) ** 2 * 13.0, 0.32) * smoothstep(0.32, 0.72, dz);
      const mw = smoothstep(
        0.16,
        0.50,
        (Math.max(maskEye, maskBridge * 0.90) + feather) * smoothstep(-0.18, 0.24, dz),
      );
      r = r * (1 - mw) + (0.17 + gn * 0.22) * mw;
      g = g * (1 - mw) + (0.125 + gn * 0.18) * mw;
      b = b * (1 - mw) + (0.10 + gn * 0.16) * mw;

      const idx = (iy * w + ix) * 4;
      d[idx] = Math.round(clamp01(r) * 255);
      d[idx + 1] = Math.round(clamp01(g) * 255);
      d[idx + 2] = Math.round(clamp01(b) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // 2,200 radiating hand-drawn wax-crayon pencil fur strokes across crown, mask edges & cheeks
  const rng = makeSeededRng(5512);
  ctx.lineCap = "round";
  const palette = ["#f7efe0", "#998d7c", "#332922"] as const;
  for (let i = 0; i < 2200; i++) {
    const px = rng() * w;
    const py = rng() * h;
    const cx = px - w * 0.5;
    const cy = py - h * 0.46;
    const radial = Math.atan2(cy, cx);
    const len = 4 + rng() * 10;
    const ang = radial + (rng() - 0.5) * 0.55;
    ctx.globalAlpha = 0.12 + rng() * 0.18;
    ctx.strokeStyle = palette[i % 3];
    ctx.lineWidth = 0.9 + rng() * 1.4;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + Math.cos(ang) * len, py + Math.sin(ang) * len);
    ctx.stroke();
  }
  // Fine cold-press paper-tooth stipple
  ctx.globalAlpha = 0.08;
  for (let i = 0; i < 1200; i++) {
    ctx.fillStyle = i % 2 === 0 ? "#f7efe0" : "#332922";
    ctx.fillRect(rng() * w, rng() * h, 1.5, 1.5);
  }
  ctx.globalAlpha = 1;
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeEarFurTexture(): THREE.CanvasTexture {
  const w = 128;
  const h = 128;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  for (let iy = 0; iy < h; iy++) {
    const v = 1 - (iy + 0.5) / h;
    const lat = (v - 0.5) * Math.PI;
    const dy = Math.sin(lat);
    const cosL = Math.cos(lat);
    for (let ix = 0; ix < w; ix++) {
      const u = (ix + 0.5) / w;
      const ang = (u - 0.5) * Math.PI * 2;
      const dx = Math.sin(ang) * cosL;
      const dz = Math.cos(ang) * cosL;
      const innerCream = smoothstep(0.05, 0.52, dz) * smoothstep(0.88, 0.26, Math.abs(dx));
      const innerOat =
        smoothstep(0.18, 0.65, dz) * smoothstep(0.70, 0.10, Math.abs(dx)) * smoothstep(0.55, -0.15, dy);
      const rim = smoothstep(0.24, 0.68, dy) * 0.98;
      const cw = clamp01(Math.max(innerCream * 0.90, rim));
      // Warm charcoal-sepia outer back -> parchment-cream rim -> oatmeal-peach inner hollow
      let r = 0.26 * (1 - cw) + 0.95 * cw;
      let g = 0.22 * (1 - cw) + 0.91 * cw;
      let b = 0.19 * (1 - cw) + 0.83 * cw;
      const bw = clamp01(innerOat * 0.72);
      r = r * (1 - bw) + 0.86 * bw;
      g = g * (1 - bw) + 0.76 * bw;
      b = b * (1 - bw) + 0.66 * bw;
      const idx = (iy * w + ix) * 4;
      img.data[idx] = Math.round(clamp01(r) * 255);
      img.data[idx + 1] = Math.round(clamp01(g) * 255);
      img.data[idx + 2] = Math.round(clamp01(b) * 255);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const rng = makeSeededRng(4271);
  ctx.lineCap = "round";
  for (let i = 0; i < 420; i++) {
    const px = rng() * w;
    const py = rng() * h;
    const ang = -Math.PI * 0.5 + ((px / w) - 0.5) * 0.75 + (rng() - 0.5) * 0.35;
    const len = 4 + rng() * 8;
    ctx.strokeStyle =
      i % 3 === 0
        ? "rgba(247, 239, 224, 0.24)"
        : i % 3 === 1
          ? "rgba(153, 141, 124, 0.18)"
          : "rgba(51, 41, 34, 0.20)";
    ctx.lineWidth = 1.0 + rng() * 1.1;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + Math.cos(ang) * len, py + Math.sin(ang) * len);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeNeckRuffTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 128;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#e9dfc9";
  ctx.fillRect(0, 0, w, h);
  const rng = makeSeededRng(6183);
  ctx.lineCap = "round";
  for (let i = 0; i < 900; i++) {
    const px = rng() * w;
    const py = rng() * h;
    const len = 7 + rng() * 13;
    const ang = Math.PI * 0.5 + (rng() - 0.5) * 0.34;
    ctx.strokeStyle =
      i % 3 === 0
        ? "rgba(250, 244, 230, 0.26)"
        : i % 3 === 1
          ? "rgba(153, 141, 124, 0.22)"
          : "rgba(92, 76, 62, 0.16)";
    ctx.lineWidth = 1.1 + rng() * 1.4;
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(px + Math.cos(ang) * len, py + Math.sin(ang) * len);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  return tex;
}

function makeTailFurTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 256;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  for (let iy = 0; iy < h; iy++) {
    const t = 1 - (iy + 0.5) / h; // 0 = base .. 1 = fluffy tip
    for (let ix = 0; ix < w; ix++) {
      const jitter = Math.sin(ix * 0.17) * 0.022 + Math.sin(ix * 0.43 + iy * 0.19) * 0.01;
      const wave = Math.sin((t + jitter) * Math.PI * 9.0);
      const stripe = smoothstep(-0.24, 0.24, wave);
      // Warm cream-parchment & warm charcoal-umber bands
      const r = 0.19 * (1 - stripe) + 0.93 * stripe;
      const g = 0.15 * (1 - stripe) + 0.89 * stripe;
      const b = 0.13 * (1 - stripe) + 0.81 * stripe;
      const idx = (iy * w + ix) * 4;
      img.data[idx] = Math.round(clamp01(r) * 255);
      img.data[idx + 1] = Math.round(clamp01(g) * 255);
      img.data[idx + 2] = Math.round(clamp01(b) * 255);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const rng = makeSeededRng(8842);
  ctx.lineCap = "round";
  for (let i = 0; i < 1100; i++) {
    const x = rng() * w;
    const y = rng() * h;
    const dx = (rng() - 0.5) * 8 + (x < w * 0.5 ? -3 : 3);
    const dy = 7 + rng() * 9;
    ctx.strokeStyle =
      i % 4 === 0
        ? "rgba(255, 250, 238, 0.24)"
        : i % 4 === 1
          ? "rgba(235, 224, 204, 0.18)"
          : "rgba(44, 34, 28, 0.20)";
    ctx.lineWidth = 1.1 + rng() * 1.3;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + dx, y + dy);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  return tex;
}

// ---------------------------------------------------------------------------
// Geometry Builder Accumulator for Unified SkinnedMesh
// ---------------------------------------------------------------------------
class SkinnedGeoBuilder {
  public readonly pos: number[] = [];
  public readonly uv: number[] = [];
  public readonly col: number[] = [];
  public readonly sIdx: number[] = [];
  public readonly sWt: number[] = [];
  public readonly morphs: Float32Array[] = [];
  public readonly groupIndices: number[][] = [[], [], [], [], [], []];
  private readonly morphDeltas: number[][] = Array.from({ length: MORPH_COUNT }, () => []);

  public addVertex(
    x: number,
    y: number,
    z: number,
    u: number,
    v: number,
    ao: number,
    weights: Array<[BoneName, number]>,
  ): number {
    const id = this.pos.length / 3;
    this.pos.push(x, y, z);
    this.uv.push(u, v);
    const c = clamp01(ao);
    this.col.push(c, c, c);

    // Pick top 4 positive bone weights & normalize strictly to sum == 1.0
    const sorted = weights
      .filter((p) => p[1] > 1e-4)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4);
    if (sorted.length === 0) sorted.push(["pelvis", 1]);
    const tot = sorted.reduce((s, p) => s + p[1], 0) || 1;
    const idx4 = [0, 0, 0, 0];
    const wt4 = [0, 0, 0, 0];
    for (let k = 0; k < sorted.length; k++) {
      idx4[k] = BONE_IDX[sorted[k][0]];
      wt4[k] = sorted[k][1] / tot;
    }
    this.sIdx.push(idx4[0], idx4[1], idx4[2], idx4[3]);
    this.sWt.push(wt4[0], wt4[1], wt4[2], wt4[3]);
    for (let m = 0; m < MORPH_COUNT; m++) {
      this.morphDeltas[m].push(x, y, z);
    }
    return id;
  }

  public addMorphDelta(vi: number, morphIdx: number, dx: number, dy: number, dz: number): void {
    const arr = this.morphDeltas[morphIdx];
    const o = vi * 3;
    arr[o] += dx;
    arr[o + 1] += dy;
    arr[o + 2] += dz;
  }

  public addTri(a: number, b: number, c: number, matGroup: number): void {
    this.groupIndices[matGroup].push(a, b, c);
  }

  public addQuad(a: number, b: number, c: number, d: number, matGroup: number): void {
    this.groupIndices[matGroup].push(a, b, c, a, c, d);
  }

  public build(): THREE.BufferGeometry {
    const geo = new THREE.BufferGeometry();
    const indices: number[] = [];
    for (let g = 0; g < this.groupIndices.length; g++) {
      const start = indices.length;
      const arr = this.groupIndices[g];
      if (arr.length > 0) {
        for (let k = 0; k < arr.length; k++) indices.push(arr[k]);
        geo.addGroup(start, arr.length, g);
      }
    }
    geo.setAttribute("position", new THREE.Float32BufferAttribute(this.pos, 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(this.uv, 2));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(this.col, 3));
    geo.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(this.sIdx, 4));
    geo.setAttribute("skinWeight", new THREE.Float32BufferAttribute(this.sWt, 4));
    geo.setIndex(indices);
    geo.computeVertexNormals();

    geo.morphAttributes.position = this.morphDeltas.map(
      (arr) => new THREE.Float32BufferAttribute(arr, 3),
    );
    geo.morphTargetsRelative = false;
    return geo;
  }
}

function buildContourFromSkinned(
  sourceGeo: THREE.BufferGeometry,
  inflate: number,
  mat: THREE.Material,
  skeleton: THREE.Skeleton,
): THREE.SkinnedMesh {
  const geo = sourceGeo.clone();
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const nrm = geo.getAttribute("normal") as THREE.BufferAttribute;
  const buckets = new Map<string, number[]>();
  for (let i = 0; i < pos.count; i++) {
    const key = `${Math.round(pos.getX(i) * 200)},${Math.round(pos.getY(i) * 200)},${Math.round(pos.getZ(i) * 200)}`;
    const list = buckets.get(key) ?? [];
    list.push(i);
    buckets.set(key, list);
  }
  const weldNrm = new Float32Array(pos.count * 3);
  for (const list of buckets.values()) {
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (const i of list) {
      nx += nrm.getX(i);
      ny += nrm.getY(i);
      nz += nrm.getZ(i);
    }
    const l = Math.hypot(nx, ny, nz) || 1;
    for (const i of list) {
      weldNrm[i * 3] = nx / l;
      weldNrm[i * 3 + 1] = ny / l;
      weldNrm[i * 3 + 2] = nz / l;
      pos.setXYZ(
        i,
        pos.getX(i) + (nx / l) * inflate,
        pos.getY(i) + (ny / l) * inflate,
        pos.getZ(i) + (nz / l) * inflate,
      );
    }
  }
  pos.needsUpdate = true;

  // Offset morph targets by the exact same welded normal so contours track muscle bulges
  if (geo.morphAttributes.position) {
    geo.morphAttributes.position = geo.morphAttributes.position.map((attr) => {
      const mArr = new Float32Array(attr.count * 3);
      for (let i = 0; i < attr.count; i++) {
        mArr[i * 3] = attr.getX(i) + weldNrm[i * 3] * inflate;
        mArr[i * 3 + 1] = attr.getY(i) + weldNrm[i * 3 + 1] * inflate;
        mArr[i * 3 + 2] = attr.getZ(i) + weldNrm[i * 3 + 2] * inflate;
      }
      return new THREE.Float32BufferAttribute(mArr, 3);
    });
  }

  geo.clearGroups();
  const contour = new THREE.SkinnedMesh(geo, mat);
  contour.frustumCulled = false;
  contour.raycast = () => {};
  contour.bind(skeleton, new THREE.Matrix4());
  return contour;
}

function addWeldedBackfaceContour(mesh: THREE.Mesh, inflate: number, mat: THREE.Material): void {
  const geo = mesh.geometry.clone();
  if (!geo.getAttribute("normal")) geo.computeVertexNormals();
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const nrm = geo.getAttribute("normal") as THREE.BufferAttribute;
  const avg = new Map<string, [number, number, number]>();
  for (let i = 0; i < pos.count; i++) {
    const key = `${Math.round(pos.getX(i) * 200)},${Math.round(pos.getY(i) * 200)},${Math.round(pos.getZ(i) * 200)}`;
    const c = avg.get(key) ?? [0, 0, 0];
    c[0] += nrm.getX(i);
    c[1] += nrm.getY(i);
    c[2] += nrm.getZ(i);
    avg.set(key, c);
  }
  for (let i = 0; i < pos.count; i++) {
    const key = `${Math.round(pos.getX(i) * 200)},${Math.round(pos.getY(i) * 200)},${Math.round(pos.getZ(i) * 200)}`;
    const n = avg.get(key)!;
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    pos.setXYZ(i, pos.getX(i) + (n[0] / l) * inflate, pos.getY(i) + (n[1] / l) * inflate, pos.getZ(i) + (n[2] / l) * inflate);
  }
  pos.needsUpdate = true;
  const shell = new THREE.Mesh(geo, mat);
  shell.raycast = () => {};
  mesh.add(shell);
}

function assignFrontSphericalUV(geo: THREE.BufferGeometry): void {
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const l = Math.hypot(x, y, z) || 1;
    const nx = x / l;
    const ny = y / l;
    const nz = z / l;
    // Seam strictly at back (+Z); face looks toward -Z!
    uvs[i * 2] = Math.atan2(nx, -nz) / (Math.PI * 2) + 0.5;
    uvs[i * 2 + 1] = Math.asin(Math.max(-1, Math.min(1, ny))) / Math.PI + 0.5;
  }
  geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
}

export class RaccoonBodyRig {
  public readonly root = new THREE.Group();
  private readonly bones: Record<BoneName, THREE.Bone>;
  private readonly boneParents: Record<BoneName, BoneName | null>;
  private readonly restQuat: Record<BoneName, THREE.Quaternion>;
  private readonly poseMats: Record<BoneName, THREE.Matrix4>;
  private readonly skeleton: THREE.Skeleton;
  private readonly suitMesh: THREE.SkinnedMesh;
  private readonly suitContour: THREE.SkinnedMesh;
  private readonly tailMesh: THREE.SkinnedMesh;
  private readonly tailContour: THREE.SkinnedMesh;
  private readonly headPivot = new THREE.Group();
  private readonly eyelids: THREE.Mesh[] = [];
  private readonly woolCanvas: HTMLCanvasElement;
  private readonly woolTex: THREE.CanvasTexture;
  private readonly disposables: Array<{ dispose: () => void }> = [];

  constructor(contourMat: THREE.MeshBasicMaterial) {
    // ------------------------------------------------------------------
    // 1. Procedural wax-crayon fabric & fur materials
    // ------------------------------------------------------------------
    this.woolCanvas = document.createElement("canvas");
    this.woolCanvas.width = 256;
    this.woolCanvas.height = 256;
    paintWoolCanvas(this.woolCanvas, null);
    this.woolTex = new THREE.CanvasTexture(this.woolCanvas);
    this.woolTex.colorSpace = THREE.SRGBColorSpace;
    this.woolTex.wrapS = THREE.RepeatWrapping;
    this.woolTex.wrapT = THREE.RepeatWrapping;

    const satinTex = makeSatinTexture();
    const shirtTex = makeShirtTexture();
    const bowtieTex = makeBowtieTexture();
    const headFurTex = makeHeadFurTexture();
    const earFurTex = makeEarFurTexture();
    const neckRuffTex = makeNeckRuffTexture();
    const tailFurTex = makeTailFurTexture();
    this.disposables.push(
      this.woolTex,
      satinTex,
      shirtTex,
      bowtieTex,
      headFurTex,
      earFurTex,
      neckRuffTex,
      tailFurTex,
    );

    const woolMat = new THREE.MeshLambertMaterial({
      map: this.woolTex,
      vertexColors: true,
      emissive: new THREE.Color(0x16223d),
      emissiveIntensity: 0.22,
    });
    const satinMat = new THREE.MeshLambertMaterial({
      map: satinTex,
      vertexColors: true,
      emissive: new THREE.Color(0x21242d),
      emissiveIntensity: 0.20,
    });
    const shirtMat = new THREE.MeshLambertMaterial({
      map: shirtTex,
      vertexColors: true,
      emissive: new THREE.Color(0x2a231a),
      emissiveIntensity: 0.16,
    });
    const bowtieMat = new THREE.MeshLambertMaterial({
      map: bowtieTex,
      vertexColors: true,
      emissive: new THREE.Color(0x3a0f18),
      emissiveIntensity: 0.24,
    });
    const studMat = new THREE.MeshLambertMaterial({
      color: 0x22201f,
      emissive: new THREE.Color(0x181512),
      emissiveIntensity: 0.16,
    });
    const shoeMat = new THREE.MeshLambertMaterial({
      color: 0x201d1c,
      emissive: new THREE.Color(0x141212),
      emissiveIntensity: 0.18,
    });
    const suitMaterials = [woolMat, satinMat, shirtMat, bowtieMat, studMat, shoeMat];
    for (const m of suitMaterials) this.disposables.push(m);

    // ------------------------------------------------------------------
    // 2. Build 26-bone hierarchical rest skeleton (Three.js Y-up, facing -Z)
    // ------------------------------------------------------------------
    const restWristL = new THREE.Vector3(-4.8, 1.3, 2.6);
    const restWristR = new THREE.Vector3(4.8, 1.3, 2.6);
    const restShL = new THREE.Vector3(-4.6, 2.0, 14.3);
    const restShR = new THREE.Vector3(4.6, 2.0, 14.3);
    const restElL = new THREE.Vector3();
    const restElR = new THREE.Vector3();
    solveTwoBoneIK(restShL, restWristL, new THREE.Vector3(-0.76, -0.32, 0.22).normalize(), ARM_L1, ARM_L2, restElL);
    solveTwoBoneIK(restShR, restWristR, new THREE.Vector3(0.76, -0.32, 0.22).normalize(), ARM_L1, ARM_L2, restElR);

    const restPosDef: Record<BoneName, THREE.Vector3> = {
      pelvis: new THREE.Vector3(0, -6.4, SEAT_Z),
      spineLower: new THREE.Vector3(0, -4.0, SEAT_Z - 0.1),
      spineUpper: new THREE.Vector3(0, -1.2, SEAT_Z - 0.4),
      chest: new THREE.Vector3(0, 1.6, SEAT_Z - 0.9),
      neck: new THREE.Vector3(0, 3.8, SEAT_Z - 1.1),
      head: new THREE.Vector3(0, 5.4, SEAT_Z - 1.2),
      clavicleL: new THREE.Vector3(-1.3, 2.0, SEAT_Z - 1.0),
      upperArmL: restShL.clone(),
      forearmL: restElL.clone(),
      forearmTwistL: restElL.clone().lerp(restWristL, 0.5),
      wristAnchorL: restWristL.clone(),
      clavicleR: new THREE.Vector3(1.3, 2.0, SEAT_Z - 1.0),
      upperArmR: restShR.clone(),
      forearmR: restElR.clone(),
      forearmTwistR: restElR.clone().lerp(restWristR, 0.5),
      wristAnchorR: restWristR.clone(),
      thighL: new THREE.Vector3(-2.1, -6.5, SEAT_Z - 0.6),
      shinL: new THREE.Vector3(-2.7, -7.2, 9.2),
      footL: new THREE.Vector3(-2.7, -19.8, 6.2),
      thighR: new THREE.Vector3(2.1, -6.5, SEAT_Z - 0.6),
      shinR: new THREE.Vector3(2.4, -7.2, 9.2),
      footR: new THREE.Vector3(2.3, -18.8, 4.4),
      tail0: new THREE.Vector3(0, -6.8, SEAT_Z + 2.4),
      tail1: new THREE.Vector3(0, -5.0, SEAT_Z + 5.6),
      tail2: new THREE.Vector3(0, -1.6, SEAT_Z + 7.6),
      tail3: new THREE.Vector3(0, 2.8, SEAT_Z + 8.6),
    };

    const boneParents: Record<BoneName, BoneName | null> = {
      pelvis: null,
      spineLower: "pelvis",
      spineUpper: "spineLower",
      chest: "spineUpper",
      neck: "chest",
      head: "neck",
      clavicleL: "chest",
      upperArmL: "clavicleL",
      forearmL: "upperArmL",
      forearmTwistL: "forearmL",
      wristAnchorL: "forearmTwistL",
      clavicleR: "chest",
      upperArmR: "clavicleR",
      forearmR: "upperArmR",
      forearmTwistR: "forearmR",
      wristAnchorR: "forearmTwistR",
      thighL: "pelvis",
      shinL: "thighL",
      footL: "shinL",
      thighR: "pelvis",
      shinR: "thighR",
      footR: "shinR",
      tail0: "pelvis",
      tail1: "tail0",
      tail2: "tail1",
      tail3: "tail2",
    };

    const tailTarget: Partial<Record<BoneName, THREE.Vector3>> = {
      pelvis: restPosDef.spineLower,
      spineLower: restPosDef.spineUpper,
      spineUpper: restPosDef.chest,
      chest: restPosDef.neck,
      neck: restPosDef.head,
      head: new THREE.Vector3(0, 7.6, SEAT_Z - 1.2),
      clavicleL: restPosDef.upperArmL,
      upperArmL: restPosDef.forearmL,
      forearmL: restPosDef.forearmTwistL,
      forearmTwistL: restPosDef.wristAnchorL,
      wristAnchorL: new THREE.Vector3(-4.8, 1.3, 1.2),
      clavicleR: restPosDef.upperArmR,
      upperArmR: restPosDef.forearmR,
      forearmR: restPosDef.forearmTwistR,
      forearmTwistR: restPosDef.wristAnchorR,
      wristAnchorR: new THREE.Vector3(4.8, 1.3, 1.2),
      thighL: restPosDef.shinL,
      shinL: restPosDef.footL,
      footL: new THREE.Vector3(-2.7, -19.8, 2.2),
      thighR: restPosDef.shinR,
      shinR: restPosDef.footR,
      footR: new THREE.Vector3(2.3, -18.5, 0.2),
      tail0: restPosDef.tail1,
      tail1: restPosDef.tail2,
      tail2: restPosDef.tail3,
      tail3: new THREE.Vector3(0, 6.2, SEAT_Z + 8.8),
    };

    this.boneParents = boneParents;
    this.restQuat = {} as Record<BoneName, THREE.Quaternion>;
    this.poseMats = {} as Record<BoneName, THREE.Matrix4>;
    this.bones = {} as Record<BoneName, THREE.Bone>;

    const restHints: Record<BoneName, THREE.Vector3> = {
      pelvis: _vFwd,
      spineLower: _vFwd,
      spineUpper: _vFwd,
      chest: _vFwd,
      neck: _vFwd,
      head: _vFwd,
      clavicleL: _vFwd,
      upperArmL: _vFwd,
      forearmL: _vUp,
      forearmTwistL: _vUp,
      wristAnchorL: _vUp,
      clavicleR: _vFwd,
      upperArmR: _vFwd,
      forearmR: _vUp,
      forearmTwistR: _vUp,
      wristAnchorR: _vUp,
      thighL: _vUp,
      shinL: _vFwd,
      footL: _vUp,
      thighR: _vUp,
      shinR: _vFwd,
      footR: _vUp,
      tail0: _vUp,
      tail1: _vUp,
      tail2: _vUp,
      tail3: _vUp,
    };

    const boneList: THREE.Bone[] = [];
    for (const name of BONE_NAMES) {
      const b = new THREE.Bone();
      b.name = name;
      this.bones[name] = b;
      this.poseMats[name] = new THREE.Matrix4();
      const parent = boneParents[name];
      if (parent) {
        b.position.copy(restPosDef[name]).sub(restPosDef[parent]);
        this.bones[parent].add(b);
      } else {
        b.position.copy(restPosDef[name]);
        this.root.add(b);
      }
      const dir = _vTail.copy(tailTarget[name]!).sub(restPosDef[name]).normalize();
      this.restQuat[name] = makeBasisQuat(dir, restHints[name], new THREE.Quaternion());
      boneList.push(b);
    }

    this.root.updateMatrixWorld(true);
    this.skeleton = new THREE.Skeleton(boneList);
    this.skeleton.calculateInverses();

    // ------------------------------------------------------------------
    // 3. Build continuous sculpted tuxedo & body SkinnedMesh + 8 morphs
    // ------------------------------------------------------------------
    const suitGeo = this.buildSuitGeometry(restPosDef);
    this.disposables.push(suitGeo);
    this.suitMesh = new THREE.SkinnedMesh(suitGeo, suitMaterials);
    this.suitMesh.castShadow = true;
    this.suitMesh.receiveShadow = true;
    this.suitMesh.frustumCulled = false;
    this.suitMesh.bind(this.skeleton, new THREE.Matrix4());
    this.root.add(this.suitMesh);

    this.suitContour = buildContourFromSkinned(suitGeo, 0.11, contourMat, this.skeleton);
    this.disposables.push(this.suitContour.geometry);
    this.root.add(this.suitContour);

    // ------------------------------------------------------------------
    // 4. Sculpted fluffy 3D raccoon head (attached directly to `head` bone)
    // ------------------------------------------------------------------
    this.buildFluffyHead(headFurTex, earFurTex, neckRuffTex, contourMat);
    this.bones.head.add(this.headPivot);

    // ------------------------------------------------------------------
    // 5. 4-bone skinned plush ringed tail (`tail0..tail3`)
    // ------------------------------------------------------------------
    const tailGeo = this.buildTailGeometry(restPosDef);
    const tailMat = new THREE.MeshLambertMaterial({
      map: tailFurTex,
      emissive: new THREE.Color(0x221b15),
      emissiveIntensity: 0.18,
    });
    this.disposables.push(tailGeo, tailMat);
    this.tailMesh = new THREE.SkinnedMesh(tailGeo, tailMat);
    this.tailMesh.castShadow = true;
    this.tailMesh.frustumCulled = false;
    this.tailMesh.bind(this.skeleton, new THREE.Matrix4());
    this.root.add(this.tailMesh);

    this.tailContour = buildContourFromSkinned(tailGeo, 0.13, contourMat, this.skeleton);
    this.disposables.push(this.tailContour.geometry);
    this.root.add(this.tailContour);
  }

  public upgradeWoolFromEbony(ebonyImg: HTMLImageElement): void {
    paintWoolCanvas(this.woolCanvas, ebonyImg);
    this.woolTex.needsUpdate = true;
  }

  private buildSuitGeometry(rp: Record<BoneName, THREE.Vector3>): THREE.BufferGeometry {
    const gb = new SkinnedGeoBuilder();
    const yBase = BENCH_TOP_Y;

    const torsoVOpen = (ry: number): number => {
      if (ry <= 4.0) return 0;
      return 0.25 + 1.9 * Math.pow(clamp01((ry - 4.0) / 7.5), 0.8);
    };

    const torsoWeights = (x: number, ry: number): Array<[BoneName, number]> => {
      const shW = smoothstep(2.4, 4.4, Math.abs(x)) * smoothstep(7.5, 10.2, ry) * 0.45;
      return [
        ["pelvis", Math.max(0, 1 - smoothstep(1.2, 4.8, ry))],
        ["spineLower", smoothstep(1.2, 3.8, ry) * (1 - smoothstep(4.8, 7.2, ry))],
        ["spineUpper", smoothstep(4.2, 6.6, ry) * (1 - smoothstep(7.8, 10.0, ry))],
        ["chest", smoothstep(7.2, 9.6, ry)],
        [x < 0 ? "clavicleL" : "clavicleR", shW],
      ];
    };

    // A. Sculpted continuous tuxedo jacket + vented tailcoat tails + welt pocket & button
    const tRings = 24;
    const tRad = 28;
    const tGrid: number[][] = [];
    for (let ir = 0; ir <= tRings; ir++) {
      const tr = ir / tRings;
      const ry = -3.8 + tr * 15.2; // -3.8 (coat tails) .. +11.4 (collar above bench)
      const zn = clamp01(ry / 11.4);
      const broad = 0.82 + 0.34 * smoothstep(0.18, 0.84, zn);
      const waist = 1.0 - 0.16 * Math.exp(-(((zn - 0.38) / 0.22) ** 2));
      const collarTaper = 1.0 - 0.46 * smoothstep(0.86, 1.0, zn);
      const row: number[] = [];
      for (let ia = 0; ia <= tRad; ia++) {
        const ang = (ia / tRad) * Math.PI * 2;
        const ca = Math.cos(ang);
        const sa = Math.sin(ang); // sa = +1 -> front (-Z toward piano keys!), -1 -> back (+Z)
        const shPad = 0.56 * Math.exp(-(((zn - 0.86) / 0.10) ** 2)) * Math.pow(Math.abs(ca), 2.2);
        const pec = 0.48 * smoothstep(0.45, 0.85, zn) * smoothstep(0.15, 0.9, sa);
        const scye = -0.25 * Math.exp(-(((Math.abs(ca) - 0.96) / 0.22) ** 2 + ((ry - 9.4) / 1.8) ** 2));
        let rx = (4.65 * broad * waist + shPad + scye) * collarTaper * ca;
        let rzOff = (3.15 * waist * collarTaper + pec) * sa;
        let yWorld = yBase + ry;

        // Open V-front cutaway revealing pleated marcella shirt bib
        if (sa > 0.22 && ry > 4.0) {
          const vh = torsoVOpen(ry);
          if (Math.abs(rx) < vh + 0.4) {
            const fold = 1 - smoothstep(vh - 0.1, vh + 0.4, Math.abs(rx));
            rx = Math.sign(rx || ca) * Math.max(vh, Math.abs(rx));
            rzOff -= fold * 0.7;
          }
        }
        // Vented concert tailcoat tails sweeping gracefully behind the bench
        if (ry < 4.0) {
          const tt = clamp01((4.0 - ry) / 7.8);
          const backKeep = smoothstep(0.35, -0.35, sa);
          if (backKeep > 0.01) {
            rzOff -= tt * (1.2 + 1.45 * backKeep);
            const vent = Math.exp(-((ca / 0.16) ** 2)) * smoothstep(0.25, 0.9, tt) * smoothstep(0, -0.7, sa);
            rx *= 1 + tt * 0.06 + vent * 0.14;
          } else {
            yWorld = yBase + 4.0 - tt * 0.7;
            rzOff -= tt * 1.4;
          }
        }
        const zWorld = SEAT_Z - 0.55 * smoothstep(0.25, 0.95, zn) - rzOff;
        // Baked AO darkening armholes, waist crease & under-lapel
        const ao =
          0.95 -
          0.26 * Math.exp(-(((Math.abs(ca) - 0.95) / 0.22) ** 2 + ((ry - 9.4) / 2.2) ** 2)) -
          0.14 * Math.exp(-(((zn - 0.36) / 0.16) ** 2));
        const vi = gb.addVertex(rx, yWorld, zWorld, (ia / tRad) * 3, (ir / tRings) * 2.5, ao, torsoWeights(rx, ry));

        // Morph 0: chestBreath
        const bEnv = smoothstep(5.0, 9.0, ry) * (1 - smoothstep(10.6, 11.4, ry));
        gb.addMorphDelta(vi, 0, ca * 0.20 * bEnv, 0.12 * bEnv, -sa * (0.34 * smoothstep(-0.2, 0.7, sa) + 0.08) * bEnv);
        // Morph 1/2: deltoidL / deltoidR subtle shoulder tension on torso
        for (const [sgn, mIdx] of [
          [-1, 1],
          [1, 2],
        ] as const) {
          const sm = smoothstep(0.8, 4.0, sgn * rx) * smoothstep(7.2, 10.6, ry);
          if (sm > 0.01) gb.addMorphDelta(vi, mIdx, sgn * 0.18 * sm, 0.26 * sm, -0.10 * sm);
        }
        row.push(vi);
      }
      tGrid.push(row);
    }
    for (let ir = 0; ir < tRings; ir++) {
      for (let ia = 0; ia < tRad; ia++) {
        // Outward winding (+Y x (d_ang) points radially outward!)
        gb.addQuad(tGrid[ir][ia], tGrid[ir][ia + 1], tGrid[ir + 1][ia + 1], tGrid[ir + 1][ia], 0);
      }
    }

    // Pocket square peeking crisply on left chest (mat group 2 = shirt)
    const pqA = gb.addVertex(-2.6, yBase + 8.35, SEAT_Z - 3.65, 0, 0, 0.98, torsoWeights(-2.6, 8.35));
    const pqB = gb.addVertex(-1.6, yBase + 8.45, SEAT_Z - 3.85, 1, 0, 0.98, torsoWeights(-1.6, 8.45));
    const pqC = gb.addVertex(-1.85, yBase + 9.02, SEAT_Z - 3.72, 1, 1, 1.0, torsoWeights(-1.85, 9.0));
    const pqD = gb.addVertex(-2.45, yBase + 8.88, SEAT_Z - 3.58, 0, 1, 1.0, torsoWeights(-2.45, 8.9));
    gb.addQuad(pqA, pqD, pqC, pqB, 2);

    // B. Sculpted curved peaked silk-satin lapels + continuous rolled back collar (mat group 1 = satin)
    for (const sgn of [-1, 1] as const) {
      const nSt = 20;
      const nPr = 6;
      const lRings: number[][] = [];
      for (let ist = 0; ist <= nSt; ist++) {
        const u = ist / nSt;
        let pInX: number;
        let pInY: number;
        let pInZ: number;
        let pOutX: number;
        let pOutY: number;
        let pOutZ: number;
        if (u <= 0.72) {
          const t = u / 0.72;
          const ry = 4.0 + t * 7.2;
          const vh = torsoVOpen(ry);
          const peak = Math.exp(-(((t - 0.78) / 0.16) ** 2));
          const notch = 1 - 0.4 * Math.exp(-(((t - 0.94) / 0.06) ** 2));
          const lw = (0.48 + 0.95 * smoothstep(0, 0.65, t) + 0.72 * peak) * notch;
          pInX = sgn * vh;
          pInY = yBase + ry;
          pInZ = SEAT_Z - 0.55 - (3.12 - vh * 0.25);
          pOutX = sgn * (vh + lw);
          pOutY = yBase + ry + 0.35 * peak;
          pOutZ = SEAT_Z - 0.55 - (3.25 - (vh + lw) * 0.22 + 0.15 * peak);
        } else {
          const t = (u - 0.72) / 0.28;
          const ang = (Math.PI * 0.5 + sgn * 0.62) + sgn * t * (Math.PI * 0.5 - 0.62);
          pInX = Math.cos(ang) * 2.15;
          pInY = yBase + 11.45;
          pInZ = SEAT_Z - 0.85 - Math.sin(ang) * 1.9;
          pOutX = Math.cos(ang) * 2.9;
          pOutY = yBase + 10.6;
          pOutZ = SEAT_Z - 0.85 - Math.sin(ang) * 2.45;
        }
        const mx = (pInX + pOutX) * 0.5;
        const my = (pInY + pOutY) * 0.5;
        const mz = (pInZ + pOutZ) * 0.5;
        const dx = pOutX - pInX;
        const dy = pOutY - pInY;
        const dz = pOutZ - pInZ;
        const row: number[] = [];
        for (let ip = 0; ip <= nPr; ip++) {
          const a = (ip / nPr) * Math.PI * 2;
          const ca = Math.cos(a);
          const sa = Math.sin(a);
          const vx = mx + dx * 0.5 * ca;
          const vy = my + dy * 0.5 * ca;
          const vz = mz + dz * 0.5 * ca - (u <= 0.72 ? 0.20 * sa + 0.10 : -0.18 * sa);
          const vi = gb.addVertex(vx, vy, vz, ip / nPr, u * 2.2, 0.92 - 0.18 * (1 - sa), torsoWeights(vx, vy - yBase));
          gb.addMorphDelta(vi, 0, 0, 0.08 * smoothstep(5.0, 9.0, vy - yBase), -0.24 * smoothstep(5.0, 9.0, vy - yBase));
          row.push(vi);
        }
        lRings.push(row);
      }
      for (let ist = 0; ist < nSt; ist++) {
        for (let ip = 0; ip < nPr; ip++) {
          if (sgn < 0) {
            gb.addQuad(lRings[ist][ip], lRings[ist + 1][ip], lRings[ist + 1][ip + 1], lRings[ist][ip + 1], 1);
          } else {
            gb.addQuad(lRings[ist][ip], lRings[ist][ip + 1], lRings[ist + 1][ip + 1], lRings[ist + 1][ip], 1);
          }
        }
      }
    }

    // C. Pleated marcella dress shirt bib + wing collar + 3 obsidian studs
    const sU = 16;
    const sV = 12;
    const sGrid: number[][] = [];
    for (let iv = 0; iv <= sV; iv++) {
      const tv = iv / sV;
      const ry = 4.0 + tv * 7.5;
      const hw = Math.max(0.85, torsoVOpen(ry) + 0.35);
      const row: number[] = [];
      for (let iu = 0; iu <= sU; iu++) {
        const tu = iu / sU;
        const x = (tu * 2 - 1) * hw;
        const pleat = Math.abs(x) > 0.25 ? 0.07 * Math.abs(Math.sin((Math.abs(x) - 0.25) * 6.5)) : 0.09;
        const z = SEAT_Z - 0.55 - (3.08 - x * x * 0.22 + pleat);
        const ao = 0.95 - (Math.abs(x) > 0.25 ? 0.12 * Math.abs(Math.cos((Math.abs(x) - 0.25) * 6.5)) : 0);
        const vi = gb.addVertex(x, yBase + ry, z, tu * 1.5, tv * 1.5, ao, torsoWeights(x, ry));
        gb.addMorphDelta(vi, 0, 0, 0.08 * smoothstep(5, 9, ry), -0.26 * smoothstep(5, 9, ry));
        row.push(vi);
      }
      sGrid.push(row);
    }
    for (let iv = 0; iv < sV; iv++) {
      for (let iu = 0; iu < sU; iu++) {
        // Front face normal points strictly toward -Z (toward piano keys & camera!)
        gb.addQuad(sGrid[iv][iu], sGrid[iv + 1][iu], sGrid[iv + 1][iu + 1], sGrid[iv][iu + 1], 2);
      }
    }

    // 3 obsidian shirt studs along center placket (mat group 4 = studs)
    for (const ry of [6.4, 7.9, 9.4]) {
      const cGeo = new THREE.SphereGeometry(0.16, 8, 6);
      const p = cGeo.getAttribute("position") as THREE.BufferAttribute;
      const baseV = gb.pos.length / 3;
      for (let i = 0; i < p.count; i++) {
        const vi = gb.addVertex(p.getX(i), yBase + ry + p.getY(i), SEAT_Z - 3.72 + p.getZ(i) * 0.5, 0.5, 0.5, 1.0, torsoWeights(0, ry));
        gb.addMorphDelta(vi, 0, 0, 0.08, -0.26);
      }
      const idx = cGeo.getIndex()!;
      for (let i = 0; i < idx.count; i += 3) {
        gb.addTri(baseV + idx.getX(i), baseV + idx.getX(i + 1), baseV + idx.getX(i + 2), 4);
      }
      cGeo.dispose();
    }

    // Sculpted folded burgundy silk-velvet butterfly bow tie (mat group 3 = bowtie)
    const bU = 18;
    const bV = 10;
    const bGrid: number[][] = [];
    for (let iu = 0; iu <= bU; iu++) {
      const tu = iu / bU;
      const sx = (tu * 2 - 1) * 2.05;
      const ax = Math.abs(sx);
      const pinch = 0.36 + 0.64 * smoothstep(0.22, 0.9, ax);
      const h = 0.66 * pinch;
      const row: number[] = [];
      for (let iv = 0; iv <= bV; iv++) {
        const a = (iv / bV) * Math.PI * 2;
        const pleat = 0.06 * Math.sin(Math.sin(a) * Math.PI * 2) * smoothstep(0.25, 1.0, ax);
        const y = yBase + 10.85 + Math.sin(a) * h;
        const z = SEAT_Z - 3.59 - Math.cos(a) * 0.28 + ax * ax * 0.08 - pleat;
        const vi = gb.addVertex(sx, y, z, tu * 2, iv / bV, 0.96 - 0.14 * Math.abs(Math.sin(a)), [["chest", 0.7], ["neck", 0.3]]);
        row.push(vi);
      }
      bGrid.push(row);
    }
    for (let iu = 0; iu < bU; iu++) {
      for (let iv = 0; iv < bV; iv++) {
        gb.addQuad(bGrid[iu][iv], bGrid[iu][iv + 1], bGrid[iu + 1][iv + 1], bGrid[iu + 1][iv], 3);
      }
    }

    // D. Continuous anatomical muscular sleeves (`LH` / `RH`) with roped shoulder + muscle/crease morphs!
    for (const side of ["L", "R"] as const) {
      const sgn = side === "L" ? -1 : 1;
      const mDelt = side === "L" ? 1 : 2;
      const mBic = side === "L" ? 3 : 4;
      const mFore = side === "L" ? 5 : 6;
      const pRoot = new THREE.Vector3(sgn * 3.4, 2.0, SEAT_Z - 1.0);
      const pSh = rp[`upperArm${side}`];
      const pEl = rp[`forearm${side}`];
      const pFt = rp[`forearmTwist${side}`];
      const pWr = rp[`wristAnchor${side}`];
      const pCuff = pWr.clone().addScaledVector(pEl.clone().sub(pWr).normalize(), 1.38);

      const curve = new THREE.CatmullRomCurve3([pRoot, pSh, pSh.clone().lerp(pEl, 0.5), pEl, pFt, pCuff]);
      const nRings = 28;
      const nRad = 18;
      const tan0 = curve.getTangentAt(0).normalize();
      const prevTan = tan0.clone();
      const ref = Math.abs(tan0.y) > 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(0, 1, 0);
      const norm = new THREE.Vector3().crossVectors(tan0, ref).normalize();
      const binorm = new THREE.Vector3().crossVectors(tan0, norm).normalize();
      const sGridA: number[][] = [];
      const bWeights: Array<[BoneName, number]>[] = [];

      for (let i = 0; i <= nRings; i++) {
        const t = i / nRings;
        const c = curve.getPointAt(t);
        const tan = curve.getTangentAt(t).normalize();
        if (i > 0) {
          _qTmp.setFromUnitVectors(prevTan, tan);
          norm.applyQuaternion(_qTmp).normalize();
          binorm.crossVectors(tan, norm).normalize();
          prevTan.copy(tan);
        }
        const rx =
          t < 0.10
            ? 1.72 + 0.18 * Math.sin((t / 0.10) * Math.PI) // Savile Row roped sleeve head
            : t < 0.50
              ? 1.74 + (1.36 - 1.74) * smoothstep(0.10, 0.50, t)
              : 1.36 + (1.02 - 1.36) * smoothstep(0.50, 1.0, t);
        const ry = rx * (t > 0.72 ? 0.95 : 1.06);

        const rowW: Array<[BoneName, number]> = [
          ["chest", Math.max(0, 1 - smoothstep(0, 0.14, t)) * 0.55],
          [`clavicle${side}` as BoneName, smoothstep(0, 0.08, t) * (1 - smoothstep(0.08, 0.24, t))],
          [`upperArm${side}` as BoneName, smoothstep(0.06, 0.18, t) * (1 - smoothstep(0.42, 0.56, t))],
          [`forearm${side}` as BoneName, smoothstep(0.44, 0.56, t) * (1 - smoothstep(0.68, 0.84, t))],
          [`forearmTwist${side}` as BoneName, smoothstep(0.68, 0.88, t)],
        ];
        bWeights.push(rowW);

        const row: number[] = [];
        for (let j = 0; j <= nRad; j++) {
          const a = (j / nRad) * Math.PI * 2;
          const ox = norm.x * Math.cos(a) * rx + binorm.x * Math.sin(a) * ry;
          const oy = norm.y * Math.cos(a) * rx + binorm.y * Math.sin(a) * ry;
          const oz = norm.z * Math.cos(a) * rx + binorm.z * Math.sin(a) * ry;
          const rl = Math.hypot(ox, oy, oz) || 1;
          const rdx = ox / rl;
          const rdy = oy / rl;
          const rdz = oz / rl;
          // Anatomical cross-section: deltoid cap, biceps/triceps belly, olecranon, forearm flexors
          const antDot = rdy * 0.72 - rdz * 0.69;
          const latDot = rdx * sgn;
          const delt = Math.exp(-(((t - 0.15) / 0.09) ** 2)) * Math.max(0, latDot * 0.65 + 0.35);
          const bic = Math.exp(-(((t - 0.34) / 0.09) ** 2)) * Math.max(0, antDot);
          const tric = Math.exp(-(((t - 0.32) / 0.10) ** 2)) * Math.max(0, -antDot);
          const fore = Math.exp(-(((t - 0.66) / 0.12) ** 2)) * (0.45 + 0.55 * Math.abs(latDot));
          const extra = 0.22 * delt + 0.18 * bic + 0.15 * tric + 0.18 * fore;
          const ao =
            0.96 -
            0.22 * Math.exp(-(((t - 0.50) / 0.09) ** 2)) * smoothstep(0.0, 0.75, antDot) -
            0.16 * Math.exp(-((t / 0.10) ** 2));
          const vi = gb.addVertex(c.x + ox + rdx * extra, c.y + oy + rdy * extra, c.z + oz + rdz * extra, (j / nRad) * 2.2, t * 2.8, ao, rowW);

          // Live GPU muscle & cloth-fold morph deltas!
          const dEnv = Math.exp(-(((t - 0.15) / 0.08) ** 2)) * Math.max(0, latDot * 0.6 + 0.4);
          gb.addMorphDelta(vi, mDelt, rdx * 0.24 * dEnv, (rdy * 0.24 + 0.20) * dEnv, rdz * 0.24 * dEnv);

          const bEnv = Math.exp(-(((t - 0.34) / 0.09) ** 2));
          const bDisp = (0.34 * Math.max(0, antDot) + 0.10 * Math.max(0, -antDot)) * bEnv;
          const cEnv = Math.exp(-(((t - 0.50) / 0.085) ** 2));
          const crease =
            (Math.sin((t - 0.50) * 52 + latDot * 1.4) * 0.13 - 0.07) * cEnv * smoothstep(-0.05, 0.75, antDot);
          gb.addMorphDelta(vi, mBic, rdx * (bDisp + crease), rdy * (bDisp + crease), rdz * (bDisp + crease));

          const fEnv = Math.exp(-(((t - 0.66) / 0.11) ** 2)) * (0.4 + 0.6 * Math.max(0, antDot * 0.5 + latDot * 0.5 + 0.25));
          gb.addMorphDelta(vi, mFore, rdx * 0.22 * fEnv, rdy * 0.22 * fEnv, rdz * 0.22 * fEnv);
          row.push(vi);
        }
        sGridA.push(row);
      }
      for (let i = 0; i < nRings; i++) {
        for (let j = 0; j < nRad; j++) {
          gb.addQuad(sGridA[i][j], sGridA[i][j + 1], sGridA[i + 1][j + 1], sGridA[i + 1][j], 0);
        }
      }
    }

    // E. Continuous bifurcated seated trousers with silk-satin galon stripe + Oxford shoes!
    for (const side of ["L", "R"] as const) {
      const sgn = side === "L" ? -1 : 1;
      const curve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(sgn * 1.8, -5.6, SEAT_Z + 1.2),
        rp[`thigh${side}`],
        new THREE.Vector3(sgn * 2.45, -6.9, 12.2),
        rp[`shin${side}`],
        new THREE.Vector3(rp[`shin${side}`].x, -12.8, (rp[`shin${side}`].z + rp[`foot${side}`].z) * 0.5),
        rp[`foot${side}`],
      ]);
      const nSt = 24;
      const nRad = 16;
      const tan0 = curve.getTangentAt(0).normalize();
      const prevTan = tan0.clone();
      const ref = Math.abs(tan0.x) < 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
      const norm = new THREE.Vector3().crossVectors(tan0, ref).normalize();
      const binorm = new THREE.Vector3().crossVectors(tan0, norm).normalize();
      const lGrid: number[][] = [];
      const outDots: number[][] = [];

      for (let i = 0; i <= nSt; i++) {
        const t = i / nSt;
        const c = curve.getPointAt(t);
        const tan = curve.getTangentAt(t).normalize();
        if (i > 0) {
          _qTmp.setFromUnitVectors(prevTan, tan);
          norm.applyQuaternion(_qTmp).normalize();
          binorm.crossVectors(tan, norm).normalize();
          prevTan.copy(tan);
        }
        const rx = t < 0.5 ? 2.25 + (1.45 - 2.25) * smoothstep(0, 0.5, t) : 1.45 + (1.16 - 1.45) * smoothstep(0.5, 1, t);
        const calf = t > 0.5 ? 0.22 * Math.exp(-(((t - 0.68) / 0.12) ** 2)) : 0;
        const rz = rx + calf;
        const rowW: Array<[BoneName, number]> = [
          ["pelvis", Math.max(0, 1 - smoothstep(0.0, 0.20, t))],
          [`thigh${side}` as BoneName, smoothstep(0.06, 0.22, t) * (1 - smoothstep(0.42, 0.58, t))],
          [`shin${side}` as BoneName, smoothstep(0.42, 0.56, t) * (1 - smoothstep(0.84, 0.98, t))],
          [`foot${side}` as BoneName, smoothstep(0.84, 1.0, t)],
        ];
        const row: number[] = [];
        const dots: number[] = [];
        for (let j = 0; j <= nRad; j++) {
          const a = (j / nRad) * Math.PI * 2;
          const ox = norm.x * Math.cos(a) * rx + binorm.x * Math.sin(a) * rz;
          const oy = norm.y * Math.cos(a) * rx + binorm.y * Math.sin(a) * rz;
          const oz = norm.z * Math.cos(a) * rx + binorm.z * Math.sin(a) * rz;
          const rl = Math.hypot(ox, oy, oz) || 1;
          dots.push((ox / rl) * sgn);
          const ao = 0.94 - 0.18 * Math.exp(-(((t - 0.50) / 0.10) ** 2));
          const vi = gb.addVertex(c.x + ox, c.y + oy, c.z + oz, (j / nRad) * 2.0, t * 2.6, ao, rowW);
          if (side === "R") {
            const quad = Math.exp(-(((t - 0.30) / 0.14) ** 2)) * Math.max(0, oy / rl);
            const calfM = Math.exp(-(((t - 0.68) / 0.14) ** 2)) * Math.max(0, oz / rl);
            gb.addMorphDelta(vi, 7, 0, 0.18 * quad, 0.18 * calfM);
          }
          row.push(vi);
        }
        lGrid.push(row);
        outDots.push(dots);
      }
      for (let i = 0; i < nSt; i++) {
        for (let j = 0; j < nRad; j++) {
          const matGrp = outDots[i][j] > 0.88 && i / nSt > 0.08 ? 1 : 0; // satin side braid!
          gb.addQuad(lGrid[i][j], lGrid[i][j + 1], lGrid[i + 1][j + 1], lGrid[i + 1][j], matGrp);
        }
      }

      // Sculpted Oxford patent-leather dress shoe (mat group 5 = shoe)
      const shGeo = new THREE.SphereGeometry(1, 14, 10);
      const sp = shGeo.getAttribute("position") as THREE.BufferAttribute;
      const baseV = gb.pos.length / 3;
      const fPos = rp[`foot${side}`];
      const toeZOff = side === "L" ? -1.8 : -2.2;
      const soleY = side === "L" ? FLOOR_Y + 0.05 : -19.2;
      for (let i = 0; i < sp.count; i++) {
        const lx = sp.getX(i) * 1.15;
        let ly = sp.getY(i) * 0.85;
        const lz = sp.getZ(i) * 2.45;
        if (ly < -0.25) ly = -0.58; // crisp flat sole underside
        gb.addVertex(fPos.x + lx, soleY + 0.6 + ly, fPos.z + toeZOff + lz, 0.5, 0.5, 1.0, [[`foot${side}` as BoneName, 1]]);
      }
      const sIdx = shGeo.getIndex()!;
      for (let i = 0; i < sIdx.count; i += 3) {
        gb.addTri(baseV + sIdx.getX(i), baseV + sIdx.getX(i + 1), baseV + sIdx.getX(i + 2), 5);
      }
      shGeo.dispose();
    }

    return gb.build();
  }

  private buildFluffyHead(
    headFurTex: THREE.Texture,
    earFurTex: THREE.Texture,
    neckRuffTex: THREE.Texture,
    contourMat: THREE.MeshBasicMaterial,
  ): void {
    const headFurMat = new THREE.MeshLambertMaterial({
      map: headFurTex,
      emissive: new THREE.Color(0x28211a),
      emissiveIntensity: 0.20,
    });
    const earFurMat = new THREE.MeshLambertMaterial({
      map: earFurTex,
      emissive: new THREE.Color(0x261f18),
      emissiveIntensity: 0.18,
    });
    const neckRuffMat = new THREE.MeshLambertMaterial({
      map: neckRuffTex,
      emissive: new THREE.Color(0x2c241b),
      emissiveIntensity: 0.20,
    });
    const irisMat = new THREE.MeshBasicMaterial({ color: 0x542913 });
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x120a07 });
    const glintMat = new THREE.MeshBasicMaterial({ color: 0xfffaf0 });
    const noseMat = new THREE.MeshBasicMaterial({ color: 0x221b18 });
    const lidMat = new THREE.MeshLambertMaterial({ color: 0x352922 });
    const whiskerMat = new THREE.MeshBasicMaterial({ color: 0xf4ecdc });
    this.disposables.push(
      headFurMat,
      earFurMat,
      neckRuffMat,
      irisMat,
      pupilMat,
      glintMat,
      noseMat,
      lidMat,
      whiskerMat,
    );

    // Heart-shaped fluffy sculpted raccoon cranium with cheek ruffs & rounded snout
    const headGeo = new THREE.SphereGeometry(1, 32, 24);
    const hp = headGeo.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < hp.count; i++) {
      const x = hp.getX(i);
      const y = hp.getY(i);
      const z = hp.getZ(i); // front = -Z
      let sx = x * 3.85;
      let sy = y * 3.15;
      let sz = z * 3.15;
      const cheekL = gauss((sx + 2.8) ** 2 + (sy + 0.6) ** 2 + (sz + 0.4) ** 2, 1.5);
      const cheekR = gauss((sx - 2.8) ** 2 + (sy + 0.6) ** 2 + (sz + 0.4) ** 2, 1.5);
      sx += (cheekR - cheekL) * 1.65;
      sy -= (cheekL + cheekR) * 0.25;
      const crown = gauss(sx * sx + (sy - 2.8) ** 2 + sz * sz, 1.0);
      sy += crown * 0.45;
      const snout = gauss(sx * sx * 0.9 + (sy + 0.85) ** 2 * 1.2, 1.25) * clamp01((-sz - 0.6) / 2.2);
      sz -= snout * 1.25;
      hp.setXYZ(i, sx, sy, sz);
    }
    assignFrontSphericalUV(headGeo);
    headGeo.computeVertexNormals();
    const headMesh = new THREE.Mesh(headGeo, headFurMat);
    headMesh.position.set(0, 1.35, -0.2);
    headMesh.castShadow = true;
    addWeldedBackfaceContour(headMesh, 0.14, contourMat);
    this.disposables.push(headGeo);
    this.headPivot.add(headMesh);

    // Plush furry neck ruff bridging tuxedo wing collar seamlessly into head
    const ruffGeo = new THREE.SphereGeometry(2.38, 18, 12);
    ruffGeo.scale(1.12, 0.72, 1.0);
    assignFrontSphericalUV(ruffGeo);
    const ruffMesh = new THREE.Mesh(ruffGeo, neckRuffMat);
    ruffMesh.position.set(0, -1.15, 0.05);
    addWeldedBackfaceContour(ruffMesh, 0.10, contourMat);
    this.disposables.push(ruffGeo);
    this.headPivot.add(ruffMesh);

    // Cute soft fur cheek tuft fins reinforcing fluffy plush silhouette
    for (const sgn of [-1, 1] as const) {
      const earGeo = new THREE.SphereGeometry(1, 20, 14);
      const ep = earGeo.getAttribute("position") as THREE.BufferAttribute;
      for (let i = 0; i < ep.count; i++) {
        let ex = ep.getX(i) * 1.55;
        let ey = ep.getY(i) * 1.9;
        let ez = ep.getZ(i) * 0.68;
        if (ez < 0) ez += gauss(ex * ex + ey * ey, 1.0) * 0.35; // cupped concave front
        ep.setXYZ(i, ex, ey, ez);
      }
      assignFrontSphericalUV(earGeo);
      earGeo.computeVertexNormals();
      const ear = new THREE.Mesh(earGeo, earFurMat);
      ear.position.set(sgn * 2.95, 4.25, 0.15);
      ear.rotation.set(0.12, sgn * -0.25, sgn * -0.32);
      addWeldedBackfaceContour(ear, 0.11, contourMat);
      this.disposables.push(earGeo);
      this.headPivot.add(ear);

      // Soulful layered eye: warm chestnut-amber iris + inset espresso pupil + dual warm catchlights
      const eyeGeo = new THREE.SphereGeometry(0.76, 16, 12);
      const eye = new THREE.Mesh(eyeGeo, irisMat);
      eye.position.set(sgn * 1.48, 1.75, -2.72);
      const pupilGeo = new THREE.SphereGeometry(0.56, 14, 10);
      const pupil = new THREE.Mesh(pupilGeo, pupilMat);
      pupil.position.set(sgn * 1.50, 1.75, -2.96);
      const g1Geo = new THREE.SphereGeometry(0.15, 8, 6);
      const g1 = new THREE.Mesh(g1Geo, glintMat);
      g1.position.set(sgn * 1.48 + 0.20, 1.97, -3.45);
      const g2Geo = new THREE.SphereGeometry(0.08, 8, 6);
      const g2 = new THREE.Mesh(g2Geo, glintMat);
      g2.position.set(sgn * 1.48 - 0.16, 1.53, -3.42);
      const lidGeo = new THREE.SphereGeometry(0.80, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.52);
      const lid = new THREE.Mesh(lidGeo, lidMat);
      lid.position.copy(eye.position);
      lid.rotation.x = 1.05; // tucked behind brow when open
      this.eyelids.push(lid);
      this.disposables.push(eyeGeo, pupilGeo, g1Geo, g2Geo, lidGeo);
      this.headPivot.add(eye, pupil, g1, g2, lid);

      // 3 gracefully curved whiskers per cheek
      for (const [dy, len] of [
        [0.2, 3.0],
        [-0.08, 3.3],
        [-0.36, 2.8],
      ] as const) {
        const wCurve = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(sgn * 1.05, 0.42 + dy, -3.72),
          new THREE.Vector3(sgn * (1.05 + len * 0.52), 0.47 + dy * 1.4, -3.52),
          new THREE.Vector3(sgn * (1.05 + len), 0.22 + dy * 1.8, -2.7),
        );
        const wGeo = new THREE.TubeGeometry(wCurve, 8, 0.045, 4, false);
        const whisker = new THREE.Mesh(wGeo, whiskerMat);
        this.disposables.push(wGeo);
        this.headPivot.add(whisker);
      }
    }

    // Wet sculpted triangular nose
    const noseGeo = new THREE.SphereGeometry(0.54, 12, 10);
    noseGeo.scale(1.15, 0.72, 0.85);
    const nose = new THREE.Mesh(noseGeo, noseMat);
    nose.position.set(0, 0.55, -4.38);
    this.disposables.push(noseGeo);
    this.headPivot.add(nose);
  }

  private buildTailGeometry(rp: Record<BoneName, THREE.Vector3>): THREE.BufferGeometry {
    const curve = new THREE.CatmullRomCurve3([rp.tail0, rp.tail1, rp.tail2, rp.tail3]);
    const rings = 20;
    const rad = 14;
    const pos: number[] = [];
    const uvs: number[] = [];
    const sIdx: number[] = [];
    const sWt: number[] = [];
    const idx: number[] = [];

    const tan0 = curve.getTangentAt(0).normalize();
    const prevTan = tan0.clone();
    const norm = new THREE.Vector3(1, 0, 0);
    const binorm = new THREE.Vector3().crossVectors(tan0, norm).normalize();

    for (let i = 0; i <= rings; i++) {
      const t = i / rings;
      const c = curve.getPointAt(t);
      const tan = curve.getTangentAt(t).normalize();
      if (i > 0) {
        _qTmp.setFromUnitVectors(prevTan, tan);
        norm.applyQuaternion(_qTmp).normalize();
        binorm.crossVectors(tan, norm).normalize();
        prevTan.copy(tan);
      }
      const r =
        t < 0.08
          ? 0.95 + (t / 0.08) * 0.45
          : (0.14 + 2.85 * Math.pow(Math.sin(t * Math.PI * 0.94 + 0.14), 0.72)) * (1 - smoothstep(0.86, 1.0, t) * 0.96);
      const b0 = Math.max(0, 1 - smoothstep(0.0, 0.35, t));
      const b1 = smoothstep(0.05, 0.33, t) * (1 - smoothstep(0.4, 0.7, t));
      const b2 = smoothstep(0.35, 0.66, t) * (1 - smoothstep(0.72, 0.98, t));
      const b3 = smoothstep(0.66, 0.96, t);
      const tot = b0 + b1 + b2 + b3 || 1;
      for (let j = 0; j <= rad; j++) {
        const a = (j / rad) * Math.PI * 2;
        pos.push(
          c.x + norm.x * Math.cos(a) * r + binorm.x * Math.sin(a) * r,
          c.y + norm.y * Math.cos(a) * r + binorm.y * Math.sin(a) * r,
          c.z + norm.z * Math.cos(a) * r + binorm.z * Math.sin(a) * r,
        );
        uvs.push(j / rad, t);
        sIdx.push(BONE_IDX.tail0, BONE_IDX.tail1, BONE_IDX.tail2, BONE_IDX.tail3);
        sWt.push(b0 / tot, b1 / tot, b2 / tot, b3 / tot);
      }
    }
    for (let i = 0; i < rings; i++) {
      for (let j = 0; j < rad; j++) {
        const a = i * (rad + 1) + j;
        const b = a + rad + 1;
        idx.push(a, a + 1, b, a + 1, b + 1, b);
      }
    }
    // Rounded closed tip cap vertex at the fluffy tail end
    const tipCenterIdx = pos.length / 3;
    const tipPt = curve.getPointAt(1);
    const tipTan = curve.getTangentAt(1).normalize();
    pos.push(tipPt.x + tipTan.x * 0.10, tipPt.y + tipTan.y * 0.10, tipPt.z + tipTan.z * 0.10);
    uvs.push(0.5, 1.0);
    sIdx.push(BONE_IDX.tail3, BONE_IDX.tail3, BONE_IDX.tail3, BONE_IDX.tail3);
    sWt.push(1, 0, 0, 0);
    const lastRing = rings * (rad + 1);
    for (let j = 0; j < rad; j++) {
      idx.push(lastRing + j, lastRing + j + 1, tipCenterIdx);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
    geo.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(sIdx, 4));
    geo.setAttribute("skinWeight", new THREE.Float32BufferAttribute(sWt, 4));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return geo;
  }

  private setBoneWorldPose(
    name: BoneName,
    headW: THREE.Vector3,
    tailW: THREE.Vector3,
    hintW: THREE.Vector3,
  ): void {
    _vTail.copy(tailW).sub(headW);
    if (_vTail.lengthSq() < 1e-6) _vTail.set(0, 1, 0);
    makeBasisQuat(_vTail, hintW, _qTmp);
    // R_delta = R_target * R_rest^-1
    _qDelta.copy(_qTmp).multiply(_qTwist.copy(this.restQuat[name]).invert());
    this.poseMats[name].compose(headW, _qDelta, _vScale.set(1, 1, 1));

    const parent = this.boneParents[name];
    if (parent) {
      _mInvParent.copy(this.poseMats[parent]).invert();
      _mLocal.multiplyMatrices(_mInvParent, this.poseMats[name]);
    } else {
      _mLocal.copy(this.poseMats[name]);
    }
    _mLocal.decompose(_vPos, _qTmp, _vScale);
    const b = this.bones[name];
    b.position.copy(_vPos);
    b.quaternion.copy(_qTmp);
    b.scale.set(1, 1, 1);
  }

  public update(
    frame: PianistFrame,
    wristL: THREE.Vector3,
    wristR: THREE.Vector3,
    elbowOutL: THREE.Vector3,
    elbowOutR: THREE.Vector3,
  ): void {
    const tx = frame.torsoX;
    const breath = frame.torsoBreathY;
    const lean = (frame.torsoLean - 0.06) * 0.42;
    const yaw = frame.torsoYaw * 0.45;
    const pedal = clamp01(frame.sustainPedal);

    const rotSpine = (dx: number, dy: number, dz: number, frac: number, out: THREE.Vector3): THREE.Vector3 => {
      _eSpine.set(-lean * frac, -yaw * frac, 0);
      _qSpine.setFromEuler(_eSpine);
      return out.set(dx, dy, dz).applyQuaternion(_qSpine);
    };

    // 1. Spine chain distributed smoothly across pelvis -> chest -> neck -> head
    _vPel.set(tx, -6.4 + breath * 0.25, SEAT_Z);
    _vPelT.copy(_vPel).add(rotSpine(0, 2.4, -0.1, 0.15, _vHint));
    _vSplT.copy(_vPelT).add(rotSpine(0, 2.8, -0.3, 0.42, _vHint));
    _vSpuT.copy(_vSplT).add(rotSpine(0, 2.8, -0.5, 0.72, _vHint));
    _vChT.copy(_vSpuT).add(rotSpine(0, 2.2, -0.2, 1.0, _vHint));
    _vNkT.copy(_vChT).add(rotSpine(0, 1.6, -0.1, 1.0, _vHint));
    _vFwd.set(0, 0, -1);

    this.setBoneWorldPose("pelvis", _vPel, _vPelT, _vFwd);
    this.setBoneWorldPose("spineLower", _vPelT, _vSplT, _vFwd);
    this.setBoneWorldPose("spineUpper", _vSplT, _vSpuT, _vFwd);
    this.setBoneWorldPose("chest", _vSpuT, _vChT, _vFwd);
    this.setBoneWorldPose("neck", _vChT, _vNkT, _vFwd);

    // Head gaze & blink
    _vHead.copy(_vNkT).add(rotSpine(0, 2.2, 0, 1.0, _vHint));
    this.setBoneWorldPose("head", _vNkT, _vHead, _vFwd);
    this.headPivot.rotation.set(
      (frame.headPitch - 0.18) * 0.45,
      frame.headYaw * 0.48,
      -frame.headTilt * 0.45,
    );
    const blink = clamp01(frame.blink);
    for (const lid of this.eyelids) {
      lid.rotation.x = 1.05 - blink * 1.42;
    }

    // 2. Arms: scapulohumeral clavicle elevation + 2-bone IK + progressive forearm twist
    const morphs = this.suitMesh.morphTargetInfluences!;
    morphs[0] = clamp01(0.35 + breath * 2.2);

    const driveArm = (
      side: "L" | "R",
      wristW: THREE.Vector3,
      elbowOut: THREE.Vector3,
      shift: number,
      pose: PianistFrame["hands"]["LH"],
    ): void => {
      const sgn = side === "L" ? -1 : 1;
      const reach = clamp01((_vChT.z - wristW.z) / 14.0 - 0.35);
      _vClavH.copy(_vSpuT).add(rotSpine(sgn * 1.3, 0.4, -0.1, 1.0, _vHint));
      _vClavT
        .copy(_vSpuT)
        .add(rotSpine(sgn * 4.6, 0.4 + shift * 0.42 + reach * 0.28, -0.3 - reach * 0.45, 1.0, _vHint));

      _vPole.set(sgn * (0.76 + pose.elbowFlare * 0.3), -0.32, 0.22).normalize();
      solveTwoBoneIK(_vClavT, wristW, _vPole, ARM_L1, ARM_L2, elbowOut);
      _vMidFore.copy(elbowOut).lerp(wristW, 0.5);

      _vUpperDir.subVectors(elbowOut, _vClavT).normalize();
      _vForeDir.subVectors(wristW, elbowOut).normalize();
      const elbowFlex = clamp01(Math.acos(Math.max(-1, Math.min(1, _vUpperDir.dot(_vForeDir)))) / (0.65 * Math.PI));
      const strike = Math.max(...pose.fingers.map((f) => f.pressDepth));

      _qTwist.setFromAxisAngle(_vForeDir, pose.forearmRoll * 0.72);
      _vHint.copy(_vUp).applyQuaternion(_qTwist);

      this.setBoneWorldPose(`clavicle${side}` as BoneName, _vClavH, _vClavT, _vFwd);
      this.setBoneWorldPose(`upperArm${side}` as BoneName, _vClavT, elbowOut, _vFwd);
      this.setBoneWorldPose(`forearm${side}` as BoneName, elbowOut, _vMidFore, _vUp);
      this.setBoneWorldPose(`forearmTwist${side}` as BoneName, _vMidFore, wristW, _vHint);
      _vTail.copy(wristW).add(_vForeDir);
      this.setBoneWorldPose(`wristAnchor${side}` as BoneName, wristW, _vTail, _vHint);

      morphs[side === "L" ? 1 : 2] = clamp01(0.25 + Math.max(0, shift) * 0.65 + pose.elbowFlare * 0.35);
      morphs[side === "L" ? 3 : 4] = clamp01(elbowFlex * 0.85 + strike * 0.25);
      morphs[side === "L" ? 5 : 6] = clamp01(Math.abs(pose.forearmRoll) * 0.65 + strike * 0.55);
    };

    driveArm("L", wristL, elbowOutL, frame.shoulderShiftL, frame.hands.LH);
    driveArm("R", wristR, elbowOutR, frame.shoulderShiftR, frame.hands.RH);

    // 3. Legs: left solidly planted on floor, right pressing sustain pedal!
    for (const side of ["L", "R"] as const) {
      const sgn = side === "L" ? -1 : 1;
      _vHip.copy(_vPel).add(rotSpine(sgn * 2.1, -0.1, -0.6, 0.15, _vHint));
      if (side === "L") {
        _vAnkle.set(tx * 0.25 - 2.7, -19.8, 6.2);
        _vToe.set(_vAnkle.x, -19.8, 2.2);
      } else {
        _vAnkle.set(2.3, -18.8 - pedal * 0.35, 4.4);
        _vToe.set(2.3, -18.5 - pedal * 0.9, 0.2);
      }
      _vLegPole.set(sgn * 0.14, 0.48, -0.86).normalize();
      solveTwoBoneIK(_vHip, _vAnkle, _vLegPole, 6.8, 12.8, _vKnee);
      this.setBoneWorldPose(`thigh${side}` as BoneName, _vHip, _vKnee, _vUp);
      this.setBoneWorldPose(`shin${side}` as BoneName, _vKnee, _vAnkle, _vFwd);
      this.setBoneWorldPose(`foot${side}` as BoneName, _vAnkle, _vToe, _vUp);
    }
    morphs[7] = pedal;

    // 4. Traveling S-wave along the 4-bone plush ringed tail
    _vTailCur.set(tx, -6.8 + breath * 0.2, SEAT_Z + 2.4);
    const tailOffsets: ReadonlyArray<readonly [number, number, number]> = [
      [0, 1.8, 3.2],
      [0, 3.4, 2.0],
      [0, 4.4, 1.0],
      [0, 3.4, 0.2],
    ];
    for (let i = 0; i < 4; i++) {
      const [ox, oy, oz] = tailOffsets[i];
      const sway = frame.tailWag * (0.4 + i * 0.48) * Math.sin(1.2 - i * 0.55);
      _vTailNext.set(_vTailCur.x + ox + sway * 1.4, _vTailCur.y + oy, _vTailCur.z + oz);
      this.setBoneWorldPose(`tail${i}` as BoneName, _vTailCur, _vTailNext, _vUp);
      _vTailCur.copy(_vTailNext);
    }

    // Mirror exact morph influences onto welded charcoal contour SkinnedMesh
    const cMorphs = this.suitContour.morphTargetInfluences;
    if (cMorphs) {
      for (let m = 0; m < MORPH_COUNT; m++) cMorphs[m] = morphs[m];
    }
  }

  public dispose(): void {
    for (const d of this.disposables) d.dispose();
  }
}
