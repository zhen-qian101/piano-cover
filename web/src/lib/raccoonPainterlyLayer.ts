/**
 * Cohesive Nano Banana wax-crayon / oil-pastel 2D compositor layered in exact
 * lockstep behind (`bgCanvas`) and in front of (`fgCanvas`) the matte crayon
 * 3D 88-key grand piano.
 *
 * - Backdrops (`Stage`, `Side`, `Hands`, `Overhead`): crisp un-mirrored crayon
 *   room plates, cached soft bokeh blur for `Hands`, and crayon-textured wood/slate
 *   floor planks with wobbly hand-drawn charcoal seams for `Overhead`.
 * - Character & hands: freshly extracted wax-crayon raccoon body/head/blink/tail/
 *   overhead sprites, unbroken top-down fingers (zero 180° foreshortening flips),
 *   articulated side-profile finger strips, and crayon-textured tuxedo sleeves
 *   with seamless shoulder caps and double-pass sketched charcoal outlines.
 * - Unifying finish: soft pastel chalk flecks + subtle sketchbook paper-tooth
 *   multiply pass so every layer lives on the same drawing sheet.
 */

import type { HandSide, PianistFrame } from "./pianoFingering";
import {
  STATIC_BACKDROP_META,
  type BackdropId,
  type CameraAngle,
  type LightingConfig,
} from "./raccoonEnvironments";
import type { ThemeMode } from "../types";

export interface Pt2 {
  x: number;
  y: number;
}

export interface Finger2D {
  knuckle: Pt2;
  pip: Pt2;
  dip: Pt2;
  tip: Pt2;
  padTip: Pt2;
  depthZ: number;
  pressBlend: number;
  pressDepth: number;
  lift: number;
  pressing: boolean;
  isThumb: boolean;
}

export interface Hand2D {
  side: HandSide;
  shoulder: Pt2;
  elbow: Pt2;
  wrist: Pt2;
  midKnuckle: Pt2;
  fingers: [Finger2D, Finger2D, Finger2D, Finger2D, Finger2D];
  depthZ: number;
  wristDrop: number;
}

export interface ProjectedScene {
  torsoCenter: Pt2;
  bodyTop: Pt2;
  feetBase: Pt2;
  neckBase: Pt2;
  headCenter: Pt2;
  headTop: Pt2;
  tailBase: Pt2;
  shoulderL: Pt2;
  shoulderR: Pt2;
  hands: { LH: Hand2D; RH: Hand2D };
}

interface FingerMeta {
  url: string;
  aspect: number;
  baseV: number;
  tipV: number;
}

// Measured directly from freshly extracted crayon RGBA cutouts (`nano_assets_meta.json`)
const TOP_PALM_META = {
  aspect: 0.6758,
  wristUV: [0.5379, 0.7399] as const,
  indexKnuckleUV: [0.2154, 0.1493] as const,
  pinkyKnuckleUV: [0.9214, 0.1209] as const,
  midKnuckleUV: [0.4837, 0.0247] as const,
  knuckleUVs: [
    [0.019, 0.3553], // thumb CMC
    [0.2154, 0.1493], // index MCP
    [0.4837, 0.0247], // middle MCP
    [0.7087, 0.0549], // ring MCP
    [0.9214, 0.1209], // pinky MCP
  ] as const,
};

const TOP_FINGERS_RH: readonly FingerMeta[] = [
  { url: "/stage/hands_2d/hand_top_f0.webp", aspect: 0.5167, baseV: 0.8533, tipV: 0.0215 }, // thumb
  { url: "/stage/hands_2d/hand_top_f1.webp", aspect: 0.3278, baseV: 0.9386, tipV: 0.0155 }, // index
  { url: "/stage/hands_2d/hand_top_f2.webp", aspect: 0.2611, baseV: 0.945, tipV: 0.0152 }, // middle
  { url: "/stage/hands_2d/hand_top_f3.webp", aspect: 0.2806, baseV: 0.9342, tipV: 0.0173 }, // ring
  { url: "/stage/hands_2d/hand_top_f4.webp", aspect: 0.3483, baseV: 0.9034, tipV: 0.0203 }, // pinky
];

interface ChalkFleck {
  x: number;
  y: number;
  r: number;
  rot: number;
  spd: number;
  phase: number;
  alpha: number;
  isStar: boolean;
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function buildChalkFlecks(): ChalkFleck[] {
  const rng = makeRng(2026);
  const out: ChalkFleck[] = [];
  for (let i = 0; i < 36; i++) {
    out.push({
      x: rng(),
      y: rng(),
      r: 2.0 + rng() * 2.8,
      rot: rng() * Math.PI,
      spd: 0.01 + rng() * 0.018,
      phase: rng() * Math.PI * 2,
      alpha: 0.2 + rng() * 0.38,
      isStar: rng() > 0.68,
    });
  }
  return out;
}

function drawCoverImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement | HTMLCanvasElement,
  w: number,
  h: number,
  focusX: number,
  focusY: number,
): void {
  const iw = img.width || 1;
  const ih = img.height || 1;
  const scale = Math.max(w / iw, h / ih);
  const dw = iw * scale;
  const dh = ih * scale;
  const dx = (w - dw) * focusX;
  const dy = (h - dh) * focusY;
  ctx.drawImage(img, dx, dy, dw, dh);
}

type Affine2D = readonly [number, number, number, number, number, number];

/**
 * Exact 3-point 2D affine solver mapping source pixels `(s0, s1, s2)` onto
 * live projected screen points `(d0, d1, d2)`. Handles mirroring naturally.
 */
function solveAffine3(
  s0: Pt2,
  s1: Pt2,
  s2: Pt2,
  d0: Pt2,
  d1: Pt2,
  d2: Pt2,
): Affine2D | null {
  const u1 = s1.x - s0.x;
  const v1 = s1.y - s0.y;
  const u2 = s2.x - s0.x;
  const v2 = s2.y - s0.y;
  const det = u1 * v2 - u2 * v1;
  if (Math.abs(det) < 1e-4) return null;
  const inv = 1 / det;
  const x1 = d1.x - d0.x;
  const y1 = d1.y - d0.y;
  const x2 = d2.x - d0.x;
  const y2 = d2.y - d0.y;
  const a = (x1 * v2 - x2 * v1) * inv;
  const c = (u1 * x2 - u2 * x1) * inv;
  const b = (y1 * v2 - y2 * v1) * inv;
  const d = (u1 * y2 - u2 * y1) * inv;
  const e = d0.x - a * s0.x - c * s0.y;
  const f = d0.y - b * s0.x - d * s0.y;
  if (![a, b, c, d, e, f].every(Number.isFinite)) return null;
  return [a, b, c, d, e, f];
}

function applyAffine(m: Affine2D, x: number, y: number): Pt2 {
  return { x: m[0] * x + m[2] * y + m[4], y: m[1] * x + m[3] * y + m[5] };
}

/**
 * Height-aware soft drop shadow cast on piano keys underneath a fingertip:
 * hovering fingers cast a softer shifted shadow; pressing fingers anchor tightly.
 */
function drawFingerKeyShadow(
  ctx: CanvasRenderingContext2D,
  padTip: Pt2,
  pressBlend: number,
  radiusPx: number,
  isLight: boolean,
): void {
  const p = Math.max(0, Math.min(1, pressBlend));
  const dx = (1 - p) * 4.0;
  const dy = (1 - p) * 7.0 + p * 1.5;
  const r = radiusPx * (1.28 - 0.28 * p);
  const alpha = (0.12 + 0.22 * p) * (isLight ? 0.85 : 1.0);
  const sx = padTip.x + dx;
  const sy = padTip.y + dy;
  ctx.save();
  const sg = ctx.createRadialGradient(sx, sy, 1, sx, sy, r);
  sg.addColorStop(0, `rgba(26, 16, 12, ${alpha.toFixed(3)})`);
  sg.addColorStop(1, "rgba(26, 16, 12, 0)");
  ctx.fillStyle = sg;
  ctx.beginPath();
  ctx.ellipse(sx, sy, r, r * (0.56 - 0.1 * p), 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/**
 * Draw one unbroken wax-crayon top-down finger sprite anchored cleanly at its
 * affine-mapped palm root with natural pressing highlight, tip shade, knuckle crease,
 * and subtle key-bounce tint.
 */
function drawTopDownFinger(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  meta: FingerMeta,
  root: Pt2,
  dirAngle: number,
  targetDistPx: number,
  drawW: number,
  seatBack: number,
  pressBlend: number,
  side: HandSide,
  mirrorX: boolean,
): void {
  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  if (iw <= 0 || ih <= 0) return;

  const ux = Math.cos(dirAngle);
  const uy = Math.sin(dirAngle);
  const rx = -uy;
  const ry = ux;

  const drawLen = targetDistPx + seatBack;
  const baseX = root.x - ux * seatBack;
  const baseY = root.y - uy * seatBack;
  const spanV = meta.baseV - meta.tipV;
  const imgDrawH = drawLen / spanV;
  const drawY = -meta.tipV * imgDrawH - drawLen;
  const p = Math.max(0, Math.min(1, pressBlend));

  ctx.save();
  ctx.translate(baseX, baseY);
  ctx.transform(rx, ry, -ux, -uy, 0, 0);
  if (mirrorX) ctx.scale(-1, 1);

  ctx.drawImage(img, 0, 0, iw, ih, -drawW * 0.5, drawY, drawW, imgDrawH);

  // Gentle natural top-down pressing depth cues (no harsh horizontal stripes or banding)
  if (p > 0.06) {
    // 1. Soft sunlit highlight over the raised PIP arch
    const hlY = -drawLen * 0.45;
    const hlR = drawW * 0.48;
    const hlg = ctx.createRadialGradient(0, hlY, hlR * 0.06, 0, hlY, hlR);
    hlg.addColorStop(0, `rgba(255, 246, 232, ${(0.16 * p).toFixed(3)})`);
    hlg.addColorStop(1, "rgba(255, 246, 232, 0)");
    ctx.fillStyle = hlg;
    ctx.beginPath();
    ctx.ellipse(0, hlY, hlR * 0.58, drawLen * 0.16, 0, 0, Math.PI * 2);
    ctx.fill();

    // 2. Soft feathered warm shading along the dipped distal fingertip
    const tipSh = ctx.createRadialGradient(0, -drawLen * 0.88, drawW * 0.08, 0, -drawLen * 0.84, drawW * 0.52);
    tipSh.addColorStop(0, `rgba(145, 72, 44, ${(0.16 * p).toFixed(3)})`);
    tipSh.addColorStop(1, "rgba(145, 72, 44, 0)");
    ctx.fillStyle = tipSh;
    ctx.beginPath();
    ctx.ellipse(0, -drawLen * 0.84, drawW * 0.44, drawLen * 0.2, 0, 0, Math.PI * 2);
    ctx.fill();

    // 3. Subtle key-bounce tint right at the fingertip pad
    const tintRgb = side === "RH" ? "245, 190, 65" : "109, 158, 199";
    const bg = ctx.createRadialGradient(0, -drawLen * 0.94, 1, 0, -drawLen * 0.94, drawW * 0.42);
    bg.addColorStop(0, `rgba(${tintRgb}, ${(0.18 * p).toFixed(3)})`);
    bg.addColorStop(1, `rgba(${tintRgb}, 0)`);
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.arc(0, -drawLen * 0.94, drawW * 0.42, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function evalCubicBezier(p0: Pt2, p1: Pt2, p2: Pt2, p3: Pt2, t: number): Pt2 {
  const u = 1 - t;
  const u2 = u * u;
  const t2 = t * t;
  return {
    x: u2 * u * p0.x + 3 * u2 * t * p1.x + 3 * u * t2 * p2.x + t2 * t * p3.x,
    y: u2 * u * p0.y + 3 * u2 * t * p1.y + 3 * u * t2 * p2.y + t2 * t * p3.y,
  };
}

/**
 * Draw one continuous, unbroken curved wax-crayon side-profile finger using
 * the seamless Nano Banana peach skin swatch, anatomical taper proportional to
 * the wrist, upward piano arch enforcement, beveled fingernail, and open-root
 * double-pass charcoal outline.
 */
function drawCurvedCrayonFinger(
  ctx: CanvasRenderingContext2D,
  skinImg: HTMLImageElement | null,
  root: Pt2,
  f: Finger2D,
  palmArchLen: number,
  fingerThick: number,
  minLenMul: number,
  maxLenMul: number,
  mirrorSide: boolean,
  depthRank: number,
  isFarGroup: boolean,
  seed: number,
): void {
  const p = Math.max(0, Math.min(1, f.pressBlend));
  let tipEnd: Pt2 = { x: f.padTip.x, y: f.padTip.y };

  let dx = tipEnd.x - root.x;
  let dy = tipEnd.y - root.y;
  let chordLen = Math.hypot(dx, dy);
  if (chordLen < 2) {
    dx = mirrorSide ? -1 : 1;
    dy = 0.25;
    chordLen = Math.hypot(dx, dy);
  }

  const minLen = palmArchLen * minLenMul;
  const maxHoverLen = palmArchLen * maxLenMul;
  if (p > 0.25) {
    // Pressing fingers stay locked on the depressed key pad (only guard extreme collapse)
    const minPressLen = minLen * 0.72;
    if (chordLen < minPressLen) {
      const sc = minPressLen / chordLen;
      tipEnd = { x: root.x + dx * sc, y: root.y + dy * sc };
      dx = tipEnd.x - root.x;
      dy = tipEnd.y - root.y;
      chordLen = minPressLen;
    }
  } else if (chordLen < minLen || chordLen > maxHoverLen) {
    const targetLen = Math.max(minLen, Math.min(maxHoverLen, chordLen));
    const sc = targetLen / chordLen;
    tipEnd = { x: root.x + dx * sc, y: root.y + dy * sc };
    dx = tipEnd.x - root.x;
    dy = tipEnd.y - root.y;
    chordLen = targetLen;
  }

  const ux = dx / chordLen;
  const uy = dy / chordLen;
  // Normal guaranteed to point UPWARD in screen space (ny <= 0)
  let nx = -uy;
  let ny = ux;
  if (ny > 0) {
    nx = -nx;
    ny = -ny;
  }

  // Gentle convex upward piano arch (never straight or snapped backward)
  const minArch = palmArchLen * (f.isThumb ? 0.05 : 0.1 + 0.07 * p);
  const idealPip: Pt2 = {
    x: root.x + ux * chordLen * 0.36 + nx * minArch * 1.15,
    y: root.y + uy * chordLen * 0.36 + ny * minArch * 1.15,
  };
  const idealDip: Pt2 = {
    x: root.x + ux * chordLen * 0.72 + nx * minArch * 0.68,
    y: root.y + uy * chordLen * 0.72 + ny * minArch * 0.68,
  };

  let p1: Pt2 = {
    x: f.pip.x * 0.48 + idealPip.x * 0.52,
    y: f.pip.y * 0.48 + idealPip.y * 0.52,
  };
  let p2: Pt2 = {
    x: f.dip.x * 0.45 + idealDip.x * 0.55,
    y: f.dip.y * 0.45 + idealDip.y * 0.55,
  };

  const h1 = (p1.x - root.x) * nx + (p1.y - root.y) * ny;
  if (h1 < minArch) {
    const push = minArch - h1;
    p1 = { x: p1.x + nx * push, y: p1.y + ny * push };
  }
  const h2 = (p2.x - root.x) * nx + (p2.y - root.y) * ny;
  const minDipArch = minArch * 0.5;
  if (h2 < minDipArch) {
    const push = minDipArch - h2;
    p2 = { x: p2.x + nx * push, y: p2.y + ny * push };
  }

  const thick = Math.max(5.5, fingerThick);
  const segs = 14;
  const spine: Pt2[] = [];
  const radii: number[] = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    spine.push(evalCubicBezier(root, p1, p2, tipEnd, t));
    radii.push(thick * (0.5 - 0.14 * t));
  }

  const dorsal: Pt2[] = [];
  const ventral: Pt2[] = [];
  for (let i = 0; i <= segs; i++) {
    const prev = spine[Math.max(0, i - 1)];
    const next = spine[Math.min(segs, i + 1)];
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const tl = Math.hypot(tx, ty) || 1;
    let snx = -ty / tl;
    let sny = tx / tl;
    if (snx * nx + sny * ny < 0) {
      snx = -snx;
      sny = -sny;
    }
    dorsal.push({ x: spine[i].x + snx * radii[i], y: spine[i].y + sny * radii[i] });
    ventral.push({ x: spine[i].x - snx * radii[i], y: spine[i].y - sny * radii[i] });
  }

  const tipC = spine[segs];
  const tipR = radii[segs];
  const startCapAng = Math.atan2(dorsal[segs].y - tipC.y, dorsal[segs].x - tipC.x);
  const endCapAng = Math.atan2(ventral[segs].y - tipC.y, ventral[segs].x - tipC.x);
  const fwdX = tipC.x - spine[segs - 1].x;
  const fwdY = tipC.y - spine[segs - 1].y;
  const midCross = (dorsal[segs].x - tipC.x) * fwdY - (dorsal[segs].y - tipC.y) * fwdX;
  const anticlockwise = midCross < 0;

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(dorsal[0].x, dorsal[0].y);
  for (let i = 1; i <= segs; i++) ctx.lineTo(dorsal[i].x, dorsal[i].y);
  ctx.arc(tipC.x, tipC.y, tipR, startCapAng, endCapAng, anticlockwise);
  for (let i = segs - 1; i >= 0; i--) ctx.lineTo(ventral[i].x, ventral[i].y);
  ctx.closePath();

  const skinPat = skinImg ? ctx.createPattern(skinImg, "repeat") : null;
  if (skinPat) {
    ctx.fillStyle = skinPat;
    ctx.fill();
  } else {
    ctx.fillStyle = "#f2bfa0";
    ctx.fill();
  }

  const midIdx = Math.floor(segs * 0.45);
  const cylG = ctx.createLinearGradient(
    dorsal[midIdx].x,
    dorsal[midIdx].y,
    ventral[midIdx].x,
    ventral[midIdx].y,
  );
  cylG.addColorStop(0, isFarGroup ? "rgba(255, 240, 224, 0.14)" : "rgba(255, 244, 228, 0.24)");
  cylG.addColorStop(0.55, "rgba(255, 210, 180, 0.0)");
  cylG.addColorStop(1, "rgba(145, 76, 48, 0.28)");
  ctx.fillStyle = cylG;
  ctx.fill();

  const depthShade = isFarGroup ? 0.22 - depthRank * 0.06 : (4 - depthRank) * 0.04;
  if (depthShade > 0.001) {
    ctx.fillStyle = `rgba(145, 76, 48, ${depthShade.toFixed(3)})`;
    ctx.fill();
  }

  // Beveled pale-cream curved side-profile fingernail
  const nailIdx = segs - 1;
  const nailTx = spine[segs].x - spine[segs - 2].x;
  const nailTy = spine[segs].y - spine[segs - 2].y;
  const nailAng = Math.atan2(nailTy, nailTx);
  const nailCx = dorsal[nailIdx].x * 0.72 + spine[nailIdx].x * 0.28;
  const nailCy = dorsal[nailIdx].y * 0.72 + spine[nailIdx].y * 0.28;
  ctx.save();
  ctx.translate(nailCx, nailCy);
  ctx.rotate(nailAng);
  ctx.fillStyle = isFarGroup ? "rgba(244, 222, 206, 0.74)" : "rgba(254, 238, 226, 0.86)";
  ctx.strokeStyle = isFarGroup ? "rgba(92, 60, 46, 0.42)" : "rgba(88, 56, 42, 0.54)";
  ctx.lineWidth = Math.max(0.7, tipR * 0.14);
  ctx.beginPath();
  ctx.ellipse(0, 0, tipR * 0.84, tipR * 0.4, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  // Subtle curved PIP & DIP wax-crayon knuckle crease ticks
  for (const frac of [0.36, 0.68]) {
    const k = Math.min(segs - 2, Math.max(2, Math.round(segs * frac)));
    const a = dorsal[k];
    const b = spine[k];
    ctx.strokeStyle = isFarGroup ? "rgba(92, 58, 42, 0.3)" : "rgba(86, 54, 38, 0.4)";
    ctx.lineWidth = Math.max(0.75, thick * 0.055);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(a.x * 0.86 + b.x * 0.14, a.y * 0.86 + b.y * 0.14);
    ctx.lineTo(a.x * 0.45 + b.x * 0.55, a.y * 0.45 + b.y * 0.55);
    ctx.stroke();
  }

  // Open-root continuous double-pass charcoal/warm-brown wax-crayon outline
  const rng1 = makeRng(seed);
  const strokeRgb = isFarGroup ? "68, 44, 34" : "48, 34, 26";
  const mainAlpha = isFarGroup ? 0.62 : 0.82;
  const traceOpen = (lw: number, alpha: number, amp: number) => {
    ctx.strokeStyle = `rgba(${strokeRgb}, ${alpha.toFixed(2)})`;
    ctx.lineWidth = lw;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(dorsal[0].x, dorsal[0].y);
    for (let i = 1; i <= segs; i++) {
      ctx.lineTo(dorsal[i].x + (rng1() - 0.5) * amp, dorsal[i].y + (rng1() - 0.5) * amp);
    }
    ctx.arc(tipC.x, tipC.y, tipR, startCapAng, endCapAng, anticlockwise);
    for (let i = segs - 1; i >= 0; i--) {
      ctx.lineTo(ventral[i].x + (rng1() - 0.5) * amp, ventral[i].y + (rng1() - 0.5) * amp);
    }
    ctx.stroke();
  };
  traceOpen(Math.max(1.2, thick * 0.095), mainAlpha, 0.45);
  traceOpen(Math.max(0.85, thick * 0.055), mainAlpha * 0.36, 0.85);
  ctx.restore();
}

/**
 * Tailored forearm-aligned white French shirt cuff tucked cleanly inside a
 * slightly overlapping midnight-indigo tuxedo sleeve hem lip with gold buttons.
 */
function drawCrayonCuff(
  ctx: CanvasRenderingContext2D,
  sleeveEnd: Pt2,
  wristPt: Pt2,
  jacketW: number,
  isFarArm: boolean,
  isLight: boolean,
  sleevePat: HTMLCanvasElement | null,
  seed: number,
): void {
  const dx = wristPt.x - sleeveEnd.x;
  const dy = wristPt.y - sleeveEnd.y;
  const armLen = Math.hypot(dx, dy) || 1;
  const ang = Math.atan2(dy, dx);
  const flipY = Math.cos(ang) < 0;

  const cuffH = jacketW * 0.86;
  const cuffStart = -jacketW * 0.14;
  const cuffEnd = Math.max(armLen, jacketW * 0.34) + jacketW * 0.04;
  const cuffW = cuffEnd - cuffStart;
  const cuffR = Math.max(2, cuffH * 0.12);

  ctx.save();
  ctx.translate(sleeveEnd.x, sleeveEnd.y);
  ctx.rotate(ang);
  if (flipY) ctx.scale(1, -1);

  // 1. Crisp cream-white French shirt cuff emerging strictly along forearm axis
  ctx.beginPath();
  ctx.roundRect(cuffStart, -cuffH * 0.5, cuffW, cuffH, cuffR);
  const wg = ctx.createLinearGradient(0, -cuffH * 0.5, 0, cuffH * 0.5);
  if (isFarArm) {
    wg.addColorStop(0, "#ede5d6");
    wg.addColorStop(0.55, "#dfd5c3");
    wg.addColorStop(1, "#c9bba6");
  } else {
    wg.addColorStop(0, "#fbf6eb");
    wg.addColorStop(0.55, "#efe6d4");
    wg.addColorStop(1, "#d9ccb6");
  }
  ctx.fillStyle = wg;
  ctx.fill();

  // Subtle hand-sketched cuff fold crease
  ctx.strokeStyle = "rgba(130, 120, 108, 0.35)";
  ctx.lineWidth = Math.max(0.8, jacketW * 0.032);
  ctx.beginPath();
  ctx.moveTo(cuffEnd - cuffW * 0.24, -cuffH * 0.36);
  ctx.lineTo(cuffEnd - cuffW * 0.28, cuffH * 0.36);
  ctx.stroke();

  // Double-pass dark charcoal-brown outline on white cuff
  const rng = makeRng(seed);
  ctx.strokeStyle = isFarArm ? "rgba(46, 36, 32, 0.72)" : "rgba(38, 30, 26, 0.86)";
  ctx.lineWidth = Math.max(1.2, jacketW * 0.052);
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.roundRect(
    cuffStart + (rng() - 0.5) * 0.6,
    -cuffH * 0.5 + (rng() - 0.5) * 0.6,
    cuffW,
    cuffH,
    cuffR,
  );
  ctx.stroke();

  // Tiny warm-gold wax-crayon cufflink button near lower outer edge
  const btnR = Math.max(1.8, jacketW * 0.072);
  const bx = armLen - jacketW * 0.14;
  const by = cuffH * 0.24;
  ctx.fillStyle = isFarArm ? "#c99842" : "#e5b654";
  ctx.strokeStyle = "rgba(74, 48, 22, 0.8)";
  ctx.lineWidth = Math.max(0.7, jacketW * 0.028);
  ctx.beginPath();
  ctx.arc(bx, by, btnR, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "rgba(255, 246, 210, 0.65)";
  ctx.beginPath();
  ctx.arc(bx - btnR * 0.28, by - btnR * 0.28, btnR * 0.32, 0, Math.PI * 2);
  ctx.fill();

  // 2. Overlapping tailored midnight-indigo tuxedo sleeve cuff hem lip
  const lipH = jacketW * 1.02;
  const lipX = -jacketW * 0.26;
  const lipW = jacketW * 0.32;
  ctx.beginPath();
  ctx.roundRect(lipX, -lipH * 0.5, lipW, lipH, jacketW * 0.1);
  const pat = sleevePat ? ctx.createPattern(sleevePat, "repeat") : null;
  ctx.fillStyle =
    pat ?? (isFarArm ? (isLight ? "#24304c" : "#1b2439") : isLight ? "#32446a" : "#283656");
  ctx.fill();
  ctx.fillStyle = isFarArm ? "rgba(16, 22, 36, 0.28)" : "rgba(28, 38, 60, 0.16)";
  ctx.fill();
  ctx.strokeStyle = "rgba(28, 22, 20, 0.86)";
  ctx.lineWidth = Math.max(1.3, jacketW * 0.056);
  ctx.stroke();

  if (!isFarArm) {
    // Two tiny tailored gold sleeve buttons on the near tuxedo cuff lip
    const sbR = Math.max(1.2, jacketW * 0.044);
    for (const offX of [lipX + lipW * 0.36, lipX + lipW * 0.68]) {
      ctx.fillStyle = "#dfb050";
      ctx.strokeStyle = "rgba(68, 46, 22, 0.72)";
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.arc(offX, lipH * 0.28, sbR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
  ctx.restore();
}

/**
 * Seamless arched wax-crayon wrist & palm emerging straight out of the white
 * French shirt cuff, with an open knuckle mouth so the near fingers flow out
 * continuously with zero straight vertical seam.
 */
function drawUnifiedSidePalm(
  ctx: CanvasRenderingContext2D,
  skinImg: HTMLImageElement | null,
  wristPt: Pt2,
  knuckleCenter: Pt2,
  palmDir: Pt2,
  downNorm: Pt2,
  wristH: number,
  palmArchLen: number,
  isFarArm: boolean,
  seed: number,
): void {
  const ux = palmDir.x;
  const uy = palmDir.y;
  const dx = downNorm.x;
  const dy = downNorm.y;

  const base: Pt2 = {
    x: wristPt.x - ux * (wristH * 0.18),
    y: wristPt.y - uy * (wristH * 0.18),
  };

  // Dorsal arch (upper silhouette from cuff -> gently rounded knuckle dome)
  const d0: Pt2 = { x: base.x - dx * wristH * 0.46, y: base.y - dy * wristH * 0.46 };
  const d1: Pt2 = {
    x: wristPt.x + ux * palmArchLen * 0.36 - dx * wristH * 0.44,
    y: wristPt.y + uy * palmArchLen * 0.36 - dy * wristH * 0.44,
  };
  const d2: Pt2 = {
    x: wristPt.x + ux * palmArchLen * 0.76 - dx * wristH * 0.68,
    y: wristPt.y + uy * palmArchLen * 0.76 - dy * wristH * 0.68,
  };
  const d3: Pt2 = {
    x: knuckleCenter.x - ux * palmArchLen * 0.04 - dx * wristH * 0.36,
    y: knuckleCenter.y - uy * palmArchLen * 0.04 - dy * wristH * 0.36,
  };

  // Ventral palm heel (lower silhouette rounding gracefully back into cuff)
  const v3: Pt2 = {
    x: knuckleCenter.x - ux * palmArchLen * 0.04 + dx * wristH * 0.38,
    y: knuckleCenter.y - uy * palmArchLen * 0.04 + dy * wristH * 0.38,
  };
  const v2: Pt2 = {
    x: wristPt.x + ux * palmArchLen * 0.66 + dx * wristH * 0.62,
    y: wristPt.y + uy * palmArchLen * 0.66 + dy * wristH * 0.62,
  };
  const v1: Pt2 = {
    x: wristPt.x + ux * palmArchLen * 0.28 + dx * wristH * 0.6,
    y: wristPt.y + uy * palmArchLen * 0.28 + dy * wristH * 0.6,
  };
  const v0: Pt2 = { x: base.x + dx * wristH * 0.46, y: base.y + dy * wristH * 0.46 };

  const mouthCtrl: Pt2 = {
    x: knuckleCenter.x + ux * palmArchLen * 0.1 + dx * wristH * 0.02,
    y: knuckleCenter.y + uy * palmArchLen * 0.1 + dy * wristH * 0.02,
  };

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(d0.x, d0.y);
  ctx.bezierCurveTo(d1.x, d1.y, d2.x, d2.y, d3.x, d3.y);
  ctx.quadraticCurveTo(mouthCtrl.x, mouthCtrl.y, v3.x, v3.y);
  ctx.bezierCurveTo(v2.x, v2.y, v1.x, v1.y, v0.x, v0.y);
  ctx.closePath();

  const skinPat = skinImg ? ctx.createPattern(skinImg, "repeat") : null;
  ctx.fillStyle = skinPat ?? "#f2bfa0";
  ctx.fill();

  const midX = (wristPt.x + knuckleCenter.x) * 0.5;
  const midY = (wristPt.y + knuckleCenter.y) * 0.5;
  const cylG = ctx.createLinearGradient(
    midX - dx * wristH * 0.56,
    midY - dy * wristH * 0.56,
    midX + dx * wristH * 0.56,
    midY + dy * wristH * 0.56,
  );
  cylG.addColorStop(0, isFarArm ? "rgba(255, 240, 224, 0.12)" : "rgba(255, 244, 228, 0.22)");
  cylG.addColorStop(0.55, "rgba(255, 210, 180, 0.0)");
  cylG.addColorStop(1, "rgba(145, 76, 48, 0.26)");
  ctx.fillStyle = cylG;
  ctx.fill();

  if (isFarArm) {
    ctx.fillStyle = "rgba(130, 68, 44, 0.16)";
    ctx.fill();
  }

  // Soft wrist/thenar tendon shading tick
  ctx.strokeStyle = isFarArm ? "rgba(120, 74, 52, 0.2)" : "rgba(120, 74, 52, 0.28)";
  ctx.lineWidth = Math.max(0.8, wristH * 0.045);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(
    wristPt.x + ux * palmArchLen * 0.26 + dx * wristH * 0.14,
    wristPt.y + uy * palmArchLen * 0.26 + dy * wristH * 0.14,
  );
  ctx.quadraticCurveTo(
    wristPt.x + ux * palmArchLen * 0.54 + dx * wristH * 0.2,
    wristPt.y + uy * palmArchLen * 0.54 + dy * wristH * 0.2,
    knuckleCenter.x - ux * palmArchLen * 0.16 + dx * wristH * 0.1,
    knuckleCenter.y - uy * palmArchLen * 0.16 + dy * wristH * 0.1,
  );
  ctx.stroke();

  // Double-pass open-mouth sketchy charcoal-brown outline ONLY on dorsal & ventral edges
  const rng = makeRng(seed);
  const strokeRgb = isFarArm ? "68, 44, 34" : "48, 34, 26";
  const mainAlpha = isFarArm ? 0.68 : 0.84;
  const drawEdge = (lw: number, alpha: number, amp: number) => {
    const j = () => (rng() - 0.5) * amp;
    ctx.strokeStyle = `rgba(${strokeRgb}, ${alpha.toFixed(2)})`;
    ctx.lineWidth = lw;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(d0.x, d0.y);
    ctx.bezierCurveTo(d1.x + j(), d1.y + j(), d2.x + j(), d2.y + j(), d3.x, d3.y);
    ctx.moveTo(v3.x, v3.y);
    ctx.bezierCurveTo(v2.x + j(), v2.y + j(), v1.x + j(), v1.y + j(), v0.x, v0.y);
    ctx.stroke();
  };
  drawEdge(Math.max(1.3, wristH * 0.068), mainAlpha, 0.55);
  drawEdge(Math.max(0.9, wristH * 0.04), mainAlpha * 0.36, 1.0);
  ctx.restore();
}

/**
 * Hand-sketched jittered polyline path helper for authentic wax-crayon contours.
 */
function traceJitteredEdge(
  ctx: CanvasRenderingContext2D,
  edge: Pt2[],
  amp: number,
  seed: number,
): void {
  if (edge.length === 0) return;
  const rng = makeRng(seed);
  ctx.moveTo(edge[0].x + (rng() - 0.5) * amp, edge[0].y + (rng() - 0.5) * amp);
  for (let i = 1; i < edge.length; i++) {
    ctx.lineTo(edge[i].x + (rng() - 0.5) * amp, edge[i].y + (rng() - 0.5) * amp);
  }
}

/**
 * Smooth tapered wax-crayon tuxedo sleeve with seamless semicircular shoulder cap,
 * crayon grain pattern fill, waxy highlight stroke, and double-pass charcoal outline.
 */
function drawCrayonSleeve(
  ctx: CanvasRenderingContext2D,
  shoulder: Pt2,
  elbow: Pt2,
  wrist: Pt2,
  shoulderW: number,
  wristW: number,
  isFarArm: boolean,
  isLight: boolean,
  patternCanvas: HTMLCanvasElement | null,
  seed: number,
): void {
  const segs = 14;
  const pts: Array<{ x: number; y: number; w: number }> = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const u = 1 - t;
    const x = u * u * shoulder.x + 2 * u * t * elbow.x + t * t * wrist.x;
    const y = u * u * shoulder.y + 2 * u * t * elbow.y + t * t * wrist.y;
    const w = shoulderW + (wristW - shoulderW) * (t * 0.82 + t * t * 0.18);
    pts.push({ x, y, w });
  }

  const leftEdge: Pt2[] = [];
  const rightEdge: Pt2[] = [];
  for (let i = 0; i <= segs; i++) {
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(segs, i + 1)];
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const tl = Math.hypot(tx, ty) || 1;
    const nx = -ty / tl;
    const ny = tx / tl;
    leftEdge.push({ x: pts[i].x + nx * pts[i].w * 0.5, y: pts[i].y + ny * pts[i].w * 0.5 });
    rightEdge.push({ x: pts[i].x - nx * pts[i].w * 0.5, y: pts[i].y - ny * pts[i].w * 0.5 });
  }

  const startCapAng = Math.atan2(rightEdge[0].y - shoulder.y, rightEdge[0].x - shoulder.x);
  const endCapAng = Math.atan2(leftEdge[0].y - shoulder.y, leftEdge[0].x - shoulder.x);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(leftEdge[0].x, leftEdge[0].y);
  for (let i = 1; i <= segs; i++) ctx.lineTo(leftEdge[i].x, leftEdge[i].y);
  for (let i = segs; i >= 0; i--) ctx.lineTo(rightEdge[i].x, rightEdge[i].y);
  ctx.arc(shoulder.x, shoulder.y, shoulderW * 0.5, startCapAng, endCapAng, true);
  ctx.closePath();

  // Base midnight-indigo wax-crayon pattern fill (or soft fallback tone before load)
  const pat = patternCanvas ? ctx.createPattern(patternCanvas, "repeat") : null;
  if (pat) {
    ctx.fillStyle = pat;
    ctx.fill();
  } else {
    ctx.fillStyle = isFarArm ? (isLight ? "#24304c" : "#1b2439") : isLight ? "#32446a" : "#283656";
    ctx.fill();
  }

  // Subtle soft directional wax shading pass over the sleeve polygon
  const grad = ctx.createLinearGradient(shoulder.x, shoulder.y, wrist.x, wrist.y);
  if (isFarArm) {
    grad.addColorStop(0, "rgba(18, 22, 36, 0.24)");
    grad.addColorStop(0.55, "rgba(16, 20, 32, 0.32)");
    grad.addColorStop(1, "rgba(24, 30, 46, 0.16)");
  } else {
    grad.addColorStop(0, "rgba(195, 212, 240, 0.14)");
    grad.addColorStop(0.5, "rgba(22, 28, 44, 0.08)");
    grad.addColorStop(1, "rgba(28, 36, 56, 0.14)");
  }
  ctx.fillStyle = grad;
  ctx.fill();

  // Waxy slate-blue highlight crayon streak along the upper sleeve fold
  ctx.strokeStyle = isFarArm ? "rgba(180,198,230,0.14)" : "rgba(210,224,248,0.24)";
  ctx.lineWidth = Math.max(1.6, wristW * 0.1);
  ctx.lineCap = "round";
  ctx.beginPath();
  for (let i = 1; i < segs; i++) {
    const hx = leftEdge[i].x * 0.72 + rightEdge[i].x * 0.28;
    const hy = leftEdge[i].y * 0.72 + rightEdge[i].y * 0.28;
    if (i === 1) ctx.moveTo(hx, hy);
    else ctx.lineTo(hx, hy);
  }
  ctx.stroke();

  // Double-pass hand-sketched dark charcoal-brown crayon outline
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "rgba(30, 24, 22, 0.84)";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  traceJitteredEdge(ctx, leftEdge, 1.35, seed);
  traceJitteredEdge(ctx, rightEdge, 1.35, seed + 19);
  ctx.stroke();

  ctx.strokeStyle = "rgba(30, 24, 22, 0.36)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  traceJitteredEdge(ctx, leftEdge, 2.3, seed + 71);
  traceJitteredEdge(ctx, rightEdge, 2.3, seed + 131);
  ctx.stroke();
  ctx.restore();
}

export class RaccoonPainterlyLayer {
  private readonly images = new Map<string, HTMLImageElement>();
  private readonly blurredBackdrops = new Map<BackdropId, HTMLCanvasElement>();
  private readonly floorPatterns = new Map<BackdropId, HTMLCanvasElement>();
  private readonly sleevePatterns = new Map<string, HTMLCanvasElement>();
  private readonly flecks = buildChalkFlecks();
  private loaded = 0;
  private total = 0;

  constructor() {
    const urls: string[] = [
      "/stage/character/raccoon_stage_body.webp",
      "/stage/character/raccoon_stage_head.webp",
      "/stage/character/raccoon_stage_head_blink.webp",
      "/stage/character/raccoon_tail.webp",
      "/stage/character/raccoon_overhead.webp",
      "/stage/hands_2d/hand_top_palm.webp",
      "/stage/hands_2d/hand_crayon_skin.webp",
      ...TOP_FINGERS_RH.map((f) => f.url),
      "/stage/backdrops/concert.webp",
      "/stage/backdrops/living_room.webp",
      "/stage/backdrops/rooftop.webp",
      "/stage/backdrops/studio.webp",
      "/stage/backdrops/cafe.webp",
      "/stage/piano/piano_crayon_ebony.webp",
      "/stage/piano/piano_crayon_wood.webp",
      "/stage/piano/piano_crayon_paper.webp",
    ];
    this.total = urls.length;
    for (const url of urls) {
      const im = new Image();
      im.decoding = "async";
      im.onload = () => {
        this.loaded += 1;
      };
      im.onerror = () => {
        this.loaded += 1;
      };
      im.src = url;
      this.images.set(url, im);
    }
  }

  public isReady(): boolean {
    return this.loaded >= this.total;
  }

  private getImg(url: string): HTMLImageElement | null {
    const im = this.images.get(url);
    return im && im.complete && im.naturalWidth > 0 ? im : null;
  }

  private getBlurredBackdrop(id: BackdropId): HTMLCanvasElement | null {
    const cached = this.blurredBackdrops.get(id);
    if (cached) return cached;
    const src = this.getImg(`/stage/backdrops/${id}.webp`);
    if (!src) return null;
    const c = document.createElement("canvas");
    c.width = 480;
    c.height = 270;
    const cx = c.getContext("2d");
    if (!cx) return null;
    cx.filter = "blur(8px)";
    cx.drawImage(src, -16, -16, c.width + 32, c.height + 32);
    cx.filter = "none";
    this.blurredBackdrops.set(id, c);
    return c;
  }

  private getSleevePattern(isFarArm: boolean, isLight: boolean): HTMLCanvasElement | null {
    const key = `${isFarArm ? "f" : "n"}_${isLight ? "l" : "d"}`;
    const cached = this.sleevePatterns.get(key);
    if (cached) return cached;
    const ebony = this.getImg("/stage/piano/piano_crayon_ebony.webp");
    if (!ebony) return null;
    const c = document.createElement("canvas");
    c.width = 256;
    c.height = 256;
    const cx = c.getContext("2d")!;
    cx.drawImage(ebony, 0, 0, 256, 256);
    // Tint charcoal crayon grain to match midnight-indigo wax-crayon coat of raccoon_stage_body
    cx.globalCompositeOperation = "screen";
    cx.fillStyle = isFarArm ? (isLight ? "#1b2848" : "#15203a") : isLight ? "#2a3e6b" : "#22345c";
    cx.fillRect(0, 0, 256, 256);
    cx.globalCompositeOperation = "source-over";
    cx.fillStyle = isFarArm ? "rgba(18, 26, 48, 0.42)" : "rgba(32, 48, 86, 0.34)";
    cx.fillRect(0, 0, 256, 256);
    this.sleevePatterns.set(key, c);
    return c;
  }

  private getOverheadFloor(id: BackdropId, lc: LightingConfig): HTMLCanvasElement {
    const cached = this.floorPatterns.get(id);
    if (cached) return cached;
    const wood = this.getImg("/stage/piano/piano_crayon_wood.webp");
    const size = 512;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d")!;
    const rng = makeRng(id.length * 913 + 77);

    if (wood) {
      ctx.drawImage(wood, 0, 0, size, size);
      ctx.globalCompositeOperation = "multiply";
      ctx.fillStyle = lc.floorBase;
      ctx.globalAlpha = id === "living_room" ? 0.48 : 0.78;
      ctx.fillRect(0, 0, size, size);
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 0.3;
      ctx.fillStyle = lc.floorBase;
      ctx.fillRect(0, 0, size, size);
    } else {
      ctx.fillStyle = lc.floorBase;
      ctx.fillRect(0, 0, size, size);
    }

    // Subtle tonal plank variation & wobbly hand-drawn charcoal crayon seams
    const rows = 9;
    const rowH = size / rows;
    for (let r = 0; r < rows; r++) {
      const y = r * rowH;
      const cols = 3;
      const off = (r % 2) * (size / (cols * 2));
      for (let k = -1; k <= cols; k++) {
        ctx.fillStyle = rng() > 0.5 ? lc.floorA : lc.floorB;
        ctx.globalAlpha = 0.28 + rng() * 0.24;
        ctx.fillRect(k * (size / cols) + off, y, size / cols - 2, rowH - 2);
      }

      // Wobbly hand-sketched plank horizontal seam
      ctx.globalAlpha = 0.62;
      ctx.strokeStyle = lc.floorSeam;
      ctx.lineWidth = 2.0;
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let sx = 0; sx <= size; sx += 32) {
        const wy = y + (rng() - 0.5) * 1.8;
        if (sx === 0) ctx.moveTo(sx, wy);
        else ctx.lineTo(sx, wy);
      }
      ctx.stroke();

      // Vertical plank joint seams
      for (let k = 0; k < cols; k++) {
        const vx = ((k * (size / cols) + off) % size + size) % size;
        ctx.beginPath();
        ctx.moveTo(vx + (rng() - 0.5) * 1.4, y);
        ctx.lineTo(vx + (rng() - 0.5) * 1.4, y + rowH);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    // Cache only once wood texture has actually loaded
    if (wood) this.floorPatterns.set(id, c);
    return c;
  }

  public drawBackground(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    angle: CameraAngle,
    backdropId: BackdropId,
    theme: ThemeMode,
    lc: LightingConfig,
  ): void {
    const meta = STATIC_BACKDROP_META[backdropId];
    const isLight = theme === "light";
    ctx.save();
    ctx.clearRect(0, 0, w, h);

    if (angle === "overhead") {
      const tile = this.getOverheadFloor(backdropId, lc);
      const pat = ctx.createPattern(tile, "repeat");
      if (pat) {
        ctx.fillStyle = pat;
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.fillStyle = lc.floorBase;
        ctx.fillRect(0, 0, w, h);
      }
      const vig = ctx.createRadialGradient(
        w * 0.5,
        h * 0.52,
        Math.min(w, h) * 0.22,
        w * 0.5,
        h * 0.52,
        Math.max(w, h) * 0.72,
      );
      vig.addColorStop(0, "rgba(0,0,0,0)");
      vig.addColorStop(1, isLight ? "rgba(38,26,18,0.18)" : "rgba(12,8,8,0.44)");
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      return;
    }

    if (angle === "hands") {
      const blur = this.getBlurredBackdrop(backdropId);
      if (blur) {
        drawCoverImage(ctx, blur, w, h, 0.5, 0.45);
      } else {
        ctx.fillStyle = isLight ? "#ded5c8" : "#1c1616";
        ctx.fillRect(0, 0, w, h);
      }
      ctx.fillStyle = isLight ? "rgba(250,245,236,0.18)" : "rgba(18,14,14,0.34)";
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
      return;
    }

    // `stage` and `side`: crisp un-mirrored wax-crayon storybook room plates
    const bg = this.getImg(`/stage/backdrops/${backdropId}.webp`);
    if (bg) {
      drawCoverImage(
        ctx,
        bg,
        w,
        h,
        angle === "stage" ? meta.stageFocusX : meta.sideFocusX,
        angle === "stage" ? meta.stageFocusY : meta.sideFocusY,
      );
    } else {
      ctx.fillStyle = isLight ? "#dcd2c4" : "#1e1616";
      ctx.fillRect(0, 0, w, h);
    }

    ctx.fillStyle = isLight
      ? `rgba(255, 250, 240, ${meta.lightVeil})`
      : `rgba(18, 12, 12, ${meta.darkVeil})`;
    ctx.fillRect(0, 0, w, h);

    // Gentle warm pastel spotlight pool bathing pianist & keyboard
    const sx = angle === "stage" ? w * 0.42 : w * 0.58;
    const spot = ctx.createRadialGradient(
      sx,
      h * 0.36,
      Math.min(w, h) * 0.08,
      sx,
      h * 0.46,
      Math.max(w, h) * 0.65,
    );
    spot.addColorStop(0, `rgba(${meta.spotRgb}, ${isLight ? 0.12 : 0.15})`);
    spot.addColorStop(0.55, `rgba(${meta.spotRgb}, ${isLight ? 0.03 : 0.04})`);
    spot.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = spot;
    ctx.fillRect(0, 0, w, h);
    ctx.restore();
  }

  private drawTopHand(
    ctx: CanvasRenderingContext2D,
    h: Hand2D,
    isLH: boolean,
    isLight: boolean,
  ): void {
    const palmImg = this.getImg("/stage/hands_2d/hand_top_palm.webp");
    const wristToMidDx = h.midKnuckle.x - h.wrist.x;
    const wristToMidDy = h.midKnuckle.y - h.wrist.y;
    const palmLenPx = Math.max(18, Math.hypot(wristToMidDx, wristToMidDy));

    const idxK = isLH ? h.fingers[3].knuckle : h.fingers[1].knuckle;
    const pkyK = isLH ? h.fingers[0].knuckle : h.fingers[4].knuckle;
    const palmWidthPx = Math.max(22, Math.hypot(pkyK.x - idxK.x, pkyK.y - idxK.y));

    // Pass 1: ALL shadows on piano keys FIRST (zero gray smudges over fingers or palm)
    ctx.save();
    const shCx = (h.wrist.x + h.midKnuckle.x) * 0.5;
    const shCy = (h.wrist.y + h.midKnuckle.y) * 0.5 + palmLenPx * 0.14;
    const shR = palmWidthPx * 0.72;
    const shG = ctx.createRadialGradient(shCx, shCy, shR * 0.15, shCx, shCy, shR);
    shG.addColorStop(0, `rgba(24, 16, 14, ${isLight ? 0.15 : 0.22})`);
    shG.addColorStop(1, "rgba(24, 16, 14, 0)");
    ctx.fillStyle = shG;
    ctx.beginPath();
    ctx.arc(shCx, shCy, shR, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    for (let i = 0; i < 5; i++) {
      const f = h.fingers[i];
      drawFingerKeyShadow(ctx, f.padTip, f.pressBlend, palmWidthPx * 0.14, isLight);
    }

    // Pass 2: Exact 3-point affine-fitted feathered palm (zero blunt stumps or double-hand overlay)
    const roots: Pt2[] = h.fingers.map((f) => ({ x: f.knuckle.x, y: f.knuckle.y }));
    if (palmImg) {
      const pw = palmImg.naturalWidth || 369;
      const ph = palmImg.naturalHeight || 546;
      const sWrist = { x: TOP_PALM_META.wristUV[0] * pw, y: TOP_PALM_META.wristUV[1] * ph };
      const sIdx = { x: TOP_PALM_META.indexKnuckleUV[0] * pw, y: TOP_PALM_META.indexKnuckleUV[1] * ph };
      const sPky = { x: TOP_PALM_META.pinkyKnuckleUV[0] * pw, y: TOP_PALM_META.pinkyKnuckleUV[1] * ph };
      const affine = solveAffine3(sWrist, sIdx, sPky, h.wrist, idxK, pkyK);
      if (affine) {
        ctx.save();
        ctx.transform(affine[0], affine[1], affine[2], affine[3], affine[4], affine[5]);
        ctx.drawImage(palmImg, 0, 0, pw, ph);
        ctx.restore();
        for (let i = 0; i < 5; i++) {
          const specIdx = isLH ? 4 - i : i;
          const ku = TOP_PALM_META.knuckleUVs[specIdx];
          roots[i] = applyAffine(affine, ku[0] * pw, ku[1] * ph);
        }
      } else {
        const spanV = TOP_PALM_META.wristUV[1] - TOP_PALM_META.midKnuckleUV[1];
        const drawH = (palmLenPx / spanV) * 0.96;
        const drawW = drawH * TOP_PALM_META.aspect;
        const ang = Math.atan2(wristToMidDy, wristToMidDx) + Math.PI * 0.5;
        ctx.save();
        ctx.translate(h.wrist.x, h.wrist.y);
        ctx.rotate(ang);
        if (isLH) ctx.scale(-1, 1);
        ctx.drawImage(
          palmImg,
          -TOP_PALM_META.wristUV[0] * drawW,
          -TOP_PALM_META.wristUV[1] * drawH,
          drawW,
          drawH,
        );
        ctx.restore();
      }
    }

    // Pass 3: 5 seamless fingers rooted exactly on the affine-mapped palm knuckles
    const palmFwd = Math.atan2(wristToMidDy, wristToMidDx);
    const DEG = Math.PI / 180;
    const rhBounds: ReadonlyArray<readonly [number, number]> = [
      [-56 * DEG, -18 * DEG], // thumb
      [-22 * DEG, 4 * DEG], // index
      [-10 * DEG, 10 * DEG], // middle
      [-2 * DEG, 18 * DEG], // ring
      [6 * DEG, 30 * DEG], // pinky
    ];
    const hoverDeltas: number[] = [];
    for (let i = 0; i < 5; i++) {
      const f = h.fingers[i];
      const specIdx = isLH ? 4 - i : i;
      const dx = f.padTip.x - roots[i].x;
      const dy = f.padTip.y - roots[i].y;
      const rawAng = Math.hypot(dx, dy) < 4 ? palmFwd : Math.atan2(dy, dx);
      let d = Math.atan2(Math.sin(rawAng - palmFwd), Math.cos(rawAng - palmFwd));
      const [loR, hiR] = rhBounds[specIdx];
      const lo = isLH ? -hiR : loR;
      const hi = isLH ? -loR : hiR;
      d = Math.max(lo, Math.min(hi, d));
      if (i > 0) {
        const minGap = (f.isThumb || h.fingers[i - 1].isThumb ? 10 : 6) * DEG;
        if (d < hoverDeltas[i - 1] + minGap) {
          d = Math.min(hi + 6 * DEG, hoverDeltas[i - 1] + minGap);
        }
      }
      hoverDeltas.push(d);
    }

    for (let i = 0; i < 5; i++) {
      const f = h.fingers[i];
      const specIdx = isLH ? 4 - i : i;
      const meta = TOP_FINGERS_RH[specIdx];
      const img = this.getImg(meta.url);
      if (!img) continue;

      const root = roots[i];
      const dx = f.padTip.x - root.x;
      const dy = f.padTip.y - root.y;
      const rawDist = Math.hypot(dx, dy);
      const drawW = Math.max(9, palmWidthPx * (f.isThumb ? 0.35 : 0.235));

      let dirAngle: number;
      let targetDist: number;
      if (f.pressBlend > 0.25) {
        // Pressing fingers aim straight at the exact depressed key surface pad point
        dirAngle = rawDist >= 4 ? Math.atan2(dy, dx) : palmFwd + hoverDeltas[i];
        targetDist = Math.max(rawDist + drawW * 0.14, palmWidthPx * (f.isThumb ? 0.42 : 0.46));
      } else {
        // Hovering fingers stay gracefully fanned in the non-crossing anatomical corridor
        dirAngle = palmFwd + hoverDeltas[i];
        targetDist = Math.max(rawDist, palmWidthPx * (f.isThumb ? 0.5 : 0.62));
      }

      const seatBack = palmLenPx * (f.isThumb ? 0.15 : 0.09);
      drawTopDownFinger(
        ctx,
        img,
        meta,
        root,
        dirAngle,
        targetDist,
        drawW,
        seatBack,
        f.pressBlend,
        h.side,
        isLH,
      );
    }
  }

  private drawSideHand(
    ctx: CanvasRenderingContext2D,
    h: Hand2D,
    visualWrist: Pt2,
    sleeveEnd: Pt2,
    jacketW: number,
    mirrorSide: boolean,
    isFarArm: boolean,
    isLight: boolean,
    sleevePat: HTMLCanvasElement | null,
  ): void {
    const skinImg = this.getImg("/stage/hands_2d/hand_crayon_skin.webp");
    const isLH = h.side === "LH";
    const seedBase = isLH ? 900 : 500;

    // Unified hand basis strictly scaled to the tailored tuxedo cuff & wrist
    const rawDx = h.midKnuckle.x - visualWrist.x;
    const rawDy = h.midKnuckle.y - visualWrist.y;
    const rawPalmLen = Math.hypot(rawDx, rawDy) || 1;
    const palmDir: Pt2 = { x: rawDx / rawPalmLen, y: rawDy / rawPalmLen };
    const palmArchLen = Math.max(jacketW * 0.82, Math.min(jacketW * 1.18, rawPalmLen));
    const knuckleCenter: Pt2 = {
      x: visualWrist.x + palmDir.x * palmArchLen,
      y: visualWrist.y + palmDir.y * palmArchLen,
    };

    // Normal guaranteed to point DOWNWARD on screen (downNorm.y >= 0)
    let downX = -palmDir.y;
    let downY = palmDir.x;
    if (downY < 0) {
      downX = -downX;
      downY = -downY;
    }
    const downNorm: Pt2 = { x: downX, y: downY };

    const wristH = jacketW * 0.86 * 0.82;

    // Pass 1: ALL shadows on piano keys FIRST (under entire hand)
    ctx.save();
    const shR = palmArchLen * 0.78;
    const shG = ctx.createRadialGradient(
      h.midKnuckle.x,
      h.midKnuckle.y + palmArchLen * 0.36,
      palmArchLen * 0.1,
      h.midKnuckle.x,
      h.midKnuckle.y + palmArchLen * 0.36,
      shR,
    );
    shG.addColorStop(0, `rgba(22, 16, 14, ${isLight ? 0.15 : 0.23})`);
    shG.addColorStop(1, "rgba(22, 16, 14, 0)");
    ctx.fillStyle = shG;
    ctx.beginPath();
    ctx.ellipse(
      h.midKnuckle.x,
      h.midKnuckle.y + palmArchLen * 0.36,
      shR,
      palmArchLen * 0.24,
      0,
      0,
      Math.PI * 2,
    );
    ctx.fill();
    ctx.restore();

    for (let i = 0; i < 5; i++) {
      const f = h.fingers[i];
      drawFingerKeyShadow(ctx, f.padTip, f.pressBlend, jacketW * 0.34, isLight);
    }

    // Anatomical finger roots, thickness & length bounds (specIdx: 0=thumb, 1=index, 2=middle, 3=ring, 4=pinky)
    const thickBySpec = [0.5, 0.42, 0.43, 0.4, 0.35];
    const minLenBySpec = [0.65, 0.96, 1.04, 0.96, 0.8];
    const knuckleStaggerBySpec = [0.34, -0.18, -0.06, 0.06, 0.16];
    const rootFor = (idx: number): Pt2 => {
      const f = h.fingers[idx];
      const specIdx = isLH ? 4 - idx : idx;
      if (f.isThumb) {
        // Thumb sprouts naturally from the fleshy lower thenar palm heel
        return {
          x: visualWrist.x + palmDir.x * (palmArchLen * 0.42) + downNorm.x * (wristH * 0.22),
          y: visualWrist.y + palmDir.y * (palmArchLen * 0.42) + downNorm.y * (wristH * 0.22),
        };
      }
      // 4 fingers emerge seamlessly from the rounded knuckle dome
      return {
        x:
          knuckleCenter.x -
          palmDir.x * (palmArchLen * 0.08) +
          downNorm.x * (wristH * knuckleStaggerBySpec[specIdx]),
        y:
          knuckleCenter.y -
          palmDir.y * (palmArchLen * 0.08) +
          downNorm.y * (wristH * knuckleStaggerBySpec[specIdx]),
      };
    };

    // Sort all 5 fingers strictly Far -> Near by real 3D camera depthZ
    const order = [0, 1, 2, 3, 4].sort((a, b) => h.fingers[b].depthZ - h.fingers[a].depthZ);

    // Pass 2: Far fingers (rank 0, 1) cleanly tucked behind the arched palm body
    for (let rank = 0; rank < 2; rank++) {
      const idx = order[rank];
      const f = h.fingers[idx];
      const specIdx = isLH ? 4 - idx : idx;
      drawCurvedCrayonFinger(
        ctx,
        skinImg,
        rootFor(idx),
        f,
        palmArchLen,
        wristH * thickBySpec[specIdx],
        minLenBySpec[specIdx],
        1.38,
        mirrorSide,
        rank,
        true,
        seedBase + idx * 37,
      );
    }

    // Pass 3: Tailored forearm-aligned French shirt cuff + jacket hem lip + seamless arched palm
    drawCrayonCuff(ctx, sleeveEnd, visualWrist, jacketW, isFarArm, isLight, sleevePat, seedBase + 13);
    drawUnifiedSidePalm(
      ctx,
      skinImg,
      visualWrist,
      knuckleCenter,
      palmDir,
      downNorm,
      wristH,
      palmArchLen,
      isFarArm,
      seedBase + 29,
    );

    // Pass 4: Near fingers (rank 2, 3, 4) flowing smoothly out of the open knuckle mouth / palm heel
    for (let rank = 2; rank < 5; rank++) {
      const idx = order[rank];
      const f = h.fingers[idx];
      const specIdx = isLH ? 4 - idx : idx;
      const rootPt = rootFor(idx);
      drawCurvedCrayonFinger(
        ctx,
        skinImg,
        rootPt,
        f,
        palmArchLen,
        wristH * thickBySpec[specIdx],
        minLenBySpec[specIdx],
        1.38,
        mirrorSide,
        rank,
        false,
        seedBase + idx * 37,
      );
      if (f.isThumb) {
        // Soft un-stroked fleshy peach thenar blend so the thumb root melts seamlessly into the palm heel
        const skinPat = skinImg ? ctx.createPattern(skinImg, "repeat") : null;
        const bx = rootPt.x - palmDir.x * (wristH * 0.08);
        const by = rootPt.y - palmDir.y * (wristH * 0.08);
        const palmAng = Math.atan2(palmDir.y, palmDir.x);
        ctx.save();
        ctx.beginPath();
        ctx.ellipse(bx, by, wristH * 0.28, wristH * 0.22, palmAng, 0, Math.PI * 2);
        ctx.fillStyle = skinPat ?? "#f2bfa0";
        ctx.fill();
        ctx.fillStyle = isFarArm ? "rgba(130, 68, 44, 0.22)" : "rgba(145, 76, 48, 0.08)";
        ctx.fill();
        ctx.restore();
      }
    }
  }

  public drawForeground(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    angle: CameraAngle,
    backdropId: BackdropId,
    theme: ThemeMode,
    frame: PianistFrame,
    proj: ProjectedScene,
    timeSec: number,
    reducedMotion: boolean,
  ): void {
    ctx.save();
    ctx.clearRect(0, 0, w, h);
    const isLight = theme === "light";
    const nearPat = this.getSleevePattern(false, isLight);
    const farPat = this.getSleevePattern(true, isLight);

    if (angle === "hands" || angle === "overhead") {
      const rhPalmLen = Math.max(
        20,
        Math.hypot(
          proj.hands.RH.midKnuckle.x - proj.hands.RH.wrist.x,
          proj.hands.RH.midKnuckle.y - proj.hands.RH.wrist.y,
        ),
      );
      const wristW = rhPalmLen * 0.54;
      const shoulderW = wristW * 1.48;
      drawCrayonSleeve(
        ctx,
        proj.hands.LH.shoulder,
        proj.hands.LH.elbow,
        proj.hands.LH.wrist,
        shoulderW,
        wristW,
        false,
        isLight,
        nearPat,
        101,
      );
      drawCrayonSleeve(
        ctx,
        proj.hands.RH.shoulder,
        proj.hands.RH.elbow,
        proj.hands.RH.wrist,
        shoulderW,
        wristW,
        false,
        isLight,
        nearPat,
        211,
      );

      this.drawTopHand(ctx, proj.hands.LH, true, isLight);
      this.drawTopHand(ctx, proj.hands.RH, false, isLight);

      const ov = this.getImg("/stage/character/raccoon_overhead.webp");
      if (ov) {
        const shSpan = Math.max(
          70,
          Math.hypot(proj.shoulderR.x - proj.shoulderL.x, proj.shoulderR.y - proj.shoulderL.y),
        );
        const ovW = angle === "overhead" ? shSpan * 1.48 : shSpan * 1.38;
        const ovH = ovW * ((ov.naturalHeight || 600) / (ov.naturalWidth || 570));
        const cx = (proj.shoulderL.x + proj.shoulderR.x) * 0.5;
        const cy =
          angle === "overhead" ? proj.headCenter.y + ovH * 0.08 : proj.headCenter.y + ovH * 0.16;
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(frame.headYaw * 0.35 + frame.torsoYaw * 0.25);
        ctx.drawImage(ov, -ovW * 0.5, -ovH * 0.5, ovW, ovH);
        ctx.restore();
      }
    } else {
      const mirror = angle === "side";
      const dir = mirror ? -1 : 1;
      const farHand = proj.hands.LH.depthZ >= proj.hands.RH.depthZ ? proj.hands.LH : proj.hands.RH;
      const nearHand = farHand === proj.hands.LH ? proj.hands.RH : proj.hands.LH;

      const bodyH = Math.max(120, Math.abs(proj.feetBase.y - proj.bodyTop.y));
      const bodyImg = this.getImg("/stage/character/raccoon_stage_body.webp");
      const headImg = this.getImg(
        frame.blink > 0.42
          ? "/stage/character/raccoon_stage_head_blink.webp"
          : "/stage/character/raccoon_stage_head.webp",
      );
      const tailImg = this.getImg("/stage/character/raccoon_tail.webp");

      const bodyW = bodyImg
        ? bodyH * ((bodyImg.naturalWidth || 532) / (bodyImg.naturalHeight || 720))
        : bodyH * 0.739;
      const bodyPivotX = proj.torsoCenter.x + dir * (-bodyW * 0.04);
      const bodyPivotY = proj.torsoCenter.y + bodyH * 0.06;

      // Exact armhole anchors measured from `crayon_body_grid.png` (drawn at -0.46W, -0.48H)
      const farShoulder: Pt2 = {
        x: bodyPivotX + dir * (bodyW * 0.19),
        y: bodyPivotY - bodyH * 0.32,
      };
      const nearShoulder: Pt2 = {
        x: bodyPivotX + dir * (-bodyW * 0.25),
        y: bodyPivotY - bodyH * 0.29,
      };

      // Proportional sleeve & cuff widths strictly derived from bodyW (never blown up by perspective palmLenPx)
      const farShoulderW = bodyW * 0.145;
      const farJacketW = bodyW * 0.105;
      const nearShoulderW = bodyW * 0.18;
      const nearJacketW = bodyW * 0.132;

      const computeSideArm = (hand: Hand2D, shoulder: Pt2, jacketW: number, isFar: boolean) => {
        const visualWrist: Pt2 = {
          x: hand.wrist.x + (hand.midKnuckle.x - hand.wrist.x) * 0.36,
          y:
            hand.wrist.y +
            (hand.midKnuckle.y - hand.wrist.y) * 0.36 +
            hand.wristDrop * jacketW * 0.16,
        };
        const elbow: Pt2 = {
          x:
            shoulder.x +
            (visualWrist.x - shoulder.x) * (isFar ? 0.46 : 0.42) +
            dir * (isFar ? bodyW * 0.02 : -bodyW * 0.04),
          y:
            shoulder.y +
            (visualWrist.y - shoulder.y) * (isFar ? 0.48 : 0.54) +
            bodyH * (isFar ? 0.12 : 0.15),
        };
        const adx = visualWrist.x - elbow.x;
        const ady = visualWrist.y - elbow.y;
        const al = Math.hypot(adx, ady) || 1;
        const sleeveEnd: Pt2 = {
          x: visualWrist.x - (adx / al) * (jacketW * 0.36),
          y: visualWrist.y - (ady / al) * (jacketW * 0.36),
        };
        return { visualWrist, elbow, sleeveEnd };
      };

      const farArm = computeSideArm(farHand, farShoulder, farJacketW, true);
      const nearArm = computeSideArm(nearHand, nearShoulder, nearJacketW, false);

      // 1. Fluffy wagging wax-crayon tail tucked behind tailcoat
      if (tailImg) {
        const tailH = bodyH * 0.56;
        const tailW = tailH * ((tailImg.naturalWidth || 500) / (tailImg.naturalHeight || 560));
        ctx.save();
        ctx.translate(bodyPivotX - dir * (bodyW * 0.26), bodyPivotY + bodyH * 0.08);
        if (mirror) ctx.scale(-1, 1);
        ctx.rotate(frame.tailWag * 0.45);
        ctx.drawImage(tailImg, -tailW * 0.86, -tailH * 0.88, tailW, tailH);
        ctx.restore();
      }

      // 2. Far tuxedo sleeve -> cuff -> unified wax-crayon hand
      drawCrayonSleeve(
        ctx,
        farShoulder,
        farArm.elbow,
        farArm.sleeveEnd,
        farShoulderW,
        farJacketW,
        true,
        isLight,
        farPat,
        307,
      );
      this.drawSideHand(
        ctx,
        farHand,
        farArm.visualWrist,
        farArm.sleeveEnd,
        farJacketW,
        mirror,
        true,
        isLight,
        farPat,
      );

      // 3. Seated wax-crayon tuxedo body
      if (bodyImg) {
        ctx.save();
        ctx.translate(bodyPivotX, bodyPivotY);
        if (mirror) ctx.scale(-1, 1);
        ctx.rotate((frame.torsoLean - 0.06) * 0.35);
        ctx.drawImage(bodyImg, -bodyW * 0.46, -bodyH * 0.48, bodyW, bodyH);
        ctx.restore();
      }

      // 4. Plush wax-crayon head seated cleanly above the burgundy bow tie
      if (headImg) {
        const headH = bodyH * 0.5;
        const headW = headH * ((headImg.naturalWidth || 609) / (headImg.naturalHeight || 640));
        const headX = bodyPivotX + dir * (-bodyW * 0.01);
        const headY = bodyPivotY - bodyH * 0.445;
        ctx.save();
        ctx.translate(headX, headY);
        if (mirror) ctx.scale(-1, 1);
        ctx.rotate((frame.headPitch - 0.22) * 0.45 + frame.headTilt * 0.42);
        ctx.drawImage(headImg, -headW * 0.46, -headH * 0.86, headW, headH);
        ctx.restore();
      }

      // 5. Near tuxedo sleeve -> cuff -> unified wax-crayon hand
      drawCrayonSleeve(
        ctx,
        nearShoulder,
        nearArm.elbow,
        nearArm.sleeveEnd,
        nearShoulderW,
        nearJacketW,
        false,
        isLight,
        nearPat,
        409,
      );
      this.drawSideHand(
        ctx,
        nearHand,
        nearArm.visualWrist,
        nearArm.sleeveEnd,
        nearJacketW,
        mirror,
        false,
        isLight,
        nearPat,
      );
    }

    // Soft pastel chalk flecks & tiny hand-drawn tilted sparkles
    const meta = STATIC_BACKDROP_META[backdropId];
    const mScale = reducedMotion ? 0 : 1;
    const baseOpacity = isLight ? 0.32 : 0.65;
    ctx.fillStyle = meta.particleHex;
    ctx.strokeStyle = meta.particleHex;
    for (const m of this.flecks) {
      const mx = (((m.x + Math.sin(timeSec * 0.14 + m.phase) * 0.02 * mScale) % 1) + 1) % 1;
      const my = (((m.y - timeSec * m.spd * 0.07 * mScale) % 1) + 1) % 1;
      ctx.globalAlpha = m.alpha * baseOpacity * (0.72 + 0.28 * Math.sin(timeSec * 1.4 + m.phase));
      ctx.save();
      ctx.translate(mx * w, my * h);
      ctx.rotate(m.rot + timeSec * 0.08 * mScale);
      if (m.isStar) {
        const sr = m.r * 1.5;
        ctx.lineWidth = 1.4;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(-sr, 0);
        ctx.lineTo(sr, 0);
        ctx.moveTo(0, -sr);
        ctx.lineTo(0, sr);
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.ellipse(0, 0, m.r * 1.15, m.r * 0.72, 0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Unifying cold-press cream sketchbook paper tooth multiply pass
    const paper = this.getImg("/stage/piano/piano_crayon_paper.webp");
    if (paper) {
      const pat = ctx.createPattern(paper, "repeat");
      if (pat) {
        ctx.globalCompositeOperation = "multiply";
        ctx.globalAlpha = isLight ? 0.14 : 0.08;
        ctx.fillStyle = pat;
        ctx.fillRect(0, 0, w, h);
      }
    }
    ctx.restore();
  }
}
