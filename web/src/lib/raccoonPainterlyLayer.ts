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
  pressBlend: number;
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
  aspect: 0.7123,
  wristUV: [0.5645, 0.7192] as const,
  midKnuckleUV: [0.5316, 0.0771] as const,
};

const TOP_FINGERS_RH: readonly FingerMeta[] = [
  { url: "/stage/hands_2d/hand_top_f0.webp", aspect: 0.5167, baseV: 0.8533, tipV: 0.0215 }, // thumb
  { url: "/stage/hands_2d/hand_top_f1.webp", aspect: 0.3278, baseV: 0.9386, tipV: 0.0155 }, // index
  { url: "/stage/hands_2d/hand_top_f2.webp", aspect: 0.2611, baseV: 0.945, tipV: 0.0152 }, // middle
  { url: "/stage/hands_2d/hand_top_f3.webp", aspect: 0.2806, baseV: 0.9342, tipV: 0.0173 }, // ring
  { url: "/stage/hands_2d/hand_top_f4.webp", aspect: 0.3483, baseV: 0.9034, tipV: 0.0203 }, // pinky
];

const SIDE_PALM_META = {
  aspect: 1.9412,
  wristUV: [0.28, 0.5] as const,
  knuckleUV: [0.92, 0.44] as const,
};

const SIDE_FINGER_META: FingerMeta = {
  url: "/stage/hands_2d/hand_side_finger.webp",
  aspect: 0.291,
  baseV: 0.9,
  tipV: 0.06,
};

const SIDE_THUMB_META: FingerMeta = {
  url: "/stage/hands_2d/hand_side_thumb.webp",
  aspect: 0.4,
  baseV: 0.9,
  tipV: 0.06,
};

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

/**
 * Draw one unbroken wax-crayon top-down finger sprite cleanly from
 * `f.knuckle -> f.tip` using a pre-clamped anatomical forward direction so
 * steeply curled fingers never flip sideways or cross neighbors in 2D view.
 */
function drawTopDownFinger(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  meta: FingerMeta,
  f: Finger2D,
  dirAngle: number,
  palmLenPx: number,
  mirrorX: boolean,
): void {
  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  if (iw <= 0 || ih <= 0) return;

  const ux = Math.cos(dirAngle);
  const uy = Math.sin(dirAngle);
  const rx = -uy;
  const ry = ux;

  // Project tip onto the clamped forward axis so curled fingers keep graceful length
  const projDist = (f.tip.x - f.knuckle.x) * ux + (f.tip.y - f.knuckle.y) * uy;
  const seatBack = palmLenPx * 0.08;
  const minLen = palmLenPx * (f.isThumb ? 0.44 : 0.54);
  const drawLen = Math.max(projDist, minLen) + seatBack;
  const baseX = f.knuckle.x - ux * seatBack;
  const baseY = f.knuckle.y - uy * seatBack;

  const spanV = meta.baseV - meta.tipV;
  const imgDrawH = drawLen / spanV;
  const drawW = Math.max(10, palmLenPx * (f.isThumb ? 0.28 : 0.21));
  const drawY = -meta.tipV * imgDrawH - drawLen;

  if (f.pressBlend > 0.25) {
    ctx.save();
    const sr = drawW * 0.56;
    const sg = ctx.createRadialGradient(f.tip.x, f.tip.y + 1.5, 1, f.tip.x, f.tip.y + 1.5, sr);
    sg.addColorStop(0, `rgba(28, 18, 14, ${Math.min(0.28, f.pressBlend * 0.28).toFixed(3)})`);
    sg.addColorStop(1, "rgba(28, 18, 14, 0)");
    ctx.fillStyle = sg;
    ctx.beginPath();
    ctx.ellipse(f.tip.x, f.tip.y + 1.5, sr, sr * 0.48, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  ctx.save();
  ctx.translate(baseX, baseY);
  ctx.transform(rx, ry, -ux, -uy, 0, 0);
  if (mirrorX) ctx.scale(-1, 1);

  ctx.drawImage(img, 0, 0, iw, ih, -drawW * 0.5, drawY, drawW, imgDrawH);

  // Subtle warm pastel PIP arch highlight conveying curled piano posture
  if (f.pressBlend > 0.05) {
    const hlY = -drawLen * 0.52;
    const hlR = drawW * 0.5;
    const hlg = ctx.createRadialGradient(0, hlY, hlR * 0.1, 0, hlY, hlR);
    hlg.addColorStop(0, `rgba(255, 240, 224, ${(0.14 * f.pressBlend).toFixed(3)})`);
    hlg.addColorStop(1, "rgba(255, 240, 224, 0)");
    ctx.fillStyle = hlg;
    ctx.beginPath();
    ctx.ellipse(0, hlY, hlR * 0.72, drawLen * 0.24, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Draw one wax-crayon side-profile finger bent cleanly across `(knuckle -> pip -> dip -> tip)`.
 */
function drawArticulatedFingerStrip(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  meta: FingerMeta,
  f: Finger2D,
  thicknessPx: number,
  mirrorX: boolean,
): void {
  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  if (iw <= 0 || ih <= 0) return;

  const r1 = f.isThumb ? 0.4 : 0.52;
  const r2 = f.isThumb ? 0.4 : 0.31;
  const spanV = meta.baseV - meta.tipV;
  const v0 = meta.baseV;
  const v1 = meta.baseV - spanV * r1;
  const v2 = meta.baseV - spanV * (r1 + r2);
  const v3 = meta.tipV;

  const segs: ReadonlyArray<{ a: Pt2; b: Pt2; syBot: number; syTop: number; wMul: number }> = [
    { a: f.knuckle, b: f.pip, syBot: Math.min(ih, (v0 + 0.05) * ih), syTop: Math.max(0, (v1 - 0.04) * ih), wMul: 1.04 },
    { a: f.pip, b: f.dip, syBot: Math.min(ih, (v1 + 0.045) * ih), syTop: Math.max(0, (v2 - 0.04) * ih), wMul: 0.96 },
    { a: f.dip, b: f.tip, syBot: Math.min(ih, (v2 + 0.045) * ih), syTop: Math.max(0, (v3 - 0.03) * ih), wMul: 0.9 },
  ];

  if (f.pressBlend > 0.25) {
    ctx.save();
    const sr = thicknessPx * 0.62;
    const sg = ctx.createRadialGradient(f.tip.x, f.tip.y + 1.5, 1, f.tip.x, f.tip.y + 1.5, sr);
    sg.addColorStop(0, `rgba(28, 18, 14, ${Math.min(0.28, f.pressBlend * 0.28).toFixed(3)})`);
    sg.addColorStop(1, "rgba(28, 18, 14, 0)");
    ctx.fillStyle = sg;
    ctx.beginPath();
    ctx.ellipse(f.tip.x, f.tip.y + 1.5, sr, sr * 0.48, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    const dx = s.b.x - s.a.x;
    const dy = s.b.y - s.a.y;
    const len = Math.hypot(dx, dy);
    if (len < 1.2) continue;
    const ux = dx / len;
    const uy = dy / len;
    const rx = -uy;
    const ry = ux;
    const sh = Math.max(2, s.syBot - s.syTop);
    const halfW = thicknessPx * 0.46 * s.wMul;
    const ovBot = Math.min(len * 0.14, halfW * 0.45);
    const ovTop = Math.min(len * (i === 2 ? 0.18 : 0.12), halfW * (i === 2 ? 0.55 : 0.4));
    const drawLen = len + ovTop + ovBot;
    const cornerR = Math.min(halfW * 0.85, drawLen * 0.46);

    ctx.save();
    ctx.translate(s.a.x, s.a.y);
    ctx.transform(rx, ry, -ux, -uy, 0, 0);
    if (mirrorX) ctx.scale(-1, 1);

    ctx.beginPath();
    ctx.roundRect(-halfW, -(len + ovTop), halfW * 2, drawLen, cornerR);
    ctx.clip();
    ctx.drawImage(img, 0, s.syTop, iw, sh, -halfW, -(len + ovTop), halfW * 2, drawLen);
    ctx.restore();
  }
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
      "/stage/hands_2d/hand_side_palm.webp",
      "/stage/hands_2d/hand_side_finger.webp",
      "/stage/hands_2d/hand_side_thumb.webp",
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

    ctx.save();
    const shCx = (h.wrist.x + h.midKnuckle.x) * 0.5;
    const shCy = (h.wrist.y + h.midKnuckle.y) * 0.5 + palmLenPx * 0.1;
    const shR = palmLenPx * 0.65;
    const shG = ctx.createRadialGradient(shCx, shCy, shR * 0.15, shCx, shCy, shR);
    shG.addColorStop(0, `rgba(24, 16, 14, ${isLight ? 0.16 : 0.24})`);
    shG.addColorStop(1, "rgba(24, 16, 14, 0)");
    ctx.fillStyle = shG;
    ctx.beginPath();
    ctx.arc(shCx, shCy, shR, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    if (palmImg) {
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

    // Compute strictly monotonic anatomical splay deltas (left->right) relative to palm forward
    const palmFwd = Math.atan2(wristToMidDy, wristToMidDx);
    const DEG = Math.PI / 180;
    const rhBounds: ReadonlyArray<readonly [number, number]> = [
      [-56 * DEG, -18 * DEG], // thumb
      [-22 * DEG, 4 * DEG],   // index
      [-10 * DEG, 10 * DEG],  // middle
      [-2 * DEG, 18 * DEG],   // ring
      [6 * DEG, 30 * DEG],    // pinky
    ];
    const deltas: number[] = [];
    for (let i = 0; i < 5; i++) {
      const f = h.fingers[i];
      const specIdx = isLH ? 4 - i : i;
      let dx = f.tip.x - f.knuckle.x;
      let dy = f.tip.y - f.knuckle.y;
      if (Math.hypot(dx, dy) < 6) {
        dx = f.pip.x - f.knuckle.x;
        dy = f.pip.y - f.knuckle.y;
      }
      const rawAng = Math.hypot(dx, dy) < 4 ? palmFwd : Math.atan2(dy, dx);
      let d = Math.atan2(Math.sin(rawAng - palmFwd), Math.cos(rawAng - palmFwd));
      const [loR, hiR] = rhBounds[specIdx];
      const lo = isLH ? -hiR : loR;
      const hi = isLH ? -loR : hiR;
      d = Math.max(lo, Math.min(hi, d));
      if (i > 0) {
        const minGap = (f.isThumb || h.fingers[i - 1].isThumb ? 10 : 6) * DEG;
        if (d < deltas[i - 1] + minGap) {
          d = Math.min(hi + 6 * DEG, deltas[i - 1] + minGap);
        }
      }
      deltas.push(d);
    }

    for (let i = 0; i < 5; i++) {
      const f = h.fingers[i];
      const specIdx = isLH ? 4 - i : i;
      const meta = TOP_FINGERS_RH[specIdx];
      const img = this.getImg(meta.url);
      if (!img) continue;
      drawTopDownFinger(ctx, img, meta, f, palmFwd + deltas[i], palmLenPx, isLH);
    }
  }

  private drawSideHand(
    ctx: CanvasRenderingContext2D,
    h: Hand2D,
    mirrorSide: boolean,
    isLight: boolean,
  ): void {
    const palmImg = this.getImg("/stage/hands_2d/hand_side_palm.webp");
    const fImg = this.getImg(SIDE_FINGER_META.url);
    const tImg = this.getImg(SIDE_THUMB_META.url);

    const dx = h.midKnuckle.x - h.wrist.x;
    const dy = h.midKnuckle.y - h.wrist.y;
    const palmLenPx = Math.max(16, Math.hypot(dx, dy));

    ctx.save();
    ctx.globalAlpha = isLight ? 0.14 : 0.22;
    ctx.fillStyle = "rgba(22, 16, 14, 0.85)";
    ctx.beginPath();
    ctx.ellipse(
      h.midKnuckle.x,
      h.midKnuckle.y + palmLenPx * 0.48,
      palmLenPx * 0.72,
      palmLenPx * 0.2,
      0,
      0,
      Math.PI * 2,
    );
    ctx.fill();
    ctx.restore();

    const order = mirrorSide ? [4, 3, 2, 1, 0] : [0, 1, 2, 3, 4];
    for (let k = 0; k < 2; k++) {
      const idx = order[k];
      const f = h.fingers[idx];
      const img = f.isThumb ? tImg : fImg;
      if (!img) continue;
      const meta = f.isThumb ? SIDE_THUMB_META : SIDE_FINGER_META;
      const thick = Math.max(6, palmLenPx * (f.isThumb ? 0.34 : 0.25));
      drawArticulatedFingerStrip(ctx, img, meta, f, thick, mirrorSide);
    }

    if (palmImg) {
      const spanU = SIDE_PALM_META.knuckleUV[0] - SIDE_PALM_META.wristUV[0];
      const drawW = palmLenPx / spanU;
      const drawH = (drawW / SIDE_PALM_META.aspect) * 0.88;
      const ang = mirrorSide ? Math.atan2(-dy, -dx) : Math.atan2(dy, dx);
      ctx.save();
      ctx.translate(h.wrist.x, h.wrist.y);
      ctx.rotate(ang);
      if (mirrorSide) ctx.scale(-1, 1);
      ctx.drawImage(
        palmImg,
        -SIDE_PALM_META.wristUV[0] * drawW,
        -SIDE_PALM_META.wristUV[1] * drawH,
        drawW,
        drawH,
      );
      ctx.restore();
    }

    for (let k = 2; k < 5; k++) {
      const idx = order[k];
      const f = h.fingers[idx];
      const img = f.isThumb ? tImg : fImg;
      if (!img) continue;
      const meta = f.isThumb ? SIDE_THUMB_META : SIDE_FINGER_META;
      const thick = Math.max(6, palmLenPx * (f.isThumb ? 0.34 : 0.25));
      drawArticulatedFingerStrip(ctx, img, meta, f, thick, mirrorSide);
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
      const farElbow: Pt2 = {
        x: farShoulder.x + (farHand.wrist.x - farShoulder.x) * 0.46 + dir * (bodyW * 0.02),
        y: farShoulder.y + (farHand.wrist.y - farShoulder.y) * 0.48 + bodyH * 0.16,
      };
      const nearElbow: Pt2 = {
        x: nearShoulder.x + (nearHand.wrist.x - nearShoulder.x) * 0.42 - dir * (bodyW * 0.04),
        y: nearShoulder.y + (nearHand.wrist.y - nearShoulder.y) * 0.54 + bodyH * 0.21,
      };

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

      // 2. Far tuxedo sleeve + far wax-crayon hand
      const farPalmLen = Math.max(
        18,
        Math.hypot(farHand.midKnuckle.x - farHand.wrist.x, farHand.midKnuckle.y - farHand.wrist.y),
      );
      drawCrayonSleeve(
        ctx,
        farShoulder,
        farElbow,
        farHand.wrist,
        bodyW * 0.15,
        farPalmLen * 0.42,
        true,
        isLight,
        farPat,
        307,
      );
      this.drawSideHand(ctx, farHand, mirror, isLight);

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

      // 5. Near tuxedo sleeve emerging cleanly from the sleeveless armhole into the cuff
      const nearPalmLen = Math.max(
        20,
        Math.hypot(
          nearHand.midKnuckle.x - nearHand.wrist.x,
          nearHand.midKnuckle.y - nearHand.wrist.y,
        ),
      );
      drawCrayonSleeve(
        ctx,
        nearShoulder,
        nearElbow,
        nearHand.wrist,
        bodyW * 0.19,
        nearPalmLen * 0.46,
        false,
        isLight,
        nearPat,
        409,
      );
      this.drawSideHand(ctx, nearHand, mirror, isLight);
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
