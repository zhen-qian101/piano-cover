/**
 * High-craft 2D editorial-illustrated Raccoon in a tailored suit playing an
 * 88-key Concert Grand Piano across 4 camera angles (`stage`, `hands`,
 * `overhead`, `side`) and 5 animated backgrounds.
 *
 * Uses shared `pianoGeometry.ts` + non-stretching `pianoFingering.ts` so every
 * finger moves naturally and lands strictly on the exact key being played.
 */

import {
  drawSceneBackdrop,
  type BackdropId,
  type CameraAngle,
} from "./raccoonBackgrounds";
import type { HandSide, PianistFrame } from "./pianoFingering";
import {
  BLACK_KEYS,
  KEYBOARD_HALF_WIDTH,
  WHITE_KEYS,
  type PianoKeyGeometry,
} from "./pianoGeometry";
import type { ThemeMode } from "../types";

export type { CameraAngle, BackdropId };

interface KeyQuad {
  midi: number;
  isBlack: boolean;
  x0: number;
  y0: number; // back edge left/right
  x1: number;
  y1: number;
  x2: number;
  y2: number; // front edge right/left
  x3: number;
  y3: number;
  strikeX: number;
  strikeY: number;
  dipPx: number;
}

interface Pt2 {
  x: number;
  y: number;
}

const INK = "#19191b";
const FUR_BASE = "#8e939c";
const FUR_LIGHT = "#c3c7ce";
const FUR_CREAM = "#ece8e0";
const FUR_DARK = "#2d3038";
const SUIT_DARK = "#20232b";
const SUIT_LAPEL = "#14161c";
const SHIRT_WHITE = "#f6f3ed";
const GOLD = "#d4ad58";
const RH_LIGHT = "#e0af4c";
const RH_DARK = "#f2c669";
const LH_LIGHT = "#6c8196";
const LH_DARK = "#8fa7bf";

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Analytical 2D 2-bone IK returning elbow/joint position (fixed lengths where reachable). */
function solve2DIK(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  l1: number,
  l2: number,
  bendSign: 1 | -1,
): Pt2 {
  const dx = bx - ax;
  const dy = by - ay;
  const rawD = Math.hypot(dx, dy);
  if (rawD < 1e-3) {
    return { x: ax, y: ay + l1 * 0.5 * bendSign };
  }
  let s1 = l1;
  let s2 = l2;
  const maxR = (l1 + l2) * 0.992;
  const d = rawD > maxR ? maxR : Math.max(Math.abs(l1 - l2) + 0.05, rawD);
  if (rawD > maxR) {
    const scale = rawD / maxR;
    s1 = l1 * scale;
    s2 = l2 * scale;
  }
  const cosA = clamp((s1 * s1 + d * d - s2 * s2) / (2 * s1 * d), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  const ux = dx / rawD;
  const uy = dy / rawD;
  const px = -uy * bendSign;
  const py = ux * bendSign;
  return {
    x: ax + ux * s1 * cosA + px * s1 * sinA,
    y: ay + uy * s1 * cosA + py * s1 * sinA,
  };
}

function pointInQuad(px: number, py: number, q: KeyQuad): boolean {
  const pts: ReadonlyArray<Pt2> = [
    { x: q.x0, y: q.y0 },
    { x: q.x1, y: q.y1 },
    { x: q.x2, y: q.y2 + q.dipPx + 8 },
    { x: q.x3, y: q.y3 + q.dipPx + 8 },
  ];
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i].x;
    const yi = pts[i].y;
    const xj = pts[j].x;
    const yj = pts[j].y;
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

export class RaccoonPianoRenderer {
  private lastQuads: KeyQuad[] = [];
  private handsCenterX = 0; // smoothly tracks active hand center in `hands` close-up
  private smoothSwayX = 0;

  public hitTestKey(cssX: number, cssY: number): number | null {
    // Check black keys first since they sit above white keys
    for (let i = this.lastQuads.length - 1; i >= 0; i--) {
      const q = this.lastQuads[i];
      if (q.isBlack && pointInQuad(cssX, cssY, q)) return q.midi;
    }
    for (let i = this.lastQuads.length - 1; i >= 0; i--) {
      const q = this.lastQuads[i];
      if (!q.isBlack && pointInQuad(cssX, cssY, q)) return q.midi;
    }
    return null;
  }

  public render(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    frame: PianistFrame,
    opts: {
      angle: CameraAngle;
      backdrop: BackdropId;
      theme: ThemeMode;
      timeSec: number;
      dt: number;
      reducedMotion: boolean;
    },
  ): void {
    const { angle, backdrop, theme, timeSec, dt, reducedMotion } = opts;

    // Smoothly track active hand midpoint for `hands` close-up
    const activeMid = (frame.hands.LH.palmPos.x + frame.hands.RH.palmPos.x) * 0.5;
    const trackRate = 1 - Math.exp(-Math.min(0.1, dt) * 4.2);
    this.handsCenterX = lerp(this.handsCenterX, clamp(activeMid, -13, 13), trackRate);
    this.smoothSwayX = lerp(this.smoothSwayX, frame.torsoX, trackRate);

    ctx.save();
    // 1. Illustrated animated backdrop
    drawSceneBackdrop(ctx, w, h, backdrop, angle, theme, timeSec, frame.energy, reducedMotion);

    // 2. Dispatch camera composition
    switch (angle) {
      case "hands":
        this.renderHandsCloseUp(ctx, w, h, frame, theme);
        break;
      case "overhead":
        this.renderOverhead(ctx, w, h, frame, theme);
        break;
      case "side":
        this.renderSideProfile(ctx, w, h, frame, theme);
        break;
      case "stage":
      default:
        this.renderStageHero(ctx, w, h, frame, theme);
        break;
    }
    ctx.restore();
  }

  // ---------------------------------------------------------------------------
  // Key drawing helpers (shared geometry across all 4 angles!)
  // ---------------------------------------------------------------------------

  private buildPerspectiveKeyQuads(
    frame: PianistFrame,
    project: (wx: number, wy: number, wz: number) => Pt2,
    dipScale: number,
  ): KeyQuad[] {
    const quads: KeyQuad[] = [];
    const pushSpec = (spec: PianoKeyGeometry) => {
      const dep = frame.keyDepressions[spec.index];
      const dy = -dep * dipScale;
      const halfW = spec.width * 0.5;
      const zBack = spec.centerZ - spec.length * 0.5;
      const zFront = spec.centerZ + spec.length * 0.5;
      const p0 = project(spec.centerX - halfW, spec.topY + dy, zBack);
      const p1 = project(spec.centerX + halfW, spec.topY + dy, zBack);
      const p2 = project(spec.centerX + halfW, spec.topY + dy, zFront);
      const p3 = project(spec.centerX - halfW, spec.topY + dy, zFront);
      const strike = project(spec.centerX, spec.topY + dy, spec.strikeZ);
      quads.push({
        midi: spec.midi,
        isBlack: spec.isBlack,
        x0: p0.x,
        y0: p0.y,
        x1: p1.x,
        y1: p1.y,
        x2: p2.x,
        y2: p2.y,
        x3: p3.x,
        y3: p3.y,
        strikeX: strike.x,
        strikeY: strike.y,
        dipPx: spec.isBlack ? 5 : 8,
      });
    };

    for (const wk of WHITE_KEYS) pushSpec(wk);
    for (const bk of BLACK_KEYS) pushSpec(bk);
    return quads;
  }

  private drawKeysFromQuads(
    ctx: CanvasRenderingContext2D,
    quads: readonly KeyQuad[],
    frame: PianistFrame,
    theme: ThemeMode,
    showFrontLip: boolean,
  ): Map<number, KeyQuad> {
    const byMidi = new Map<number, KeyQuad>();
    const rhCol = theme === "dark" ? RH_DARK : RH_LIGHT;
    const lhCol = theme === "dark" ? LH_DARK : LH_LIGHT;

    const drawPass = (isBlack: boolean) => {
      for (const q of quads) {
        if (q.isBlack !== isBlack) continue;
        byMidi.set(q.midi, q);
        const idx = q.midi - 21;
        const dep = frame.keyDepressions[idx];
        const owner = frame.keyHandOwner[idx];

        let fill = isBlack ? "#1b1d22" : "#faf7f0";
        if (owner === 1 || owner === 3) {
          fill = owner === 3 ? (theme === "dark" ? "#ffffff" : "#222220") : rhCol;
        } else if (owner === 2) {
          fill = lhCol;
        }

        // Front vertical lip for realistic key depression depth
        if (showFrontLip) {
          const lipH = isBlack ? 5 + (1 - dep) * 4 : 6 + (1 - dep) * 5;
          ctx.fillStyle = isBlack
            ? "#0d0e11"
            : owner === 1
              ? "#a47a27"
              : owner === 2
                ? "#4c5d6e"
                : "#d6cfc1";
          ctx.beginPath();
          ctx.moveTo(q.x3, q.y3);
          ctx.lineTo(q.x2, q.y2);
          ctx.lineTo(q.x2, q.y2 + lipH);
          ctx.lineTo(q.x3, q.y3 + lipH);
          ctx.closePath();
          ctx.fill();
          ctx.strokeStyle = isBlack ? "#090a0d" : "rgba(25,25,27,0.22)";
          ctx.lineWidth = 0.7;
          ctx.stroke();
        }

        // Top key surface
        ctx.fillStyle = fill;
        ctx.beginPath();
        ctx.moveTo(q.x0, q.y0);
        ctx.lineTo(q.x1, q.y1);
        ctx.lineTo(q.x2, q.y2);
        ctx.lineTo(q.x3, q.y3);
        ctx.closePath();
        ctx.fill();

        if (isBlack) {
          // Subtle top bevel sheen on ebony keys
          ctx.fillStyle =
            owner === 1 || owner === 2 ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.09)";
          ctx.beginPath();
          ctx.moveTo(q.x0 + (q.x1 - q.x0) * 0.14, q.y0 + 1);
          ctx.lineTo(q.x1 - (q.x1 - q.x0) * 0.14, q.y1 + 1);
          ctx.lineTo(q.x2 - (q.x2 - q.x3) * 0.18, q.y2 - 2);
          ctx.lineTo(q.x3 + (q.x2 - q.x3) * 0.18, q.y3 - 2);
          ctx.closePath();
          ctx.fill();
        }

        ctx.strokeStyle = isBlack ? "#0b0c0e" : "rgba(25,25,27,0.28)";
        ctx.lineWidth = isBlack ? 0.9 : 0.75;
        ctx.stroke();

        // Crisp subtle press glow ring right at exact strike point
        if (dep > 0.12 && (owner === 1 || owner === 2 || owner === 3)) {
          ctx.save();
          ctx.globalAlpha = Math.min(0.65, dep * 0.65);
          ctx.fillStyle = owner === 2 ? "#c7d9ea" : "#ffe7a3";
          ctx.beginPath();
          ctx.ellipse(q.strikeX, q.strikeY, isBlack ? 3.8 : 5.2, isBlack ? 2.4 : 3.2, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
    };

    drawPass(false);
    drawPass(true);
    return byMidi;
  }

  // ---------------------------------------------------------------------------
  // Charming Editorial-Illustrated Raccoon Drawing Helpers
  // ---------------------------------------------------------------------------

  private drawRingedTail(
    ctx: CanvasRenderingContext2D,
    baseX: number,
    baseY: number,
    scale: number,
    wag: number,
    dir: -1 | 1,
  ): void {
    ctx.save();
    ctx.translate(baseX, baseY);
    ctx.rotate(wag * 0.55);
    ctx.scale(dir * scale, scale);

    // Build fluffy curved tail path with clipping for alternating charcoal rings
    const tailPath = new Path2D();
    tailPath.moveTo(0, 0);
    tailPath.bezierCurveTo(-24, -4, -48, -28, -56, -68);
    tailPath.bezierCurveTo(-60, -88, -42, -98, -32, -82);
    tailPath.bezierCurveTo(-20, -60, -6, -34, 8, -12);
    tailPath.closePath();

    ctx.fillStyle = FUR_BASE;
    ctx.fill(tailPath);

    ctx.save();
    ctx.clip(tailPath);
    ctx.fillStyle = FUR_DARK;
    for (let i = 0; i < 4; i++) {
      const cy = -18 - i * 19;
      ctx.save();
      ctx.translate(-12 - i * 10, cy);
      ctx.rotate(-0.48);
      ctx.beginPath();
      ctx.ellipse(0, 0, 26, 7.5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    ctx.restore();

    ctx.strokeStyle = INK;
    ctx.lineWidth = 2.0 / Math.max(0.6, scale * 0.7);
    ctx.lineJoin = "round";
    ctx.stroke(tailPath);
    ctx.restore();
  }

  private drawRaccoonHead(
    ctx: CanvasRenderingContext2D,
    cx: number,
    cy: number,
    scale: number,
    tilt: number,
    blink: number,
    earSwingL: number,
    earSwingR: number,
    lookX: number, // -1..1
    profileDir: 0 | 1 | -1 = 0,
  ): void {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(tilt);
    ctx.scale(scale, scale);

    if (profileDir !== 0) {
      // Adorable side-profile raccoon head facing toward `profileDir` (+1 right / -1 left)
      ctx.scale(profileDir, 1);

      // Back ear
      ctx.save();
      ctx.translate(-10, -24);
      ctx.rotate(-0.2 + earSwingL * 0.5);
      ctx.fillStyle = FUR_DARK;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.ellipse(0, -10, 9, 13, -0.15, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = FUR_CREAM;
      ctx.beginPath();
      ctx.ellipse(1, -9, 5, 8.5, -0.15, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Main head + fluffy cheek ruff + tapered muzzle
      ctx.fillStyle = FUR_BASE;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ctx.moveTo(-26, 2);
      ctx.bezierCurveTo(-28, -24, -4, -34, 16, -24);
      ctx.bezierCurveTo(26, -18, 29, -8, 34, -2);
      ctx.lineTo(48, 4);
      ctx.quadraticCurveTo(51, 9, 46, 13);
      ctx.lineTo(24, 16);
      ctx.bezierCurveTo(10, 26, -18, 24, -26, 2);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Soft cream muzzle bridge + cheek fur
      ctx.fillStyle = FUR_CREAM;
      ctx.beginPath();
      ctx.moveTo(22, -4);
      ctx.lineTo(47, 4);
      ctx.quadraticCurveTo(49, 10, 44, 13);
      ctx.lineTo(14, 16);
      ctx.quadraticCurveTo(14, 6, 22, -4);
      ctx.closePath();
      ctx.fill();

      // Iconic dark bandit mask sweeping back from snout across eye
      ctx.fillStyle = FUR_DARK;
      ctx.beginPath();
      ctx.moveTo(2, -10);
      ctx.bezierCurveTo(14, -14, 27, -10, 30, -1);
      ctx.bezierCurveTo(24, 9, 8, 12, -2, 6);
      ctx.bezierCurveTo(-6, 1, -4, -7, 2, -10);
      ctx.closePath();
      ctx.fill();

      // Expressive dark eye with catchlight & blink lid
      if (blink > 0.7) {
        ctx.strokeStyle = "#f4f1ea";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(10, -1);
        ctx.quadraticCurveTo(16, 3, 21, -1);
        ctx.stroke();
      } else {
        ctx.fillStyle = "#0e0f12";
        ctx.beginPath();
        ctx.ellipse(16, -2, 5.2, 5.6 * (1 - blink * 0.8), 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(17.8, -3.8, 1.9, 0, Math.PI * 2);
        ctx.fill();
      }

      // Glossy button nose & gentle smile
      ctx.fillStyle = "#121316";
      ctx.beginPath();
      ctx.ellipse(47, 5.2, 5.2, 4.1, 0.15, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(255,255,255,0.45)";
      ctx.beginPath();
      ctx.ellipse(48.3, 3.6, 1.7, 1.0, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = INK;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(43, 12.2);
      ctx.quadraticCurveTo(36, 13.8, 30, 10.6);
      ctx.stroke();

      // Front ear
      ctx.save();
      ctx.translate(-1, -24);
      ctx.rotate(-0.08 + earSwingR * 0.5);
      ctx.fillStyle = FUR_BASE;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.ellipse(0, -10, 9.5, 13.5, 0.08, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = FUR_DARK;
      ctx.beginPath();
      ctx.ellipse(0, -11, 7.2, 10.4, 0.08, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = FUR_CREAM;
      ctx.beginPath();
      ctx.ellipse(1.5, -9, 4.8, 7.8, 0.08, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.restore();
      return;
    }

    // Charming 3/4 front raccoon head
    // Ears
    for (const [side, swing] of [
      [-1, earSwingL],
      [1, earSwingR],
    ] as const) {
      ctx.save();
      ctx.translate(side * 22, -23);
      ctx.rotate(side * 0.34 + swing * 0.55);
      ctx.fillStyle = FUR_DARK;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.ellipse(0, -9, 10.5, 13.5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = FUR_CREAM;
      ctx.beginPath();
      ctx.ellipse(side * 0.6, -7.5, 6.2, 8.8, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Fluffy wide raccoon cheek-ruff silhouette
    ctx.fillStyle = FUR_BASE;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    ctx.moveTo(0, -30);
    ctx.bezierCurveTo(22, -30, 32, -14, 34, 0);
    ctx.quadraticCurveTo(38, 8, 30, 12);
    ctx.bezierCurveTo(22, 24, 10, 26, 0, 26);
    ctx.bezierCurveTo(-10, 26, -22, 24, -30, 12);
    ctx.quadraticCurveTo(-38, 8, -34, 0);
    ctx.bezierCurveTo(-32, -14, -22, -30, 0, -30);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Cream eyebrow/cheek trim around mask
    ctx.fillStyle = FUR_CREAM;
    ctx.beginPath();
    ctx.ellipse(-15 + lookX * 2, 10, 14, 10.5, -0.25, 0, Math.PI * 2);
    ctx.ellipse(15 + lookX * 2, 10, 14, 10.5, 0.25, 0, Math.PI * 2);
    ctx.fill();

    // Iconic forehead charcoal stripe + twin bandit mask patches
    ctx.fillStyle = FUR_DARK;
    ctx.beginPath();
    ctx.moveTo(-4 + lookX * 2, -26);
    ctx.lineTo(4 + lookX * 2, -26);
    ctx.lineTo(2.5 + lookX * 2.5, -2);
    ctx.lineTo(-2.5 + lookX * 2.5, -2);
    ctx.closePath();
    ctx.fill();

    for (const side of [-1, 1] as const) {
      ctx.save();
      ctx.translate(side * 14 + lookX * 2.5, -3);
      ctx.rotate(side * -0.18);
      ctx.beginPath();
      ctx.ellipse(0, 0, 13.5, 9.8, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Glossy expressive eyes with double catchlights
    for (const side of [-1, 1] as const) {
      const ex = side * 12 + lookX * 3.0;
      const ey = -3.2;
      if (blink > 0.68) {
        ctx.strokeStyle = "#f4f1ea";
        ctx.lineWidth = 2.2;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(ex - 4.8, ey + 0.5);
        ctx.quadraticCurveTo(ex, ey + 3.5, ex + 4.8, ey + 0.5);
        ctx.stroke();
      } else {
        ctx.fillStyle = "#0e0f12";
        ctx.beginPath();
        ctx.ellipse(ex, ey, 5.2, 5.6 * (1 - blink * 0.78), 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(ex + 1.8, ey - 1.9, 1.9, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(ex - 1.6, ey + 1.7, 0.9, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Soft cream muzzle + dark button nose + whiskers + gentle smile
    ctx.fillStyle = FUR_CREAM;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.ellipse(lookX * 3.5, 11.5, 11.5, 8.8, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#121316";
    ctx.beginPath();
    ctx.ellipse(lookX * 3.8, 8.2, 5.6, 4.0, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgba(255,255,255,0.42)";
    ctx.beginPath();
    ctx.ellipse(lookX * 3.8 + 1.8, 6.9, 1.7, 0.95, 0, 0, Math.PI * 2);
    ctx.fill();

    // Smile
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lookX * 3.8, 12.0);
    ctx.lineTo(lookX * 3.8, 14.5);
    ctx.moveTo(lookX * 3.8 - 5.2, 14.4);
    ctx.quadraticCurveTo(lookX * 3.8 - 2.2, 17.0, lookX * 3.8, 14.4);
    ctx.quadraticCurveTo(lookX * 3.8 + 2.2, 17.0, lookX * 3.8 + 5.2, 14.4);
    ctx.stroke();

    // Fine whisker strokes
    ctx.strokeStyle = "rgba(25,25,27,0.5)";
    ctx.lineWidth = 1.0;
    for (const side of [-1, 1] as const) {
      for (const wy of [9.5, 12.5, 15.2]) {
        ctx.beginPath();
        ctx.moveTo(lookX * 3.5 + side * 9, wy);
        ctx.lineTo(lookX * 3.5 + side * 24, wy + (wy - 12.5) * 0.55);
        ctx.stroke();
      }
    }

    ctx.restore();
  }

  private drawSuitTorso(
    ctx: CanvasRenderingContext2D,
    cx: number,
    cy: number,
    scale: number,
    leanX: number,
  ): void {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(leanX);
    ctx.scale(scale, scale);

    // Tailored charcoal tuxedo jacket silhouette
    ctx.fillStyle = SUIT_DARK;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(-29, -22);
    ctx.quadraticCurveTo(-34, -10, -28, 34);
    ctx.lineTo(28, 34);
    ctx.quadraticCurveTo(34, -10, 29, -22);
    ctx.quadraticCurveTo(0, -32, -29, -22);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Crisp ivory shirt V-front
    ctx.fillStyle = SHIRT_WHITE;
    ctx.beginPath();
    ctx.moveTo(-11, -24);
    ctx.lineTo(11, -24);
    ctx.lineTo(0, 14);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "rgba(25,25,27,0.25)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Satin peak lapels
    ctx.fillStyle = SUIT_LAPEL;
    for (const side of [-1, 1] as const) {
      ctx.beginPath();
      ctx.moveTo(0, 14);
      ctx.lineTo(side * 11, -24);
      ctx.lineTo(side * 20, -14);
      ctx.lineTo(side * 10, -2);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = "#2f333f";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Crisp white pocket square
    ctx.fillStyle = SHIRT_WHITE;
    ctx.beginPath();
    ctx.moveTo(11, -4);
    ctx.lineTo(15, -9);
    ctx.lineTo(20, -5);
    ctx.lineTo(22, -4);
    ctx.closePath();
    ctx.fill();

    // Sculpted silk bow-tie
    ctx.fillStyle = "#101116";
    ctx.strokeStyle = "#3a3e4d";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-2, -19);
    ctx.lineTo(-12, -24);
    ctx.lineTo(-12, -13);
    ctx.closePath();
    ctx.moveTo(2, -19);
    ctx.lineTo(12, -24);
    ctx.lineTo(12, -13);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#1a1c24";
    drawRoundedRect(ctx, -3.5, -22, 7, 6.5, 2);
    ctx.fill();

    // Jacket brass button
    ctx.fillStyle = GOLD;
    ctx.beginPath();
    ctx.arc(0, 21, 2.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  /**
   * Draw an articulated suit sleeve + crisp white French cuff + gold cufflink
   * + natural tapered 5-fingered raccoon paw pressing exact `keyMap` target points.
   */
  private drawHandAndSleeve(
    ctx: CanvasRenderingContext2D,
    side: HandSide,
    shoulder: Pt2,
    wrist: Pt2,
    fingerTips: readonly { tip: Pt2; knuckle: Pt2; pressing: boolean; lift: number; owner: number }[],
    armWidth: number,
    fingerThickness: number,
    bendSign: 1 | -1,
    palmScale: number,
    showSleeve: boolean,
    viewStyle: "front" | "top" | "side" = "top",
  ): void {
    // 1. Suit sleeve (upper arm + forearm) with fixed natural proportions
    if (showSleeve) {
      const dist = Math.hypot(wrist.x - shoulder.x, wrist.y - shoulder.y);
      const seg = Math.max(dist * 0.54, armWidth * 1.45);
      const elbow = solve2DIK(shoulder.x, shoulder.y, wrist.x, wrist.y, seg, seg, bendSign);

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      // Ink outline
      ctx.strokeStyle = INK;
      ctx.lineWidth = armWidth + 3.6;
      ctx.beginPath();
      ctx.moveTo(shoulder.x, shoulder.y);
      ctx.lineTo(elbow.x, elbow.y);
      ctx.lineTo(wrist.x, wrist.y);
      ctx.stroke();
      // Charcoal tailored jacket fabric
      ctx.strokeStyle = SUIT_DARK;
      ctx.lineWidth = armWidth;
      ctx.beginPath();
      ctx.moveTo(shoulder.x, shoulder.y);
      ctx.lineTo(elbow.x, elbow.y);
      ctx.lineTo(wrist.x, wrist.y);
      ctx.stroke();
      // Subtle satin sleeve highlight
      ctx.strokeStyle = "rgba(195,205,222,0.14)";
      ctx.lineWidth = armWidth * 0.24;
      ctx.beginPath();
      ctx.moveTo(shoulder.x, shoulder.y - armWidth * 0.16);
      ctx.lineTo(elbow.x, elbow.y - armWidth * 0.16);
      ctx.lineTo(wrist.x, wrist.y - armWidth * 0.16);
      ctx.stroke();

      // Crisp white French shirt cuff + tiny gold cufflink
      const ang = Math.atan2(wrist.y - elbow.y, wrist.x - elbow.x);
      ctx.save();
      ctx.translate(wrist.x, wrist.y);
      ctx.rotate(ang);
      ctx.fillStyle = SHIRT_WHITE;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 1.5;
      drawRoundedRect(ctx, -armWidth * 0.54, -armWidth * 0.48, armWidth * 0.52, armWidth * 0.96, 2.5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = GOLD;
      ctx.beginPath();
      ctx.arc(
        -armWidth * 0.28,
        (side === "LH" ? -1 : 1) * armWidth * 0.28,
        Math.max(1.8, armWidth * 0.11),
        0,
        Math.PI * 2,
      );
      ctx.fill();
      ctx.restore();
      ctx.restore();
    }

    // 2. Contact shadows + 5 naturally proportioned tapered raccoon fingers (NO crab loops!)
    for (let fi = 0; fi < fingerTips.length; fi++) {
      const f = fingerTips[fi];
      const isThumb = (side === "RH" && fi === 0) || (side === "LH" && fi === 4);
      const thick = fingerThickness * (isThumb ? 1.12 : fi === 0 || fi === 4 ? 0.88 : 1.0);

      // Soft contact shadow directly under fingertip pad
      ctx.save();
      ctx.fillStyle = f.pressing ? "rgba(0,0,0,0.34)" : "rgba(0,0,0,0.12)";
      ctx.beginPath();
      ctx.ellipse(
        f.tip.x,
        f.tip.y + (f.pressing ? 1.4 : 4.2 + f.lift * 3),
        thick * (f.pressing ? 0.78 : 0.62),
        thick * 0.32,
        0,
        0,
        Math.PI * 2,
      );
      ctx.fill();
      ctx.restore();

      const dx = f.tip.x - f.knuckle.x;
      const dy = f.tip.y - f.knuckle.y;
      const rawDist = Math.hypot(dx, dy);
      let cpx = (f.knuckle.x + f.tip.x) * 0.5;
      let cpy = (f.knuckle.y + f.tip.y) * 0.5;
      if (viewStyle === "top") {
        // Gentle subtle anatomical curvature (<5% of finger length)
        const perp = (fi - 2) * 0.03;
        cpx += -dy * perp;
        cpy += dx * perp;
      } else {
        // Natural classical-pianist knuckle arch facing forward/side
        const archH = Math.min(rawDist * 0.22, thick * (f.pressing ? 1.25 : 1.7 + f.lift * 0.45));
        cpy = Math.min(f.knuckle.y, f.tip.y) - archH;
      }

      const ux = rawDist > 0.001 ? dx / rawDist : 0;
      const uy = rawDist > 0.001 ? dy / rawDist : -1;
      const nx = -uy;
      const ny = ux;
      const rBase = thick * 0.58;
      const rMid = thick * 0.5;
      const rTip = thick * 0.42;

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(f.knuckle.x + nx * rBase, f.knuckle.y + ny * rBase);
      ctx.quadraticCurveTo(cpx + nx * rMid, cpy + ny * rMid, f.tip.x + nx * rTip, f.tip.y + ny * rTip);
      ctx.lineTo(f.tip.x - nx * rTip, f.tip.y - ny * rTip);
      ctx.quadraticCurveTo(cpx - nx * rMid, cpy - ny * rMid, f.knuckle.x - nx * rBase, f.knuckle.y - ny * rBase);
      ctx.closePath();

      const fg = ctx.createLinearGradient(f.knuckle.x, f.knuckle.y, f.tip.x, f.tip.y);
      fg.addColorStop(0, FUR_BASE);
      fg.addColorStop(0.42, "#545862");
      fg.addColorStop(1, FUR_DARK);
      ctx.fillStyle = fg;
      ctx.fill();
      ctx.strokeStyle = INK;
      ctx.lineWidth = Math.max(1.1, thick * 0.2);
      ctx.lineJoin = "round";
      ctx.stroke();

      // Subtle PIP joint crease line
      const jx = (f.knuckle.x + 2 * cpx + f.tip.x) * 0.25;
      const jy = (f.knuckle.y + 2 * cpy + f.tip.y) * 0.25;
      ctx.strokeStyle = "rgba(255,255,255,0.2)";
      ctx.lineWidth = Math.max(0.8, thick * 0.12);
      ctx.beginPath();
      ctx.moveTo(jx + nx * rMid * 0.55, jy + ny * rMid * 0.55);
      ctx.lineTo(jx - nx * rMid * 0.55, jy - ny * rMid * 0.55);
      ctx.stroke();

      // Rounded fingertip pad landing EXACTLY on key strike point
      ctx.fillStyle = f.pressing
        ? side === "RH"
          ? "#ffdf92"
          : "#c7dbef"
        : "#202228";
      ctx.strokeStyle = INK;
      ctx.lineWidth = Math.max(1.0, thick * 0.16);
      ctx.beginPath();
      ctx.arc(f.tip.x, f.tip.y, thick * (f.pressing ? 0.52 : 0.42), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 3. Soft furred anatomical raccoon palm connecting all 5 knuckles naturally
    if (fingerTips.length >= 5) {
      const k0 = fingerTips[0].knuckle;
      const k4 = fingerTips[4].knuckle;
      const kxMid = (k0.x + k4.x) * 0.5;
      const kyMid = (k0.y + k4.y) * 0.5;
      const spanW = Math.hypot(k4.x - k0.x, k4.y - k0.y);
      const pw = Math.min(armWidth * 0.95, Math.max(palmScale * 0.85, spanW * 0.36));
      const ph = Math.max(palmScale * 0.48, armWidth * 0.48);
      const palmCx = lerp(wrist.x, kxMid, 0.42);
      const palmCy = lerp(wrist.y, kyMid, 0.42);
      const palmAng = Math.atan2(k4.y - k0.y, k4.x - k0.x);

      ctx.save();
      ctx.translate(palmCx, palmCy);
      ctx.rotate(palmAng);
      ctx.fillStyle = FUR_BASE;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.ellipse(0, 0, pw, ph, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = FUR_LIGHT;
      ctx.beginPath();
      ctx.ellipse(0, -ph * 0.14, pw * 0.56, ph * 0.42, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // ---------------------------------------------------------------------------
  // 4 Distinct Camera Compositions
  // ---------------------------------------------------------------------------

  private renderStageHero(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    frame: PianistFrame,
    theme: ThemeMode,
  ): void {
    const unit = Math.min(w / 920, h / 560);
    const floorY = h * 0.84;
    const kbLeft = w * 0.085;
    const kbRight = w * 0.915;
    const kbW = kbRight - kbLeft;
    const kbBackY = h * 0.635;
    const kbFrontY = h * 0.745;

    const project = (wx: number, wy: number, wz: number): Pt2 => {
      const u = (wx + KEYBOARD_HALF_WIDTH) / (KEYBOARD_HALF_WIDTH * 2);
      const zFrac = clamp((wz + 3.1) / 6.2, 0, 1);
      const persp = lerp(0.95, 1.0, zFrac);
      const x = w * 0.5 + (u - 0.5) * kbW * persp;
      const y = lerp(kbBackY, kbFrontY, zFrac) - wy * 10 * unit;
      return { x, y };
    };

    // 1. Soft floor shadow under concert grand piano
    ctx.fillStyle = "rgba(0,0,0,0.28)";
    ctx.beginPath();
    ctx.ellipse(w * 0.5, floorY + 26 * unit, w * 0.45, 22 * unit, 0, 0, Math.PI * 2);
    ctx.fill();

    // 2. Centered Suited Raccoon behind the grand keyboard facing viewer (classic recital portrait!)
    //    Short, perfectly proportioned arms reach symmetrically onto LH & RH keys with zero stretching!
    const racX = w * 0.5 + (this.smoothSwayX / KEYBOARD_HALF_WIDTH) * (kbW * 0.4);
    const racShoulderY = kbBackY - 72 * unit;

    const tailSide: -1 | 1 = this.smoothSwayX >= 0 ? -1 : 1;
    this.drawRingedTail(
      ctx,
      racX + tailSide * 44 * unit,
      kbBackY - 6 * unit,
      1.28 * unit,
      frame.tailWag * tailSide,
      tailSide === -1 ? 1 : -1,
    );

    this.drawSuitTorso(ctx, racX, racShoulderY + 28 * unit, 1.82 * unit, frame.torsoYaw * 0.35);

    const lookX = clamp((frame.hands.RH.palmPos.x - frame.torsoX) / 14, -1, 1);
    this.drawRaccoonHead(
      ctx,
      racX + 2 * unit,
      racShoulderY - 58 * unit + Math.sin(frame.headPitch * 4) * 2.2 * unit,
      1.78 * unit,
      frame.headTilt * 0.85,
      frame.blink,
      frame.earSwingL,
      frame.earSwingR,
      lookX,
      0,
    );

    // 3. Concert Grand Piano Cabinet, cheek blocks, legs & elevated open grand lid corner
    ctx.fillStyle = "#14151a";
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.8;
    for (const lx of [kbLeft + 18 * unit, kbRight - 18 * unit]) {
      ctx.fillRect(lx - 9 * unit, kbFrontY + 22 * unit, 18 * unit, h - kbFrontY);
      ctx.fillStyle = GOLD;
      ctx.fillRect(lx - 10 * unit, h - 10 * unit, 20 * unit, 6 * unit);
      ctx.fillStyle = "#14151a";
    }
    drawRoundedRect(ctx, kbLeft - 22 * unit, kbBackY - 18 * unit, kbW + 44 * unit, 26 * unit, 5);
    ctx.fillStyle = "#17181d";
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = GOLD;
    ctx.fillRect(w * 0.5 - 32 * unit, kbBackY - 10 * unit, 64 * unit, 3.6 * unit);

    ctx.fillStyle = "#181a20";
    ctx.fillRect(kbLeft - 22 * unit, kbBackY - 14 * unit, 20 * unit, kbFrontY - kbBackY + 34 * unit);
    ctx.fillRect(kbRight + 2 * unit, kbBackY - 14 * unit, 20 * unit, kbFrontY - kbBackY + 34 * unit);
    ctx.fillStyle = "#131418";
    ctx.fillRect(kbLeft - 22 * unit, kbFrontY + 11 * unit, kbW + 44 * unit, 18 * unit);

    const fL = project(-KEYBOARD_HALF_WIDTH, 0, -3.1);
    const fR = project(KEYBOARD_HALF_WIDTH, 0, -3.1);
    ctx.strokeStyle = "#8c2328";
    ctx.lineWidth = 3 * unit;
    ctx.beginPath();
    ctx.moveTo(fL.x, fL.y - 1);
    ctx.lineTo(fR.x, fR.y - 1);
    ctx.stroke();

    // 4. All 88 crisp perspective keys (`A0..C8`)
    const quads = this.buildPerspectiveKeyQuads(frame, project, 0.52);
    this.lastQuads = quads;
    const keyMap = this.drawKeysFromQuads(ctx, quads, frame, theme, true);

    // 5. Natural proportional suit sleeves + white French cuffs + 5-fingered raccoon paws!
    const pxPerWorld = kbW / (KEYBOARD_HALF_WIDTH * 2);
    for (const side of ["LH", "RH"] as const) {
      const hPose = frame.hands[side];
      const wrist = project(hPose.palmPos.x, 1.35, hPose.palmPos.z - 0.65);
      wrist.y = Math.min(wrist.y, kbBackY - 12 * unit);
      const shoulder: Pt2 = {
        x: racX + (side === "LH" ? -46 : 46) * unit,
        y: racShoulderY + 4 * unit,
      };
      const fingers = hPose.fingers.map((f) => {
        const mapped = f.pitch !== null ? keyMap.get(f.pitch) : undefined;
        const tip = mapped
          ? { x: mapped.strikeX, y: mapped.strikeY }
          : project(f.tip.x, Math.max(0.25, f.tip.y * 0.7), f.tip.z);
        const knuckle = {
          x: project(f.knuckleX, 1.0, hPose.palmPos.z - 1.15).x,
          y: wrist.y + 5 * unit,
        };
        return {
          tip,
          knuckle,
          pressing: f.pressing,
          lift: f.lift,
          owner: side === "RH" ? 1 : 2,
        };
      });

      this.drawHandAndSleeve(
        ctx,
        side,
        shoulder,
        wrist,
        fingers,
        21 * unit,
        clamp(pxPerWorld * 0.42, 4.2, 6.2),
        side === "LH" ? -1 : 1,
        clamp(pxPerWorld * 1.18, 12, 18),
        true,
        "front",
      );
    }
  }

  private renderHandsCloseUp(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    frame: PianistFrame,
    theme: ThemeMode,
  ): void {
    // Softly frame ~28 white keys (~4 octaves) centered on active hands for crisp finger inspection
    const halfSpanWorld = 15.5;
    const centerWorldX = this.handsCenterX;
    const kbBackY = h * 0.25;
    const kbFrontY = h * 0.78;
    const kbPad = w * 0.025;

    ctx.fillStyle = theme === "light" ? "rgba(22, 23, 28, 0.72)" : "rgba(16, 17, 22, 0.78)";
    ctx.fillRect(0, 0, w, kbBackY - 4);
    ctx.fillStyle = "#8d2228";
    ctx.fillRect(0, kbBackY - 5, w, 6);
    ctx.fillStyle = GOLD;
    ctx.fillRect(w * 0.5 - 38, kbBackY * 0.48, 76, 5);

    const project = (wx: number, wy: number, wz: number): Pt2 => {
      const zFrac = clamp((wz + 3.1) / 6.2, 0, 1);
      const persp = lerp(0.92, 1.06, zFrac);
      const normX = (wx - centerWorldX) / halfSpanWorld;
      const x = w * 0.5 + normX * (w * 0.5 - kbPad) * persp;
      const y = lerp(kbBackY, kbFrontY, zFrac) - wy * 18;
      return { x, y };
    };

    const quads = this.buildPerspectiveKeyQuads(frame, project, 0.55);
    this.lastQuads = quads;
    const keyMap = this.drawKeysFromQuads(ctx, quads, frame, theme, true);

    // Lower apron wood beneath keys
    ctx.fillStyle = "#14151a";
    ctx.fillRect(0, kbFrontY + 12, w, h - kbFrontY);

    // Draw both cuffed suit sleeves & crisp 5-fingered paws (zero stretch!)
    const pxPerWorld = (w - kbPad * 2) / (halfSpanWorld * 2);
    for (const side of ["LH", "RH"] as const) {
      const hPose = frame.hands[side];
      const wrist = project(hPose.palmPos.x, 1.15, hPose.palmPos.z + 0.35);
      const shoulder: Pt2 = {
        x: wrist.x + (side === "LH" ? -pxPerWorld * 6.5 : pxPerWorld * 6.5),
        y: h + 46,
      };
      const fingers = hPose.fingers.map((f) => {
        const mapped = f.pitch !== null ? keyMap.get(f.pitch) : undefined;
        const tip = mapped
          ? { x: mapped.strikeX, y: mapped.strikeY }
          : project(f.tip.x, f.tip.y, f.tip.z);
        const knuckle = {
          x: project(f.knuckleX, 1.0, hPose.palmPos.z - 1.15).x,
          y: wrist.y - 12,
        };
        return {
          tip,
          knuckle,
          pressing: f.pressing,
          lift: f.lift,
          owner: side === "RH" ? 1 : 2,
        };
      });

      this.drawHandAndSleeve(
        ctx,
        side,
        shoulder,
        wrist,
        fingers,
        clamp(pxPerWorld * 1.95, 28, 48),
        clamp(pxPerWorld * 0.44, 7.2, 12),
        side === "LH" ? -1 : 1,
        clamp(pxPerWorld * 1.25, 20, 34),
        true,
        "top",
      );
    }
  }

  private renderOverhead(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    frame: PianistFrame,
    theme: ThemeMode,
  ): void {
    const padX = Math.max(12, w * 0.025);
    const kbW = w - padX * 2;
    const kbTop = h * 0.24;
    const kbBot = h * 0.56;

    // Piano case top border & miniature sheet music desk viewed from above
    ctx.fillStyle = "#16171c";
    ctx.fillRect(padX - 10, 0, kbW + 20, kbTop + 4);
    // Warm inner harp glimpse
    ctx.fillStyle = "#7d6134";
    ctx.fillRect(padX + kbW * 0.08, 0, kbW * 0.84, kbTop * 0.48);
    ctx.strokeStyle = GOLD;
    ctx.lineWidth = 1.2;
    for (let i = 0; i < 18; i++) {
      const sx = padX + kbW * (0.1 + (i / 17) * 0.8);
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx - 6, kbTop * 0.48);
      ctx.stroke();
    }
    // Open sheet music stand with crisp miniature grand-staff staves & noteheads
    const sTop = kbTop * 0.2;
    const sH = kbTop * 0.62;
    ctx.fillStyle = "#faf7f0";
    ctx.fillRect(w * 0.5 - 102, sTop, 98, sH);
    ctx.fillRect(w * 0.5 + 4, sTop, 98, sH);
    ctx.strokeStyle = "rgba(25,25,27,0.45)";
    ctx.lineWidth = 0.8;
    for (const px of [w * 0.5 - 92, w * 0.5 + 14]) {
      for (let st = 0; st < 3; st++) {
        const sy = sTop + 11 + st * (sH * 0.3);
        for (let ln = 0; ln < 5; ln++) {
          ctx.beginPath();
          ctx.moveTo(px, sy + ln * 2.6);
          ctx.lineTo(px + 78, sy + ln * 2.6);
          ctx.stroke();
        }
        ctx.fillStyle = "#19191b";
        for (let n = 0; n < 7; n++) {
          ctx.beginPath();
          ctx.ellipse(px + 8 + n * 10.5, sy + ((n * 3 + st * 2) % 5) * 2.6, 1.9, 1.3, -0.3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.fillStyle = "#8d2228";
    ctx.fillRect(padX, kbTop - 4, kbW, 5);

    const project = (wx: number, _wy: number, wz: number): Pt2 => {
      const u = (wx + KEYBOARD_HALF_WIDTH) / (KEYBOARD_HALF_WIDTH * 2);
      const zFrac = clamp((wz + 3.1) / 6.2, 0, 1);
      return {
        x: padX + u * kbW,
        y: lerp(kbTop, kbBot, zFrac),
      };
    };

    const quads = this.buildPerspectiveKeyQuads(frame, project, 0.25);
    this.lastQuads = quads;
    const keyMap = this.drawKeysFromQuads(ctx, quads, frame, theme, true);

    // Concert bench & top-down suited raccoon
    const unit = Math.min(w / 920, h / 560);
    const bodyX = w * 0.5 + (frame.torsoX / KEYBOARD_HALF_WIDTH) * (kbW * 0.42);
    const bodyY = h * 0.84;

    drawRoundedRect(ctx, w * 0.5 - 190 * unit, h * 0.72, 380 * unit, 96 * unit, 8);
    ctx.fillStyle = "#22242c";
    ctx.fill();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Wagging ringed tail behind bench
    this.drawRingedTail(ctx, bodyX, h * 0.88, 1.15 * unit, frame.tailWag + Math.PI * 0.5, 1);

    // Tailored suit shoulders viewed from above
    ctx.save();
    ctx.translate(bodyX, bodyY);
    ctx.rotate(frame.torsoYaw * 0.6);
    ctx.fillStyle = SUIT_DARK;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.ellipse(0, 0, 86 * unit, 44 * unit, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    const pxPerWorld = kbW / (KEYBOARD_HALF_WIDTH * 2);
    for (const side of ["LH", "RH"] as const) {
      const hPose = frame.hands[side];
      const wrist = project(hPose.palmPos.x, 0, hPose.palmPos.z + 1.25);
      const shoulder: Pt2 = {
        x: bodyX + (side === "LH" ? -64 : 64) * unit,
        y: bodyY - 6 * unit,
      };
      const fingers = hPose.fingers.map((f) => {
        const mapped = f.pitch !== null ? keyMap.get(f.pitch) : undefined;
        const tip = mapped
          ? { x: mapped.strikeX, y: mapped.strikeY }
          : project(f.tip.x, f.tip.y, f.tip.z);
        const knuckle = project(f.knuckleX, 0, hPose.palmPos.z - 0.6);
        return {
          tip,
          knuckle,
          pressing: f.pressing,
          lift: f.lift,
          owner: side === "RH" ? 1 : 2,
        };
      });

      this.drawHandAndSleeve(
        ctx,
        side,
        shoulder,
        wrist,
        fingers,
        clamp(pxPerWorld * 1.85, 17, 28),
        clamp(pxPerWorld * 0.34, 4.2, 7.0),
        side === "LH" ? -1 : 1,
        clamp(pxPerWorld * 1.05, 11, 18),
        true,
        "top",
      );
    }

    // Top-down fluffy raccoon head & ears bobbing softly above collar
    ctx.save();
    ctx.translate(bodyX, bodyY - 12 * unit);
    ctx.rotate(frame.headYaw * 0.65);
    for (const side of [-1, 1] as const) {
      ctx.fillStyle = FUR_DARK;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.ellipse(side * 34 * unit, -12 * unit, 13 * unit, 10 * unit, side * 0.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = FUR_BASE;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.ellipse(0, -14 * unit, 38 * unit, 32 * unit, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    // Classic dorsal dark stripe + tiny snout tip peeking toward keys
    ctx.fillStyle = FUR_DARK;
    ctx.beginPath();
    ctx.ellipse(0, -24 * unit, 10 * unit, 19 * unit, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = FUR_CREAM;
    ctx.beginPath();
    ctx.ellipse(0, -48 * unit, 12 * unit, 10 * unit, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#121316";
    ctx.beginPath();
    ctx.ellipse(0, -56 * unit, 6.5 * unit, 4.8 * unit, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  private renderSideProfile(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    frame: PianistFrame,
    theme: ThemeMode,
  ): void {
    const unit = Math.min(w / 920, h / 560);
    const floorY = h * 0.77;
    const keybedY = h * 0.61;
    const pianoLeft = w * 0.04;
    const pianoFrontX = w * 0.62;

    // 1. Classic grand piano side silhouette on the LEFT facing raccoon on RIGHT
    ctx.fillStyle = "rgba(0,0,0,0.26)";
    ctx.beginPath();
    ctx.ellipse(w * 0.36, floorY + 14 * unit, w * 0.3, 20 * unit, 0, 0, Math.PI * 2);
    ctx.fill();

    // Open raised lid angling up toward back-left
    ctx.fillStyle = "#17181d";
    ctx.strokeStyle = "#363944";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(pianoLeft + 10, keybedY - 56 * unit);
    ctx.lineTo(pianoFrontX - 70 * unit, h * 0.14);
    ctx.lineTo(pianoFrontX - 50 * unit, h * 0.16);
    ctx.lineTo(pianoLeft + 26, keybedY - 46 * unit);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Brass prop stick
    ctx.strokeStyle = GOLD;
    ctx.lineWidth = 3.8 * unit;
    ctx.beginPath();
    ctx.moveTo(pianoFrontX - 88 * unit, keybedY - 52 * unit);
    ctx.lineTo(pianoFrontX - 76 * unit, h * 0.17);
    ctx.stroke();

    // Piano side body, legs, brass lyre & animated sustain pedal
    ctx.fillStyle = "#16171c";
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2;
    ctx.fillRect(pianoLeft, keybedY - 54 * unit, pianoFrontX - pianoLeft, 76 * unit);
    ctx.strokeRect(pianoLeft, keybedY - 54 * unit, pianoFrontX - pianoLeft, 76 * unit);

    for (const lx of [pianoLeft + 38 * unit, pianoFrontX - 66 * unit]) {
      ctx.fillRect(lx - 10 * unit, keybedY + 20 * unit, 20 * unit, floorY - keybedY - 12 * unit);
      ctx.fillStyle = GOLD;
      ctx.beginPath();
      ctx.arc(lx, floorY + 8 * unit, 5 * unit, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#16171c";
    }

    // Side brass pedal lyre
    const pedX = pianoFrontX - 30 * unit;
    const pedalDrop = frame.sustainPedal * 9 * unit;
    ctx.fillRect(pedX - 4 * unit, keybedY + 22 * unit, 8 * unit, floorY - keybedY - 26 * unit);
    ctx.strokeStyle = GOLD;
    ctx.lineWidth = 2.6 * unit;
    ctx.beginPath();
    ctx.moveTo(pedX + 4 * unit, floorY - 12 * unit);
    ctx.lineTo(pedX + 54 * unit, floorY - 12 * unit + pedalDrop);
    ctx.stroke();

    // Side-angled music desk + open score sheet
    ctx.fillStyle = "#1a1b20";
    ctx.beginPath();
    ctx.moveTo(pianoFrontX - 96 * unit, keybedY - 54 * unit);
    ctx.lineTo(pianoFrontX - 114 * unit, keybedY - 134 * unit);
    ctx.lineTo(pianoFrontX - 106 * unit, keybedY - 136 * unit);
    ctx.lineTo(pianoFrontX - 88 * unit, keybedY - 54 * unit);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#faf7f0";
    ctx.beginPath();
    ctx.moveTo(pianoFrontX - 90 * unit, keybedY - 58 * unit);
    ctx.lineTo(pianoFrontX - 105 * unit, keybedY - 126 * unit);
    ctx.lineTo(pianoFrontX - 98 * unit, keybedY - 128 * unit);
    ctx.lineTo(pianoFrontX - 83 * unit, keybedY - 60 * unit);
    ctx.closePath();
    ctx.fill();

    // Isometric cutaway strip showing all 88 keys cleanly on right front edge
    const stripL = pianoFrontX - 42 * unit;
    const stripR = pianoFrontX + 44 * unit;
    const stripTop = keybedY - 16 * unit;
    const stripBot = keybedY + 12 * unit;
    const project = (wx: number, wy: number, wz: number): Pt2 => {
      const u = (wx + KEYBOARD_HALF_WIDTH) / (KEYBOARD_HALF_WIDTH * 2);
      const zFrac = clamp((wz + 3.1) / 6.2, 0, 1);
      return {
        x: lerp(stripL, stripR, zFrac) + (u - 0.5) * 18 * unit,
        y: lerp(stripTop, stripBot, u) - wy * 10 * unit,
      };
    };

    const quads = this.buildPerspectiveKeyQuads(frame, project, 0.5);
    this.lastQuads = quads;
    const keyMap = this.drawKeysFromQuads(ctx, quads, frame, theme, true);

    // 2. Tufted bench & charming side-profile suited raccoon facing LEFT toward piano
    const rx = w * 0.78;
    const seatY = floorY - 76 * unit;
    ctx.fillStyle = "#191b20";
    ctx.fillRect(rx - 52 * unit, seatY + 18 * unit, 10 * unit, floorY - seatY - 10 * unit);
    ctx.fillRect(rx + 42 * unit, seatY + 18 * unit, 10 * unit, floorY - seatY - 10 * unit);
    drawRoundedRect(ctx, rx - 64 * unit, seatY, 128 * unit, 22 * unit, 5);
    ctx.fillStyle = "#24262e";
    ctx.fill();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Wagging ringed tail behind bench
    this.drawRingedTail(ctx, rx + 50 * unit, seatY + 2 * unit, 1.45 * unit, -frame.tailWag, -1);

    // Tailored trouser leg & raccoon hind foot physically pressing the brass sustain pedal!
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = INK;
    ctx.lineWidth = 26 * unit;
    ctx.beginPath();
    ctx.moveTo(rx - 10 * unit, seatY + 10 * unit);
    ctx.lineTo(rx - 86 * unit, seatY + 18 * unit);
    ctx.lineTo(pedX + 42 * unit, floorY - 16 * unit + pedalDrop);
    ctx.stroke();
    ctx.strokeStyle = SUIT_DARK;
    ctx.lineWidth = 21 * unit;
    ctx.stroke();
    ctx.fillStyle = FUR_DARK;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.ellipse(pedX + 38 * unit, floorY - 14 * unit + pedalDrop, 16 * unit, 7 * unit, -0.15, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // Side-profile tuxedo torso leaning subtly with phrasing
    const torsoCx = rx + 4 * unit;
    const torsoCy = seatY - 54 * unit;
    ctx.save();
    ctx.translate(torsoCx, torsoCy);
    ctx.rotate(-frame.torsoLean * 0.85);
    ctx.fillStyle = SUIT_DARK;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(-26 * unit, -34 * unit);
    ctx.quadraticCurveTo(32 * unit, -34 * unit, 36 * unit, 52 * unit);
    ctx.lineTo(-28 * unit, 52 * unit);
    ctx.quadraticCurveTo(-36 * unit, 12 * unit, -26 * unit, -34 * unit);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // Crisp white shirt collar + bow-tie peeking out at chest front
    ctx.fillStyle = SHIRT_WHITE;
    ctx.beginPath();
    ctx.moveTo(-24 * unit, -28 * unit);
    ctx.lineTo(-32 * unit, 0);
    ctx.lineTo(-14 * unit, 2 * unit);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#101116";
    ctx.beginPath();
    ctx.moveTo(-28 * unit, -22 * unit);
    ctx.lineTo(-40 * unit, -28 * unit);
    ctx.lineTo(-40 * unit, -14 * unit);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Articulated arms reaching directly onto the keyboard strip (zero stretch!)
    for (const side of ["LH", "RH"] as const) {
      const hPose = frame.hands[side];
      const wrist = project(hPose.palmPos.x, 1.35, hPose.palmPos.z + 1.0);
      const shoulder: Pt2 = {
        x: torsoCx + (side === "LH" ? -18 : -6) * unit,
        y: torsoCy - 20 * unit,
      };
      const fingers = hPose.fingers.map((f) => {
        const mapped = f.pitch !== null ? keyMap.get(f.pitch) : undefined;
        const tip = mapped
          ? { x: mapped.strikeX, y: mapped.strikeY }
          : project(f.tip.x, f.tip.y, f.tip.z);
        const knuckle = { x: wrist.x - 10 * unit, y: wrist.y - 3 * unit };
        return {
          tip,
          knuckle,
          pressing: f.pressing,
          lift: f.lift,
          owner: side === "RH" ? 1 : 2,
        };
      });

      this.drawHandAndSleeve(
        ctx,
        side,
        shoulder,
        wrist,
        fingers,
        22 * unit,
        4.2 * unit,
        -1,
        10.5 * unit,
        true,
        "side",
      );
    }

    // Charming side-profile raccoon head facing left toward the sheet music & keys
    this.drawRaccoonHead(
      ctx,
      torsoCx - 12 * unit,
      torsoCy - 66 * unit,
      1.68 * unit,
      -frame.headPitch * 0.25 + frame.headTilt * 0.4,
      frame.blink,
      frame.earSwingL,
      frame.earSwingR,
      0,
      -1,
    );
  }
}

export type { PianoKeyGeometry };
