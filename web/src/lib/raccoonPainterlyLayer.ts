/**
 * Cohesive Nano Banana wax-crayon / oil-pastel 2D backdrop & unifying paper-tooth
 * compositor layered behind (`bgCanvas`) and over (`fgCanvas`) the unified Three.js
 * scene (matte crayon 88-key grand piano + 3D raccoon planes + 3D tuxedo sleeves +
 * 25-bone code-driven anatomical `SkinnedMesh` hands).
 */

import {
  STATIC_BACKDROP_META,
  type BackdropId,
  type CameraAngle,
  type LightingConfig,
} from "./raccoonEnvironments";
import type { ThemeMode } from "../types";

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

export class RaccoonPainterlyLayer {
  private readonly images = new Map<string, HTMLImageElement>();
  private readonly blurredBackdrops = new Map<BackdropId, HTMLCanvasElement>();
  private readonly floorPatterns = new Map<BackdropId, HTMLCanvasElement>();
  private readonly flecks = buildChalkFlecks();
  private loaded = 0;
  private total = 0;

  constructor() {
    const urls: string[] = [
      "/stage/backdrops/concert.webp",
      "/stage/backdrops/living_room.webp",
      "/stage/backdrops/rooftop.webp",
      "/stage/backdrops/studio.webp",
      "/stage/backdrops/cafe.webp",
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

      for (let k = 0; k < cols; k++) {
        const vx = ((k * (size / cols) + off) % size + size) % size;
        ctx.beginPath();
        ctx.moveTo(vx + (rng() - 0.5) * 1.4, y);
        ctx.lineTo(vx + (rng() - 0.5) * 1.4, y + rowH);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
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

  /**
   * Draw floating pastel chalk flecks & unifying cold-press sketchbook paper tooth
   * over the unified Three.js render so piano, raccoon, sleeves, and 3D hands share
   * the same drawing sheet.
   */
  public drawOverlay(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    backdropId: BackdropId,
    theme: ThemeMode,
    timeSec: number,
    reducedMotion: boolean,
  ): void {
    ctx.save();
    ctx.clearRect(0, 0, w, h);
    const isLight = theme === "light";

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

    const paper = this.getImg("/stage/piano/piano_crayon_paper.webp");
    if (paper) {
      const pat = ctx.createPattern(paper, "repeat");
      if (pat) {
        ctx.globalCompositeOperation = "multiply";
        ctx.globalAlpha = isLight ? 0.13 : 0.075;
        ctx.fillStyle = pat;
        ctx.fillRect(0, 0, w, h);
      }
    }
    ctx.restore();
  }
}
