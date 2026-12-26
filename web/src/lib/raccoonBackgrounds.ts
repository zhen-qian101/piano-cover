/**
 * Five hand-crafted 2D illustrated backgrounds for the Raccoon Piano Recital stage.
 * Adapts smoothly to both light/dark theme modes and all 4 camera angles
 * (`stage`, `hands`, `overhead`, `side`).
 */

import type { ThemeMode } from "../types";

export type BackdropId = "concert" | "living_room" | "rooftop" | "studio" | "cafe";
export type CameraAngle = "stage" | "hands" | "overhead" | "side";

export interface BackdropOption {
  id: BackdropId;
  label: string;
}

export const BACKDROP_OPTIONS: ReadonlyArray<BackdropOption> = [
  { id: "concert", label: "Concert" },
  { id: "living_room", label: "Living Room" },
  { id: "rooftop", label: "Rooftop" },
  { id: "studio", label: "Studio" },
  { id: "cafe", label: "Café" },
];

export const BACKDROP_STORAGE_KEY = "piano-cover-backdrop";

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

function drawDustMotes(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  timeSec: number,
  color: string,
  count: number,
  reducedMotion: boolean,
): void {
  const t = reducedMotion ? 0 : timeSec;
  ctx.save();
  ctx.fillStyle = color;
  for (let i = 0; i < count; i++) {
    const seed = i * 97.31 + 13.7;
    const fx = ((Math.sin(seed * 1.13) * 0.5 + 0.5) + Math.sin(t * 0.16 + seed) * 0.025) % 1;
    const fy = ((Math.cos(seed * 0.77) * 0.5 + 0.5) * 0.78 - ((t * 0.012 + i * 0.07) % 0.18) + 1) % 0.78;
    const r = 1.0 + (i % 3) * 0.85;
    const alpha = 0.25 + 0.35 * (0.5 + 0.5 * Math.sin(t * 1.1 + seed));
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(fx * w, fy * h, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawConcertHall(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  angle: CameraAngle,
  theme: ThemeMode,
  timeSec: number,
  energy: number,
  reducedMotion: boolean,
): void {
  const isLight = theme === "light";
  const floorY = angle === "hands" ? h * 0.28 : angle === "overhead" ? h * 0.1 : h * 0.76;

  // Deep recital hall wall gradient
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  if (isLight) {
    bg.addColorStop(0, "#2f1b20");
    bg.addColorStop(0.55, "#46282b");
    bg.addColorStop(1, "#2a1a16");
  } else {
    bg.addColorStop(0, "#120c10");
    bg.addColorStop(0.55, "#1f1318");
    bg.addColorStop(1, "#0d090a");
  }
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  if (angle === "overhead") {
    // Rich dark concert stage floor with warm center spotlight pool
    const wood = ctx.createRadialGradient(w * 0.5, h * 0.54, w * 0.06, w * 0.5, h * 0.54, w * 0.72);
    wood.addColorStop(0, isLight ? "#5a3c29" : "#3a2519");
    wood.addColorStop(0.6, isLight ? "#362218" : "#1c120d");
    wood.addColorStop(1, "#0d0907");
    ctx.fillStyle = wood;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,220,170,0.06)";
    ctx.lineWidth = 1;
    for (let y = 0; y < h; y += 22) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    return;
  }

  // Grand arched proscenium backdrop + gilded organ pipes
  const archCx = w * 0.5;
  const archTopY = h * 0.08;
  ctx.save();
  ctx.fillStyle = isLight ? "rgba(18,10,12,0.55)" : "rgba(8,5,7,0.68)";
  ctx.beginPath();
  ctx.arc(archCx, floorY * 0.85, Math.min(w * 0.3, h * 0.52), Math.PI, 0, false);
  ctx.lineTo(archCx + Math.min(w * 0.3, h * 0.52), floorY);
  ctx.lineTo(archCx - Math.min(w * 0.3, h * 0.52), floorY);
  ctx.closePath();
  ctx.fill();

  // Golden organ pipes silhouette
  if (angle !== "hands") {
    const pipeCount = 19;
    const pipeSpan = w * 0.34;
    const startX = archCx - pipeSpan * 0.5;
    for (let i = 0; i < pipeCount; i++) {
      const u = i / (pipeCount - 1);
      const dist = Math.abs(u - 0.5) * 2;
      const pipeH = h * (0.36 - dist * 0.16);
      const px = startX + u * pipeSpan;
      const pw = Math.max(3, pipeSpan / (pipeCount * 1.45));
      const pg = ctx.createLinearGradient(px, 0, px + pw, 0);
      pg.addColorStop(0, "rgba(130, 96, 44, 0.38)");
      pg.addColorStop(0.45, "rgba(232, 194, 112, 0.62)");
      pg.addColorStop(1, "rgba(92, 65, 28, 0.32)");
      ctx.fillStyle = pg;
      ctx.fillRect(px - pw * 0.5, floorY - pipeH - h * 0.04, pw, pipeH);
    }

    // Distant balcony arc + warm tiny footlight dots
    ctx.strokeStyle = "rgba(220, 182, 108, 0.25)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(w * 0.1, floorY * 0.62);
    ctx.quadraticCurveTo(archCx, floorY * 0.54, w * 0.9, floorY * 0.62);
    ctx.stroke();
    ctx.fillStyle = "rgba(255, 218, 138, 0.45)";
    for (let i = 0; i < 12; i++) {
      const u = (i + 0.5) / 12;
      const lx = w * 0.14 + u * w * 0.72;
      const ly = floorY * (0.61 - Math.sin(u * Math.PI) * 0.04);
      ctx.beginPath();
      ctx.arc(lx, ly, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();

  // Warm overhead theatrical spotlight cones
  const sway = reducedMotion ? 0 : Math.sin(timeSec * 0.35) * w * 0.012;
  const spotAlpha = 0.15 + energy * 0.07;
  for (const [cx, spread] of [
    [w * 0.46 + sway, w * 0.24],
    [w * 0.62 - sway * 0.7, w * 0.2],
  ]) {
    const sg = ctx.createRadialGradient(cx, archTopY - 20, 8, cx, floorY * 0.85, spread * 1.9);
    sg.addColorStop(0, `rgba(255, 232, 178, ${(spotAlpha + 0.12).toFixed(3)})`);
    sg.addColorStop(0.55, `rgba(244, 198, 118, ${spotAlpha.toFixed(3)})`);
    sg.addColorStop(1, "rgba(244, 198, 118, 0)");
    ctx.fillStyle = sg;
    ctx.beginPath();
    ctx.moveTo(cx - 28, 0);
    ctx.lineTo(cx + 28, 0);
    ctx.lineTo(cx + spread * 1.45, h);
    ctx.lineTo(cx - spread * 1.45, h);
    ctx.closePath();
    ctx.fill();
  }

  // Polished hardwood stage floor
  const floorGrad = ctx.createLinearGradient(0, floorY, 0, h);
  floorGrad.addColorStop(0, isLight ? "#5e3b25" : "#2f1e14");
  floorGrad.addColorStop(0.3, isLight ? "#442a1b" : "#1d120c");
  floorGrad.addColorStop(1, isLight ? "#24160e" : "#0b0705");
  ctx.fillStyle = floorGrad;
  ctx.fillRect(0, floorY, w, h - floorY);

  // Subtle floor sheen & plank lines
  ctx.save();
  ctx.strokeStyle = "rgba(255, 224, 168, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, floorY);
  ctx.lineTo(w, floorY);
  ctx.stroke();
  for (let i = 1; i < 8; i++) {
    const py = floorY + ((h - floorY) * i * i) / 64;
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(w, py);
    ctx.stroke();
  }
  ctx.restore();

  // Deep pleated velvet curtains left & right
  const curtainW = angle === "hands" ? w * 0.08 : w * 0.145;
  for (const side of [-1, 1] as const) {
    const xStart = side === -1 ? 0 : w - curtainW;
    const folds = 4;
    for (let f = 0; f < folds; f++) {
      const fx = xStart + (f / folds) * curtainW;
      const fw = curtainW / folds + 2;
      const cg = ctx.createLinearGradient(fx, 0, fx + fw, 0);
      if (isLight) {
        cg.addColorStop(0, "#43131c");
        cg.addColorStop(0.5, "#7b2030");
        cg.addColorStop(1, "#3a0e16");
      } else {
        cg.addColorStop(0, "#240a10");
        cg.addColorStop(0.5, "#4a1521");
        cg.addColorStop(1, "#1c070c");
      }
      ctx.fillStyle = cg;
      ctx.beginPath();
      ctx.moveTo(fx, 0);
      ctx.lineTo(fx + fw, 0);
      ctx.quadraticCurveTo(
        fx + fw + side * 8,
        floorY * 0.55,
        fx + fw + side * (f === folds - 1 ? 10 : 4),
        h,
      );
      ctx.lineTo(fx + side * 2, h);
      ctx.closePath();
      ctx.fill();
    }
    // Gold tieback tassel chord
    if (angle !== "hands") {
      ctx.strokeStyle = "#d3ad5b";
      ctx.lineWidth = 3;
      const ty = floorY * 0.62;
      ctx.beginPath();
      ctx.moveTo(side === -1 ? 0 : w, ty - 14);
      ctx.quadraticCurveTo(
        side === -1 ? curtainW * 0.92 : w - curtainW * 0.92,
        ty + 18,
        side === -1 ? curtainW : w - curtainW,
        ty,
      );
      ctx.stroke();
    }
  }

  // Soft dust motes floating in spotlights
  drawDustMotes(ctx, w, h, timeSec, "#ffe3a8", 22, reducedMotion);
}

function drawLivingRoom(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  angle: CameraAngle,
  theme: ThemeMode,
  timeSec: number,
  energy: number,
  reducedMotion: boolean,
): void {
  const isLight = theme === "light";
  const floorY = angle === "hands" ? h * 0.25 : h * 0.74;

  if (angle === "overhead") {
    // Warm herringbone oak floor & cozy woven rug under the grand piano
    ctx.fillStyle = isLight ? "#c6a47e" : "#493728";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = isLight ? "rgba(110,76,48,0.16)" : "rgba(0,0,0,0.22)";
    ctx.lineWidth = 1;
    for (let y = 0; y < h; y += 24) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    // Woven cream/terracotta rug
    drawRoundedRect(ctx, w * 0.08, h * 0.14, w * 0.84, h * 0.78, 8);
    ctx.fillStyle = isLight ? "#e6d9c6" : "#3a312c";
    ctx.fill();
    ctx.strokeStyle = isLight ? "#b98a64" : "#6c5244";
    ctx.lineWidth = 3;
    ctx.stroke();
    return;
  }

  // Soft plaster wall
  const wallGrad = ctx.createLinearGradient(0, 0, 0, floorY);
  if (isLight) {
    wallGrad.addColorStop(0, "#ede5d7");
    wallGrad.addColorStop(1, "#dfd3be");
  } else {
    wallGrad.addColorStop(0, "#242126");
    wallGrad.addColorStop(1, "#181519");
  }
  ctx.fillStyle = wallGrad;
  ctx.fillRect(0, 0, w, h);

  // Mid-century wainscoting
  const wainscotY = floorY - (floorY * 0.26);
  ctx.fillStyle = isLight ? "#d2c3aa" : "#221e21";
  ctx.fillRect(0, wainscotY, w, floorY - wainscotY);
  ctx.fillStyle = isLight ? "#c0ae90" : "#312a2c";
  ctx.fillRect(0, wainscotY - 3, w, 5);
  ctx.strokeStyle = isLight ? "rgba(120,98,70,0.22)" : "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (let x = 24; x < w; x += 68) {
    ctx.strokeRect(x, wainscotY + 10, 48, Math.max(8, floorY - wainscotY - 18));
  }

  // Tall sunlit / moonlit window (left-center)
  if (angle !== "hands") {
    const winW = w * 0.24;
    const winH = floorY * 0.62;
    const winX = angle === "side" ? w * 0.64 : w * 0.08;
    const winY = floorY * 0.1;

    const sky = ctx.createLinearGradient(0, winY, 0, winY + winH);
    if (isLight) {
      sky.addColorStop(0, "#a8cbe0");
      sky.addColorStop(0.65, "#dcebf2");
      sky.addColorStop(1, "#f7e6c9");
    } else {
      sky.addColorStop(0, "#141d30");
      sky.addColorStop(1, "#2a334d");
    }
    ctx.fillStyle = sky;
    ctx.fillRect(winX, winY, winW, winH);

    // Subtle soft clouds / moon inside window
    if (isLight) {
      ctx.fillStyle = "rgba(255,252,244,0.68)";
      ctx.beginPath();
      ctx.arc(winX + winW * 0.34, winY + winH * 0.38, winW * 0.14, 0, Math.PI * 2);
      ctx.arc(winX + winW * 0.5, winY + winH * 0.34, winW * 0.17, 0, Math.PI * 2);
      ctx.arc(winX + winW * 0.66, winY + winH * 0.4, winW * 0.12, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = "#f4ebd0";
      ctx.beginPath();
      ctx.arc(winX + winW * 0.72, winY + winH * 0.26, 13, 0, Math.PI * 2);
      ctx.fill();
    }

    // Window mullions + sill
    ctx.strokeStyle = isLight ? "#f4efe4" : "#3a3638";
    ctx.lineWidth = 6;
    ctx.strokeRect(winX, winY, winW, winH);
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(winX + winW * 0.5, winY);
    ctx.lineTo(winX + winW * 0.5, winY + winH);
    ctx.moveTo(winX, winY + winH * 0.5);
    ctx.lineTo(winX + winW, winY + winH * 0.5);
    ctx.stroke();

    // Soft linen curtains
    ctx.fillStyle = isLight ? "rgba(202, 181, 152, 0.85)" : "rgba(62, 54, 58, 0.9)";
    ctx.fillRect(winX - 14, winY - 8, 22, winH + 28);
    ctx.fillRect(winX + winW - 8, winY - 8, 22, winH + 28);

    // Warm angled light beam from window
    const beam = ctx.createLinearGradient(winX, winY, winX + winW * 1.4, floorY + 60);
    beam.addColorStop(0, isLight ? "rgba(255, 240, 200, 0.24)" : "rgba(165, 195, 240, 0.1)");
    beam.addColorStop(1, "rgba(255, 240, 200, 0)");
    ctx.fillStyle = beam;
    ctx.beginPath();
    ctx.moveTo(winX, winY);
    ctx.lineTo(winX + winW, winY);
    ctx.lineTo(winX + winW * 1.9, floorY + 40);
    ctx.lineTo(winX + winW * 0.25, floorY + 40);
    ctx.closePath();
    ctx.fill();

    // Curated bookshelf + vinyl records (right side)
    const shelfX = angle === "side" ? w * 0.08 : w * 0.74;
    const shelfW = w * 0.17;
    const shelfY = floorY * 0.18;
    const shelfH = floorY - shelfY;
    ctx.fillStyle = isLight ? "#8d6a49" : "#30231b";
    ctx.fillRect(shelfX, shelfY, shelfW, shelfH);
    const colors = isLight
      ? ["#b86c52", "#5d7a6e", "#d4b06a", "#526273", "#c9b89c", "#8f5446"]
      : ["#7b4739", "#3d544c", "#987a43", "#3a4859", "#6d6054", "#5c332c"];
    for (let row = 0; row < 4; row++) {
      const ry = shelfY + 12 + row * (shelfH * 0.24);
      ctx.fillStyle = isLight ? "#6e5036" : "#1f1611";
      ctx.fillRect(shelfX + 7, ry, shelfW - 14, shelfH * 0.2);
      // Colorful book spines
      let bx = shelfX + 11;
      for (let b = 0; b < 7 && bx < shelfX + shelfW - 18; b++) {
        const bw = 6 + ((b * 7 + row * 3) % 7);
        const bh = (shelfH * 0.14) + ((b + row) % 3) * 6;
        ctx.fillStyle = colors[(b + row * 2) % colors.length];
        ctx.fillRect(bx, ry + shelfH * 0.2 - bh, bw, bh);
        bx += bw + 3;
      }
    }

    // Cozy standing floor lamp with warm glowing halo
    const lampX = angle === "side" ? w * 0.29 : w * 0.67;
    const lampTop = floorY * 0.26;
    const haloR = w * (0.14 + energy * 0.03);
    const glow = ctx.createRadialGradient(lampX, lampTop + 14, 4, lampX, lampTop + 14, haloR);
    glow.addColorStop(0, isLight ? "rgba(255, 224, 148, 0.45)" : "rgba(255, 200, 110, 0.48)");
    glow.addColorStop(1, "rgba(255, 200, 110, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(lampX, lampTop + 14, haloR, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = isLight ? "#5a4636" : "#222024";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(lampX, lampTop + 26);
    ctx.lineTo(lampX, floorY);
    ctx.stroke();
    ctx.fillStyle = isLight ? "#f4e6c7" : "#f0cf88";
    ctx.beginPath();
    ctx.moveTo(lampX - 16, lampTop);
    ctx.lineTo(lampX + 16, lampTop);
    ctx.lineTo(lampX + 24, lampTop + 28);
    ctx.lineTo(lampX - 24, lampTop + 28);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = isLight ? "#c6a471" : "#c09142";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Potted monstera plant near window
    const potX = angle === "side" ? w * 0.91 : w * 0.055;
    const potY = floorY - 34;
    ctx.fillStyle = isLight ? "#b76e52" : "#6c3f30";
    ctx.beginPath();
    ctx.moveTo(potX - 18, potY);
    ctx.lineTo(potX + 18, potY);
    ctx.lineTo(potX + 13, floorY);
    ctx.lineTo(potX - 13, floorY);
    ctx.closePath();
    ctx.fill();
    const leafSway = reducedMotion ? 0 : Math.sin(timeSec * 0.9) * 0.06;
    ctx.fillStyle = isLight ? "#4d7453" : "#2e4b34";
    for (const [ang, len] of [
      [-0.75 + leafSway, 46],
      [-0.25 + leafSway, 56],
      [0.3 + leafSway, 50],
      [0.8 + leafSway, 42],
    ]) {
      ctx.save();
      ctx.translate(potX, potY);
      ctx.rotate(ang);
      ctx.beginPath();
      ctx.ellipse(0, -len * 0.6, 11, len * 0.45, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // Hardwood floor + cozy woven rug
  const fGrad = ctx.createLinearGradient(0, floorY, 0, h);
  fGrad.addColorStop(0, isLight ? "#b38b62" : "#3a2a1e");
  fGrad.addColorStop(1, isLight ? "#856241" : "#1f1610");
  ctx.fillStyle = fGrad;
  ctx.fillRect(0, floorY, w, h - floorY);

  ctx.fillStyle = isLight ? "#e0d2ba" : "#342a28";
  ctx.beginPath();
  ctx.ellipse(w * 0.5, floorY + (h - floorY) * 0.62, w * 0.44, (h - floorY) * 0.42, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = isLight ? "#b98a64" : "#6c5244";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawRooftop(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  angle: CameraAngle,
  theme: ThemeMode,
  timeSec: number,
  energy: number,
  reducedMotion: boolean,
): void {
  const isLight = theme === "light";
  const horizonY = angle === "hands" ? h * 0.34 : h * 0.72;

  if (angle === "overhead") {
    const stone = ctx.createRadialGradient(w * 0.5, h * 0.5, w * 0.1, w * 0.5, h * 0.5, w * 0.72);
    stone.addColorStop(0, isLight ? "#555a66" : "#252935");
    stone.addColorStop(1, isLight ? "#2a2e38" : "#10131a");
    ctx.fillStyle = stone;
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,230,175,0.08)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    return;
  }

  // Twilight / starlit sky
  const sky = ctx.createLinearGradient(0, 0, 0, horizonY);
  if (isLight) {
    sky.addColorStop(0, "#243b61");
    sky.addColorStop(0.55, "#5c688a");
    sky.addColorStop(1, "#e2a27d");
  } else {
    sky.addColorStop(0, "#090f1d");
    sky.addColorStop(0.6, "#162138");
    sky.addColorStop(1, "#2f2c44");
  }
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  // Twinkling stars & crescent moon
  const t = reducedMotion ? 0 : timeSec;
  ctx.save();
  for (let i = 0; i < 48; i++) {
    const sx = ((i * 193.7 + 41) % 1000) / 1000 * w;
    const sy = ((i * 119.3 + 17) % 1000) / 1000 * horizonY * 0.7;
    const tw = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 2.1 + i * 1.7));
    ctx.globalAlpha = tw * 0.9;
    ctx.fillStyle = "#fff8e8";
    ctx.beginPath();
    ctx.arc(sx, sy, (i % 4 === 0 ? 1.7 : 1.0), 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  if (angle !== "hands") {
    const mx = w * 0.82;
    const my = h * 0.16;
    const moonGlow = ctx.createRadialGradient(mx, my, 4, mx, my, 68);
    moonGlow.addColorStop(0, "rgba(255, 244, 208, 0.36)");
    moonGlow.addColorStop(1, "rgba(255, 244, 208, 0)");
    ctx.fillStyle = moonGlow;
    ctx.beginPath();
    ctx.arc(mx, my, 68, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fbf0d0";
    ctx.beginPath();
    ctx.arc(mx, my, 19, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = isLight ? "#2c4166" : "#0e1526";
    ctx.beginPath();
    ctx.arc(mx + 8, my - 5, 16, 0, Math.PI * 2);
    ctx.fill();

    // Distant city skyline silhouettes with twinkling warm windows
    const buildings: ReadonlyArray<[number, number, number]> = [
      [0.0, 0.08, 0.24],
      [0.07, 0.06, 0.32],
      [0.12, 0.09, 0.2],
      [0.2, 0.07, 0.38],
      [0.27, 0.1, 0.28],
      [0.37, 0.07, 0.22],
      [0.44, 0.09, 0.34],
      [0.53, 0.07, 0.25],
      [0.6, 0.11, 0.4],
      [0.71, 0.08, 0.29],
      [0.79, 0.09, 0.23],
      [0.88, 0.07, 0.33],
      [0.94, 0.08, 0.26],
    ];
    for (let bi = 0; bi < buildings.length; bi++) {
      const [bxF, bwF, bhF] = buildings[bi];
      const bx = bxF * w;
      const bw = bwF * w;
      const bh = bhF * horizonY;
      ctx.fillStyle = isLight ? "#2a3046" : "#111624";
      ctx.fillRect(bx, horizonY - bh, bw + 1, bh + 10);
      // Warm apartment windows
      for (let wy = horizonY - bh + 10; wy < horizonY - 12; wy += 12) {
        for (let wx = bx + 6; wx < bx + bw - 8; wx += 11) {
          const lit = ((bi * 17 + Math.round(wx) + Math.round(wy)) % 7) < 2;
          if (!lit) continue;
          ctx.fillStyle = "rgba(255, 222, 148, 0.65)";
          ctx.fillRect(wx, wy, 4, 6);
        }
      }
    }

    // Festoon string lights overhead
    const strY = h * 0.09;
    ctx.strokeStyle = "rgba(35,32,38,0.65)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(0, strY - 10);
    ctx.quadraticCurveTo(w * 0.5, strY + 46, w, strY - 6);
    ctx.stroke();
    for (let i = 1; i <= 11; i++) {
      const u = i / 12;
      const lx = u * w;
      const ly = (1 - u) * (1 - u) * (strY - 10) + 2 * (1 - u) * u * (strY + 46) + u * u * (strY - 6);
      const bulbR = 14 + energy * 5;
      const bg = ctx.createRadialGradient(lx, ly + 4, 1, lx, ly + 4, bulbR);
      bg.addColorStop(0, "rgba(255, 228, 152, 0.85)");
      bg.addColorStop(1, "rgba(255, 210, 120, 0)");
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.arc(lx, ly + 4, bulbR, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fff1c2";
      ctx.beginPath();
      ctx.arc(lx, ly + 4, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Rooftop parapet wall + terrace tiles
  ctx.fillStyle = isLight ? "#3a3e4d" : "#1b1f2c";
  ctx.fillRect(0, horizonY - 22, w, 24);
  ctx.fillStyle = isLight ? "#505568" : "#2b3042";
  ctx.fillRect(0, horizonY - 26, w, 6);

  const deck = ctx.createLinearGradient(0, horizonY, 0, h);
  deck.addColorStop(0, isLight ? "#444854" : "#1f222d");
  deck.addColorStop(1, isLight ? "#242730" : "#0e1017");
  ctx.fillStyle = deck;
  ctx.fillRect(0, horizonY, w, h - horizonY);
}

function drawStudio(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  angle: CameraAngle,
  theme: ThemeMode,
  _timeSec: number,
  _energy: number,
  _reducedMotion: boolean,
): void {
  const isLight = theme === "light";
  const floorY = angle === "hands" ? h * 0.25 : h * 0.75;

  if (angle === "overhead") {
    ctx.fillStyle = isLight ? "#e5e0d6" : "#161615";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = isLight ? "rgba(11,11,11,0.06)" : "rgba(255,255,255,0.05)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 64) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    return;
  }

  // Minimalist gallery plaster wall matching site monochrome aesthetic
  const wall = ctx.createLinearGradient(0, 0, 0, floorY);
  if (isLight) {
    wall.addColorStop(0, "#f4f1ea");
    wall.addColorStop(1, "#e7e2d7");
  } else {
    wall.addColorStop(0, "#151514");
    wall.addColorStop(1, "#0d0d0c");
  }
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, w, h);

  if (angle !== "hands") {
    // Oak architectural slat acoustic panel
    const slatX = angle === "side" ? w * 0.06 : w * 0.68;
    const slatW = w * 0.24;
    ctx.fillStyle = isLight ? "#cbb494" : "#2d251e";
    for (let x = slatX; x < slatX + slatW; x += 12) {
      ctx.fillRect(x, 0, 6, floorY);
    }

    // Tall minimalist steel-mullion studio window (left)
    const winX = angle === "side" ? w * 0.7 : w * 0.06;
    const winW = w * 0.22;
    const winH = floorY * 0.82;
    ctx.fillStyle = isLight ? "#dde4e8" : "#1b2029";
    ctx.fillRect(winX, 0, winW, winH);
    ctx.strokeStyle = isLight ? "#2c2b28" : "#3a3936";
    ctx.lineWidth = 3;
    ctx.strokeRect(winX, 0, winW, winH);
    for (let r = 1; r <= 3; r++) {
      ctx.beginPath();
      ctx.moveTo(winX, (winH * r) / 4);
      ctx.lineTo(winX + winW, (winH * r) / 4);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(winX + winW * 0.5, 0);
    ctx.lineTo(winX + winW * 0.5, winH);
    ctx.stroke();

    // Soft angled architectural sunbeam
    const beam = ctx.createLinearGradient(winX, 0, winX + winW * 1.6, floorY);
    beam.addColorStop(0, isLight ? "rgba(255,252,242,0.45)" : "rgba(200,210,235,0.08)");
    beam.addColorStop(1, "rgba(255,252,242,0)");
    ctx.fillStyle = beam;
    ctx.beginPath();
    ctx.moveTo(winX, 0);
    ctx.lineTo(winX + winW, 0);
    ctx.lineTo(winX + winW * 2.1, floorY + 20);
    ctx.lineTo(winX + winW * 0.3, floorY + 20);
    ctx.closePath();
    ctx.fill();

    // Minimalist monochrome framed art print
    const artX = w * 0.38;
    const artY = floorY * 0.14;
    const artW = w * 0.14;
    const artH = floorY * 0.34;
    ctx.fillStyle = isLight ? "#faf8f4" : "#1c1c1a";
    ctx.fillRect(artX, artY, artW, artH);
    ctx.strokeStyle = isLight ? "#181817" : "#44423e";
    ctx.lineWidth = 3;
    ctx.strokeRect(artX, artY, artW, artH);
    ctx.strokeStyle = isLight ? "#1a1a18" : "#d8d4ca";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(artX + artW * 0.5, artY + artH * 0.5, Math.min(artW, artH) * 0.28, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Concrete / oak studio floor
  const fl = ctx.createLinearGradient(0, floorY, 0, h);
  fl.addColorStop(0, isLight ? "#d6d0c4" : "#1d1d1b");
  fl.addColorStop(1, isLight ? "#bdb5a6" : "#10100f");
  ctx.fillStyle = fl;
  ctx.fillRect(0, floorY, w, h - floorY);
}

function drawCafe(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  angle: CameraAngle,
  theme: ThemeMode,
  timeSec: number,
  energy: number,
  reducedMotion: boolean,
): void {
  const isLight = theme === "light";
  const floorY = angle === "hands" ? h * 0.25 : h * 0.74;

  if (angle === "overhead") {
    ctx.fillStyle = isLight ? "#6e4e38" : "#281b14";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(0,0,0,0.22)";
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 28) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    return;
  }

  // Warm jazz café interior wall
  const bg = ctx.createLinearGradient(0, 0, 0, floorY);
  if (isLight) {
    bg.addColorStop(0, "#4a3326");
    bg.addColorStop(1, "#35241b");
  } else {
    bg.addColorStop(0, "#241913");
    bg.addColorStop(1, "#140e0b");
  }
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  if (angle !== "hands") {
    // Large rainy café window with amber streetlamp bokeh outside
    const winX = w * 0.08;
    const winW = w * 0.52;
    const winY = floorY * 0.09;
    const winH = floorY * 0.62;

    const ext = ctx.createLinearGradient(0, winY, 0, winY + winH);
    ext.addColorStop(0, isLight ? "#1f2a3a" : "#0e1522");
    ext.addColorStop(1, isLight ? "#36333d" : "#1c1c28");
    ctx.fillStyle = ext;
    ctx.fillRect(winX, winY, winW, winH);

    // Bokeh circles outside window
    ctx.save();
    ctx.beginPath();
    ctx.rect(winX, winY, winW, winH);
    ctx.clip();
    const bokeh = [
      [0.14, 0.55, 22, "rgba(255,196,108,0.42)"],
      [0.24, 0.6, 15, "rgba(255,168,92,0.34)"],
      [0.48, 0.5, 26, "rgba(255,214,138,0.38)"],
      [0.72, 0.58, 18, "rgba(180,210,255,0.28)"],
      [0.86, 0.52, 24, "rgba(255,192,110,0.4)"],
    ] as const;
    for (const [fx, fy, r, col] of bokeh) {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(winX + fx * winW, winY + fy * winH, r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Animated falling rain streaks on window glass
    const t = reducedMotion ? 0 : timeSec;
    ctx.strokeStyle = "rgba(218, 232, 255, 0.28)";
    ctx.lineWidth = 1.2;
    for (let i = 0; i < 36; i++) {
      const rx = winX + (((i * 73.1) % 100) / 100) * winW;
      const ry = winY + ((((t * 140 + i * 57) % (winH + 30)) + winH + 30) % (winH + 30)) - 15;
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx - 4, ry + 16);
      ctx.stroke();
    }
    ctx.restore();

    // Window timber frames
    ctx.strokeStyle = "#2b1c14";
    ctx.lineWidth = 6;
    ctx.strokeRect(winX, winY, winW, winH);
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(winX + winW * 0.5, winY);
    ctx.lineTo(winX + winW * 0.5, winY + winH);
    ctx.stroke();

    // Warm Edison pendant lamps
    for (const px of [w * 0.25, w * 0.72, w * 0.86]) {
      const py = floorY * 0.22;
      ctx.strokeStyle = "rgba(25,18,14,0.9)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, py);
      ctx.stroke();
      const glowR = 54 + energy * 12;
      const gg = ctx.createRadialGradient(px, py + 8, 2, px, py + 8, glowR);
      gg.addColorStop(0, "rgba(255, 206, 120, 0.65)");
      gg.addColorStop(0.45, "rgba(255, 174, 88, 0.18)");
      gg.addColorStop(1, "rgba(255, 174, 88, 0)");
      ctx.fillStyle = gg;
      ctx.beginPath();
      ctx.arc(px, py + 8, glowR, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffe5a8";
      ctx.beginPath();
      ctx.arc(px, py + 7, 5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Little bistro side table + steaming espresso mug (right side)
    const tx = w * 0.88;
    const ty = floorY - 48;
    ctx.fillStyle = "#2b1c14";
    ctx.fillRect(tx - 24, ty, 48, 6);
    ctx.fillRect(tx - 3, ty + 6, 6, 42);
    ctx.fillStyle = "#f2ece0";
    drawRoundedRect(ctx, tx - 8, ty - 14, 15, 14, 3);
    ctx.fill();
    // Delicate rising steam curls
    ctx.strokeStyle = "rgba(255,244,225,0.4)";
    ctx.lineWidth = 1.4;
    const st = reducedMotion ? 0 : timeSec * 1.4;
    for (const dx of [-3, 3]) {
      ctx.beginPath();
      ctx.moveTo(tx + dx, ty - 18);
      ctx.quadraticCurveTo(
        tx + dx + Math.sin(st + dx) * 5,
        ty - 28,
        tx + dx - Math.cos(st + dx) * 3,
        ty - 38,
      );
      ctx.stroke();
    }
  }

  // Timber floorboards
  const fl = ctx.createLinearGradient(0, floorY, 0, h);
  fl.addColorStop(0, isLight ? "#4d3423" : "#251811");
  fl.addColorStop(1, isLight ? "#2a1b12" : "#120c08");
  ctx.fillStyle = fl;
  ctx.fillRect(0, floorY, w, h - floorY);
}

export function drawSceneBackdrop(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  backdrop: BackdropId,
  angle: CameraAngle,
  theme: ThemeMode,
  timeSec: number,
  energy: number,
  reducedMotion: boolean,
): void {
  switch (backdrop) {
    case "living_room":
      drawLivingRoom(ctx, w, h, angle, theme, timeSec, energy, reducedMotion);
      break;
    case "rooftop":
      drawRooftop(ctx, w, h, angle, theme, timeSec, energy, reducedMotion);
      break;
    case "studio":
      drawStudio(ctx, w, h, angle, theme, timeSec, energy, reducedMotion);
      break;
    case "cafe":
      drawCafe(ctx, w, h, angle, theme, timeSec, energy, reducedMotion);
      break;
    case "concert":
    default:
      drawConcertHall(ctx, w, h, angle, theme, timeSec, energy, reducedMotion);
      break;
  }
}
