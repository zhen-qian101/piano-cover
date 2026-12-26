/**
 * Five rich procedural 3D Three.js environments for the suited Raccoon Concert
 * Grand Piano recital stage.
 *
 * Camera clearance invariant:
 * - Stage camera:    ( 30.5, 16.2,  1.8) -> looks at (-1.0, 2.5, 6.0) (sees -X wall & +Z/-Z corners)
 * - Side camera:     (-34.5, 13.8, 10.5) -> looks at (-1.5, 1.2, 4.5) (sees +X wall & -Z corner)
 * - Hands camera:    (hx*0.48, 16.2, 11.4) -> looks at (hx*0.68, 0.35, 0.25)
 * - Overhead camera: (0, 41.5, 3.0) -> looks at (0, 0.0, 2.2)
 *
 * Therefore every perimeter wall/railing sits safely out at X = ±52, Z = -52
 * (floor at Y = -21.2) so no wall, pillar, or lamp ever blocks a camera preset.
 */

import * as THREE from "three";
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

const FLOOR_Y = -21.2;

export interface LightingConfig {
  bg: number;
  fogColor: number;
  fogNear: number;
  fogFar: number;
  ambient: number;
  hemiSky: number;
  hemiGround: number;
  hemiIntensity: number;
  keyColor: number;
  keyIntensity: number;
  rimColor: number;
  rimIntensity: number;
  fillColor: number;
  fillIntensity: number;
  pianoCase: number;
  pianoCaseRough: number;
  benchLeather: number;
  whiteKey: number;
  blackKey: number;
  rhWhite: number;
  rhBlack: number;
  lhWhite: number;
  lhBlack: number;
  userKey: number;
  rhRing: number;
  lhRing: number;
  ringOpacity: number;
  exposure: number;
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeWoodFloorTexture(
  baseHex: string,
  plankHexA: string,
  plankHexB: string,
  seamHex: string,
  seed: number,
  herringbone = false,
): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeRng(seed);

  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  const rows = herringbone ? 16 : 10;
  const rowH = size / rows;
  for (let r = 0; r < rows; r++) {
    const y = r * rowH;
    const cols = 3;
    const offset = (r % 2) * (size / (cols * 2));
    for (let k = -1; k <= cols; k++) {
      const x = k * (size / cols) + offset;
      const w = size / cols;
      ctx.fillStyle = rng() > 0.5 ? plankHexA : plankHexB;
      ctx.globalAlpha = 0.42 + rng() * 0.45;
      ctx.fillRect(x, y, w - 1.5, rowH - 1.5);

      // Subtle wood grain fibers
      ctx.strokeStyle = seamHex;
      ctx.globalAlpha = 0.14;
      ctx.lineWidth = 1;
      for (let g = 0; g < 6; g++) {
        const gy = y + rng() * rowH;
        ctx.beginPath();
        ctx.moveTo(x, gy);
        ctx.bezierCurveTo(
          x + w * 0.35,
          gy + (rng() - 0.5) * 4,
          x + w * 0.65,
          gy + (rng() - 0.5) * 4,
          x + w,
          gy,
        );
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 0.55;
    ctx.fillStyle = seamHex;
    ctx.fillRect(0, y, size, 1.4);
  }
  ctx.globalAlpha = 1;

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(7, 7);
  return tex;
}

function makeRugTexture(
  bgHex: string,
  stripeHex: string,
  accentHex: string,
): THREE.CanvasTexture {
  const w = 512;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, w, h);

  // Subtle woven linen warp/weft grain
  const rng = makeRng(441);
  ctx.fillStyle = stripeHex;
  for (let i = 0; i < 4000; i++) {
    ctx.globalAlpha = 0.04 + rng() * 0.04;
    ctx.fillRect(rng() * w, rng() * h, 4, 1.5);
  }
  ctx.globalAlpha = 1;

  // Minimalist geometric double border
  ctx.strokeStyle = stripeHex;
  ctx.lineWidth = 10;
  ctx.strokeRect(26, 26, w - 52, h - 52);
  ctx.lineWidth = 4;
  ctx.strokeRect(48, 48, w - 96, h - 96);

  // Elegant diamond lattice motif
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 3;
  ctx.globalAlpha = 0.55;
  const step = 92;
  for (let gx = 80; gx <= w - 80; gx += step) {
    for (let gy = 80; gy <= h - 80; gy += step) {
      ctx.beginPath();
      ctx.moveTo(gx, gy - 32);
      ctx.lineTo(gx + 32, gy);
      ctx.lineTo(gx, gy + 32);
      ctx.lineTo(gx - 32, gy);
      ctx.closePath();
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeVelvetDrapeTexture(baseHex: string, deepHex: string, sheenHex: string): THREE.CanvasTexture {
  const w = 512;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;

  const pleats = 8;
  const pw = w / pleats;
  for (let i = 0; i < pleats; i++) {
    const x0 = i * pw;
    const g = ctx.createLinearGradient(x0, 0, x0 + pw, 0);
    g.addColorStop(0.0, deepHex);
    g.addColorStop(0.28, baseHex);
    g.addColorStop(0.55, sheenHex);
    g.addColorStop(0.82, baseHex);
    g.addColorStop(1.0, deepHex);
    ctx.fillStyle = g;
    ctx.fillRect(x0, 0, pw + 1, h);
  }

  // Subtle vertical height shadow gradient
  const v = ctx.createLinearGradient(0, 0, 0, h);
  v.addColorStop(0, "rgba(0,0,0,0.45)");
  v.addColorStop(0.18, "rgba(0,0,0,0)");
  v.addColorStop(0.75, "rgba(0,0,0,0.08)");
  v.addColorStop(1, "rgba(0,0,0,0.52)");
  ctx.fillStyle = v;
  ctx.fillRect(0, 0, w, h);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.repeat.set(3, 1);
  return tex;
}

function makeSlateTileTexture(): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeRng(909);

  ctx.fillStyle = "#2b2f38";
  ctx.fillRect(0, 0, size, size);

  const n = 4;
  const s = size / n;
  for (let r = 0; r < n; r++) {
    for (let col = 0; col < n; col++) {
      const shade = 38 + Math.floor(rng() * 14);
      ctx.fillStyle = `rgb(${shade}, ${shade + 3}, ${shade + 9})`;
      ctx.fillRect(col * s + 2, r * s + 2, s - 4, s - 4);
      for (let k = 0; k < 24; k++) {
        ctx.fillStyle = rng() > 0.5 ? "rgba(255,255,255,0.035)" : "rgba(0,0,0,0.08)";
        ctx.fillRect(col * s + rng() * s, r * s + rng() * s, 10 + rng() * 18, 2 + rng() * 4);
      }
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 8);
  return tex;
}

function makeBrickTexture(): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeRng(1204);

  ctx.fillStyle = "#3f322a"; // warm mortar
  ctx.fillRect(0, 0, size, size);

  const rows = 14;
  const cols = 6;
  const rh = size / rows;
  const cw = size / cols;
  for (let r = 0; r < rows; r++) {
    const off = (r % 2) * (cw * 0.5);
    for (let col = -1; col <= cols; col++) {
      const x = col * cw + off;
      const y = r * rh;
      const red = 108 + Math.floor(rng() * 34);
      const grn = 60 + Math.floor(rng() * 20);
      const blu = 46 + Math.floor(rng() * 14);
      ctx.fillStyle = `rgb(${red},${grn},${blu})`;
      ctx.fillRect(x + 2, y + 2, cw - 4, rh - 4);
      ctx.fillStyle = "rgba(0,0,0,0.14)";
      ctx.fillRect(x + 2, y + rh - 5, cw - 4, 3);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 2.5);
  return tex;
}

function makeCityWindowsTexture(seed: number, litDensity: number): THREE.CanvasTexture {
  const w = 256;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const rng = makeRng(seed);

  ctx.fillStyle = "#101622";
  ctx.fillRect(0, 0, w, h);

  const cols = 8;
  const rows = 20;
  const cw = w / cols;
  const rh = h / rows;
  for (let r = 1; r < rows - 1; r++) {
    for (let col = 1; col < cols - 1; col++) {
      if (rng() < litDensity) {
        const warm = rng();
        ctx.fillStyle = warm > 0.35 ? "#ffd791" : warm > 0.12 ? "#ffbe6b" : "#b9d7f5";
        ctx.globalAlpha = 0.55 + rng() * 0.4;
        ctx.fillRect(col * cw + 5, r * rh + 6, cw - 10, rh - 12);
      } else {
        ctx.fillStyle = "#1c2536";
        ctx.globalAlpha = 0.65;
        ctx.fillRect(col * cw + 5, r * rh + 6, cw - 10, rh - 12);
      }
    }
  }
  ctx.globalAlpha = 1;
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeChalkboardMenuTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 384;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#1d2220";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(244,238,220,0.45)";
  ctx.lineWidth = 4;
  ctx.strokeRect(18, 18, w - 36, h - 36);

  ctx.fillStyle = "#f2ebd9";
  ctx.font = "600 38px Georgia, serif";
  ctx.textAlign = "center";
  ctx.fillText("CAFÉ NOCTURNE", w * 0.5, 76);

  ctx.strokeStyle = "rgba(232,193,108,0.6)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(96, 94);
  ctx.lineTo(w - 96, 94);
  ctx.stroke();

  const items = [
    ["Espresso", "$4"],
    ["Cortado", "$5"],
    ["Cappuccino", "$5.5"],
    ["Cinnamon Latte", "$6"],
    ["Matcha Tonic", "$6.5"],
    ["Midnight Cake", "$7"],
  ];
  ctx.font = "400 24px Georgia, serif";
  items.forEach(([name, price], i) => {
    const y = 148 + i * 38;
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(242,235,217,0.88)";
    ctx.fillText(name, 56, y);
    ctx.textAlign = "right";
    ctx.fillStyle = "#e8c16c";
    ctx.fillText(price, w - 56, y);
  });

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeOnAirTexture(): THREE.CanvasTexture {
  const w = 512;
  const h = 160;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#261210";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#f48844";
  ctx.lineWidth = 10;
  ctx.strokeRect(14, 14, w - 28, h - 28);

  ctx.fillStyle = "#ffbc6b";
  ctx.font = "700 84px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("ON AIR", w * 0.5, h * 0.53);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeArtPrintTexture(): THREE.CanvasTexture {
  const w = 384;
  const h = 512;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#f2ede2";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#d5cdbd";
  ctx.lineWidth = 6;
  ctx.strokeRect(20, 20, w - 40, h - 40);

  // Minimalist mid-century geometric piano notes print
  ctx.fillStyle = "#22211f";
  ctx.beginPath();
  ctx.arc(w * 0.5, h * 0.42, 92, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#c99642";
  ctx.beginPath();
  ctx.arc(w * 0.62, h * 0.54, 62, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#f2ede2";
  ctx.fillRect(w * 0.24, h * 0.41, w * 0.52, 8);
  ctx.fillStyle = "#22211f";
  ctx.fillRect(w * 0.24, h * 0.72, w * 0.52, 5);
  ctx.fillRect(w * 0.34, h * 0.76, w * 0.32, 3);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeSoftGlowDotTexture(coreHex: string, edgeRgba: string): THREE.CanvasTexture {
  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, coreHex);
  g.addColorStop(0.35, coreHex);
  g.addColorStop(1, edgeRgba);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeCrescentMoonTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  ctx.clearRect(0, 0, size, size);

  const glow = ctx.createRadialGradient(128, 128, 40, 128, 128, 124);
  glow.addColorStop(0, "rgba(255, 244, 210, 0.55)");
  glow.addColorStop(0.55, "rgba(255, 236, 190, 0.16)");
  glow.addColorStop(1, "rgba(255, 236, 190, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, size, size);

  // Draw bright full disc then punch out offset circle for crisp crescent
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const octx = off.getContext("2d")!;
  octx.fillStyle = "#fff4d4";
  octx.beginPath();
  octx.arc(128, 128, 66, 0, Math.PI * 2);
  octx.fill();
  octx.globalCompositeOperation = "destination-out";
  octx.beginPath();
  octx.arc(154, 114, 58, 0, Math.PI * 2);
  octx.fill();
  ctx.drawImage(off, 0, 0);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

interface EnvBundle {
  id: BackdropId;
  group: THREE.Group;
  update: (timeSec: number, energy: number, reducedMotion: boolean, theme: ThemeMode) => void;
  applyTheme: (theme: ThemeMode) => void;
}

function buildFloorMesh(
  mat: THREE.Material,
  size = 180,
): THREE.Mesh {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size), mat);
  m.rotation.x = -Math.PI / 2;
  m.position.y = FLOOR_Y;
  m.receiveShadow = true;
  return m;
}

function addPottedPlant(
  parent: THREE.Group,
  x: number,
  z: number,
  scale = 1,
): void {
  const g = new THREE.Group();
  g.position.set(x, FLOOR_Y, z);
  g.scale.setScalar(scale);

  const potMat = new THREE.MeshStandardMaterial({ color: 0xa46244, roughness: 0.82 });
  const soilMat = new THREE.MeshStandardMaterial({ color: 0x31231b, roughness: 0.96 });
  const stemMat = new THREE.MeshStandardMaterial({ color: 0x45583a, roughness: 0.78 });
  const leafMat = new THREE.MeshStandardMaterial({
    color: 0x3f6742,
    roughness: 0.62,
    side: THREE.DoubleSide,
  });

  const pot = new THREE.Mesh(new THREE.CylinderGeometry(3.2, 2.2, 5.2, 18), potMat);
  pot.position.y = 2.6;
  pot.castShadow = true;
  pot.receiveShadow = true;
  g.add(pot);

  const rim = new THREE.Mesh(new THREE.CylinderGeometry(3.45, 3.3, 0.75, 18), potMat);
  rim.position.y = 5.1;
  g.add(rim);

  const soil = new THREE.Mesh(new THREE.CircleGeometry(3.0, 14), soilMat);
  soil.rotation.x = -Math.PI / 2;
  soil.position.y = 5.15;
  g.add(soil);

  // Layered lush broad leaves arching radially
  const leafGeo = new THREE.SphereGeometry(2.1, 10, 8);
  leafGeo.scale(1.0, 0.16, 1.8);
  for (let i = 0; i < 7; i++) {
    const a = (i / 7) * Math.PI * 2 + 0.3;
    const h = 8.5 + (i % 3) * 3.1;
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.22, h, 8), stemMat);
    stem.position.set(Math.cos(a) * 1.1, 5.0 + h * 0.45, Math.sin(a) * 1.1);
    stem.rotation.z = -Math.cos(a) * 0.22;
    stem.rotation.x = Math.sin(a) * 0.22;
    g.add(stem);

    const leaf = new THREE.Mesh(leafGeo, leafMat);
    leaf.position.set(Math.cos(a) * (2.6 + (i % 2) * 0.8), 4.6 + h, Math.sin(a) * (2.6 + (i % 2) * 0.8));
    leaf.rotation.y = -a + Math.PI / 2;
    leaf.rotation.x = 0.48 + (i % 2) * 0.14;
    leaf.castShadow = true;
    g.add(leaf);
  }
  parent.add(g);
}

export class RaccoonEnvironmentManager {
  private readonly root: THREE.Group;
  private readonly bundles: Record<BackdropId, EnvBundle>;
  private readonly disposables: Array<{ dispose: () => void }> = [];
  private activeId: BackdropId = "concert";
  private theme: ThemeMode = "dark";

  constructor(scene: THREE.Scene) {
    this.root = new THREE.Group();
    scene.add(this.root);

    this.bundles = {
      concert: this.buildConcertHall(),
      living_room: this.buildLivingRoom(),
      rooftop: this.buildRooftop(),
      studio: this.buildStudio(),
      cafe: this.buildCafe(),
    };

    for (const id of Object.keys(this.bundles) as BackdropId[]) {
      const b = this.bundles[id];
      b.group.visible = id === this.activeId;
      this.root.add(b.group);
    }
    this.applyThemeAll();
  }

  private track<T extends { dispose: () => void }>(res: T): T {
    this.disposables.push(res);
    return res;
  }

  private buildConcertHall(): EnvBundle {
    const group = new THREE.Group();
    const floorTex = this.track(makeWoodFloorTexture("#3c271b", "#4c3222", "#342016", "#1a0f0a", 101, true));
    const floorMat = this.track(new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.56, metalness: 0.06 }));
    group.add(buildFloorMesh(floorMat, 190));

    const drapeDarkTex = this.track(makeVelvetDrapeTexture("#4d1720", "#22090e", "#762733"));
    const drapeLightTex = this.track(makeVelvetDrapeTexture("#a89b89", "#6c6154", "#cabfa9"));
    const drapeMat = this.track(
      new THREE.MeshStandardMaterial({ map: drapeDarkTex, roughness: 0.88, metalness: 0.02 }),
    );
    const woodWallMat = this.track(new THREE.MeshStandardMaterial({ color: 0x3b281c, roughness: 0.62 }));
    const brassMat = this.track(new THREE.MeshStandardMaterial({ color: 0xd3af62, roughness: 0.28, metalness: 0.85 }));
    const bulbMat = this.track(new THREE.MeshStandardMaterial({
      color: 0xffe4ad,
      emissive: 0xffc668,
      emissiveIntensity: 1.6,
      roughness: 0.2,
    }));

    // Perimeter velvet stage curtains (X = ±52, Z = -52)
    const wallH = 66;
    const wallY = FLOOR_Y + wallH * 0.5;
    const makeCurtain = (w: number, x: number, z: number, ry: number) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, wallH), drapeMat);
      m.position.set(x, wallY, z);
      m.rotation.y = ry;
      m.receiveShadow = true;
      group.add(m);
    };
    makeCurtain(120, -52, 0, Math.PI / 2); // behind raccoon in Stage
    makeCurtain(110, 0, -52, 0); // rear stage
    makeCurtain(120, 52, 0, -Math.PI / 2); // behind piano in Side

    // Acoustic fluted wooden pilasters & warm brass wall sconces
    const pilasterPositions: Array<[number, number, number]> = [
      [-50.5, -24, Math.PI / 2],
      [-50.5, 0, Math.PI / 2],
      [-50.5, 24, Math.PI / 2],
      [-26, -50.5, 0],
      [0, -50.5, 0],
      [26, -50.5, 0],
      [50.5, -24, -Math.PI / 2],
      [50.5, 0, -Math.PI / 2],
      [50.5, 24, -Math.PI / 2],
    ];
    for (const [px, pz, ry] of pilasterPositions) {
      const pGroup = new THREE.Group();
      pGroup.position.set(px, FLOOR_Y, pz);
      pGroup.rotation.y = ry;

      const pil = new THREE.Mesh(new THREE.BoxGeometry(5.5, wallH, 2.2), woodWallMat);
      pil.position.y = wallH * 0.5;
      pGroup.add(pil);

      const trim = new THREE.Mesh(new THREE.BoxGeometry(6.0, 1.4, 2.6), brassMat);
      trim.position.y = 6.0;
      pGroup.add(trim);

      // Wall sconce glow
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.55, 1.4, 12), brassMat);
      base.position.set(0, 29.0, 1.7);
      pGroup.add(base);
      const shade = new THREE.Mesh(new THREE.CylinderGeometry(1.15, 0.65, 2.4, 14), bulbMat);
      shade.position.set(0, 30.8, 1.7);
      pGroup.add(shade);

      group.add(pGroup);
    }

    // Subtle brass footlights along rear stage apron
    for (let fx = -28; fx <= 28; fx += 14) {
      const hood = new THREE.Mesh(new THREE.BoxGeometry(2.6, 1.1, 1.5), brassMat);
      hood.position.set(fx, FLOOR_Y + 0.55, -43);
      group.add(hood);
      const glow = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.65, 0.2), bulbMat);
      glow.position.set(fx, FLOOR_Y + 0.65, -42.2);
      group.add(glow);
    }

    // Subtle stage riser trim carpet runner under piano
    const runnerMat = this.track(new THREE.MeshStandardMaterial({ color: 0x3b181f, roughness: 0.94 }));
    const runner = new THREE.Mesh(new THREE.PlaneGeometry(76, 72), runnerMat);
    runner.rotation.x = -Math.PI / 2;
    runner.position.set(0, FLOOR_Y + 0.06, -4);
    runner.receiveShadow = true;
    group.add(runner);

    // Floating warm golden dust motes
    const moteCount = 110;
    const positions = new Float32Array(moteCount * 3);
    const rng = makeRng(55);
    for (let i = 0; i < moteCount; i++) {
      positions[i * 3] = (rng() - 0.5) * 86;
      positions[i * 3 + 1] = FLOOR_Y + 6 + rng() * 44;
      positions[i * 3 + 2] = (rng() - 0.5) * 86 - 6;
    }
    const moteGeo = this.track(new THREE.BufferGeometry());
    moteGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const moteTex = this.track(makeSoftGlowDotTexture("rgba(255, 224, 156, 0.95)", "rgba(255, 210, 120, 0)"));
    const moteMat = this.track(
      new THREE.PointsMaterial({
        map: moteTex,
        color: 0xffe2a3,
        size: 1.45,
        transparent: true,
        opacity: 0.65,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    const motes = new THREE.Points(moteGeo, moteMat);
    group.add(motes);

    const warmWash = new THREE.PointLight(0xffcb82, 240, 120, 1.8);
    warmWash.position.set(-28, 12, 8);
    group.add(warmWash);

    const applyTheme = (theme: ThemeMode) => {
      if (theme === "light") {
        drapeMat.map = drapeLightTex;
        woodWallMat.color.setHex(0x8e7255);
        runnerMat.color.setHex(0xcdc4b4);
        moteMat.opacity = 0.25;
        warmWash.intensity = 100;
      } else {
        drapeMat.map = drapeDarkTex;
        woodWallMat.color.setHex(0x3a251a);
        runnerMat.color.setHex(0x33141a);
        moteMat.opacity = 0.58;
        warmWash.intensity = 260;
      }
      drapeMat.needsUpdate = true;
    };

    const update = (t: number, energy: number, reducedMotion: boolean) => {
      const m = reducedMotion ? 0 : 1;
      motes.position.y = Math.sin(t * 0.24) * 1.1 * m;
      motes.rotation.y = Math.sin(t * 0.08) * 0.08 * m;
      bulbMat.emissiveIntensity = (this.theme === "light" ? 0.9 : 1.55) + energy * 0.45;
    };

    return { id: "concert", group, update, applyTheme };
  }

  private buildLivingRoom(): EnvBundle {
    const group = new THREE.Group();
    const floorTex = this.track(makeWoodFloorTexture("#9a734f", "#ad835c", "#8c6644", "#5c4028", 202));
    const floorMat = this.track(new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.62 }));
    group.add(buildFloorMesh(floorMat, 180));

    // Woven area rug directly beneath piano & bench
    const rugTex = this.track(makeRugTexture("#e9e1d2", "#47413c", "#a37b4b"));
    const rugMat = this.track(new THREE.MeshStandardMaterial({ map: rugTex, roughness: 0.95 }));
    const rug = new THREE.Mesh(new THREE.PlaneGeometry(72, 74), rugMat);
    rug.rotation.x = -Math.PI / 2;
    rug.position.set(0, FLOOR_Y + 0.08, -2);
    rug.receiveShadow = true;
    group.add(rug);

    // Warm plaster walls & crisp baseboard trim
    const wallMat = this.track(new THREE.MeshStandardMaterial({ color: 0xddd4c6, roughness: 0.92 }));
    const trimMat = this.track(new THREE.MeshStandardMaterial({ color: 0xf4efe6, roughness: 0.72 }));
    const walnutMat = this.track(new THREE.MeshStandardMaterial({ color: 0x5c3d29, roughness: 0.56 }));
    const wallH = 64;
    const makeWall = (w: number, x: number, z: number, ry: number) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, wallH), wallMat);
      m.position.set(x, FLOOR_Y + wallH * 0.5, z);
      m.rotation.y = ry;
      m.receiveShadow = true;
      group.add(m);

      const base = new THREE.Mesh(new THREE.BoxGeometry(w, 2.8, 0.9), trimMat);
      base.position.set(x, FLOOR_Y + 1.4, z);
      base.rotation.y = ry;
      group.add(base);
    };
    makeWall(120, -52, 0, Math.PI / 2);
    makeWall(110, 0, -52, 0);
    makeWall(120, 52, 0, -Math.PI / 2);

    // Cozy Stone Hearth Fireplace on -X wall (clearly visible beside raccoon in Stage!)
    const fp = new THREE.Group();
    fp.position.set(-49.2, FLOOR_Y, 20);
    fp.rotation.y = Math.PI / 2;

    const stoneMat = this.track(new THREE.MeshStandardMaterial({ color: 0xb9aea0, roughness: 0.9 }));
    const fireboxMat = this.track(new THREE.MeshStandardMaterial({ color: 0x1e1916, roughness: 0.95 }));
    const emberMat = this.track(
      new THREE.MeshStandardMaterial({
        color: 0xff9f45,
        emissive: 0xff6b1c,
        emissiveIntensity: 2.2,
        roughness: 0.4,
      }),
    );

    const hearth = new THREE.Mesh(new THREE.BoxGeometry(26, 2.2, 7.6), stoneMat);
    hearth.position.set(0, 1.1, 1.8);
    hearth.receiveShadow = true;
    fp.add(hearth);

    const pillarL = new THREE.Mesh(new THREE.BoxGeometry(5.8, 17, 5.2), stoneMat);
    pillarL.position.set(-9.2, 10.7, 0.6);
    const pillarR = pillarL.clone();
    pillarR.position.x = 9.2;
    const lintel = new THREE.Mesh(new THREE.BoxGeometry(24.2, 4.4, 5.2), stoneMat);
    lintel.position.set(0, 18.8, 0.6);
    const mantle = new THREE.Mesh(new THREE.BoxGeometry(27.5, 1.6, 6.8), walnutMat);
    mantle.position.set(0, 21.6, 1.4);
    const firebox = new THREE.Mesh(new THREE.BoxGeometry(12.6, 14.5, 3.2), fireboxMat);
    firebox.position.set(0, 9.4, -0.3);
    fp.add(pillarL, pillarR, lintel, mantle, firebox);

    // Firewood logs & glowing embers
    const logMat = this.track(new THREE.MeshStandardMaterial({ color: 0x452d1d, roughness: 0.9 }));
    for (const [lx, ly, rz] of [
      [-1.5, 4.0, 0.2],
      [1.8, 4.2, -0.3],
      [0.0, 5.4, 0.1],
    ]) {
      const log = new THREE.Mesh(new THREE.CylinderGeometry(0.95, 0.85, 7.5, 10), logMat);
      log.position.set(lx, ly, 0.4);
      log.rotation.z = Math.PI / 2 + rz * 0.25;
      fp.add(log);
    }
    const flameGeo = new THREE.ConeGeometry(1.8, 5.8, 8);
    const flameL = new THREE.Mesh(flameGeo, emberMat);
    flameL.position.set(-1.6, 7.2, 0.5);
    const flameC = new THREE.Mesh(new THREE.ConeGeometry(2.3, 7.6, 8), emberMat);
    flameC.position.set(0.2, 8.0, 0.7);
    const flameR = new THREE.Mesh(flameGeo, emberMat);
    flameR.position.set(2.0, 6.9, 0.4);
    fp.add(flameL, flameC, flameR);

    // Framed art print above fireplace mantle
    const artTex = this.track(makeArtPrintTexture());
    const frame = new THREE.Mesh(new THREE.BoxGeometry(14.5, 18.5, 0.8), walnutMat);
    frame.position.set(0, 34.5, 0.0);
    const art = new THREE.Mesh(
      new THREE.PlaneGeometry(12.6, 16.6),
      this.track(new THREE.MeshStandardMaterial({ map: artTex, roughness: 0.82 })),
    );
    art.position.set(0, 34.5, 0.46);
    fp.add(frame, art);

    // Brass candlesticks on mantle
    const brassMat = this.track(new THREE.MeshStandardMaterial({ color: 0xd0ac5d, roughness: 0.28, metalness: 0.8 }));
    for (const bx of [-9.5, 9.5]) {
      const vase = new THREE.Mesh(new THREE.CylinderGeometry(1.2, 1.5, 4.2, 14), brassMat);
      vase.position.set(bx, 24.4, 1.4);
      fp.add(vase);
    }

    const fireLight = new THREE.PointLight(0xff8e42, 210, 65, 1.6);
    fireLight.position.set(0, 9.5, 6.5);
    fp.add(fireLight);

    group.add(fp);

    // Built-in wooden bookshelf packed with colorful book spines (-X wall right of fireplace)
    const shelf = new THREE.Group();
    shelf.position.set(-49.2, FLOOR_Y, -22);
    shelf.rotation.y = Math.PI / 2;
    const back = new THREE.Mesh(new THREE.BoxGeometry(19, 34, 4.2), walnutMat);
    back.position.set(0, 17, 0);
    shelf.add(back);

    const bookColors = [0x8b3a3a, 0x35506b, 0xc39b56, 0x4b6a4e, 0xdfd8cb, 0x624d6e, 0xa86444];
    const rng = makeRng(308);
    for (let s = 0; s < 4; s++) {
      const sy = 5.5 + s * 7.2;
      const board = new THREE.Mesh(new THREE.BoxGeometry(18.2, 0.8, 4.8), walnutMat);
      board.position.set(0, sy, 0.5);
      shelf.add(board);

      let bx = -7.6;
      while (bx < 7.2) {
        const bw = 1.0 + rng() * 0.9;
        const bh = 3.8 + rng() * 1.9;
        const bm = new THREE.MeshStandardMaterial({
          color: bookColors[Math.floor(rng() * bookColors.length)],
          roughness: 0.78,
        });
        this.track(bm);
        const book = new THREE.Mesh(new THREE.BoxGeometry(bw, bh, 3.2), bm);
        book.position.set(bx + bw * 0.5, sy + 0.4 + bh * 0.5, 0.9);
        shelf.add(book);
        bx += bw + 0.16;
      }
    }
    group.add(shelf);

    // Paned window on -Z wall & +X wall
    const winSkyMat = this.track(
      new THREE.MeshBasicMaterial({ color: 0xe6eff8 }),
    );
    const addWindow = (wx: number, wz: number, ry: number) => {
      const wg = new THREE.Group();
      wg.position.set(wx, 6, wz);
      wg.rotation.y = ry;
      const pane = new THREE.Mesh(new THREE.PlaneGeometry(24, 28), winSkyMat);
      wg.add(pane);
      const barH = new THREE.Mesh(new THREE.BoxGeometry(25, 1.0, 0.9), trimMat);
      const barV = new THREE.Mesh(new THREE.BoxGeometry(1.0, 29, 0.9), trimMat);
      const top = new THREE.Mesh(new THREE.BoxGeometry(26, 1.5, 1.3), trimMat);
      top.position.y = 14.2;
      const bot = top.clone();
      bot.position.y = -14.2;
      const lft = new THREE.Mesh(new THREE.BoxGeometry(1.5, 29.8, 1.3), trimMat);
      lft.position.x = -12.3;
      const rgt = lft.clone();
      rgt.position.x = 12.3;
      wg.add(barH, barV, top, bot, lft, rgt);
      group.add(wg);
    };
    addWindow(10, -51.2, 0);
    addWindow(51.2, -10, -Math.PI / 2);

    // Warm linen floor lamp + lush potted plants
    const lampGroup = new THREE.Group();
    lampGroup.position.set(-40, FLOOR_Y, 32);
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.45, 28, 10), brassMat);
    pole.position.y = 14;
    const base = new THREE.Mesh(new THREE.CylinderGeometry(3.2, 3.5, 1.1, 16), brassMat);
    base.position.y = 0.55;
    const shadeMat = this.track(new THREE.MeshStandardMaterial({
      color: 0xfff0d2,
      emissive: 0xffd28d,
      emissiveIntensity: 0.75,
      roughness: 0.85,
      side: THREE.DoubleSide,
    }));
    const shade = new THREE.Mesh(new THREE.CylinderGeometry(3.0, 4.2, 6.2, 20, 1, true), shadeMat);
    shade.position.y = 28;
    lampGroup.add(base, pole, shade);
    group.add(lampGroup);

    addPottedPlant(group, -42, -6, 1.35);
    addPottedPlant(group, 41, -35, 1.45);

    const applyTheme = (theme: ThemeMode) => {
      if (theme === "light") {
        wallMat.color.setHex(0xe1d8c9);
        trimMat.color.setHex(0xf5f0e7);
        winSkyMat.color.setHex(0xebf2f7);
        shadeMat.emissiveIntensity = 0.4;
      } else {
        wallMat.color.setHex(0x3a322c);
        trimMat.color.setHex(0x52463d);
        winSkyMat.color.setHex(0x162032);
        shadeMat.emissiveIntensity = 1.25;
      }
    };

    const update = (t: number, energy: number, reducedMotion: boolean) => {
      const m = reducedMotion ? 0 : 1;
      const flicker = Math.sin(t * 7.5) * 0.14 + Math.cos(t * 11.2) * 0.08;
      emberMat.emissiveIntensity = 1.9 + flicker * m + energy * 0.5;
      fireLight.intensity = (this.theme === "light" ? 130 : 240) + flicker * 35 * m + energy * 45;
      flameC.scale.y = 1 + flicker * 0.18 * m;
      flameL.scale.y = 1 - flicker * 0.14 * m;
      flameR.scale.y = 1 + flicker * 0.12 * m;
    };

    return { id: "living_room", group, update, applyTheme };
  }

  private buildRooftop(): EnvBundle {
    const group = new THREE.Group();
    const slateTex = this.track(makeSlateTileTexture());
    const floorMat = this.track(new THREE.MeshStandardMaterial({ map: slateTex, roughness: 0.72, metalness: 0.08 }));
    group.add(buildFloorMesh(floorMat, 110));

    // Sleek perimeter steel & glass balcony railing (±46, -46)
    const railMat = this.track(new THREE.MeshStandardMaterial({ color: 0x1a1d24, roughness: 0.42, metalness: 0.75 }));
    const glassMat = this.track(new THREE.MeshStandardMaterial({
      color: 0x89a8c9,
      transparent: true,
      opacity: 0.16,
      roughness: 0.15,
      metalness: 0.3,
    }));
    const addRailing = (len: number, x: number, z: number, ry: number) => {
      const rg = new THREE.Group();
      rg.position.set(x, FLOOR_Y, z);
      rg.rotation.y = ry;
      const top = new THREE.Mesh(new THREE.BoxGeometry(len, 1.0, 1.1), railMat);
      top.position.y = 12.2;
      const bot = new THREE.Mesh(new THREE.BoxGeometry(len, 0.9, 1.1), railMat);
      bot.position.y = 1.6;
      const glass = new THREE.Mesh(new THREE.PlaneGeometry(len - 2, 10), glassMat);
      glass.position.y = 6.9;
      rg.add(top, bot, glass);
      for (let px = -len * 0.5; px <= len * 0.5; px += 18) {
        const post = new THREE.Mesh(new THREE.BoxGeometry(1.1, 13.0, 1.1), railMat);
        post.position.set(px, 6.5, 0);
        rg.add(post);
      }
      group.add(rg);
    };
    addRailing(92, -46, 0, Math.PI / 2);
    addRailing(92, 0, -46, 0);
    addRailing(92, 46, 0, -Math.PI / 2);

    // 3D City skyline silhouettes beyond railing with warm glowing windows
    const rng = makeRng(707);
    const towerMats = [
      this.track(new THREE.MeshStandardMaterial({ map: this.track(makeCityWindowsTexture(11, 0.42)), roughness: 0.6 })),
      this.track(new THREE.MeshStandardMaterial({ map: this.track(makeCityWindowsTexture(22, 0.3)), roughness: 0.6 })),
      this.track(new THREE.MeshStandardMaterial({ map: this.track(makeCityWindowsTexture(33, 0.5)), roughness: 0.6 })),
    ];
    const addSkylineArc = (baseX: number, baseZ: number, alongZ: boolean, count: number) => {
      for (let i = 0; i < count; i++) {
        const w = 12 + rng() * 14;
        const d = 12 + rng() * 10;
        const h = 24 + rng() * 28; // leave crisp upper twilight sky visible above skyline!
        const offset = (i - (count - 1) * 0.5) * 19 + (rng() - 0.5) * 5;
        const mat = towerMats[i % towerMats.length];
        const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
        if (alongZ) {
          b.position.set(baseX + (rng() - 0.5) * 14, FLOOR_Y - 22 + h * 0.5, offset);
        } else {
          b.position.set(offset, FLOOR_Y - 22 + h * 0.5, baseZ + (rng() - 0.5) * 14);
        }
        group.add(b);
      }
    };
    addSkylineArc(-78, 0, true, 8);
    addSkylineArc(0, -78, false, 8);
    addSkylineArc(78, 0, true, 7);

    // Glowing crescent moon floating cleanly above skyline in Stage upper sky!
    const moonTex = this.track(makeCrescentMoonTexture());
    const moonMat = this.track(new THREE.MeshBasicMaterial({ map: moonTex, transparent: true, depthWrite: false }));
    const moon = new THREE.Mesh(new THREE.PlaneGeometry(18, 18), moonMat);
    moon.position.set(-56, 15.5, 22);
    moon.lookAt(33, 16.8, 2.2);
    group.add(moon);

    // Twinkling starfield dome
    const starCount = 260;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const az = rng() * Math.PI * 2;
      const el = 0.14 + rng() * 0.95;
      const r = 105 + rng() * 12;
      starPos[i * 3] = Math.cos(el) * Math.cos(az) * r;
      starPos[i * 3 + 1] = Math.sin(el) * r - 4;
      starPos[i * 3 + 2] = Math.cos(el) * Math.sin(az) * r;
    }
    const starGeo = this.track(new THREE.BufferGeometry());
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    const starTex = this.track(makeSoftGlowDotTexture("rgba(255, 248, 226, 1)", "rgba(255, 240, 200, 0)"));
    const starMat = this.track(
      new THREE.PointsMaterial({
        map: starTex,
        color: 0xfef4d8,
        size: 1.9,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
      }),
    );
    const stars = new THREE.Points(starGeo, starMat);
    group.add(stars);

    // Corner steel poles & overhead warm café festoon string lights
    const bulbMat = this.track(
      new THREE.MeshStandardMaterial({
        color: 0xffe9b8,
        emissive: 0xffc668,
        emissiveIntensity: 2.0,
        roughness: 0.2,
      }),
    );
    const corners: Array<[number, number]> = [
      [-45, -45],
      [-45, 45],
      [45, -45],
      [45, 45],
    ];
    for (const [cx, cz] of corners) {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.55, 52, 8), railMat);
      pole.position.set(cx, FLOOR_Y + 26, cz);
      group.add(pole);
    }
    const wireMat = this.track(new THREE.MeshBasicMaterial({ color: 0x16181e }));
    const addStringLights = (a: THREE.Vector3, b: THREE.Vector3) => {
      const mid = a.clone().lerp(b, 0.5);
      mid.y -= 6.5;
      const curve = new THREE.CatmullRomCurve3([a, mid, b]);
      group.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 18, 0.09, 6, false), wireMat));
      for (let i = 1; i <= 9; i++) {
        const pt = curve.getPoint(i / 10);
        const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.58, 8, 8), bulbMat);
        bulb.position.copy(pt);
        bulb.position.y -= 0.7;
        group.add(bulb);
      }
    };
    addStringLights(new THREE.Vector3(-45, 29, -45), new THREE.Vector3(-45, 29, 45));
    addStringLights(new THREE.Vector3(-45, 29, -45), new THREE.Vector3(45, 29, -45));
    addStringLights(new THREE.Vector3(45, 29, -45), new THREE.Vector3(45, 29, 45));

    const applyTheme = (theme: ThemeMode) => {
      if (theme === "light") {
        starMat.opacity = 0.25;
        moonMat.opacity = 0.7;
        bulbMat.emissiveIntensity = 1.0;
        floorMat.color.setHex(0xb8c0ca);
      } else {
        starMat.opacity = 0.9;
        moonMat.opacity = 1.0;
        bulbMat.emissiveIntensity = 2.1;
        floorMat.color.setHex(0xffffff);
      }
    };

    const update = (t: number, energy: number, reducedMotion: boolean) => {
      const m = reducedMotion ? 0 : 1;
      starMat.opacity =
        (this.theme === "light" ? 0.22 : 0.82) + Math.sin(t * 1.4) * 0.1 * m;
      bulbMat.emissiveIntensity =
        (this.theme === "light" ? 1.0 : 2.0) + Math.sin(t * 2.2) * 0.12 * m + energy * 0.35;
    };

    return { id: "rooftop", group, update, applyTheme };
  }

  private buildStudio(): EnvBundle {
    const group = new THREE.Group();
    const floorTex = this.track(makeWoodFloorTexture("#6d5641", "#7c624a", "#5f4936", "#392c20", 404));
    const floorMat = this.track(new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.68 }));
    group.add(buildFloorMesh(floorMat, 180));

    const rugTex = this.track(makeRugTexture("#3d4046", "#2a2c31", "#9b7b4e"));
    const rug = new THREE.Mesh(
      new THREE.PlaneGeometry(66, 68),
      this.track(new THREE.MeshStandardMaterial({ map: rugTex, roughness: 0.96 })),
    );
    rug.rotation.x = -Math.PI / 2;
    rug.position.set(0, FLOOR_Y + 0.08, -2);
    rug.receiveShadow = true;
    group.add(rug);

    // Charcoal acoustic studio walls + vertical warm walnut slat panels
    const wallMat = this.track(new THREE.MeshStandardMaterial({ color: 0x26292e, roughness: 0.92 }));
    const slatMat = this.track(new THREE.MeshStandardMaterial({ color: 0x8d633f, roughness: 0.62 }));
    const ledMat = this.track(
      new THREE.MeshStandardMaterial({
        color: 0xffd7a1,
        emissive: 0xffa64d,
        emissiveIntensity: 1.5,
        roughness: 0.3,
      }),
    );

    const wallH = 64;
    const makeSlatWall = (len: number, x: number, z: number, ry: number) => {
      const wg = new THREE.Group();
      wg.position.set(x, FLOOR_Y, z);
      wg.rotation.y = ry;
      const base = new THREE.Mesh(new THREE.PlaneGeometry(len, wallH), wallMat);
      base.position.y = wallH * 0.5;
      base.receiveShadow = true;
      wg.add(base);

      // Vertical walnut acoustic slats
      for (let sx = -len * 0.44; sx <= len * 0.44; sx += 3.2) {
        const slat = new THREE.Mesh(new THREE.BoxGeometry(1.5, wallH * 0.72, 1.1), slatMat);
        slat.position.set(sx, wallH * 0.44, 0.55);
        wg.add(slat);
      }

      // Warm horizontal LED cove accent strips
      const strip = new THREE.Mesh(new THREE.BoxGeometry(len * 0.88, 0.65, 0.4), ledMat);
      strip.position.set(0, wallH * 0.82, 0.9);
      wg.add(strip);
      group.add(wg);
    };
    makeSlatWall(120, -52, 0, Math.PI / 2);
    makeSlatWall(110, 0, -52, 0);
    makeSlatWall(120, 52, 0, -Math.PI / 2);

    // Glowing "ON AIR" studio sign on -X wall directly behind raccoon in Stage
    const onAirTex = this.track(makeOnAirTexture());
    const onAirMat = this.track(
      new THREE.MeshStandardMaterial({
        map: onAirTex,
        emissiveMap: onAirTex,
        emissive: 0xff9b48,
        emissiveIntensity: 1.35,
        roughness: 0.35,
      }),
    );
    const signBox = new THREE.Mesh(new THREE.BoxGeometry(16, 5.2, 1.6), wallMat);
    signBox.position.set(-49.8, 9.2, 24);
    signBox.rotation.y = Math.PI / 2;
    const signFace = new THREE.Mesh(new THREE.PlaneGeometry(15.2, 4.6), onAirMat);
    signFace.position.set(-48.9, 9.2, 24);
    signFace.rotation.y = Math.PI / 2;
    group.add(signBox, signFace);

    // Studio monitor speaker pedestals & monitors
    const metalMat = this.track(new THREE.MeshStandardMaterial({ color: 0x1e2024, roughness: 0.45, metalness: 0.72 }));
    const coneMat = this.track(new THREE.MeshStandardMaterial({ color: 0xd9a854, roughness: 0.4 }));
    for (const [sx, sz] of [
      [-38, -28],
      [38, -28],
    ]) {
      const sp = new THREE.Group();
      sp.position.set(sx, FLOOR_Y, sz);
      sp.lookAt(0, FLOOR_Y + 20, 10);
      const stand = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.85, 22, 10), metalMat);
      stand.position.y = 11;
      const box = new THREE.Mesh(new THREE.BoxGeometry(5.6, 8.6, 5.0), wallMat);
      box.position.y = 26.2;
      const woofer = new THREE.Mesh(new THREE.CylinderGeometry(1.75, 1.75, 0.35, 18), coneMat);
      woofer.rotation.x = Math.PI / 2;
      woofer.position.set(0, 24.8, 2.55);
      const tweet = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 0.35, 16), metalMat);
      tweet.rotation.x = Math.PI / 2;
      tweet.position.set(0, 28.1, 2.55);
      sp.add(stand, box, woofer, tweet);
      group.add(sp);
    }

    // Vintage condenser mic on tall boom stand poised safely beside piano bass curve
    const mic = new THREE.Group();
    mic.position.set(-22, FLOOR_Y, -16);
    const mBase = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.8, 0.8, 16), metalMat);
    mBase.position.y = 0.4;
    const mPole = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.32, 31, 8), metalMat);
    mPole.position.y = 15.5;
    const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 18, 8), metalMat);
    boom.position.set(4.5, 31.2, 3.0);
    boom.rotation.z = -1.25;
    boom.rotation.y = -0.35;
    const micHead = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 2.9, 14), coneMat);
    micHead.position.set(11.5, 32.8, 5.0);
    micHead.rotation.z = 0.3;
    mic.add(mBase, mPole, boom, micHead);
    group.add(mic);

    const applyTheme = (theme: ThemeMode) => {
      if (theme === "light") {
        wallMat.color.setHex(0xc8c3ba);
        slatMat.color.setHex(0xa87c52);
        ledMat.emissiveIntensity = 0.65;
        onAirMat.emissiveIntensity = 0.95;
      } else {
        wallMat.color.setHex(0x23262b);
        slatMat.color.setHex(0x7c5434);
        ledMat.emissiveIntensity = 1.65;
        onAirMat.emissiveIntensity = 1.5;
      }
    };

    const update = (_t: number, energy: number) => {
      onAirMat.emissiveIntensity = (this.theme === "light" ? 0.9 : 1.35) + energy * 0.65;
      ledMat.emissiveIntensity = (this.theme === "light" ? 0.65 : 1.4) + energy * 0.4;
    };

    return { id: "studio", group, update, applyTheme };
  }

  private buildCafe(): EnvBundle {
    const group = new THREE.Group();
    const floorTex = this.track(makeWoodFloorTexture("#4e3826", "#5e432e", "#443020", "#231710", 505));
    const floorMat = this.track(new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.66 }));
    group.add(buildFloorMesh(floorMat, 180));

    const brickTex = this.track(makeBrickTexture());
    const brickMat = this.track(new THREE.MeshStandardMaterial({ map: brickTex, roughness: 0.9 }));
    const wainscotMat = this.track(new THREE.MeshStandardMaterial({ color: 0x2d2018, roughness: 0.68 }));
    const brassMat = this.track(new THREE.MeshStandardMaterial({ color: 0xd0a957, roughness: 0.3, metalness: 0.8 }));

    const wallH = 64;
    const makeBrickWall = (len: number, x: number, z: number, ry: number) => {
      const wg = new THREE.Group();
      wg.position.set(x, FLOOR_Y, z);
      wg.rotation.y = ry;
      const brick = new THREE.Mesh(new THREE.PlaneGeometry(len, wallH), brickMat);
      brick.position.y = wallH * 0.5;
      brick.receiveShadow = true;
      wg.add(brick);
      const wain = new THREE.Mesh(new THREE.BoxGeometry(len, 14, 1.0), wainscotMat);
      wain.position.set(0, 7, 0.5);
      const rail = new THREE.Mesh(new THREE.BoxGeometry(len, 1.2, 1.6), wainscotMat);
      rail.position.set(0, 14.3, 0.7);
      wg.add(wain, rail);
      group.add(wg);
    };
    makeBrickWall(120, -52, 0, Math.PI / 2);
    makeBrickWall(110, 0, -52, 0);
    makeBrickWall(120, 52, 0, -Math.PI / 2);

    // Chalkboard café menu on -X wall framed clearly beside raccoon in Stage
    const menuTex = this.track(makeChalkboardMenuTexture());
    const menuFrame = new THREE.Mesh(new THREE.BoxGeometry(20, 15.5, 1.0), wainscotMat);
    menuFrame.position.set(-50.5, 5.5, 22);
    menuFrame.rotation.y = Math.PI / 2;
    const menuFace = new THREE.Mesh(
      new THREE.PlaneGeometry(18.2, 13.7),
      this.track(new THREE.MeshStandardMaterial({ map: menuTex, roughness: 0.85 })),
    );
    menuFace.position.set(-49.8, 5.5, 22);
    menuFace.rotation.y = Math.PI / 2;
    group.add(menuFrame, menuFace);

    // Arched evening bokeh windows on -Z and +X walls
    const winGlowMat = this.track(new THREE.MeshBasicMaterial({ color: 0x1e2532 }));
    for (const [wx, wz, ry] of [
      [-12, -51.0, 0],
      [20, -51.0, 0],
      [51.0, -8, -Math.PI / 2],
    ]) {
      const wg = new THREE.Group();
      wg.position.set(wx, 5, wz);
      wg.rotation.y = ry;
      const pane = new THREE.Mesh(new THREE.PlaneGeometry(18, 28), winGlowMat);
      wg.add(pane);
      const mullV = new THREE.Mesh(new THREE.BoxGeometry(0.9, 28, 0.8), wainscotMat);
      const mullH = new THREE.Mesh(new THREE.BoxGeometry(18, 0.9, 0.8), wainscotMat);
      wg.add(mullV, mullH);
      // Warm streetlamp bokeh circles
      for (const [bx, by, br, col] of [
        [-4, -2, 2.2, 0xffc774],
        [3.5, 4.5, 1.8, 0xffd799],
        [-2.2, 7.2, 1.3, 0xa8c6ea],
      ]) {
        const dot = new THREE.Mesh(
          new THREE.CircleGeometry(br, 16),
          this.track(new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.45 })),
        );
        dot.position.set(bx, by, 0.08);
        wg.add(dot);
      }
      group.add(wg);
    }

    // Small round marble bistro table with espresso cup & glowing candle
    const tbl = new THREE.Group();
    tbl.position.set(-37, FLOOR_Y, -14);
    const tLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.6, 0.75, 14, 12), wainscotMat);
    tLeg.position.y = 7;
    const tBase = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 4.5, 0.8, 16), wainscotMat);
    tBase.position.y = 0.4;
    const tTop = new THREE.Mesh(
      new THREE.CylinderGeometry(7.2, 7.2, 0.8, 24),
      this.track(new THREE.MeshStandardMaterial({ color: 0xf1ece2, roughness: 0.25 })),
    );
    tTop.position.y = 14.3;
    const cup = new THREE.Mesh(
      new THREE.CylinderGeometry(0.85, 0.65, 1.2, 14),
      this.track(new THREE.MeshStandardMaterial({ color: 0xfaf7f0, roughness: 0.3 })),
    );
    cup.position.set(-2.2, 15.3, 1.5);
    const candle = new THREE.Mesh(
      new THREE.CylinderGeometry(0.65, 0.65, 2.2, 12),
      this.track(new THREE.MeshStandardMaterial({ color: 0xfff0d0, emissive: 0xffa840, emissiveIntensity: 1.4 })),
    );
    candle.position.set(1.8, 15.8, -1.0);
    tbl.add(tBase, tLeg, tTop, cup, candle);
    group.add(tbl);

    // Warm Edison pendant lamps hanging near perimeter (never blocking cameras!)
    const bulbMat = this.track(
      new THREE.MeshStandardMaterial({
        color: 0xffde9d,
        emissive: 0xffae45,
        emissiveIntensity: 2.1,
        roughness: 0.15,
      }),
    );
    for (const [lx, ly, lz] of [
      [-36, 26, -12],
      [-38, 24, 24],
      [-14, 28, -36],
      [18, 27, -36],
      [38, 26, -12],
    ]) {
      const cord = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 24, 6), wainscotMat);
      cord.position.set(lx, ly + 12, lz);
      const sock = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.85, 1.4, 10), brassMat);
      sock.position.set(lx, ly + 0.5, lz);
      const bulb = new THREE.Mesh(new THREE.SphereGeometry(1.15, 12, 10), bulbMat);
      bulb.position.set(lx, ly - 0.9, lz);
      group.add(cord, sock, bulb);
    }

    const cafeGlow = new THREE.PointLight(0xffb56b, 200, 95, 1.6);
    cafeGlow.position.set(-34, 18, 8);
    group.add(cafeGlow);

    const applyTheme = (theme: ThemeMode) => {
      if (theme === "light") {
        winGlowMat.color.setHex(0xe8eef4);
        bulbMat.emissiveIntensity = 0.85;
        cafeGlow.intensity = 90;
      } else {
        winGlowMat.color.setHex(0x161d2a);
        bulbMat.emissiveIntensity = 2.2;
        cafeGlow.intensity = 220;
      }
    };

    const update = (t: number, energy: number, reducedMotion: boolean) => {
      const m = reducedMotion ? 0 : 1;
      bulbMat.emissiveIntensity =
        (this.theme === "light" ? 0.85 : 2.15) + Math.sin(t * 3.1) * 0.12 * m + energy * 0.35;
    };

    return { id: "cafe", group, update, applyTheme };
  }

  public setBackdrop(id: BackdropId): void {
    if (id === this.activeId) return;
    this.bundles[this.activeId].group.visible = false;
    this.activeId = id;
    this.bundles[this.activeId].group.visible = true;
    this.bundles[this.activeId].applyTheme(this.theme);
  }

  public setTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.applyThemeAll();
  }

  private applyThemeAll(): void {
    for (const id of Object.keys(this.bundles) as BackdropId[]) {
      this.bundles[id].applyTheme(this.theme);
    }
  }

  public getLightingConfig(): LightingConfig {
    const isLight = this.theme === "light";
    const keyBase = {
      whiteKey: isLight ? 0xfcfaf4 : 0xefeae0,
      blackKey: isLight ? 0x181817 : 0x141413,
      rhWhite: isLight ? 0xd8a84a : 0xf0c263,
      rhBlack: isLight ? 0xe8c16c : 0xf6d383,
      lhWhite: isLight ? 0x6f7e8d : 0x889cb0,
      lhBlack: isLight ? 0x8da0b2 : 0xa4b8cc,
      userKey: isLight ? 0x141413 : 0xf7f5ef,
      rhRing: isLight ? 0xc9932c : 0xffcf6e,
      lhRing: isLight ? 0x4f6172 : 0x99b3cb,
      ringOpacity: isLight ? 0.9 : 0.95,
    };

    switch (this.activeId) {
      case "living_room":
        return {
          ...keyBase,
          bg: isLight ? 0xebe4d8 : 0x1e1915,
          fogColor: isLight ? 0xebe4d8 : 0x1e1915,
          fogNear: 78,
          fogFar: 175,
          ambient: isLight ? 0.56 : 0.34,
          hemiSky: isLight ? 0xfff8eb : 0xffd9b0,
          hemiGround: isLight ? 0x8d7254 : 0x2c2017,
          hemiIntensity: isLight ? 0.92 : 0.62,
          keyColor: isLight ? 0xfff3de : 0xffddb5,
          keyIntensity: isLight ? 1.85 : 2.15,
          rimColor: isLight ? 0xdfeaf5 : 0xc2d1e8,
          rimIntensity: isLight ? 0.65 : 0.9,
          fillColor: isLight ? 0xffe9c7 : 0xffb370,
          fillIntensity: isLight ? 0.55 : 0.52,
          pianoCase: 0x171514,
          pianoCaseRough: 0.22,
          benchLeather: 0x221c18,
          exposure: isLight ? 1.04 : 1.08,
        };
      case "rooftop":
        return {
          ...keyBase,
          bg: isLight ? 0x7392b8 : 0x0c1428,
          fogColor: isLight ? 0x7e9bc0 : 0x0e1830,
          fogNear: 90,
          fogFar: 220,
          ambient: isLight ? 0.5 : 0.32,
          hemiSky: isLight ? 0xdbe9f8 : 0x4b6ba8,
          hemiGround: isLight ? 0x4b525c : 0x161b26,
          hemiIntensity: isLight ? 0.9 : 0.66,
          keyColor: isLight ? 0xfff6e8 : 0xffdfb0,
          keyIntensity: isLight ? 1.9 : 2.1,
          rimColor: isLight ? 0xd4e6ff : 0x9ec0f2,
          rimIntensity: isLight ? 0.78 : 1.25,
          fillColor: isLight ? 0xe5eef8 : 0x6c8bbd,
          fillIntensity: isLight ? 0.5 : 0.55,
          pianoCase: 0x141518,
          pianoCaseRough: 0.2,
          benchLeather: 0x1d1e22,
          exposure: isLight ? 1.04 : 1.12,
        };
      case "studio":
        return {
          ...keyBase,
          bg: isLight ? 0xdad5cc : 0x141619,
          fogColor: isLight ? 0xdad5cc : 0x141619,
          fogNear: 78,
          fogFar: 175,
          ambient: isLight ? 0.52 : 0.32,
          hemiSky: isLight ? 0xf8f3eb : 0xffe4c4,
          hemiGround: isLight ? 0x6c5e50 : 0x1c1e22,
          hemiIntensity: isLight ? 0.85 : 0.58,
          keyColor: isLight ? 0xfff5e6 : 0xffe1b8,
          keyIntensity: isLight ? 1.9 : 2.35,
          rimColor: isLight ? 0xd8e4f2 : 0x9fbce0,
          rimIntensity: isLight ? 0.68 : 1.15,
          fillColor: isLight ? 0xf4e4d0 : 0xffb36c,
          fillIntensity: isLight ? 0.52 : 0.45,
          pianoCase: 0x161617,
          pianoCaseRough: 0.21,
          benchLeather: 0x1f1e1d,
          exposure: isLight ? 1.04 : 1.1,
        };
      case "cafe":
        return {
          ...keyBase,
          bg: isLight ? 0xd9cbb8 : 0x1a1310,
          fogColor: isLight ? 0xd9cbb8 : 0x1a1310,
          fogNear: 75,
          fogFar: 175,
          ambient: isLight ? 0.52 : 0.34,
          hemiSky: isLight ? 0xfff3de : 0xffcfa0,
          hemiGround: isLight ? 0x6e543e : 0x261a14,
          hemiIntensity: isLight ? 0.82 : 0.58,
          keyColor: isLight ? 0xfff1d6 : 0xffc882,
          keyIntensity: isLight ? 1.85 : 2.25,
          rimColor: isLight ? 0xe0e8f0 : 0xb2c9e6,
          rimIntensity: isLight ? 0.6 : 0.95,
          fillColor: isLight ? 0xf7dfc0 : 0xffaa5c,
          fillIntensity: isLight ? 0.58 : 0.5,
          pianoCase: 0x181412,
          pianoCaseRough: 0.22,
          benchLeather: 0x241914,
          exposure: isLight ? 1.04 : 1.1,
        };
      case "concert":
      default:
        return {
          ...keyBase,
          bg: isLight ? 0xe8e1d5 : 0x120d10,
          fogColor: isLight ? 0xe8e1d5 : 0x120d10,
          fogNear: 78,
          fogFar: 185,
          ambient: isLight ? 0.5 : 0.34,
          hemiSky: isLight ? 0xfffaf0 : 0xf7e8d6,
          hemiGround: isLight ? 0x8d8274 : 0x24181a,
          hemiIntensity: isLight ? 0.82 : 0.6,
          keyColor: isLight ? 0xfff4e0 : 0xffebc9,
          keyIntensity: isLight ? 1.9 : 2.45,
          rimColor: isLight ? 0xdbe4f0 : 0xc6d5ed,
          rimIntensity: isLight ? 0.72 : 1.2,
          fillColor: isLight ? 0xf7ead8 : 0xe3b996,
          fillIntensity: isLight ? 0.54 : 0.48,
          pianoCase: 0x161515,
          pianoCaseRough: 0.2,
          benchLeather: 0x1d1a19,
          exposure: isLight ? 1.05 : 1.12,
        };
    }
  }

  public update(timeSec: number, energy: number, reducedMotion: boolean): void {
    this.bundles[this.activeId].update(timeSec, energy, reducedMotion, this.theme);
  }

  public dispose(): void {
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
  }
}
