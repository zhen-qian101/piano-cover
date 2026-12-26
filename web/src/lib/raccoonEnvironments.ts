/**
 * Five lush painterly Nano Banana illustrated backdrops mapped onto a curved
 * 3D panoramic cyclorama behind the real 3D grand piano & shadow-receiving
 * stage floor, paired with subtle ambient 3D particles & tuned lighting.
 *
 * Textures are served from `/stage/backdrops/{id}.webp` (1440×810).
 * Both the `Stage` (-X) and `Side` (+X) hemispheres use un-mirrored UVs so
 * text ("ON AIR", "CAFÉ NOCTURNE") always reads cleanly left-to-right.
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
  envIntensity: number;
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
): THREE.CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeRng(seed);

  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  const rows = 12;
  const rowH = size / rows;
  for (let r = 0; r < rows; r++) {
    const y = r * rowH;
    const cols = 3;
    const offset = (r % 2) * (size / (cols * 2));
    for (let k = -1; k <= cols; k++) {
      const x = k * (size / cols) + offset;
      const w = size / cols;
      ctx.fillStyle = rng() > 0.5 ? plankHexA : plankHexB;
      ctx.globalAlpha = 0.44 + rng() * 0.44;
      ctx.fillRect(x, y, w - 1.5, rowH - 1.5);
    }
    ctx.globalAlpha = 0.5;
    ctx.fillStyle = seamHex;
    ctx.fillRect(0, y, size, 1.4);
  }
  ctx.globalAlpha = 1;

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 8);
  return tex;
}

function makeFloorVignetteTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(size / 2, size / 2, size * 0.24, size / 2, size / 2, size * 0.5);
  g.addColorStop(0, "rgba(0,0,0,0)");
  g.addColorStop(0.68, "rgba(0,0,0,0.22)");
  g.addColorStop(1, "rgba(0,0,0,0.62)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeSoftGlowDotTexture(coreRgba: string, edgeRgba: string): THREE.CanvasTexture {
  const size = 64;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  g.addColorStop(0, coreRgba);
  g.addColorStop(0.38, coreRgba);
  g.addColorStop(1, edgeRgba);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Create a curved half-cylinder backdrop panel centered at `centerTheta`
 * viewed from inside (`BackSide`), with U flipped so left-to-right painting
 * orientation & signage never mirror!
 */
function createBackdropArcGeometry(
  radius: number,
  height: number,
  thetaStart: number,
  thetaLength: number,
): THREE.BufferGeometry {
  const geo = new THREE.CylinderGeometry(radius, radius, height, 48, 1, true, thetaStart, thetaLength);
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) {
    uv.setX(i, 1.0 - uv.getX(i));
  }
  uv.needsUpdate = true;
  return geo;
}

interface EnvBundle {
  id: BackdropId;
  group: THREE.Group;
  cyMat: THREE.MeshBasicMaterial;
  floorMat: THREE.MeshStandardMaterial;
  particles: THREE.Points | null;
  particleMat: THREE.PointsMaterial | null;
  update: (t: number, energy: number, reducedMotion: boolean) => void;
  applyTheme: (theme: ThemeMode) => void;
}

export class RaccoonEnvironmentManager {
  private readonly root: THREE.Group;
  private readonly bundles: Record<BackdropId, EnvBundle>;
  private readonly disposables: Array<{ dispose: () => void }> = [];
  private readonly loader = new THREE.TextureLoader();
  private activeId: BackdropId = "concert";
  private theme: ThemeMode = "dark";
  private loadedCount = 0;

  constructor(scene: THREE.Scene) {
    this.root = new THREE.Group();
    scene.add(this.root);

    this.bundles = {
      concert: this.buildSceneBundle("concert", 101, "#3b2519", "#4f3222", "#311e14", "#180d08", 0xffe0a0, 0x4b1a22),
      living_room: this.buildSceneBundle("living_room", 202, "#8f6948", "#a47a55", "#815d3e", "#4e3622", 0xffd594, 0x8e6b4a),
      rooftop: this.buildSceneBundle("rooftop", 303, "#2a303b", "#343b48", "#232833", "#151821", 0xfef2d0, 0x222834),
      studio: this.buildSceneBundle("studio", 404, "#6c533c", "#7c5f46", "#5e4733", "#38291d", 0xffcf88, 0x564332),
      cafe: this.buildSceneBundle("cafe", 505, "#4c3524", "#5c402c", "#422d1e", "#20150e", 0xffca7a, 0x3b281c),
    };

    for (const id of Object.keys(this.bundles) as BackdropId[]) {
      const b = this.bundles[id];
      b.group.visible = id === this.activeId;
      this.root.add(b.group);
    }
    this.applyThemeAll();
  }

  public isReady(): boolean {
    return this.loadedCount >= 5;
  }

  private track<T extends { dispose: () => void }>(res: T): T {
    this.disposables.push(res);
    return res;
  }

  private buildSceneBundle(
    id: BackdropId,
    seed: number,
    floorBase: string,
    floorA: string,
    floorB: string,
    floorSeam: string,
    particleColor: number,
    rugFallbackHex: number,
  ): EnvBundle {
    const group = new THREE.Group();

    // Load lush Nano Banana 1440×810 painterly backdrop WebP
    const tex = this.loader.load(
      `/stage/backdrops/${id}.webp`,
      () => {
        this.loadedCount += 1;
      },
      undefined,
      () => {
        this.loadedCount += 1;
      },
    );
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    this.track(tex);

    const cyMat = this.track(
      new THREE.MeshBasicMaterial({
        map: tex,
        color: new THREE.Color(0xffffff),
        side: THREE.BackSide,
        fog: false,
      }),
    );

    // Two seamless un-mirrored panoramic curved arcs so BOTH Stage (-X) and Side (+X)
    // frame crisp painterly artwork directly behind the piano with readable signage!
    // Center of Stage sightline from (32.8,16.8,2.2) -> (-1.5,2.2,6.2) hits theta ~ 1.54π
    const arcRadius = 64;
    const arcHeight = 52;
    const arcCenterY = FLOOR_Y + 12.5;
    const stageArcGeo = this.track(createBackdropArcGeometry(arcRadius, arcHeight, Math.PI * 1.04, Math.PI * 1.02));
    const stageArc = new THREE.Mesh(stageArcGeo, cyMat);
    stageArc.position.y = arcCenterY;
    group.add(stageArc);

    const sideArcGeo = this.track(createBackdropArcGeometry(arcRadius, arcHeight, Math.PI * 0.04, Math.PI * 1.02));
    const sideArc = new THREE.Mesh(sideArcGeo, cyMat);
    sideArc.position.y = arcCenterY;
    group.add(sideArc);

    // Rich 3D hardwood / slate floor receiving real shadows from grand piano & raccoon!
    const floorTex = this.track(makeWoodFloorTexture(floorBase, floorA, floorB, floorSeam, seed));
    const floorMat = this.track(
      new THREE.MeshStandardMaterial({
        map: floorTex,
        color: rugFallbackHex > 0 ? 0xffffff : 0xffffff,
        roughness: id === "rooftop" ? 0.68 : 0.56,
        metalness: id === "rooftop" ? 0.08 : 0.04,
      }),
    );
    const floor = new THREE.Mesh(new THREE.CircleGeometry(arcRadius + 2, 48), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = FLOOR_Y;
    floor.receiveShadow = true;
    group.add(floor);

    const vigTex = this.track(makeFloorVignetteTexture());
    const vigMat = this.track(
      new THREE.MeshBasicMaterial({
        map: vigTex,
        transparent: true,
        depthWrite: false,
      }),
    );
    const vigFloor = new THREE.Mesh(new THREE.CircleGeometry(arcRadius + 2, 48), vigMat);
    vigFloor.rotation.x = -Math.PI / 2;
    vigFloor.position.y = FLOOR_Y + 0.04;
    group.add(vigFloor);

    // Subtle soft glowing 3D bokeh dust motes / stars drifting in depth
    let particles: THREE.Points | null = null;
    let particleMat: THREE.PointsMaterial | null = null;
    const count = id === "rooftop" ? 160 : id === "concert" || id === "cafe" ? 95 : 50;
    const pos = new Float32Array(count * 3);
    const rng = makeRng(seed + 77);
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (rng() - 0.5) * 78;
      pos[i * 3 + 1] = id === "rooftop" ? 6 + rng() * 34 : FLOOR_Y + 8 + rng() * 44;
      pos[i * 3 + 2] = (rng() - 0.5) * 78 - 4;
    }
    const pGeo = this.track(new THREE.BufferGeometry());
    pGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const pTex = this.track(makeSoftGlowDotTexture("rgba(255,232,175,0.92)", "rgba(255,215,140,0)"));
    particleMat = this.track(
      new THREE.PointsMaterial({
        map: pTex,
        color: particleColor,
        size: id === "rooftop" ? 1.5 : 1.35,
        transparent: true,
        opacity: id === "living_room" || id === "studio" ? 0.28 : 0.58,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    particles = new THREE.Points(pGeo, particleMat);
    group.add(particles);

    const applyTheme = (theme: ThemeMode) => {
      if (theme === "light") {
        // Gentle airy daylight lift so painterly backdrops match light editorial page
        cyMat.color.setHex(id === "rooftop" ? 0xd9e1f0 : 0xffffff);
        floorMat.color.setHex(0xffffff);
        if (particleMat) particleMat.opacity = id === "rooftop" ? 0.22 : 0.28;
      } else {
        // Rich cozy moody cinema tint so spotlighted raccoon & ivory keys pop
        cyMat.color.setHex(id === "living_room" ? 0x9b8e80 : id === "studio" ? 0xa3978c : 0xb8b0a8);
        floorMat.color.setHex(0x888078);
        if (particleMat) particleMat.opacity = id === "rooftop" ? 0.72 : 0.56;
      }
    };

    const update = (t: number, energy: number, reducedMotion: boolean) => {
      if (!particles || !particleMat) return;
      const m = reducedMotion ? 0 : 1;
      particles.position.y = Math.sin(t * 0.25) * 1.1 * m;
      particles.rotation.y = Math.sin(t * 0.08) * 0.07 * m;
      const base =
        this.theme === "light"
          ? id === "rooftop"
            ? 0.22
            : 0.26
          : id === "rooftop"
            ? 0.72
            : 0.54;
      particleMat.opacity = Math.min(0.92, base + energy * 0.24);
    };

    return { id, group, cyMat, floorMat, particles, particleMat, update, applyTheme };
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
          bg: isLight ? 0xded3c1 : 0x1c1510,
          fogColor: isLight ? 0xded3c1 : 0x1c1510,
          fogNear: 95,
          fogFar: 220,
          ambient: isLight ? 0.56 : 0.36,
          hemiSky: isLight ? 0xfff6e8 : 0xffd7ab,
          hemiGround: isLight ? 0x8d6f4f : 0x2a1f16,
          hemiIntensity: isLight ? 0.9 : 0.65,
          keyColor: isLight ? 0xfff1d8 : 0xffd9b0,
          keyIntensity: isLight ? 1.85 : 2.15,
          rimColor: isLight ? 0xdce7f5 : 0xc0d2eb,
          rimIntensity: isLight ? 0.68 : 0.95,
          fillColor: isLight ? 0xffe4bc : 0xffad66,
          fillIntensity: isLight ? 0.56 : 0.54,
          pianoCase: 0x161413,
          pianoCaseRough: 0.16,
          benchLeather: 0x221b17,
          exposure: isLight ? 1.04 : 1.08,
          envIntensity: isLight ? 0.32 : 0.24,
        };
      case "rooftop":
        return {
          ...keyBase,
          bg: isLight ? 0x5c759a : 0x0b1224,
          fogColor: isLight ? 0x5c759a : 0x0b1224,
          fogNear: 100,
          fogFar: 240,
          ambient: isLight ? 0.46 : 0.32,
          hemiSky: isLight ? 0xcadbf2 : 0x5a7bc0,
          hemiGround: isLight ? 0x3b4454 : 0x151a26,
          hemiIntensity: isLight ? 0.85 : 0.72,
          keyColor: isLight ? 0xfff4e2 : 0xffdfb2,
          keyIntensity: isLight ? 1.85 : 2.05,
          rimColor: isLight ? 0xcce0ff : 0x9ac0f7,
          rimIntensity: isLight ? 0.8 : 1.32,
          fillColor: isLight ? 0xdce6f5 : 0x7090c8,
          fillIntensity: isLight ? 0.5 : 0.56,
          pianoCase: 0x141518,
          pianoCaseRough: 0.15,
          benchLeather: 0x1c1e22,
          exposure: isLight ? 1.04 : 1.12,
          envIntensity: isLight ? 0.3 : 0.26,
        };
      case "studio":
        return {
          ...keyBase,
          bg: isLight ? 0xc8b39a : 0x181412,
          fogColor: isLight ? 0xc8b39a : 0x181412,
          fogNear: 95,
          fogFar: 220,
          ambient: isLight ? 0.52 : 0.34,
          hemiSky: isLight ? 0xfff2e0 : 0xffdfb8,
          hemiGround: isLight ? 0x6b533e : 0x1e1916,
          hemiIntensity: isLight ? 0.85 : 0.62,
          keyColor: isLight ? 0xfff2dc : 0xffddb4,
          keyIntensity: isLight ? 1.9 : 2.25,
          rimColor: isLight ? 0xd8e4f2 : 0xa5c0e3,
          rimIntensity: isLight ? 0.68 : 1.08,
          fillColor: isLight ? 0xf7dfc2 : 0xffb16b,
          fillIntensity: isLight ? 0.54 : 0.48,
          pianoCase: 0x161515,
          pianoCaseRough: 0.16,
          benchLeather: 0x201d1a,
          exposure: isLight ? 1.04 : 1.09,
          envIntensity: isLight ? 0.32 : 0.24,
        };
      case "cafe":
        return {
          ...keyBase,
          bg: isLight ? 0xcab8a2 : 0x18120f,
          fogColor: isLight ? 0xcab8a2 : 0x18120f,
          fogNear: 95,
          fogFar: 220,
          ambient: isLight ? 0.5 : 0.34,
          hemiSky: isLight ? 0xfff1db : 0xffcb9c,
          hemiGround: isLight ? 0x664d39 : 0x241913,
          hemiIntensity: isLight ? 0.82 : 0.6,
          keyColor: isLight ? 0xfff0d4 : 0xffc985,
          keyIntensity: isLight ? 1.85 : 2.2,
          rimColor: isLight ? 0xdce6f0 : 0xafc8e8,
          rimIntensity: isLight ? 0.62 : 0.98,
          fillColor: isLight ? 0xf5dcbb : 0xffa85a,
          fillIntensity: isLight ? 0.56 : 0.52,
          pianoCase: 0x171412,
          pianoCaseRough: 0.16,
          benchLeather: 0x231914,
          exposure: isLight ? 1.04 : 1.1,
          envIntensity: isLight ? 0.3 : 0.24,
        };
      case "concert":
      default:
        return {
          ...keyBase,
          bg: isLight ? 0xdcd1c2 : 0x160e10,
          fogColor: isLight ? 0xdcd1c2 : 0x160e10,
          fogNear: 95,
          fogFar: 230,
          ambient: isLight ? 0.5 : 0.36,
          hemiSky: isLight ? 0xfff8ed : 0xfce6cd,
          hemiGround: isLight ? 0x86725f : 0x261717,
          hemiIntensity: isLight ? 0.84 : 0.65,
          keyColor: isLight ? 0xfff2dc : 0xffebc6,
          keyIntensity: isLight ? 1.9 : 2.38,
          rimColor: isLight ? 0xdbe4f0 : 0xc6d5ed,
          rimIntensity: isLight ? 0.72 : 1.18,
          fillColor: isLight ? 0xf7e6d0 : 0xe3b48c,
          fillIntensity: isLight ? 0.54 : 0.5,
          pianoCase: 0x151414,
          pianoCaseRough: 0.15,
          benchLeather: 0x1e1918,
          exposure: isLight ? 1.05 : 1.11,
          envIntensity: isLight ? 0.32 : 0.24,
        };
    }
  }

  public update(timeSec: number, energy: number, reducedMotion: boolean): void {
    this.bundles[this.activeId].update(timeSec, energy, reducedMotion);
  }

  public dispose(): void {
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
  }
}
