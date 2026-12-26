/**
 * Five hand-drawn wax-crayon Nano Banana illustrated room plates & matte storybook
 * lighting configs tuned for the 4 curated static camera angles
 * (`Stage`, `Hands`, `Overhead`, `Side`).
 *
 * With 360° orbiting removed, the 3D curved cylinder cyclorama is replaced by
 * crisp distortion-free 2D background compositing (`raccoonPainterlyLayer.ts`),
 * while Three.js renders the matte wax-crayon 88-key grand piano and soft
 * grounded shadows on an invisible `ShadowMaterial` catcher.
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
  floorBase: string;
  floorA: string;
  floorB: string;
  floorSeam: string;
  particleColor: string;
  shadowOpacity: number;
}

export interface StaticBackdropMeta {
  /** Horizontal focal crop anchor [0..1] for Stage (`-X` looking right). */
  stageFocusX: number;
  /** Vertical focal crop anchor [0..1] for Stage. */
  stageFocusY: number;
  /** Horizontal focal crop anchor [0..1] for Side (kept un-mirrored so signage reads LTR!). */
  sideFocusX: number;
  /** Vertical focal crop anchor [0..1] for Side. */
  sideFocusY: number;
  /** Dark-theme tint alpha over the painting. */
  darkVeil: number;
  /** Light-theme lift alpha over the painting. */
  lightVeil: number;
  /** Warm spotlight cone tint (RGB comma tuple). */
  spotRgb: string;
  /** Particle color hex. */
  particleHex: string;
}

export const STATIC_BACKDROP_META: Record<BackdropId, StaticBackdropMeta> = {
  concert: {
    stageFocusX: 0.46,
    stageFocusY: 0.44,
    sideFocusX: 0.54,
    sideFocusY: 0.44,
    darkVeil: 0.16,
    lightVeil: 0.05,
    spotRgb: "255, 228, 172",
    particleHex: "#ffe4a4",
  },
  living_room: {
    stageFocusX: 0.46,
    stageFocusY: 0.46,
    sideFocusX: 0.56,
    sideFocusY: 0.46,
    darkVeil: 0.18,
    lightVeil: 0.03,
    spotRgb: "255, 222, 162",
    particleHex: "#ffdc9c",
  },
  rooftop: {
    stageFocusX: 0.5,
    stageFocusY: 0.36,
    sideFocusX: 0.46,
    sideFocusY: 0.36,
    darkVeil: 0.14,
    lightVeil: 0.07,
    spotRgb: "212, 226, 255",
    particleHex: "#fff2c2",
  },
  studio: {
    stageFocusX: 0.38,
    stageFocusY: 0.42,
    sideFocusX: 0.44,
    sideFocusY: 0.42,
    darkVeil: 0.18,
    lightVeil: 0.04,
    spotRgb: "255, 218, 158",
    particleHex: "#ffd694",
  },
  cafe: {
    stageFocusX: 0.48,
    stageFocusY: 0.42,
    sideFocusX: 0.54,
    sideFocusY: 0.42,
    darkVeil: 0.2,
    lightVeil: 0.05,
    spotRgb: "255, 212, 148",
    particleHex: "#ffd08a",
  },
};

const FLOOR_PALETTES: Record<
  BackdropId,
  { base: string; a: string; b: string; seam: string }
> = {
  concert: { base: "#3b2519", a: "#4f3222", b: "#311e14", seam: "#180d08" },
  living_room: { base: "#8f6948", a: "#a47a55", b: "#815d3e", seam: "#4e3622" },
  rooftop: { base: "#2a303b", a: "#343b48", b: "#232833", seam: "#151821" },
  studio: { base: "#6c533c", a: "#7c5f46", b: "#5e4733", seam: "#38291d" },
  cafe: { base: "#4c3524", a: "#5c402c", b: "#422d1e", seam: "#20150e" },
};

export class RaccoonEnvironmentManager {
  private readonly shadowCatcher: THREE.Mesh;
  private readonly shadowMat: THREE.ShadowMaterial;
  private activeId: BackdropId = "concert";
  private theme: ThemeMode = "dark";
  private angle: CameraAngle = "stage";

  constructor(scene: THREE.Scene) {
    this.shadowMat = new THREE.ShadowMaterial({ opacity: 0.34 });
    this.shadowCatcher = new THREE.Mesh(
      new THREE.PlaneGeometry(140, 140),
      this.shadowMat,
    );
    this.shadowCatcher.rotation.x = -Math.PI / 2;
    this.shadowCatcher.position.y = FLOOR_Y;
    this.shadowCatcher.receiveShadow = true;
    scene.add(this.shadowCatcher);
  }

  public setBackdrop(id: BackdropId): void {
    this.activeId = id;
    this.syncShadowOpacity();
  }

  public setTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.syncShadowOpacity();
  }

  public setAngle(angle: CameraAngle): void {
    this.angle = angle;
    this.syncShadowOpacity();
  }

  private syncShadowOpacity(): void {
    // Grounded piano shadow under Stage/Side/Overhead; clean in Hands close-up
    if (this.angle === "hands") {
      this.shadowMat.opacity = 0.0;
    } else if (this.angle === "overhead") {
      this.shadowMat.opacity = this.theme === "light" ? 0.32 : 0.44;
    } else {
      this.shadowMat.opacity = this.theme === "light" ? 0.24 : 0.34;
    }
  }

  public getLightingConfig(): LightingConfig {
    const isLight = this.theme === "light";
    const pal = FLOOR_PALETTES[this.activeId];
    const meta = STATIC_BACKDROP_META[this.activeId];
    // Soft wax-crayon storybook key palette: white/black keys let Nano Banana textures shine directly
    const keyBase = {
      whiteKey: 0xffffff,
      blackKey: 0xded8d4,
      rhWhite: 0xf5be41,
      rhBlack: 0xffd66b,
      lhWhite: 0x6d9ec7,
      lhBlack: 0x8fbce0,
      userKey: isLight ? 0x3b3230 : 0xfaf0d8,
      rhRing: 0xf2ae2e,
      lhRing: 0x5d8eb8,
      ringOpacity: isLight ? 0.65 : 0.72,
      floorBase: pal.base,
      floorA: pal.a,
      floorB: pal.b,
      floorSeam: pal.seam,
      particleColor: meta.particleHex,
      shadowOpacity: this.shadowMat.opacity,
    };

    // Matte storybook illumination (no harsh specular or crushed blacks)
    switch (this.activeId) {
      case "living_room":
        return {
          ...keyBase,
          ambient: isLight ? 0.85 : 0.76,
          hemiSky: 0xfff4e0,
          hemiGround: 0x8b6e52,
          hemiIntensity: isLight ? 0.68 : 0.58,
          keyColor: 0xfff2d8,
          keyIntensity: isLight ? 0.96 : 0.98,
          rimColor: 0xe6edf6,
          rimIntensity: 0.34,
          fillColor: 0xffe4bc,
          fillIntensity: 0.32,
          pianoCase: 0xd8d0c8,
          pianoCaseRough: 0.96,
          benchLeather: 0xdfd4c8,
          exposure: 1.0,
          envIntensity: 0.0,
        };
      case "rooftop":
        return {
          ...keyBase,
          ambient: isLight ? 0.82 : 0.72,
          hemiSky: isLight ? 0xd8e4f6 : 0x8ea4d2,
          hemiGround: 0x363b4b,
          hemiIntensity: isLight ? 0.64 : 0.56,
          keyColor: 0xffebd0,
          keyIntensity: isLight ? 0.94 : 0.98,
          rimColor: 0xb8d0f5,
          rimIntensity: 0.44,
          fillColor: 0xaabbe0,
          fillIntensity: 0.3,
          pianoCase: 0xd2ccd2,
          pianoCaseRough: 0.96,
          benchLeather: 0xd8d0d6,
          exposure: 1.0,
          envIntensity: 0.0,
        };
      case "studio":
        return {
          ...keyBase,
          ambient: isLight ? 0.84 : 0.74,
          hemiSky: 0xfff0da,
          hemiGround: 0x6c543e,
          hemiIntensity: isLight ? 0.66 : 0.58,
          keyColor: 0xffebc8,
          keyIntensity: isLight ? 0.96 : 1.02,
          rimColor: 0xdfe8f2,
          rimIntensity: 0.34,
          fillColor: 0xf7d8b4,
          fillIntensity: 0.3,
          pianoCase: 0xd8cec6,
          pianoCaseRough: 0.96,
          benchLeather: 0xdfd4c8,
          exposure: 1.0,
          envIntensity: 0.0,
        };
      case "cafe":
        return {
          ...keyBase,
          ambient: isLight ? 0.82 : 0.73,
          hemiSky: 0xffe8cc,
          hemiGround: 0x5c4330,
          hemiIntensity: isLight ? 0.64 : 0.56,
          keyColor: 0xffe4bc,
          keyIntensity: isLight ? 0.94 : 1.02,
          rimColor: 0xd4e0ef,
          rimIntensity: 0.36,
          fillColor: 0xf5cfa4,
          fillIntensity: 0.32,
          pianoCase: 0xd6ccc4,
          pianoCaseRough: 0.96,
          benchLeather: 0xddd2c6,
          exposure: 1.0,
          envIntensity: 0.0,
        };
      case "concert":
      default:
        return {
          ...keyBase,
          ambient: isLight ? 0.84 : 0.75,
          hemiSky: 0xfff4e2,
          hemiGround: 0x7a5f4c,
          hemiIntensity: isLight ? 0.68 : 0.58,
          keyColor: 0xfff0d2,
          keyIntensity: isLight ? 0.96 : 1.04,
          rimColor: 0xe2eaf4,
          rimIntensity: 0.38,
          fillColor: 0xf6dfc2,
          fillIntensity: 0.3,
          pianoCase: 0xd8d0c8,
          pianoCaseRough: 0.96,
          benchLeather: 0xdfd4c8,
          exposure: 1.0,
          envIntensity: 0.0,
        };
    }
  }

  public dispose(): void {
    this.shadowCatcher.geometry.dispose();
    this.shadowMat.dispose();
  }
}
