/**
 * Hybrid static-angle wax-crayon storybook stage rendering inside a unified Three.js
 * depth space:
 * - Real 3D Concert Grand Piano textured with seamless Nano Banana wax-crayon surfaces,
 *   matte Lambert shading, chunky backface outer contours, and jittered crayon edges.
 * - Nano Banana wax-crayon raccoon planes positioned in 3D space (blinking head,
 *   animated tail, overhead view) with exact armhole anchors.
 * - Continuous 3D wax-crayon tuxedo sleeves (progressive forearm twist + charcoal
 *   ink contours), tailored 3D French shirt cuffs, and MIT-licensed 25-bone WebXR
 *   `SkinnedMesh` hands upgraded with code-driven anatomical shading, fingernails,
 *   joint creases, 10 knuckle/pad morph targets, and live-skinned ink contours.
 * - Crisp 2D wax-crayon room backdrops (`bgCanvas`) and unifying chalk-fleck +
 *   sketchbook paper-tooth overlay (`fgCanvas`) across 4 curated static angles.
 */

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  KEYBOARD_HALF_WIDTH,
  KEY_BACK_Z,
  PIANO_KEYS,
  type PianoKeyGeometry,
} from "./pianoGeometry";
import {
  FINGER_SPECS_BY_HAND,
  WEBXR_HAND_SCALE,
  WEBXR_WRIST_LOCAL,
  type FingerGeomSpec,
  type HandSide,
  type PianistFrame,
} from "./pianoFingering";
import { enhanceWebXrHandMesh } from "./handRigMesh";
import {
  RaccoonEnvironmentManager,
  type BackdropId,
  type CameraAngle,
} from "./raccoonEnvironments";
import { RaccoonPainterlyLayer } from "./raccoonPainterlyLayer";
import type { ThemeMode } from "../types";

const FINGER_NAMES_BY_HAND: Record<HandSide, readonly [string, string, string, string, string]> = {
  LH: ["pinky-finger", "ring-finger", "middle-finger", "index-finger", "thumb"],
  RH: ["thumb", "index-finger", "middle-finger", "ring-finger", "pinky-finger"],
};

interface WebXrHandRig {
  root: THREE.Group;
  bones: Map<string, THREE.Object3D>;
  skinnedMesh: THREE.SkinnedMesh | null;
  ready: boolean;
}

interface ArmRig {
  side: HandSide;
  sleeve: SmoothSleeveMesh;
  shoulderCap: THREE.Group;
  wristCuff: THREE.Group;
  palmGroup: THREE.Group;
  hand: WebXrHandRig;
}

/**
 * Continuous parallel-transport spline-deformed wax-crayon tuxedo sleeve with
 * progressive forearm pronation/supination twist and linked charcoal `BackSide`
 * ink contour mesh.
 */
class SmoothSleeveMesh {
  public readonly mesh: THREE.Mesh;
  public readonly contourMesh: THREE.Mesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly contourGeo: THREE.BufferGeometry;
  private readonly positions: Float32Array;
  private readonly contourPositions: Float32Array;
  private readonly rings = 22;
  private readonly radial = 16;
  private readonly p0 = new THREE.Vector3();
  private readonly p1 = new THREE.Vector3();
  private readonly p2 = new THREE.Vector3();
  private readonly p3 = new THREE.Vector3();
  private readonly curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ]);
  private readonly pt = new THREE.Vector3();
  private readonly tan = new THREE.Vector3();
  private readonly norm = new THREE.Vector3();
  private readonly binorm = new THREE.Vector3();
  private readonly prevTan = new THREE.Vector3();
  private readonly rotQ = new THREE.Quaternion();
  private readonly twistQ = new THREE.Quaternion();
  private readonly twistN = new THREE.Vector3();
  private readonly twistB = new THREE.Vector3();
  private readonly refVec = new THREE.Vector3();

  constructor(material: THREE.Material, contourMaterial: THREE.Material) {
    const vertCount = (this.rings + 1) * (this.radial + 1);
    this.positions = new Float32Array(vertCount * 3);
    this.contourPositions = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const indices: number[] = [];

    for (let i = 0; i <= this.rings; i++) {
      for (let j = 0; j <= this.radial; j++) {
        const idx = i * (this.radial + 1) + j;
        uvs[idx * 2] = (j / this.radial) * 2.0;
        uvs[idx * 2 + 1] = (i / this.rings) * 2.6;
      }
    }
    for (let i = 0; i < this.rings; i++) {
      for (let j = 0; j < this.radial; j++) {
        const a = i * (this.radial + 1) + j;
        const b = a + this.radial + 1;
        indices.push(a, a + 1, b);
        indices.push(a + 1, b + 1, b);
      }
    }

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    this.geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geometry.setIndex(indices);
    this.mesh = new THREE.Mesh(this.geometry, material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;

    this.contourGeo = new THREE.BufferGeometry();
    this.contourGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(this.contourPositions, 3),
    );
    this.contourGeo.setIndex(indices);
    this.contourMesh = new THREE.Mesh(this.contourGeo, contourMaterial);
    this.contourMesh.castShadow = false;
    this.contourMesh.receiveShadow = false;
    this.contourMesh.frustumCulled = false;
  }

  public update(
    chestInside: THREE.Vector3,
    shoulderWorld: THREE.Vector3,
    elbowWorld: THREE.Vector3,
    cuffStart: THREE.Vector3,
    forearmRoll: number,
  ): void {
    this.p0.copy(chestInside);
    this.p1.copy(shoulderWorld);
    this.p2.copy(elbowWorld);
    this.p3.copy(cuffStart);
    this.curve.points[0].copy(this.p0);
    this.curve.points[1].copy(this.p1);
    this.curve.points[2].copy(this.p2);
    this.curve.points[3].copy(this.p3);

    this.curve.getTangentAt(0, this.tan).normalize();
    this.prevTan.copy(this.tan);
    this.refVec.set(0, Math.abs(this.tan.y) > 0.9 ? 0 : 1, Math.abs(this.tan.y) > 0.9 ? 1 : 0);
    this.norm.crossVectors(this.tan, this.refVec).normalize();
    this.binorm.crossVectors(this.tan, this.norm).normalize();

    for (let i = 0; i <= this.rings; i++) {
      const t = i / this.rings;
      this.curve.getPointAt(t, this.pt);
      this.curve.getTangentAt(t, this.tan).normalize();

      if (i > 0) {
        this.rotQ.setFromUnitVectors(this.prevTan, this.tan);
        this.norm.applyQuaternion(this.rotQ).normalize();
        this.binorm.crossVectors(this.tan, this.norm).normalize();
        this.prevTan.copy(this.tan);
      }

      // Progressive twist along the forearm matching Taubman pronation/supination
      if (t > 0.52 && Math.abs(forearmRoll) > 1e-4) {
        const u = (t - 0.52) / 0.48;
        const sm = u * u * (3 - 2 * u);
        this.twistQ.setFromAxisAngle(this.tan, sm * forearmRoll * 0.72);
        this.twistN.copy(this.norm).applyQuaternion(this.twistQ);
        this.twistB.copy(this.binorm).applyQuaternion(this.twistQ);
      } else {
        this.twistN.copy(this.norm);
        this.twistB.copy(this.binorm);
      }

      let rX: number;
      let rY: number;
      if (t < 0.28) {
        const u = t / 0.28;
        const s = u * u * (3 - 2 * u);
        rX = 1.54 + (1.28 - 1.54) * s;
        rY = 1.6 + (1.32 - 1.6) * s;
      } else {
        const u = (t - 0.28) / 0.72;
        const s = u * u * (3 - 2 * u);
        rX = 1.28 + (1.04 - 1.28) * s;
        rY = 1.32 + (0.98 - 1.32) * s;
      }

      const inkPad = 0.075;
      for (let j = 0; j <= this.radial; j++) {
        const a = (j / this.radial) * Math.PI * 2;
        const cosA = Math.cos(a);
        const sinA = Math.sin(a);
        const ca = cosA * rX;
        const sa = sinA * rY;
        const caC = cosA * (rX + inkPad);
        const saC = sinA * (rY + inkPad);
        const off = (i * (this.radial + 1) + j) * 3;
        this.positions[off] = this.pt.x + this.twistN.x * ca + this.twistB.x * sa;
        this.positions[off + 1] = this.pt.y + this.twistN.y * ca + this.twistB.y * sa;
        this.positions[off + 2] = this.pt.z + this.twistN.z * ca + this.twistB.z * sa;
        this.contourPositions[off] = this.pt.x + this.twistN.x * caC + this.twistB.x * saC;
        this.contourPositions[off + 1] = this.pt.y + this.twistN.y * caC + this.twistB.y * saC;
        this.contourPositions[off + 2] = this.pt.z + this.twistN.z * caC + this.twistB.z * saC;
      }
    }

    (this.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    this.geometry.computeVertexNormals();
    (this.contourGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.contourGeo.dispose();
  }
}

/**
 * Paint a seamless midnight-indigo wax-crayon wool texture tinted from
 * `piano_crayon_ebony.webp` so the 3D sleeves match `raccoon_stage_body.webp`.
 */
function paintMidnightIndigoCanvas(
  canvas: HTMLCanvasElement,
  ebonyImg: HTMLImageElement | null,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const s = canvas.width;
  if (ebonyImg) {
    ctx.globalCompositeOperation = "source-over";
    ctx.drawImage(ebonyImg, 0, 0, s, s);
    ctx.globalCompositeOperation = "screen";
    ctx.fillStyle = "#2b4172";
    ctx.fillRect(0, 0, s, s);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "rgba(32, 49, 88, 0.34)";
    ctx.fillRect(0, 0, s, s);
  } else {
    ctx.fillStyle = "#2b3e6a";
    ctx.fillRect(0, 0, s, s);
    const rng = makeSeededRng(7331);
    for (let i = 0; i < 650; i++) {
      ctx.fillStyle = rng() > 0.5 ? "rgba(180,200,240,0.06)" : "rgba(16,22,38,0.09)";
      ctx.fillRect(rng() * s, rng() * s, 8 + rng() * 14, 2.5);
    }
  }
}

export interface RaccoonSceneCallbacks {
  onKeyDown?: (midi: number, velocity: number) => void;
  onKeyUp?: (midi: number) => void;
}

interface KeyVisual {
  spec: PianoKeyGeometry;
  pivot: THREE.Group;
  mesh: THREE.Mesh;
  material: THREE.MeshLambertMaterial;
  baseColor: THREE.Color;
  glow: THREE.Mesh;
  glowMat: THREE.MeshBasicMaterial;
}

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Box-project UVs cleanly by dominant face normal so Nano Banana wax-crayon
 * strokes render at consistent storybook scale on Extrude, Box, and Cylinder meshes.
 */
function applyWorldBoxUVs(geo: THREE.BufferGeometry, tileSize: number): void {
  if (!geo.getAttribute("normal")) geo.computeVertexNormals();
  const pos = geo.getAttribute("position");
  const norm = geo.getAttribute("normal");
  const uvs = new Float32Array(pos.count * 2);
  const inv = 1 / Math.max(0.1, tileSize);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const ax = Math.abs(norm.getX(i));
    const ay = Math.abs(norm.getY(i));
    const az = Math.abs(norm.getZ(i));
    if (ax >= ay && ax >= az) {
      uvs[i * 2] = z * inv;
      uvs[i * 2 + 1] = y * inv;
    } else if (ay >= ax && ay >= az) {
      uvs[i * 2] = x * inv;
      uvs[i * 2 + 1] = z * inv;
    } else {
      uvs[i * 2] = x * inv;
      uvs[i * 2 + 1] = y * inv;
    }
  }
  geo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
}

function shiftGeoUVs(geo: THREE.BufferGeometry, ox: number, oy: number): void {
  const uv = geo.getAttribute("uv");
  if (!uv) return;
  for (let i = 0; i < uv.count; i++) {
    uv.setXY(i, uv.getX(i) + ox, uv.getY(i) + oy);
  }
  uv.needsUpdate = true;
}

/**
 * Hand-sketched grainy chalk/crayon smudge oval replacing digital LED key glow.
 */
function createCrayonSmudgeTexture(): THREE.CanvasTexture {
  const size = 96;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;
  const rng = makeSeededRng(4242);

  for (let i = 0; i < 65; i++) {
    const a = rng() * Math.PI * 2;
    const rad = Math.sqrt(rng()) * 28;
    const cx = 48 + Math.cos(a) * rad * 0.9;
    const cy = 48 + Math.sin(a) * rad * 1.15;
    const len = 10 + rng() * 14;
    const ang = -0.35 + (rng() - 0.5) * 0.5;
    ctx.strokeStyle = `rgba(255,255,255,${(0.16 + rng() * 0.24).toFixed(3)})`;
    ctx.lineWidth = 2.4 + rng() * 3.0;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(cx - Math.cos(ang) * len * 0.5, cy - Math.sin(ang) * len * 0.5);
    ctx.lineTo(cx + Math.cos(ang) * len * 0.5, cy + Math.sin(ang) * len * 0.5);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Build deterministic subdivided hand-jittered wax-crayon edge outlines
 * attached directly to the target mesh so moving keys/lid/pedals carry them.
 */
function buildJitteredEdgeGeometry(
  sourceGeo: THREE.BufferGeometry,
  thresholdDeg: number,
  jitterAmp: number,
  seed: number,
): THREE.BufferGeometry {
  const edges = new THREE.EdgesGeometry(sourceGeo, thresholdDeg);
  const src = edges.getAttribute("position");
  const rng = makeSeededRng(seed);
  const pts: number[] = [];
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const dir = new THREE.Vector3();
  const up = new THREE.Vector3();
  const p1 = new THREE.Vector3();
  const p2 = new THREE.Vector3();
  const cur = new THREE.Vector3();
  const prev = new THREE.Vector3();

  for (let i = 0; i < src.count; i += 2) {
    a.fromBufferAttribute(src, i);
    b.fromBufferAttribute(src, i + 1);
    const len = a.distanceTo(b);
    if (len < 1e-4) continue;
    dir.subVectors(b, a).normalize();
    up.set(0, 1, 0);
    if (Math.abs(dir.dot(up)) > 0.88) up.set(1, 0, 0);
    p1.crossVectors(dir, up).normalize();
    p2.crossVectors(dir, p1).normalize();

    const steps = len > 2.4 ? Math.max(2, Math.ceil(len / 2.2)) : 1;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const amp = s === 0 || s === steps ? jitterAmp * 0.42 : jitterAmp;
      cur
        .lerpVectors(a, b, t)
        .addScaledVector(p1, (rng() - 0.5) * 2 * amp)
        .addScaledVector(p2, (rng() - 0.5) * 2 * amp);
      if (s > 0) {
        pts.push(prev.x, prev.y, prev.z, cur.x, cur.y, cur.z);
      }
      prev.copy(cur);
    }
  }
  edges.dispose();
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  return out;
}

// Reusable scratch vectors (zero per-frame allocations)
const _tmpDir = new THREE.Vector3();
const _tmpSide = new THREE.Vector3();
const _tmpBend = new THREE.Vector3();
const _tmpX = new THREE.Vector3();
const _tmpY = new THREE.Vector3();
const _tmpZ = new THREE.Vector3();
const _tmpMat4 = new THREE.Matrix4();
const _tmpKnuckle = new THREE.Vector3();
const _tmpPip = new THREE.Vector3();
const _tmpDip = new THREE.Vector3();
const _tmpTip = new THREE.Vector3();
const _tmpDorsal1 = new THREE.Vector3();
const _tmpDorsal2 = new THREE.Vector3();
const _tmpDorsal3 = new THREE.Vector3();
const _tmpMetaPos = new THREE.Vector3();
const _tmpMidKnuckle = new THREE.Vector3();
const _tmpPalmFwd = new THREE.Vector3();
const _tmpPalmUp = new THREE.Vector3();
const _tmpCupUp = new THREE.Vector3();
const _tmpRollQ = new THREE.Quaternion();
const _tmpCupQ = new THREE.Quaternion();
const _tmpChest = new THREE.Vector3();
const _tmpShoulder = new THREE.Vector3();
const _tmpWrist = new THREE.Vector3();
const _tmpElbow = new THREE.Vector3();
const _tmpCuffStart = new THREE.Vector3();
const _tmpPole = new THREE.Vector3();
const _tmpLocalArmhole = new THREE.Vector3();
const _tmpLocalChest = new THREE.Vector3();
const _tmpColor = new THREE.Color();

/**
 * Orient a real WebXR `SkinnedMesh` hand bone:
 * Verified on both `left.glb` and `right.glb`:
 * - `-Z` points forward from parent joint -> child joint
 * - `+Y` points dorsal (top/back of hand)
 * - `+X` completes right-handed basis
 */
function orientWebXrBone(
  bone: THREE.Object3D | undefined,
  posWorld: THREE.Vector3,
  childWorld: THREE.Vector3,
  dorsalRef: THREE.Vector3,
  scale: number,
): void {
  if (!bone) return;
  _tmpZ.subVectors(posWorld, childWorld);
  if (_tmpZ.lengthSq() < 1e-8) return;
  _tmpZ.normalize();

  _tmpY.copy(dorsalRef).addScaledVector(_tmpZ, -dorsalRef.dot(_tmpZ));
  if (_tmpY.lengthSq() < 1e-6) {
    _tmpY.set(0, 1, 0);
    if (Math.abs(_tmpZ.dot(_tmpY)) > 0.92) _tmpY.set(0, 0, 1);
    _tmpY.addScaledVector(_tmpZ, -_tmpZ.dot(_tmpY));
  }
  _tmpY.normalize();
  _tmpX.crossVectors(_tmpY, _tmpZ).normalize();
  _tmpY.crossVectors(_tmpZ, _tmpX).normalize();

  _tmpMat4.makeBasis(_tmpX, _tmpY, _tmpZ);
  bone.position.copy(posWorld).divideScalar(scale);
  bone.quaternion.setFromRotationMatrix(_tmpMat4);
}

function solveRigidTwoBoneIK(
  root: THREE.Vector3,
  target: THREE.Vector3,
  pole: THREE.Vector3,
  l1: number,
  l2: number,
  outJoint: THREE.Vector3,
): void {
  _tmpDir.subVectors(target, root);
  const rawDist = _tmpDir.length();
  if (rawDist < 1e-4) {
    _tmpBend.copy(pole).normalize();
    outJoint.copy(root).addScaledVector(_tmpBend, l1 * 0.65);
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
  _tmpBend.copy(pole).addScaledVector(_tmpDir, -poleDot);
  if (_tmpBend.lengthSq() < 1e-6) {
    _tmpSide.set(0, 1, 0);
    if (Math.abs(_tmpDir.dot(_tmpSide)) > 0.9) _tmpSide.set(0, 0, 1);
    _tmpBend.crossVectors(_tmpDir, _tmpSide);
  }
  _tmpBend.normalize();

  outJoint
    .copy(root)
    .addScaledVector(_tmpDir, l1 * cosAngle)
    .addScaledVector(_tmpBend, l1 * sinAngle);
}

export class RaccoonPianoScene {
  private readonly container: HTMLElement;
  private readonly callbacks: RaccoonSceneCallbacks;
  private readonly bgCanvas: HTMLCanvasElement;
  private readonly bgCtx: CanvasRenderingContext2D;
  private readonly fgCanvas: HTMLCanvasElement;
  private readonly fgCtx: CanvasRenderingContext2D;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly resizeObserver: ResizeObserver;
  private readonly envManager: RaccoonEnvironmentManager;
  private readonly painterly: RaccoonPainterlyLayer;
  private readonly gltfLoader = new GLTFLoader();

  private readonly ambientLight: THREE.AmbientLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly fillLight: THREE.DirectionalLight;

  private readonly pianoCaseMat: THREE.MeshLambertMaterial;
  private readonly benchMat: THREE.MeshLambertMaterial;
  private readonly sleeveMat: THREE.MeshLambertMaterial;
  private readonly shirtCuffMat: THREE.MeshLambertMaterial;
  private readonly cuffBrassMat: THREE.MeshLambertMaterial;
  private readonly contourMat: THREE.MeshBasicMaterial;
  private readonly keyVisuals: KeyVisual[] = [];
  private readonly keyMeshes: THREE.Mesh[] = [];
  private readonly sustainPedalMesh: THREE.Mesh;
  private readonly textures: THREE.Texture[] = [];
  private readonly outlineGeos: THREE.BufferGeometry[] = [];
  private readonly outlineMats: THREE.LineBasicMaterial[] = [];
  private readonly handSkinTex: THREE.Texture;
  private readonly sleeveCanvas: HTMLCanvasElement;
  private readonly sleeveCanvasTex: THREE.CanvasTexture;

  private readonly raccoonStageGroup: THREE.Group;
  private readonly raccoonBodyPivot: THREE.Group;
  private readonly raccoonHeadPivot: THREE.Group;
  private readonly raccoonTailPivot: THREE.Group;
  private readonly raccoonHeadMat: THREE.MeshBasicMaterial;
  private readonly raccoonHeadOpenTex: THREE.Texture;
  private readonly raccoonHeadBlinkTex: THREE.Texture;
  private readonly raccoonOverheadMesh: THREE.Mesh;
  private readonly raccoonBodyW: number;
  private readonly raccoonBodyH: number;
  private readonly arms: Record<HandSide, ArmRig>;

  private pianoTexturesLoaded = 0;
  private spriteTexturesLoaded = 0;

  private angle: CameraAngle = "stage";
  private backdrop: BackdropId = "concert";
  private theme: ThemeMode = "dark";
  private widthCss = 800;
  private heightCss = 500;

  private readonly camPos = new THREE.Vector3(36.8, 15.6, 5.2);
  private readonly camTarget = new THREE.Vector3(-1.2, 2.4, 6.2);
  private readonly desiredCamPos = new THREE.Vector3(36.8, 15.6, 5.2);
  private readonly desiredCamTarget = new THREE.Vector3(-1.2, 2.4, 6.2);

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private pressedMidi: number | null = null;
  private disposed = false;

  constructor(
    container: HTMLElement,
    initialTheme: ThemeMode,
    initialBackdrop: BackdropId,
    callbacks: RaccoonSceneCallbacks = {},
  ) {
    this.container = container;
    this.callbacks = callbacks;
    this.theme = initialTheme;
    this.backdrop = initialBackdrop;

    this.widthCss = Math.max(1, container.clientWidth);
    this.heightCss = Math.max(1, container.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    // 1. Crisp 2D wax-crayon backdrop canvas (`z-index: 0`)
    this.bgCanvas = document.createElement("canvas");
    this.bgCanvas.className = "raccoon-bg-canvas";
    this.bgCanvas.width = Math.round(this.widthCss * dpr);
    this.bgCanvas.height = Math.round(this.heightCss * dpr);
    this.bgCanvas.setAttribute("aria-hidden", "true");
    this.bgCtx = this.bgCanvas.getContext("2d")!;
    container.appendChild(this.bgCanvas);

    // 2. Transparent Three.js matte wax-crayon Concert Grand Piano (`z-index: 1`)
    this.scene = new THREE.Scene();
    this.envManager = new RaccoonEnvironmentManager(this.scene);
    this.envManager.setTheme(initialTheme);
    this.envManager.setBackdrop(initialBackdrop);
    this.envManager.setAngle(this.angle);
    const lc = this.envManager.getLightingConfig();

    this.camera = new THREE.PerspectiveCamera(39, this.widthCss / this.heightCss, 0.5, 280);
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camTarget);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(this.widthCss, this.heightCss, false);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    const dom = this.renderer.domElement;
    dom.className = "raccoon-canvas";
    dom.setAttribute("aria-label", "Wax crayon illustrated suited raccoon playing an 88-key concert grand piano");
    container.appendChild(dom);

    // 3. Foreground wax-crayon raccoon + articulated human hands + paper tooth (`z-index: 2`)
    this.fgCanvas = document.createElement("canvas");
    this.fgCanvas.className = "raccoon-fg-canvas";
    this.fgCanvas.width = Math.round(this.widthCss * dpr);
    this.fgCanvas.height = Math.round(this.heightCss * dpr);
    this.fgCanvas.setAttribute("aria-hidden", "true");
    this.fgCtx = this.fgCanvas.getContext("2d")!;
    container.appendChild(this.fgCanvas);

    this.painterly = new RaccoonPainterlyLayer();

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

    // Load 4 seamless Nano Banana wax-crayon piano textures
    const loader = new THREE.TextureLoader();
    const loadTex = (url: string, repeat: boolean): THREE.Texture => {
      const tex = loader.load(
        url,
        () => {
          this.pianoTexturesLoaded += 1;
        },
        undefined,
        () => {
          this.pianoTexturesLoaded += 1;
        },
      );
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
      tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
      tex.anisotropy = 4;
      this.textures.push(tex);
      return tex;
    };

    const ebonyTex = loadTex("/stage/piano/piano_crayon_ebony.webp", true);
    const ivoryTex = loadTex("/stage/piano/piano_crayon_ivory.webp", true);
    const woodTex = loadTex("/stage/piano/piano_crayon_wood.webp", true);
    const scoreTex = loadTex("/stage/piano/piano_crayon_score.webp", false);
    const smudgeTex = createCrayonSmudgeTexture();
    this.textures.push(smudgeTex);

    // Midnight-indigo wax-crayon tuxedo sleeve canvas texture (upgraded when ebony loads)
    this.sleeveCanvas = document.createElement("canvas");
    this.sleeveCanvas.width = 256;
    this.sleeveCanvas.height = 256;
    paintMidnightIndigoCanvas(this.sleeveCanvas, null);
    this.sleeveCanvasTex = new THREE.CanvasTexture(this.sleeveCanvas);
    this.sleeveCanvasTex.colorSpace = THREE.SRGBColorSpace;
    this.sleeveCanvasTex.wrapS = THREE.RepeatWrapping;
    this.sleeveCanvasTex.wrapT = THREE.RepeatWrapping;
    this.textures.push(this.sleeveCanvasTex);

    const sleeveTexLoader = new Image();
    sleeveTexLoader.crossOrigin = "anonymous";
    sleeveTexLoader.onload = () => {
      if (this.disposed) return;
      paintMidnightIndigoCanvas(this.sleeveCanvas, sleeveTexLoader);
      this.sleeveCanvasTex.needsUpdate = true;
    };
    sleeveTexLoader.src = "/stage/piano/piano_crayon_ebony.webp";

    // Peach wax-crayon skin swatch shared by both 25-bone WebXR SkinnedMesh hands
    this.handSkinTex = loader.load("/stage/hands_2d/hand_crayon_skin.webp");
    this.handSkinTex.colorSpace = THREE.SRGBColorSpace;
    this.handSkinTex.wrapS = THREE.RepeatWrapping;
    this.handSkinTex.wrapT = THREE.RepeatWrapping;
    this.handSkinTex.repeat.set(1.8, 1.8);
    this.handSkinTex.anisotropy = 4;
    this.textures.push(this.handSkinTex);

    const loadSpriteTex = (url: string): THREE.Texture => {
      const tex = loader.load(
        url,
        () => {
          this.spriteTexturesLoaded += 1;
        },
        undefined,
        () => {
          this.spriteTexturesLoaded += 1;
        },
      );
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      this.textures.push(tex);
      return tex;
    };

    const bodyTex = loadSpriteTex("/stage/character/raccoon_stage_body.webp");
    this.raccoonHeadOpenTex = loadSpriteTex("/stage/character/raccoon_stage_head.webp");
    this.raccoonHeadBlinkTex = loadSpriteTex("/stage/character/raccoon_stage_head_blink.webp");
    const tailTex = loadSpriteTex("/stage/character/raccoon_tail.webp");
    const overheadTex = loadSpriteTex("/stage/character/raccoon_overhead.webp");

    this.pianoCaseMat = new THREE.MeshLambertMaterial({
      map: ebonyTex,
      color: lc.pianoCase,
    });
    this.benchMat = new THREE.MeshLambertMaterial({
      map: ebonyTex,
      color: lc.benchLeather,
    });
    this.sleeveMat = new THREE.MeshLambertMaterial({
      map: this.sleeveCanvasTex,
      color: 0xffffff,
      emissive: new THREE.Color(0x162038),
      emissiveIntensity: 0.28,
    });
    this.shirtCuffMat = new THREE.MeshLambertMaterial({
      color: 0xf4ecdc,
      emissive: new THREE.Color(0x2e261c),
      emissiveIntensity: 0.22,
    });
    this.cuffBrassMat = new THREE.MeshLambertMaterial({
      color: 0xdfb050,
      emissive: new THREE.Color(0x3a2810),
      emissiveIntensity: 0.2,
    });
    this.contourMat = new THREE.MeshBasicMaterial({
      color: 0x1b1615,
      side: THREE.BackSide,
    });

    this.sustainPedalMesh = this.buildGrandPiano(ebonyTex, ivoryTex, woodTex, scoreTex, smudgeTex, lc);

    // Unified 3D Nano Banana wax-crayon raccoon planes (sized harmoniously with 3D hands)
    this.raccoonBodyH = 19.4;
    this.raccoonBodyW = this.raccoonBodyH * 0.7389; // 532/720
    this.raccoonStageGroup = new THREE.Group();
    this.raccoonBodyPivot = new THREE.Group();
    this.raccoonHeadPivot = new THREE.Group();
    this.raccoonTailPivot = new THREE.Group();

    const makeSpriteMat = (map: THREE.Texture) =>
      new THREE.MeshBasicMaterial({
        map,
        transparent: true,
        alphaTest: 0.35,
        side: THREE.DoubleSide,
      });

    const tailH = this.raccoonBodyH * 0.56;
    const tailW = tailH * 0.8929; // 500/560
    const tailMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(tailW, tailH),
      makeSpriteMat(tailTex),
    );
    tailMesh.position.set(-tailW * 0.36, tailH * 0.38, 0);
    this.raccoonTailPivot.position.set(-this.raccoonBodyW * 0.26, -this.raccoonBodyH * 0.08, -0.45);
    this.raccoonTailPivot.add(tailMesh);

    const bodyMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(this.raccoonBodyW, this.raccoonBodyH),
      makeSpriteMat(bodyTex),
    );
    bodyMesh.position.set(this.raccoonBodyW * 0.04, -this.raccoonBodyH * 0.02, 0);
    this.raccoonBodyPivot.add(bodyMesh);

    const headH = this.raccoonBodyH * 0.5;
    const headW = headH * 0.9516; // 609/640
    this.raccoonHeadMat = makeSpriteMat(this.raccoonHeadOpenTex);
    const headMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(headW, headH),
      this.raccoonHeadMat,
    );
    headMesh.position.set(headW * 0.04, headH * 0.36, 0);
    this.raccoonHeadPivot.position.set(-this.raccoonBodyW * 0.01, this.raccoonBodyH * 0.445, 0.35);
    this.raccoonHeadPivot.add(headMesh);

    this.raccoonBodyPivot.add(this.raccoonHeadPivot);
    this.raccoonStageGroup.add(this.raccoonTailPivot, this.raccoonBodyPivot);
    this.scene.add(this.raccoonStageGroup);

    const ovW = 14.5;
    const ovH = ovW / 0.95; // 570/600
    this.raccoonOverheadMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(ovW, ovH),
      makeSpriteMat(overheadTex),
    );
    this.raccoonOverheadMesh.rotation.x = -Math.PI / 2;
    this.raccoonOverheadMesh.visible = false;
    this.scene.add(this.raccoonOverheadMesh);

    // Build 3D tuxedo sleeves + rounded shoulder caps + tailored French cuffs + 25-bone hands
    const buildArmRig = (side: HandSide): ArmRig => {
      const sign = side === "LH" ? -1 : 1;
      const sleeve = new SmoothSleeveMesh(this.sleeveMat, this.contourMat);
      this.scene.add(sleeve.mesh, sleeve.contourMesh);

      const shoulderCap = new THREE.Group();
      const capGeo = new THREE.SphereGeometry(1.48, 16, 12);
      capGeo.scale(1.06, 1.12, 1.0);
      const capMesh = new THREE.Mesh(capGeo, this.sleeveMat);
      capMesh.castShadow = true;
      this.addBackfaceContour(capMesh, 0.08);
      shoulderCap.add(capMesh);
      this.scene.add(shoulderCap);

      const wristCuff = new THREE.Group();
      const sleeveCapGeo = new THREE.CylinderGeometry(1.0, 1.0, 0.58, 22);
      sleeveCapGeo.rotateX(Math.PI / 2);
      sleeveCapGeo.scale(1.12, 1.06, 1.0);
      const sleeveCap = new THREE.Mesh(sleeveCapGeo, this.sleeveMat);
      sleeveCap.position.set(0, -0.04, 1.48);
      sleeveCap.castShadow = true;
      this.addBackfaceContour(sleeveCap, 0.08);

      const cuffBandGeo = new THREE.CylinderGeometry(1.0, 1.0, 1.18, 22);
      cuffBandGeo.rotateX(Math.PI / 2);
      cuffBandGeo.scale(1.02, 0.8, 1.0);
      const cuffBand = new THREE.Mesh(cuffBandGeo, this.shirtCuffMat);
      cuffBand.position.set(0, -0.05, 0.72);
      cuffBand.castShadow = true;
      this.addBackfaceContour(cuffBand, 0.07);

      const cufflink = new THREE.Mesh(
        new THREE.CylinderGeometry(0.15, 0.15, 0.16, 14),
        this.cuffBrassMat,
      );
      cufflink.rotation.z = Math.PI / 2;
      cufflink.position.set(sign * 1.02, -0.05, 0.72);

      // Two tailored gold sleeve buttons on the tuxedo cuff hem lip
      const btnGeo = new THREE.CylinderGeometry(0.1, 0.1, 0.12, 12);
      btnGeo.rotateZ(Math.PI / 2);
      const btn1 = new THREE.Mesh(btnGeo, this.cuffBrassMat);
      btn1.position.set(sign * 1.12, -0.18, 1.38);
      const btn2 = new THREE.Mesh(btnGeo, this.cuffBrassMat);
      btn2.position.set(sign * 1.12, -0.18, 1.6);

      wristCuff.add(sleeveCap, cuffBand, cufflink, btn1, btn2);
      this.scene.add(wristCuff);

      const palmGroup = new THREE.Group();
      palmGroup.rotation.order = "YXZ";
      this.scene.add(palmGroup);

      const handRoot = new THREE.Group();
      this.scene.add(handRoot);

      return {
        side,
        sleeve,
        shoulderCap,
        wristCuff,
        palmGroup,
        hand: { root: handRoot, bones: new Map(), skinnedMesh: null, ready: false },
      };
    };

    this.arms = {
      LH: buildArmRig("LH"),
      RH: buildArmRig("RH"),
    };

    this.loadWebXrHand("LH", "/stage/hands/left.glb");
    this.loadWebXrHand("RH", "/stage/hands/right.glb");

    // Click-to-play keys ONLY (no 360° orbit dragging or wheel zoom)
    dom.addEventListener("pointerdown", this.handlePointerDown);
    window.addEventListener("pointerup", this.handlePointerUp);
    window.addEventListener("pointercancel", this.handlePointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private loadWebXrHand(side: HandSide, url: string): void {
    this.gltfLoader.load(
      url,
      (gltf) => {
        if (this.disposed) return;
        const rig = this.arms[side].hand;
        const sceneRoot = gltf.scene;
        rig.root.scale.setScalar(WEBXR_HAND_SCALE);

        let foundMesh: THREE.SkinnedMesh | null = null;
        sceneRoot.traverse((obj) => {
          if (obj.name) {
            rig.bones.set(obj.name, obj);
          }
          if ((obj as THREE.SkinnedMesh).isSkinnedMesh && !foundMesh) {
            foundMesh = obj as THREE.SkinnedMesh;
          }
        });

        rig.root.add(sceneRoot);
        if (foundMesh) {
          const enhanced = enhanceWebXrHandMesh(foundMesh, side, this.handSkinTex);
          rig.skinnedMesh = enhanced.handMesh;
        }
        rig.ready = rig.bones.has("wrist") && rig.bones.has("middle-finger-tip");
        this.syncReadyAttr();
      },
      undefined,
      (err) => {
        console.error(`Failed to load WebXR hand ${side} (${url}):`, err);
      },
    );
  }

  private syncReadyAttr(): void {
    const ready =
      this.painterly.isReady() &&
      this.pianoTexturesLoaded >= 4 &&
      this.spriteTexturesLoaded >= 5 &&
      this.arms.LH.hand.ready &&
      this.arms.RH.hand.ready;
    this.renderer.domElement.dataset.assetsReady = ready ? "true" : "false";
  }

  private addCrayonOutline(
    target: THREE.Mesh,
    thresholdDeg: number,
    jitterAmp: number,
    colorHex = 0x1c1716,
    opacity = 0.88,
    doubleStroke = true,
    seed = 101,
  ): void {
    const geo1 = buildJitteredEdgeGeometry(target.geometry, thresholdDeg, jitterAmp, seed);
    const mat1 = new THREE.LineBasicMaterial({
      color: colorHex,
      transparent: opacity < 1,
      opacity,
    });
    this.outlineGeos.push(geo1);
    this.outlineMats.push(mat1);
    const line1 = new THREE.LineSegments(geo1, mat1);
    line1.raycast = () => {};
    target.add(line1);

    if (doubleStroke) {
      const geo2 = buildJitteredEdgeGeometry(target.geometry, thresholdDeg, jitterAmp * 1.45, seed + 517);
      const mat2 = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: opacity * 0.42,
      });
      this.outlineGeos.push(geo2);
      this.outlineMats.push(mat2);
      const line2 = new THREE.LineSegments(geo2, mat2);
      line2.position.set(0.04, 0.03, 0.04);
      line2.raycast = () => {};
      target.add(line2);
    }
  }

  /**
   * Seamless welded-normal backface silhouette contour so Box/Extrude meshes
   * gain chunky hand-drawn dark charcoal outlines with zero corner gaps.
   */
  private addBackfaceContour(target: THREE.Mesh, inflate = 0.14): void {
    const geo = target.geometry.clone();
    if (!geo.getAttribute("normal")) geo.computeVertexNormals();
    const pos = geo.getAttribute("position");
    const norm = geo.getAttribute("normal");

    const avg = new Map<string, [number, number, number]>();
    for (let i = 0; i < pos.count; i++) {
      const key = `${Math.round(pos.getX(i) * 100)},${Math.round(pos.getY(i) * 100)},${Math.round(pos.getZ(i) * 100)}`;
      const cur = avg.get(key) ?? [0, 0, 0];
      cur[0] += norm.getX(i);
      cur[1] += norm.getY(i);
      cur[2] += norm.getZ(i);
      avg.set(key, cur);
    }
    for (let i = 0; i < pos.count; i++) {
      const key = `${Math.round(pos.getX(i) * 100)},${Math.round(pos.getY(i) * 100)},${Math.round(pos.getZ(i) * 100)}`;
      const n = avg.get(key)!;
      const l = Math.hypot(n[0], n[1], n[2]) || 1;
      pos.setXYZ(
        i,
        pos.getX(i) + (n[0] / l) * inflate,
        pos.getY(i) + (n[1] / l) * inflate,
        pos.getZ(i) + (n[2] / l) * inflate,
      );
    }
    pos.needsUpdate = true;
    const shell = new THREE.Mesh(geo, this.contourMat);
    shell.raycast = () => {};
    target.add(shell);
  }

  private buildGrandPiano(
    ebonyTex: THREE.Texture,
    ivoryTex: THREE.Texture,
    woodTex: THREE.Texture,
    scoreTex: THREE.Texture,
    smudgeTex: THREE.CanvasTexture,
    lc: ReturnType<RaccoonEnvironmentManager["getLightingConfig"]>,
  ): THREE.Mesh {
    const piano = new THREE.Group();
    this.scene.add(piano);

    const woodBrassMat = new THREE.MeshLambertMaterial({
      map: woodTex,
      color: 0xf4e4c4,
    });
    const spruceMat = new THREE.MeshLambertMaterial({
      map: woodTex,
      color: 0xedd6aa,
    });
    const feltMat = new THREE.MeshLambertMaterial({
      map: ebonyTex,
      color: 0xc24246,
    });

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
    applyWorldBoxUVs(rimGeo, 14);
    const rimMesh = new THREE.Mesh(rimGeo, this.pianoCaseMat);
    rimMesh.position.y = 3.2;
    rimMesh.castShadow = true;
    rimMesh.receiveShadow = true;
    this.addBackfaceContour(rimMesh, 0.16);
    this.addCrayonOutline(rimMesh, 26, 0.04, 0x1c1716, 0.85, true, 11);
    piano.add(rimMesh);

    const boardGeo = new THREE.ExtrudeGeometry(rimShape, { depth: 0.4, bevelEnabled: false });
    boardGeo.rotateX(Math.PI / 2);
    boardGeo.scale(0.92, 1.0, 0.92);
    applyWorldBoxUVs(boardGeo, 16);
    const soundboard = new THREE.Mesh(boardGeo, spruceMat);
    soundboard.position.set(0, 1.8, -1.2);
    soundboard.receiveShadow = true;
    piano.add(soundboard);

    const harpGeo = new THREE.BoxGeometry(40, 0.25, 22);
    applyWorldBoxUVs(harpGeo, 14);
    const harpPlate = new THREE.Mesh(harpGeo, woodBrassMat);
    harpPlate.position.set(-2.5, 2.05, -17.5);
    harpPlate.rotation.y = 0.08;
    this.addCrayonOutline(harpPlate, 28, 0.03, 0x4b331e, 0.55, false, 17);
    piano.add(harpPlate);

    const stringGeo = new THREE.CylinderGeometry(0.055, 0.055, 28, 6);
    stringGeo.rotateX(Math.PI / 2);
    const stringMat = new THREE.MeshBasicMaterial({ color: 0x3b2c1a });
    for (let i = 0; i < 16; i++) {
      const s = new THREE.Mesh(stringGeo, i % 2 === 0 ? woodBrassMat : stringMat);
      s.position.set(-20.5 + i * 2.55, 2.35, -18.5 + i * 0.28);
      s.scale.z = 1.0 - (i / 18) * 0.42;
      s.rotation.y = -0.06;
      piano.add(s);
    }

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
    applyWorldBoxUVs(lidGeo, 15);
    const lidMesh = new THREE.Mesh(lidGeo, this.pianoCaseMat);
    lidMesh.castShadow = true;
    lidMesh.receiveShadow = true;
    this.addBackfaceContour(lidMesh, 0.15);
    this.addCrayonOutline(lidMesh, 26, 0.04, 0x1c1716, 0.86, true, 23);
    lidPivot.add(lidMesh);
    piano.add(lidPivot);

    const stickGeo = new THREE.CylinderGeometry(0.28, 0.23, 29.0, 10);
    applyWorldBoxUVs(stickGeo, 8);
    const stick = new THREE.Mesh(stickGeo, woodBrassMat);
    stick.position.set(17.5, 16.5, -16.0);
    stick.rotation.z = 0.34;
    stick.castShadow = true;
    this.addBackfaceContour(stick, 0.08);
    piano.add(stick);

    const keybedGeo = new THREE.BoxGeometry(56.0, 2.2, 11.4);
    applyWorldBoxUVs(keybedGeo, 12);
    const keybed = new THREE.Mesh(keybedGeo, this.pianoCaseMat);
    keybed.position.set(0, -1.78, -0.4);
    keybed.castShadow = true;
    keybed.receiveShadow = true;
    this.addCrayonOutline(keybed, 25, 0.032, 0x1b1615, 0.85, true, 31);
    piano.add(keybed);

    const cheekGeo = new THREE.BoxGeometry(2.1, 3.2, 8.2);
    applyWorldBoxUVs(cheekGeo, 8);
    const cheekL = new THREE.Mesh(cheekGeo, this.pianoCaseMat);
    cheekL.position.set(-KEYBOARD_HALF_WIDTH - 1.12, 0.35, -0.45);
    cheekL.castShadow = true;
    this.addCrayonOutline(cheekL, 25, 0.025, 0x1b1615, 0.82, true, 37);
    const cheekR = new THREE.Mesh(cheekGeo, this.pianoCaseMat);
    cheekR.position.set(KEYBOARD_HALF_WIDTH + 1.12, 0.35, -0.45);
    cheekR.castShadow = true;
    this.addCrayonOutline(cheekR, 25, 0.025, 0x1b1615, 0.82, true, 41);
    piano.add(cheekL, cheekR);

    const keyslipGeo = new THREE.BoxGeometry(52.8, 0.85, 0.65);
    applyWorldBoxUVs(keyslipGeo, 10);
    const keyslip = new THREE.Mesh(keyslipGeo, this.pianoCaseMat);
    keyslip.position.set(0, -0.85, 3.4);
    this.addCrayonOutline(keyslip, 25, 0.018, 0x1b1615, 0.72, false, 43);
    piano.add(keyslip);

    const nameboardGeo = new THREE.BoxGeometry(52.8, 2.6, 1.3);
    applyWorldBoxUVs(nameboardGeo, 11);
    const nameboard = new THREE.Mesh(nameboardGeo, this.pianoCaseMat);
    nameboard.position.set(0, 1.25, -3.75);
    this.addCrayonOutline(nameboard, 25, 0.028, 0x1b1615, 0.8, true, 47);
    piano.add(nameboard);

    const feltGeo = new THREE.BoxGeometry(52.2, 0.24, 0.28);
    applyWorldBoxUVs(feltGeo, 6);
    const feltStrip = new THREE.Mesh(feltGeo, feltMat);
    feltStrip.position.set(0, 0.14, -3.14);
    piano.add(feltStrip);

    // Music desk proportioned to showcase the landscape open crayon sheet music book
    const deskGeo = new THREE.BoxGeometry(20.4, 8.4, 0.48);
    applyWorldBoxUVs(deskGeo, 9);
    const desk = new THREE.Mesh(deskGeo, this.pianoCaseMat);
    desk.position.set(0, 6.5, -5.2);
    desk.rotation.x = -0.22;
    desk.castShadow = true;
    this.addBackfaceContour(desk, 0.12);
    this.addCrayonOutline(desk, 25, 0.032, 0x1b1615, 0.86, true, 53);
    piano.add(desk);

    const scoreSheet = new THREE.Mesh(
      new THREE.PlaneGeometry(17.2, 7.6),
      new THREE.MeshLambertMaterial({ map: scoreTex }),
    );
    scoreSheet.position.set(0, 6.58, -4.88);
    scoreSheet.rotation.x = -0.22;
    this.addCrayonOutline(scoreSheet, 20, 0.03, 0x3b2c20, 0.78, false, 59);
    piano.add(scoreSheet);

    const logoGeo = new THREE.BoxGeometry(6.2, 0.34, 0.08);
    applyWorldBoxUVs(logoGeo, 5);
    const logo = new THREE.Mesh(logoGeo, woodBrassMat);
    logo.position.set(0, 1.4, -3.08);
    piano.add(logo);

    const legGeo = new THREE.CylinderGeometry(1.45, 0.9, 17.8, 12);
    applyWorldBoxUVs(legGeo, 8);
    const casterGeo = new THREE.CylinderGeometry(0.95, 0.95, 0.9, 10);
    applyWorldBoxUVs(casterGeo, 4);
    for (const [lx, lz] of [
      [-23.0, 0.8],
      [23.0, 0.8],
      [-10.0, -34.0],
    ]) {
      const leg = new THREE.Mesh(legGeo, this.pianoCaseMat);
      leg.position.set(lx, -11.6, lz);
      leg.castShadow = true;
      this.addBackfaceContour(leg, 0.11);
      const caster = new THREE.Mesh(casterGeo, woodBrassMat);
      caster.position.set(lx, -20.75, lz);
      piano.add(leg, caster);
    }

    const lyreGeo = new THREE.BoxGeometry(9.2, 1.8, 1.9);
    applyWorldBoxUVs(lyreGeo, 8);
    const lyreBox = new THREE.Mesh(lyreGeo, this.pianoCaseMat);
    lyreBox.position.set(0, -18.8, -1.8);
    this.addCrayonOutline(lyreBox, 25, 0.025, 0x1b1615, 0.78, false, 67);
    piano.add(lyreBox);

    const pillarGeo = new THREE.CylinderGeometry(0.36, 0.36, 15.8, 10);
    applyWorldBoxUVs(pillarGeo, 8);
    for (const rx of [-2.9, 2.9]) {
      const pillar = new THREE.Mesh(pillarGeo, this.pianoCaseMat);
      pillar.position.set(rx, -10.5, -1.8);
      piano.add(pillar);
    }
    const rodGeo = new THREE.CylinderGeometry(0.11, 0.11, 15.8, 8);
    for (const rodX of [-1.2, 0.0, 1.2]) {
      const rod = new THREE.Mesh(rodGeo, woodBrassMat);
      rod.position.set(rodX, -10.5, -1.8);
      piano.add(rod);
    }

    const pedalGeo = new THREE.BoxGeometry(0.95, 0.28, 3.2);
    applyWorldBoxUVs(pedalGeo, 4);
    const softPedal = new THREE.Mesh(pedalGeo, woodBrassMat);
    softPedal.position.set(-2.3, -18.7, 0.2);
    this.addCrayonOutline(softPedal, 25, 0.012, 0x3b2814, 0.72, false, 71);
    const sostPedal = new THREE.Mesh(pedalGeo, woodBrassMat);
    sostPedal.position.set(0.0, -18.7, 0.2);
    this.addCrayonOutline(sostPedal, 25, 0.012, 0x3b2814, 0.72, false, 73);
    const sustainPedal = new THREE.Mesh(pedalGeo, woodBrassMat);
    sustainPedal.position.set(2.3, -18.7, 0.2);
    this.addCrayonOutline(sustainPedal, 25, 0.012, 0x3b2814, 0.72, false, 79);
    piano.add(softPedal, sostPedal, sustainPedal);

    const bench = new THREE.Group();
    const benchSeatGeo = new THREE.BoxGeometry(27.0, 1.9, 7.8);
    applyWorldBoxUVs(benchSeatGeo, 11);
    const benchSeat = new THREE.Mesh(benchSeatGeo, this.benchMat);
    benchSeat.position.set(0, -8.6, 16.8);
    benchSeat.castShadow = true;
    benchSeat.receiveShadow = true;
    this.addBackfaceContour(benchSeat, 0.12);
    this.addCrayonOutline(benchSeat, 25, 0.03, 0x1b1615, 0.84, true, 83);

    const benchFrameGeo = new THREE.BoxGeometry(25.2, 1.4, 6.8);
    applyWorldBoxUVs(benchFrameGeo, 10);
    const benchFrame = new THREE.Mesh(benchFrameGeo, this.pianoCaseMat);
    benchFrame.position.set(0, -10.2, 16.8);
    this.addCrayonOutline(benchFrame, 25, 0.025, 0x1b1615, 0.78, false, 89);
    bench.add(benchSeat, benchFrame);

    const bLegGeo = new THREE.CylinderGeometry(0.62, 0.45, 10.4, 10);
    applyWorldBoxUVs(bLegGeo, 7);
    for (const [bx, bz] of [
      [-11.2, 13.6],
      [11.2, 13.6],
      [-11.2, 19.8],
      [11.2, 19.8],
    ]) {
      const bLeg = new THREE.Mesh(bLegGeo, this.pianoCaseMat);
      bLeg.position.set(bx, -15.9, bz);
      bLeg.castShadow = true;
      this.addBackfaceContour(bLeg, 0.07);
      bench.add(bLeg);
    }
    piano.add(bench);

    const glowGeo = new THREE.PlaneGeometry(0.96, 1.32);
    glowGeo.rotateX(-Math.PI / 2);

    // 88 unique wax-crayon keys with shifted UVs & crisp charcoal outlines
    for (const spec of PIANO_KEYS) {
      const pivot = new THREE.Group();
      pivot.position.set(spec.centerX, spec.topY, KEY_BACK_Z);

      const baseColor = new THREE.Color(spec.isBlack ? lc.blackKey : lc.whiteKey);
      const material = new THREE.MeshLambertMaterial({
        map: spec.isBlack ? ebonyTex : ivoryTex,
        color: baseColor.clone(),
      });

      const keyGeo = new THREE.BoxGeometry(spec.width, spec.height, spec.length);
      applyWorldBoxUVs(keyGeo, spec.isBlack ? 4.2 : 4.8);
      const krng = makeSeededRng(spec.midi * 97 + 13);
      shiftGeoUVs(keyGeo, krng(), krng());

      const mesh = new THREE.Mesh(keyGeo, material);
      mesh.position.set(0, -spec.height / 2, spec.centerZ - KEY_BACK_Z);
      mesh.castShadow = spec.isBlack;
      mesh.receiveShadow = true;
      mesh.userData = { midi: spec.midi };
      this.addCrayonOutline(
        mesh,
        25,
        0.008,
        spec.isBlack ? 0x161211 : 0x2c2522,
        spec.isBlack ? 0.62 : 0.46,
        false,
        spec.midi * 13 + 7,
      );
      pivot.add(mesh);

      const glowMat = new THREE.MeshBasicMaterial({
        map: smudgeTex,
        color: lc.rhRing,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const glow = new THREE.Mesh(glowGeo, glowMat);
      glow.position.set(0, 0.028, spec.strikeZ - KEY_BACK_Z);
      glow.raycast = () => {};
      pivot.add(glow);

      piano.add(pivot);
      this.keyVisuals.push({ spec, pivot, mesh, material, baseColor, glow, glowMat });
      this.keyMeshes.push(mesh);
    }

    return sustainPedal;
  }

  private applyLightingConfig(): void {
    const lc = this.envManager.getLightingConfig();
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
    this.pianoCaseMat.color.setHex(lc.pianoCase);
    this.benchMat.color.setHex(lc.benchLeather);

    for (const kv of this.keyVisuals) {
      kv.baseColor.setHex(kv.spec.isBlack ? lc.blackKey : lc.whiteKey);
    }
  }

  public setTheme(theme: ThemeMode): void {
    this.theme = theme;
    this.envManager.setTheme(theme);
    this.applyLightingConfig();
  }

  public setBackdrop(backdrop: BackdropId): void {
    this.backdrop = backdrop;
    this.envManager.setBackdrop(backdrop);
    this.applyLightingConfig();
  }

  public setCameraPreset(angle: CameraAngle): void {
    this.angle = angle;
    this.envManager.setAngle(angle);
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
    switch (this.angle) {
      case "hands": {
        const hx = Math.max(-18, Math.min(18, handCenterX));
        this.desiredCamPos.set(hx * 0.45, 17.6, 12.2);
        this.desiredCamTarget.set(hx * 0.65, 0.35, 0.45);
        break;
      }
      case "overhead": {
        this.desiredCamPos.set(0, 41.5, 3.0);
        this.desiredCamTarget.set(0, 0.0, 2.2);
        break;
      }
      case "side": {
        this.desiredCamPos.set(-38.0, 15.0, 10.8);
        this.desiredCamTarget.set(-1.2, 2.0, 5.2);
        break;
      }
      case "stage":
      default: {
        this.desiredCamPos.set(36.8, 15.6, 5.2);
        this.desiredCamTarget.set(-1.2, 2.4, 6.2);
        break;
      }
    }

    const rate = dt >= 1 ? 1 : 1 - Math.exp(-dt * 5.8);
    this.camPos.lerp(this.desiredCamPos, rate);
    this.camTarget.lerp(this.desiredCamTarget, rate);
    this.camera.position.copy(this.camPos);
    this.camera.lookAt(this.camTarget);
    this.camera.updateMatrixWorld(true);
  }

  private updateArm(
    arm: ArmRig,
    pose: PianistFrame["hands"]["LH"],
    chestWorld: THREE.Vector3,
    shoulderWorld: THREE.Vector3,
  ): void {
    const sign = arm.side === "LH" ? -1 : 1;
    const specs = FINGER_SPECS_BY_HAND[arm.side];
    const fingerNames = FINGER_NAMES_BY_HAND[arm.side];

    arm.palmGroup.position.set(pose.palmPos.x, pose.palmPos.y, pose.palmPos.z);
    arm.palmGroup.rotation.set(pose.palmPitch, pose.palmYaw, pose.palmRoll);
    arm.palmGroup.updateMatrixWorld(true);

    // Exact WebXR wrist position matched to scaled S=35.0 middle MCP offset
    _tmpWrist
      .set(WEBXR_WRIST_LOCAL.x, WEBXR_WRIST_LOCAL.y, WEBXR_WRIST_LOCAL.z)
      .applyMatrix4(arm.palmGroup.matrixWorld);

    // Anticipatory elbow flare widens outward ahead of leaps & thumb-under crossings
    _tmpPole.set(sign * (0.76 + pose.elbowFlare * 0.3), -0.32, 0.22).normalize();
    solveRigidTwoBoneIK(shoulderWorld, _tmpWrist, _tmpPole, 8.0, 8.4, _tmpElbow);

    // Rounded tailored shoulder cap hides the sleeve root cleanly on the tuxedo jacket
    arm.shoulderCap.position.copy(shoulderWorld);
    arm.shoulderCap.lookAt(_tmpElbow);

    // Continuous midnight-indigo wax-crayon tuxedo sleeve with progressive forearm roll
    _tmpDir.subVectors(_tmpElbow, _tmpWrist).normalize();
    _tmpCuffStart.copy(_tmpWrist).addScaledVector(_tmpDir, 1.48);
    arm.sleeve.update(chestWorld, shoulderWorld, _tmpElbow, _tmpCuffStart, pose.forearmRoll);

    // Tailored 3D French shirt cuff + tuxedo hem lip hugging the 3D wrist seamlessly
    arm.wristCuff.position.copy(_tmpWrist);
    arm.wristCuff.lookAt(_tmpElbow);
    arm.wristCuff.rotateZ(-pose.forearmRoll * 0.72);

    if (!arm.hand.ready) return;

    const bones = arm.hand.bones;
    const scale = WEBXR_HAND_SCALE;

    _tmpPalmUp.set(0, 1, 0).applyQuaternion(arm.palmGroup.quaternion).normalize();
    _tmpPalmFwd.set(0, 0, -1).applyQuaternion(arm.palmGroup.quaternion).normalize();

    // Subtle visual forearm pronation/supination roll on the wrist bone
    _tmpRollQ.setFromAxisAngle(_tmpPalmFwd, pose.forearmRoll * 0.45);
    const wristUp = _tmpCupUp.copy(_tmpPalmUp).applyQuaternion(_tmpRollQ).normalize();

    const midJoint = pose.fingers[2].joints;
    _tmpMidKnuckle.set(midJoint.knuckle.x, midJoint.knuckle.y, midJoint.knuckle.z);
    orientWebXrBone(bones.get("wrist"), _tmpWrist, _tmpMidKnuckle, wristUp, scale);

    // Drive all 25 bones + transverse palmar arch cupping (`palmCup`)
    for (let i = 0; i < 5; i++) {
      const fName = fingerNames[i];
      const sp: FingerGeomSpec = specs[i];
      const j = pose.fingers[i].joints;

      _tmpKnuckle.set(j.knuckle.x, j.knuckle.y, j.knuckle.z);
      _tmpPip.set(j.pip.x, j.pip.y, j.pip.z);
      _tmpDip.set(j.dip.x, j.dip.y, j.dip.z);
      _tmpTip.set(j.tip.x, j.tip.y, j.tip.z);
      _tmpDorsal1.set(j.dorsal1.x, j.dorsal1.y, j.dorsal1.z);
      _tmpDorsal2.set(j.dorsal2.x, j.dorsal2.y, j.dorsal2.z);
      _tmpDorsal3.set(j.dorsal3.x, j.dorsal3.y, j.dorsal3.z);

      if (sp.isThumb) {
        orientWebXrBone(bones.get("thumb-metacarpal"), _tmpKnuckle, _tmpPip, _tmpDorsal1, scale);
        orientWebXrBone(bones.get("thumb-phalanx-proximal"), _tmpPip, _tmpDip, _tmpDorsal2, scale);
        orientWebXrBone(bones.get("thumb-phalanx-distal"), _tmpDip, _tmpTip, _tmpDorsal3, scale);
        const tipBone = bones.get("thumb-tip");
        if (tipBone) {
          tipBone.position.copy(_tmpTip).divideScalar(scale);
          tipBone.quaternion.copy(bones.get("thumb-phalanx-distal")!.quaternion);
        }
      } else {
        _tmpMetaPos.copy(_tmpWrist).lerp(_tmpKnuckle, 0.33);
        const isRing = fName === "ring-finger";
        const isPinky = fName === "pinky-finger";
        if (isRing || isPinky) {
          // Transverse metacarpal cupping on ulnar side of palm during chords/arpeggios
          const cupAng = sign * pose.palmCup * (isPinky ? 0.14 : 0.08);
          _tmpCupQ.setFromAxisAngle(_tmpPalmFwd, cupAng);
          _tmpCupUp.copy(_tmpPalmUp).applyQuaternion(_tmpCupQ).normalize();
          _tmpMetaPos.addScaledVector(_tmpPalmUp, -pose.palmCup * (isPinky ? 0.16 : 0.08));
          orientWebXrBone(bones.get(`${fName}-metacarpal`), _tmpMetaPos, _tmpKnuckle, _tmpCupUp, scale);
        } else {
          orientWebXrBone(bones.get(`${fName}-metacarpal`), _tmpMetaPos, _tmpKnuckle, _tmpPalmUp, scale);
        }
        orientWebXrBone(bones.get(`${fName}-phalanx-proximal`), _tmpKnuckle, _tmpPip, _tmpDorsal1, scale);
        orientWebXrBone(bones.get(`${fName}-phalanx-intermediate`), _tmpPip, _tmpDip, _tmpDorsal2, scale);
        orientWebXrBone(bones.get(`${fName}-phalanx-distal`), _tmpDip, _tmpTip, _tmpDorsal3, scale);
        const tipBone = bones.get(`${fName}-tip`);
        if (tipBone) {
          tipBone.position.copy(_tmpTip).divideScalar(scale);
          tipBone.quaternion.copy(bones.get(`${fName}-phalanx-distal`)!.quaternion);
        }
      }
    }

    // Drive 10 code-driven anatomical morph targets (`0..4` knuckle curl, `5..9` pad squash)
    const inf = arm.hand.skinnedMesh?.morphTargetInfluences;
    if (inf && inf.length >= 10) {
      for (let fi = 0; fi < 5; fi++) {
        inf[fi] = pose.fingers[fi].knuckleProminence;
        inf[5 + fi] = pose.fingers[fi].padSquash;
      }
    }
  }

  public render(frame: PianistFrame, dt: number, timeSec: number, reducedMotion: boolean): void {
    if (this.disposed) return;
    const lc = this.envManager.getLightingConfig();
    this.syncReadyAttr();

    for (let i = 0; i < this.keyVisuals.length; i++) {
      const kv = this.keyVisuals[i];
      const dep = frame.keyDepressions[i];
      const owner = frame.keyHandOwner[i];
      kv.pivot.rotation.x = dep * kv.spec.maxDipRad;

      if (owner === 1) {
        _tmpColor.setHex(kv.spec.isBlack ? lc.rhBlack : lc.rhWhite);
        kv.material.color.lerpColors(kv.baseColor, _tmpColor, Math.min(1, dep * 1.12));
        kv.glowMat.color.setHex(lc.rhRing);
        kv.glowMat.opacity = Math.min(1, dep * 1.1) * lc.ringOpacity;
      } else if (owner === 2) {
        _tmpColor.setHex(kv.spec.isBlack ? lc.lhBlack : lc.lhWhite);
        kv.material.color.lerpColors(kv.baseColor, _tmpColor, Math.min(1, dep * 1.12));
        kv.glowMat.color.setHex(lc.lhRing);
        kv.glowMat.opacity = Math.min(1, dep * 1.1) * lc.ringOpacity;
      } else if (owner === 3) {
        _tmpColor.setHex(lc.userKey);
        kv.material.color.lerpColors(kv.baseColor, _tmpColor, Math.min(1, dep * 1.12));
        kv.glowMat.color.setHex(lc.rhRing);
        kv.glowMat.opacity = Math.min(1, dep * 1.1) * lc.ringOpacity;
      } else {
        kv.material.color.copy(kv.baseColor);
        kv.glowMat.opacity = 0;
      }
    }

    this.sustainPedalMesh.rotation.x = frame.sustainPedal * 0.24;

    const hx = (frame.hands.LH.palmPos.x + frame.hands.RH.palmPos.x) * 0.5;
    this.updateCameraTargets(hx, dt);

    // Position 3D wax-crayon raccoon planes & resolve connected 3D armhole sockets
    const tx = frame.torsoX;
    const isStageLike = this.angle === "stage" || this.angle === "side";
    const isOverhead = this.angle === "overhead";
    const isSide = this.angle === "side";

    this.raccoonStageGroup.visible = isStageLike;
    this.raccoonOverheadMesh.visible = isOverhead;

    // Update blinking head sprite texture
    const desiredHeadTex =
      frame.blink > 0.42 ? this.raccoonHeadBlinkTex : this.raccoonHeadOpenTex;
    if (this.raccoonHeadMat.map !== desiredHeadTex) {
      this.raccoonHeadMat.map = desiredHeadTex;
      this.raccoonHeadMat.needsUpdate = true;
    }

    const pivotY = -3.0 + frame.torsoBreathY;
    this.raccoonStageGroup.position.set(tx, pivotY, 14.2);
    this.raccoonStageGroup.lookAt(this.camPos.x, pivotY, this.camPos.z);
    this.raccoonStageGroup.scale.set(isSide ? -1 : 1, 1, 1);
    this.raccoonBodyPivot.rotation.z = -(frame.torsoLean - 0.06) * 0.34;
    this.raccoonHeadPivot.rotation.z =
      -((frame.headPitch - 0.22) * 0.45 + frame.headTilt * 0.42);
    this.raccoonTailPivot.rotation.z = frame.tailWag * 0.45;
    this.raccoonStageGroup.updateMatrixWorld(true);

    if (isOverhead) {
      this.raccoonOverheadMesh.position.set(tx, 6.2, 14.4);
      this.raccoonOverheadMesh.rotation.set(
        -Math.PI / 2,
        0,
        frame.headYaw * 0.35 + frame.torsoYaw * 0.25,
      );
    }

    const updateOneArm = (side: HandSide) => {
      const shift = side === "LH" ? frame.shoulderShiftL : frame.shoulderShiftR;
      this.arms[side].shoulderCap.visible = isStageLike;
      if (isStageLike) {
        const isNear = (this.angle === "stage" && side === "RH") || (isSide && side === "LH");
        // Exact armhole sockets on raccoon_stage_body.webp (near slightly forward, far well behind torso)
        _tmpLocalArmhole.set(
          (isNear ? -0.22 : 0.19) * this.raccoonBodyW,
          (isNear ? 0.25 : 0.3) * this.raccoonBodyH + shift * 0.42,
          isNear ? 0.38 : -2.05,
        );
        _tmpLocalChest.set(
          (isNear ? -0.06 : 0.08) * this.raccoonBodyW,
          (isNear ? 0.25 : 0.3) * this.raccoonBodyH + shift * 0.42,
          isNear ? -0.25 : -2.15,
        );
        _tmpShoulder.copy(_tmpLocalArmhole).applyMatrix4(this.raccoonStageGroup.matrixWorld);
        _tmpChest.copy(_tmpLocalChest).applyMatrix4(this.raccoonStageGroup.matrixWorld);
      } else {
        const sign = side === "LH" ? -1 : 1;
        _tmpShoulder.set(tx + sign * 4.55, 1.5 + shift * 0.45, 14.3 - shift * 0.35);
        _tmpChest.set(tx + sign * 2.1, 1.5 + shift * 0.45, 14.5);
      }
      this.updateArm(this.arms[side], frame.hands[side], _tmpChest, _tmpShoulder);
    };

    updateOneArm("LH");
    updateOneArm("RH");

    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    // 1. Background plate (wax-crayon room illustration)
    this.bgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.painterly.drawBackground(
      this.bgCtx,
      this.widthCss,
      this.heightCss,
      this.angle,
      this.backdrop,
      this.theme,
      lc,
    );

    // 2. Unified Three.js render: grand piano + 3D raccoon + 3D sleeves/cuffs + 25-bone hands
    this.renderer.render(this.scene, this.camera);

    // 3. Unifying chalk flecks + cold-press sketchbook paper-tooth multiply pass
    this.fgCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.painterly.drawOverlay(
      this.fgCtx,
      this.widthCss,
      this.heightCss,
      this.backdrop,
      this.theme,
      timeSec,
      reducedMotion,
    );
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
    const hit = this.raycastKey(e.clientX, e.clientY);
    this.pressedMidi = hit ? hit.midi : null;
  };

  private handlePointerUp = (): void => {
    if (this.pressedMidi !== null) {
      const midi = this.pressedMidi;
      this.pressedMidi = null;
      this.callbacks.onKeyDown?.(midi, 0.78);
      window.setTimeout(() => {
        if (!this.disposed) this.callbacks.onKeyUp?.(midi);
      }, 280);
    }
  };

  private handleResize(): void {
    if (this.disposed) return;
    this.widthCss = Math.max(1, this.container.clientWidth);
    this.heightCss = Math.max(1, this.container.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.bgCanvas.width = Math.round(this.widthCss * dpr);
    this.bgCanvas.height = Math.round(this.heightCss * dpr);
    this.fgCanvas.width = Math.round(this.widthCss * dpr);
    this.fgCanvas.height = Math.round(this.heightCss * dpr);

    this.camera.aspect = this.widthCss / this.heightCss;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(this.widthCss, this.heightCss, false);
  }

  public dispose(): void {
    this.disposed = true;
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener("pointerdown", this.handlePointerDown);
    window.removeEventListener("pointerup", this.handlePointerUp);
    window.removeEventListener("pointercancel", this.handlePointerUp);

    this.arms.LH.sleeve.dispose();
    this.arms.RH.sleeve.dispose();
    this.envManager.dispose();

    const disposedMats = new Set<THREE.Material>();
    this.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry?.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (m && !disposedMats.has(m)) {
            disposedMats.add(m);
            m.dispose();
          }
        }
      }
    });
    for (const g of this.outlineGeos) g.dispose();
    for (const m of this.outlineMats) m.dispose();
    for (const tex of this.textures) tex.dispose();
    this.renderer.dispose();

    for (const el of [this.bgCanvas, dom, this.fgCanvas]) {
      if (el.parentElement === this.container) {
        this.container.removeChild(el);
      }
    }
  }
}
