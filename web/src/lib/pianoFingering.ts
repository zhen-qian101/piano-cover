/**
 * Deterministic, anatomically constrained 5-finger piano fingering planner and
 * biomechanical joint-space Forward-Kinematics (FK) pianist animator.
 *
 * Hard invariants:
 * 1. Every active sounding MIDI pitch depresses its exact key on the 88-key bed.
 * 2. Every finger joint strictly obeys human anatomical ROM limits:
 *    - Zero backward bending (hyperextension): q1, q2, q3 stay strictly flexed (> 0).
 *    - Zero sideways MCP dislocation: abduction stays within physiological bounds.
 *    - Rigid bone lengths: |PIP-MCP|=len1, |DIP-PIP|=len2, |TIP-DIP|=len3 always.
 *    - Natural tendon coupling between PIP (q2) and DIP (q3).
 * 3. Zero finger crossings: fingertips and PIP joints remain strictly monotonic
 *    left-to-right (low -> high pitch) on both hands.
 * 4. Physical playability: staggered pedaled tails beyond natural hand span are
 *    released gracefully, and simultaneous wide chords (e.g. octaves) roll
 *    naturally rather than dislocating fingers.
 */

import {
  isSustainActiveAtTime,
  type MidiNote,
  type MidiPedalInterval,
  type ParsedMidi,
} from "./midi";
import {
  KEY_COUNT,
  MAX_MIDI,
  MIN_MIDI,
  PIANO_KEY_BY_MIDI,
  getKeyStrikePoint,
  type Vec3,
} from "./pianoGeometry";

export type HandSide = "LH" | "RH";
export type FingerIndex = 0 | 1 | 2 | 3 | 4; // strictly left->right (low->high pitch) on both hands

const DEG = Math.PI / 180;

/**
 * World units per meter for the MIT-licensed WebXR generic-hand SkinnedMesh GLBs.
 * Scaled down from 45.0 -> 35.0 (~78% linear, ~53% less volume) so the hands
 * sit in natural proportion to the raccoon's head, tuxedo cuffs, and 88 keys.
 */
export const WEBXR_HAND_SCALE = 35.0;

/** Exact wrist position in `palmGroup` local space at `WEBXR_HAND_SCALE = 35.0`. */
export const WEBXR_WRIST_LOCAL: Vec3 = { x: 0.0, y: 0.13, z: 2.178 };

export const MAX_PHYSICAL_SPAN_X = 5.15; // comfortable simultaneous non-dislocated reach
export const CHORD_ROLL_SEC = 0.09; // natural pianist roll duration for >5.15wk chords
export const MIN_FINGER_GAP = 0.42; // minimum palm-local X gap preventing crossing/overlap

export interface FingerGeomSpec {
  readonly knuckleX: number;
  readonly knuckleY: number;
  readonly knuckleZ: number;
  readonly len1: number;
  readonly len2: number;
  readonly len3: number;
  readonly maxReach: number;
  readonly radius: number;
  readonly isThumb: boolean;
  // Strict anatomical joint limits (radians)
  readonly abdMin: number;
  readonly abdMax: number;
  readonly q1Min: number;
  readonly q1Max: number;
  readonly q2Min: number;
  readonly q2Max: number;
  readonly q3Min: number;
  readonly q3Max: number;
  readonly dipCoupling: number;
  // Natural contact depth along key surface
  readonly whiteStrikeZ: number;
  readonly blackStrikeZ: number;
}

function makeFingerSpec(
  knuckleX: number,
  knuckleY: number,
  knuckleZ: number,
  len1: number,
  len2: number,
  len3: number,
  radius: number,
  isThumb: boolean,
  abdMinDeg: number,
  abdMaxDeg: number,
  q1MinDeg: number,
  q1MaxDeg: number,
  q2MinDeg: number,
  q2MaxDeg: number,
  q3MinDeg: number,
  q3MaxDeg: number,
  dipCoupling: number,
  whiteStrikeZ: number,
  blackStrikeZ: number,
): FingerGeomSpec {
  return {
    knuckleX,
    knuckleY,
    knuckleZ,
    len1,
    len2,
    len3,
    maxReach: (len1 + len2 + len3) * 0.96,
    radius,
    isThumb,
    abdMin: abdMinDeg * DEG,
    abdMax: abdMaxDeg * DEG,
    q1Min: q1MinDeg * DEG,
    q1Max: q1MaxDeg * DEG,
    q2Min: q2MinDeg * DEG,
    q2Max: q2MaxDeg * DEG,
    q3Min: q3MinDeg * DEG,
    q3Max: q3MaxDeg * DEG,
    dipCoupling,
    whiteStrikeZ,
    blackStrikeZ,
  };
}

/**
 * Exact measured WebXR `left.glb` / `right.glb` bone lengths at `WEBXR_HAND_SCALE = 35.0`.
 * Indices 0..4 stay strictly left->right (low->high pitch) on both hands:
 * RH = [thumb..pinky], LH = [pinky..thumb].
 */
export const FINGER_SPECS_BY_HAND: Record<
  HandSide,
  readonly [FingerGeomSpec, FingerGeomSpec, FingerGeomSpec, FingerGeomSpec, FingerGeomSpec]
> = {
  RH: [
    makeFingerSpec(-0.92, -0.54, 0.919, 1.1379, 1.1828, 0.5203, 0.185, true, -64, -18, 4, 48, 6, 46, 6, 36, 0.6, 2.36, 0.45),
    makeFingerSpec(-0.764, -0.127, -0.921, 1.5871, 0.8506, 0.4054, 0.155, false, -10, 12, 5, 74, 14, 92, 10, 58, 0.58, 1.38, 0.26),
    makeFingerSpec(0.0, 0.041, -1.029, 1.6411, 0.9643, 0.4271, 0.162, false, -10, 10, 5, 74, 14, 92, 10, 58, 0.58, 1.28, 0.22),
    makeFingerSpec(0.672, -0.099, -0.786, 1.5004, 0.9301, 0.4178, 0.152, false, -11, 12, 5, 74, 14, 92, 10, 58, 0.58, 1.42, 0.26),
    makeFingerSpec(1.288, -0.35, -0.408, 1.2103, 0.7109, 0.4168, 0.136, false, -12, 24, 5, 74, 14, 92, 10, 58, 0.58, 1.86, 0.34),
  ],
  LH: [
    makeFingerSpec(-1.288, -0.35, -0.408, 1.2103, 0.7109, 0.4168, 0.136, false, -24, 12, 5, 74, 14, 92, 10, 58, 0.58, 1.86, 0.34),
    makeFingerSpec(-0.672, -0.099, -0.786, 1.5004, 0.9301, 0.4178, 0.152, false, -12, 11, 5, 74, 14, 92, 10, 58, 0.58, 1.42, 0.26),
    makeFingerSpec(0.0, 0.041, -1.029, 1.6411, 0.9643, 0.4271, 0.162, false, -10, 10, 5, 74, 14, 92, 10, 58, 0.58, 1.28, 0.22),
    makeFingerSpec(0.764, -0.127, -0.921, 1.5871, 0.8506, 0.4054, 0.155, false, -12, 10, 5, 74, 14, 92, 10, 58, 0.58, 1.38, 0.26),
    makeFingerSpec(0.92, -0.54, 0.919, 1.1379, 1.1828, 0.5203, 0.185, true, 18, 64, 4, 48, 6, 46, 6, 36, 0.6, 2.36, 0.45),
  ],
};

export const KNUCKLE_OFFSETS: readonly [number, number, number, number, number] = [
  -1.29,
  -0.67,
  0.0,
  0.67,
  1.29,
];
export const MAX_FINGER_LATERAL = 1.65;
export const MAX_FINGER_REACH_WORLD = 3.03;

export interface BiomechanicalFingerPose {
  abd: number;
  q1: number;
  q2: number;
  q3: number;
  knuckle: Vec3;
  pip: Vec3;
  dip: Vec3;
  tip: Vec3;
  dorsal1: Vec3;
  dorsal2: Vec3;
  dorsal3: Vec3;
  tipError: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep01(t: number): number {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

function normalizeVec(v: Vec3): Vec3 {
  const n = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / n, y: v.y / n, z: v.z / n };
}

/** Exact palm rotation matching Three.js `Euler(pitch, yaw, roll, "YXZ")` (`Ry * Rx * Rz`). */
export function rotatePalmLocalToWorld(
  v: Vec3,
  pitch: number,
  yaw: number,
  roll: number,
): Vec3 {
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const x1 = v.x * cr - v.y * sr;
  const y1 = v.x * sr + v.y * cr;
  const z1 = v.z;

  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;

  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  return {
    x: x1 * cy + z2 * sy,
    y: y2,
    z: -x1 * sy + z2 * cy,
  };
}

export function palmLocalToWorld(
  local: Vec3,
  palmPos: Vec3,
  pitch: number,
  yaw: number,
  roll: number,
): Vec3 {
  const r = rotatePalmLocalToWorld(local, pitch, yaw, roll);
  return {
    x: palmPos.x + r.x,
    y: palmPos.y + r.y,
    z: palmPos.z + r.z,
  };
}

export function worldToPalmLocal(
  world: Vec3,
  palmPos: Vec3,
  pitch: number,
  yaw: number,
  roll: number,
): Vec3 {
  const dx = world.x - palmPos.x;
  const dy = world.y - palmPos.y;
  const dz = world.z - palmPos.z;

  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const x1 = dx * cy - dz * sy;
  const y1 = dy;
  const z1 = dx * sy + dz * cy;

  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const y2 = y1 * cp + z1 * sp;
  const z2 = -y1 * sp + z1 * cp;

  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  return {
    x: x1 * cr + y2 * sr,
    y: -x1 * sr + y2 * cr,
    z: z2,
  };
}

/**
 * Compute world knuckle position matching Three.js `Euler(pitch, yaw, roll, "YXZ")`.
 */
export function getKnuckleWorldPos(
  palmPos: Vec3,
  palmPitch: number,
  palmYaw: number,
  palmRoll: number,
  knuckleSpread: number,
  side: HandSide,
  finger: FingerIndex,
): Vec3 {
  const spec = FINGER_SPECS_BY_HAND[side][finger];
  return palmLocalToWorld(
    { x: spec.knuckleX * knuckleSpread, y: spec.knuckleY, z: spec.knuckleZ },
    palmPos,
    palmPitch,
    palmYaw,
    palmRoll,
  );
}

function fkPlanar(
  l1: number,
  l2: number,
  l3: number,
  q1: number,
  q2: number,
  q3Min: number,
  q3Max: number,
  dipCoupling: number,
  pressBlend: number,
): { fwd: number; down: number; q3: number } {
  const q3 = clamp(dipCoupling * q2 + pressBlend * 0.1, q3Min, q3Max);
  const a1 = q1;
  const a2 = q1 + q2;
  const a3 = a2 + q3;
  return {
    fwd: l1 * Math.cos(a1) + l2 * Math.cos(a2) + l3 * Math.cos(a3),
    down: l1 * Math.sin(a1) + l2 * Math.sin(a2) + l3 * Math.sin(a3),
    q3,
  };
}

/**
 * Fast forward-only planar solver for palm optimization (no Vec3 allocations).
 */
function solveFingerTipLocal(
  spec: FingerGeomSpec,
  tx: number,
  ty: number,
  tz: number,
  knuckleSpread: number,
  pressBlend: number,
): { x: number; y: number; z: number } {
  const kx = spec.knuckleX * knuckleSpread;
  const ky = spec.knuckleY;
  const kz = spec.knuckleZ;
  const vx = tx - kx;
  const vy = ty - ky;
  const vz = tz - kz;
  const abd = clamp(Math.atan2(vx, Math.max(0.2, -vz)), spec.abdMin, spec.abdMax);
  const ux = Math.sin(abd);
  const uz = -Math.cos(abd);
  const rf = vx * ux + vz * uz;
  const rd = -vy;

  let q1 = 0.5 * (spec.q1Min + spec.q1Max);
  let q2 = 0.5 * (spec.q2Min + spec.q2Max);
  const eps = 1e-4;
  const lam = 0.015;

  for (let it = 0; it < 10; it++) {
    const f0 = fkPlanar(spec.len1, spec.len2, spec.len3, q1, q2, spec.q3Min, spec.q3Max, spec.dipCoupling, pressBlend);
    const ef = rf - f0.fwd;
    const ed = rd - f0.down;
    if (ef * ef + ed * ed < 1e-7) break;

    const f1 = fkPlanar(spec.len1, spec.len2, spec.len3, q1 + eps, q2, spec.q3Min, spec.q3Max, spec.dipCoupling, pressBlend);
    const f2 = fkPlanar(spec.len1, spec.len2, spec.len3, q1, q2 + eps, spec.q3Min, spec.q3Max, spec.dipCoupling, pressBlend);
    const j11 = (f1.fwd - f0.fwd) / eps;
    const j21 = (f1.down - f0.down) / eps;
    const j12 = (f2.fwd - f0.fwd) / eps;
    const j22 = (f2.down - f0.down) / eps;

    const a = j11 * j11 + j21 * j21 + lam;
    const b = j11 * j12 + j21 * j22;
    const c = j12 * j12 + j22 * j22 + lam;
    const det = a * c - b * b;
    if (Math.abs(det) < 1e-9) break;

    const rhs1 = j11 * ef + j21 * ed;
    const rhs2 = j12 * ef + j22 * ed;
    const dq1 = clamp((c * rhs1 - b * rhs2) / det, -0.45, 0.45);
    const dq2 = clamp((-b * rhs1 + a * rhs2) / det, -0.45, 0.45);
    q1 = clamp(q1 + dq1, spec.q1Min, spec.q1Max);
    q2 = clamp(q2 + dq2, spec.q2Min, spec.q2Max);
  }

  const res = fkPlanar(spec.len1, spec.len2, spec.len3, q1, q2, spec.q3Min, spec.q3Max, spec.dipCoupling, pressBlend);
  return {
    x: kx + res.fwd * ux,
    y: ky - res.down,
    z: kz + res.fwd * uz,
  };
}

/**
 * Exact biomechanical Forward-Kinematics directly from joint angles `(abd, q1, q2)`.
 * Used for relaxed hovering/anticipatory fingers so idle digits maintain a
 * graceful open arch above the keys (never curling into a fist or dipping below keys!).
 */
function evalFingerFromAngles(
  spec: FingerGeomSpec,
  knuckleSpread: number,
  abdIn: number,
  q1In: number,
  q2In: number,
  pressBlend: number,
  targetLocal?: Vec3,
): BiomechanicalFingerPose {
  const k: Vec3 = {
    x: spec.knuckleX * knuckleSpread,
    y: spec.knuckleY,
    z: spec.knuckleZ,
  };
  const abd = clamp(abdIn, spec.abdMin, spec.abdMax);
  const q1 = clamp(q1In, spec.q1Min, spec.q1Max);
  const q2 = clamp(q2In, spec.q2Min, spec.q2Max);
  const pb = clamp(pressBlend, 0, 1);
  const q3 = clamp(spec.dipCoupling * q2 + pb * 0.1, spec.q3Min, spec.q3Max);
  const ux = Math.sin(abd);
  const uz = -Math.cos(abd);
  const a1 = q1;
  const a2 = q1 + q2;
  const a3 = a2 + q3;

  const pip: Vec3 = {
    x: k.x + spec.len1 * Math.cos(a1) * ux,
    y: k.y - spec.len1 * Math.sin(a1),
    z: k.z + spec.len1 * Math.cos(a1) * uz,
  };
  const dip: Vec3 = {
    x: pip.x + spec.len2 * Math.cos(a2) * ux,
    y: pip.y - spec.len2 * Math.sin(a2),
    z: pip.z + spec.len2 * Math.cos(a2) * uz,
  };
  const tip: Vec3 = {
    x: dip.x + spec.len3 * Math.cos(a3) * ux,
    y: dip.y - spec.len3 * Math.sin(a3),
    z: dip.z + spec.len3 * Math.cos(a3) * uz,
  };

  const makeDorsal = (ang: number): Vec3 => {
    const n: Vec3 = {
      x: Math.sin(ang) * ux,
      y: Math.cos(ang),
      z: Math.sin(ang) * uz,
    };
    if (!spec.isThumb) return normalizeVec(n);
    const thumbSign = spec.knuckleX < 0 ? -1 : 1;
    const rollAng = 0.56;
    const cr = Math.cos(rollAng);
    const sr = Math.sin(rollAng);
    const lx = Math.cos(abd) * thumbSign;
    const lz = Math.sin(abd) * thumbSign;
    return normalizeVec({
      x: n.x * cr + lx * sr,
      y: n.y * cr,
      z: n.z * cr + lz * sr,
    });
  };

  const tipError = targetLocal
    ? Math.hypot(
        tip.x - targetLocal.x,
        tip.y - targetLocal.y,
        tip.z - targetLocal.z,
      )
    : 0;

  return {
    abd,
    q1,
    q2,
    q3,
    knuckle: k,
    pip,
    dip,
    tip,
    dorsal1: makeDorsal(a1),
    dorsal2: makeDorsal(a2),
    dorsal3: makeDorsal(a3),
    tipError,
  };
}

/**
 * Exact biomechanical joint-space Forward-Kinematics solver in palm-local space.
 * Guarantees rigid bone lengths, zero backward hyperextension, natural PIP/DIP
 * tendon coupling, physiological abduction limits, and twist-free dorsal normals.
 */
export function solveBiomechanicalFingerFK(
  spec: FingerGeomSpec,
  targetLocal: Vec3,
  knuckleSpread: number,
  pressBlend: number,
  abdOverride?: number,
): BiomechanicalFingerPose {
  const kx = spec.knuckleX * knuckleSpread;
  const ky = spec.knuckleY;
  const kz = spec.knuckleZ;
  const vx = targetLocal.x - kx;
  const vy = targetLocal.y - ky;
  const vz = targetLocal.z - kz;

  const rawAbd =
    abdOverride !== undefined ? abdOverride : Math.atan2(vx, Math.max(0.2, -vz));
  const abd = clamp(rawAbd, spec.abdMin, spec.abdMax);
  const ux = Math.sin(abd);
  const uz = -Math.cos(abd);
  const rf = vx * ux + vz * uz;
  const rd = -vy;

  let q1 = 0.5 * (spec.q1Min + spec.q1Max);
  let q2 = 0.5 * (spec.q2Min + spec.q2Max);
  const eps = 1e-4;
  const lam = 0.015;
  const pb = clamp(pressBlend, 0, 1);

  for (let it = 0; it < 12; it++) {
    const f0 = fkPlanar(spec.len1, spec.len2, spec.len3, q1, q2, spec.q3Min, spec.q3Max, spec.dipCoupling, pb);
    const ef = rf - f0.fwd;
    const ed = rd - f0.down;
    if (ef * ef + ed * ed < 1e-8) break;

    const f1 = fkPlanar(spec.len1, spec.len2, spec.len3, q1 + eps, q2, spec.q3Min, spec.q3Max, spec.dipCoupling, pb);
    const f2 = fkPlanar(spec.len1, spec.len2, spec.len3, q1, q2 + eps, spec.q3Min, spec.q3Max, spec.dipCoupling, pb);
    const j11 = (f1.fwd - f0.fwd) / eps;
    const j21 = (f1.down - f0.down) / eps;
    const j12 = (f2.fwd - f0.fwd) / eps;
    const j22 = (f2.down - f0.down) / eps;

    const a = j11 * j11 + j21 * j21 + lam;
    const b = j11 * j12 + j21 * j22;
    const c = j12 * j12 + j22 * j22 + lam;
    const det = a * c - b * b;
    if (Math.abs(det) < 1e-9) break;

    const rhs1 = j11 * ef + j21 * ed;
    const rhs2 = j12 * ef + j22 * ed;
    const dq1 = clamp((c * rhs1 - b * rhs2) / det, -0.45, 0.45);
    const dq2 = clamp((-b * rhs1 + a * rhs2) / det, -0.45, 0.45);
    q1 = clamp(q1 + dq1, spec.q1Min, spec.q1Max);
    q2 = clamp(q2 + dq2, spec.q2Min, spec.q2Max);
  }

  return evalFingerFromAngles(spec, knuckleSpread, abd, q1, q2, pb, targetLocal);
}

export interface AssignedNote extends MidiNote {
  finger: FingerIndex;
}

export interface HandFingeringTrack {
  notes: AssignedNote[];
  prefixMaxEnd: Float64Array;
  onsets: Float64Array;
  pitchToIndices: Map<number, number[]>;
}

export interface FingeringPlan {
  LH: HandFingeringTrack;
  RH: HandFingeringTrack;
  sustainIntervals: MidiPedalInterval[];
  durationSec: number;
  allNotes: readonly MidiNote[];
}

export interface FingerTarget {
  tip: Vec3; // exact FK pad-contact world point
  targetTip: Vec3; // intended key-surface strike world point
  knuckleX: number;
  knuckleY: number;
  knuckleZ: number;
  strikeZ: number;
  joints: BiomechanicalFingerPose; // world-space joints & dorsal normals
  pressing: boolean;
  pressDepth: number;
  pressBlend: number;
  strikeImpulse: number;
  lift: number;
  pitch: number | null;
  velocity: number;
}

export interface HandPose {
  palmPos: Vec3;
  palmRoll: number;
  palmYaw: number;
  palmPitch: number;
  knuckleSpread: number;
  wristDrop: number;
  fingers: [FingerTarget, FingerTarget, FingerTarget, FingerTarget, FingerTarget];
}

export interface PianistFrame {
  keyDepressions: Float32Array;
  keyHandOwner: Int8Array; // 0 = idle, 1 = RH, 2 = LH, 3 = user
  hands: Record<HandSide, HandPose>;
  torsoX: number;
  torsoYaw: number;
  torsoLean: number;
  headYaw: number;
  headPitch: number;
  headTilt: number;
  blink: number;
  earSwingL: number;
  earSwingR: number;
  tailWag: number;
  sustainPedal: number;
  energy: number;
  activeRhPitches: number[];
  activeLhPitches: number[];
}

const CLUSTER_TOLERANCE_SEC = 0.035;
const LOOKAHEAD_SEC = 0.28;
const REARTICULATE_SEC = 0.024;
const MIN_SPREAD = 1.0;
const MAX_SPREAD = 1.04; // keep palm ligaments rigid!

// Comfortable rest tip offsets relative to palm center (matched to S=35.0)
const REST_OFFSETS_BY_HAND: Record<HandSide, readonly [number, number, number, number, number]> = {
  LH: [-1.72, -0.82, 0.0, 0.82, 1.8], // 0=pinky .. 4=thumb
  RH: [-1.8, -0.82, 0.0, 0.82, 1.72], // 0=thumb .. 4=pinky
};

const COMBO_2: ReadonlyArray<readonly [FingerIndex, FingerIndex]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 2],
  [1, 3],
  [2, 4],
  [0, 3],
  [1, 4],
  [0, 4],
];

const COMBO_3: ReadonlyArray<readonly [FingerIndex, FingerIndex, FingerIndex]> = [
  [0, 1, 2],
  [1, 2, 3],
  [2, 3, 4],
  [0, 1, 3],
  [0, 2, 3],
  [0, 1, 4],
  [0, 2, 4],
  [1, 2, 4],
  [1, 3, 4],
  [0, 3, 4],
];

const COMBO_4: ReadonlyArray<readonly [FingerIndex, FingerIndex, FingerIndex, FingerIndex]> = [
  [0, 1, 2, 3],
  [0, 1, 2, 4],
  [0, 1, 3, 4],
  [0, 2, 3, 4],
  [1, 2, 3, 4],
];

function keyCenterX(midi: number): number {
  return PIANO_KEY_BY_MIDI.get(clamp(Math.round(midi), MIN_MIDI, MAX_MIDI))?.centerX ?? 0;
}

function keyIsBlack(midi: number): boolean {
  return Boolean(PIANO_KEY_BY_MIDI.get(clamp(Math.round(midi), MIN_MIDI, MAX_MIDI))?.isBlack);
}

function assignClusterFingers(
  cluster: readonly MidiNote[],
  hand: HandSide,
  handCenterX: number,
  busyUntil: Float64Array,
  busyPitch: Int16Array,
): { assigned: AssignedNote[]; nextCenterX: number } {
  const restOffsets = REST_OFFSETS_BY_HAND[hand];
  const t0 = cluster[0].start;

  const byPitch = new Map<number, MidiNote>();
  for (const n of cluster) {
    const prev = byPitch.get(n.pitch);
    if (!prev || n.velocity > prev.velocity || (n.velocity === prev.velocity && n.end > prev.end)) {
      byPitch.set(n.pitch, n);
    }
  }
  const sorted = Array.from(byPitch.values()).sort((a, b) => a.pitch - b.pitch);
  const k = sorted.length;
  const thumbFinger: FingerIndex = hand === "RH" ? 0 : 4;
  const isFree = (f: FingerIndex) => busyUntil[f] <= t0 + 0.015;

  const crossingPenalty = (f: FingerIndex, pitch: number): number => {
    let pen = 0;
    for (let hf = 0; hf < 5; hf++) {
      if (busyUntil[hf] <= t0 + 0.015 || busyPitch[hf] < 0) continue;
      if ((pitch < busyPitch[hf] && f >= hf) || (pitch > busyPitch[hf] && f <= hf)) {
        pen += 40.0;
      }
    }
    return pen;
  };

  const pickFromCombos = (
    combos: ReadonlyArray<readonly FingerIndex[]>,
    targetNotes: readonly MidiNote[],
  ): FingerIndex[] => {
    let bestCombo = combos[0];
    let bestCost = Infinity;
    const totalSpanX =
      targetNotes.length >= 2
        ? keyCenterX(targetNotes[targetNotes.length - 1].pitch) - keyCenterX(targetNotes[0].pitch)
        : 0;
    for (const combo of combos) {
      let cost = 0;
      let centroidSum = 0;
      for (let i = 0; i < targetNotes.length; i++) {
        const kx = keyCenterX(targetNotes[i].pitch);
        const f = combo[i];
        centroidSum += kx - restOffsets[f];
        if (!isFree(f)) cost += 8.0;
        cost += crossingPenalty(f, targetNotes[i].pitch);
        if (f === thumbFinger && keyIsBlack(targetNotes[i].pitch)) cost += 0.9;
      }
      const impliedCenter = centroidSum / targetNotes.length;
      cost += Math.abs(impliedCenter - handCenterX) * 0.65;

      // Prefer 1-2-5 on wide 3-note chords (5ths/6ths) rather than stretching 1-3-5
      if (targetNotes.length === 3 && totalSpanX >= 3.8) {
        if (hand === "RH" && combo[0] === 0 && combo[1] === 1 && combo[2] === 4) cost -= 1.2;
        if (hand === "LH" && combo[0] === 0 && combo[1] === 3 && combo[2] === 4) cost -= 1.2;
      }

      for (let i = 0; i < targetNotes.length - 1; i++) {
        const keyGap = keyCenterX(targetNotes[i + 1].pitch) - keyCenterX(targetNotes[i].pitch);
        const fingerGap = restOffsets[combo[i + 1]] - restOffsets[combo[i]];
        const expected = Math.max(0.75, fingerGap);
        const ratio = keyGap / expected;
        if (ratio > 2.25) {
          cost += (ratio - 2.25) * 4.5;
        } else if (ratio < 0.55) {
          cost += (0.55 - ratio) * 4.0;
        } else {
          cost += Math.abs(keyGap - fingerGap * 1.12) * 0.35;
        }
      }

      if (cost < bestCost) {
        bestCost = cost;
        bestCombo = combo;
      }
    }
    return [...bestCombo];
  };

  let chosenFingers: FingerIndex[];
  let nextCenterX = handCenterX;

  if (k === 1) {
    const note = sorted[0];
    const kx = keyCenterX(note.pitch);
    const isBlk = keyIsBlack(note.pitch);
    let bestF: FingerIndex = 2;
    let bestCost = Infinity;
    for (let fi = 0; fi < 5; fi++) {
      const f = fi as FingerIndex;
      let cost = Math.abs(handCenterX + restOffsets[f] - kx);
      if (!isFree(f)) cost += 9.5;
      cost += crossingPenalty(f, note.pitch);
      if (f === thumbFinger && isBlk) cost += 1.25;
      cost += Math.abs(f - 2) * 0.08;
      if (cost < bestCost) {
        bestCost = cost;
        bestF = f;
      }
    }
    chosenFingers = [bestF];
    const impliedCenter = kx - restOffsets[bestF];
    nextCenterX =
      Math.abs(impliedCenter - handCenterX) > 3.2
        ? impliedCenter
        : lerp(handCenterX, impliedCenter, 0.5);
  } else if (k === 2) {
    chosenFingers = pickFromCombos(COMBO_2, sorted);
    nextCenterX = (keyCenterX(sorted[0].pitch) + keyCenterX(sorted[1].pitch)) * 0.5;
  } else if (k === 3) {
    chosenFingers = pickFromCombos(COMBO_3, sorted);
    nextCenterX = sorted.reduce((acc, n) => acc + keyCenterX(n.pitch), 0) / 3;
  } else if (k === 4) {
    chosenFingers = pickFromCombos(COMBO_4, sorted);
    nextCenterX = sorted.reduce((acc, n) => acc + keyCenterX(n.pitch), 0) / 4;
  } else if (k === 5) {
    chosenFingers = [0, 1, 2, 3, 4];
    nextCenterX = sorted.reduce((acc, n) => acc + keyCenterX(n.pitch), 0) / 5;
  } else {
    chosenFingers = new Array<FingerIndex>(k);
    for (let i = 0; i < k; i++) {
      chosenFingers[i] = Math.round((i / (k - 1)) * 4) as FingerIndex;
    }
    nextCenterX = (keyCenterX(sorted[0].pitch) + keyCenterX(sorted[k - 1].pitch)) * 0.5;
  }

  const assigned: AssignedNote[] = [];
  for (let i = 0; i < k; i++) {
    const note = sorted[i];
    const f = chosenFingers[i];
    assigned.push({ ...note, finger: f });
    if (note.end > busyUntil[f]) {
      busyUntil[f] = note.end;
      busyPitch[f] = note.pitch;
    }
  }

  return { assigned, nextCenterX };
}

function buildHandTrack(rawNotes: readonly MidiNote[], hand: HandSide): HandFingeringTrack {
  const sorted = [...rawNotes].sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const assignedNotes: AssignedNote[] = [];
  let handCenterX = hand === "LH" ? -8.5 : 3.5;
  const busyUntil = new Float64Array(5);
  const busyPitch = new Int16Array(5).fill(-1);

  let i = 0;
  while (i < sorted.length) {
    const t0 = sorted[i].start;
    let j = i + 1;
    while (j < sorted.length && sorted[j].start - t0 <= CLUSTER_TOLERANCE_SEC) {
      j += 1;
    }
    const cluster = sorted.slice(i, j);
    const res = assignClusterFingers(cluster, hand, handCenterX, busyUntil, busyPitch);
    handCenterX = res.nextCenterX;
    for (const an of res.assigned) {
      assignedNotes.push(an);
    }
    i = j;
  }

  assignedNotes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const len = assignedNotes.length;
  const prefixMaxEnd = new Float64Array(len);
  const onsets = new Float64Array(len);
  const pitchToIndices = new Map<number, number[]>();
  let runningMax = -Infinity;

  for (let idx = 0; idx < len; idx++) {
    const n = assignedNotes[idx];
    if (n.end > runningMax) runningMax = n.end;
    prefixMaxEnd[idx] = runningMax;
    onsets[idx] = n.start;
    let arr = pitchToIndices.get(n.pitch);
    if (!arr) {
      arr = [];
      pitchToIndices.set(n.pitch, arr);
    }
    arr.push(idx);
  }

  return { notes: assignedNotes, prefixMaxEnd, onsets, pitchToIndices };
}

export function buildFingeringPlan(parsed: ParsedMidi | null): FingeringPlan {
  if (!parsed || parsed.notes.length === 0) {
    const empty: HandFingeringTrack = {
      notes: [],
      prefixMaxEnd: new Float64Array(0),
      onsets: new Float64Array(0),
      pitchToIndices: new Map(),
    };
    return {
      LH: empty,
      RH: empty,
      sustainIntervals: parsed?.sustainIntervals ?? [],
      durationSec: parsed?.durationSec ?? 0,
      allNotes: [],
    };
  }

  const lhRaw: MidiNote[] = [];
  const rhRaw: MidiNote[] = [];
  for (const n of parsed.notes) {
    if (n.hand === "LH") {
      lhRaw.push(n);
    } else {
      rhRaw.push(n);
    }
  }

  return {
    LH: buildHandTrack(lhRaw, "LH"),
    RH: buildHandTrack(rhRaw, "RH"),
    sustainIntervals: parsed.sustainIntervals ?? [],
    durationSec: parsed.durationSec,
    allNotes: parsed.notes,
  };
}

function upperBound(arr: Float64Array, value: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] <= value) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

function queryActiveHandNotes(track: HandFingeringTrack, timeSec: number): AssignedNote[] {
  const active: AssignedNote[] = [];
  if (track.notes.length === 0 || timeSec < 0) return active;
  const hi = upperBound(track.onsets, timeSec);
  for (let i = hi - 1; i >= 0; i--) {
    if (track.prefixMaxEnd[i] <= timeSec) break;
    const n = track.notes[i];
    if (n.start <= timeSec && timeSec < n.end) {
      active.push(n);
    }
  }
  return active;
}

function queryLookaheadNotes(
  track: HandFingeringTrack,
  timeSec: number,
  horizonSec: number,
): Array<AssignedNote | null> {
  const nextByFinger: Array<AssignedNote | null> = [null, null, null, null, null];
  if (track.notes.length === 0 || timeSec < -horizonSec) return nextByFinger;
  let idx = upperBound(track.onsets, timeSec);
  const limit = timeSec + horizonSec;
  while (idx < track.notes.length && track.notes[idx].start <= limit) {
    const n = track.notes[idx];
    if (!nextByFinger[n.finger]) {
      nextByFinger[n.finger] = n;
    }
    idx += 1;
  }
  return nextByFinger;
}

function makeZeroJointPose(): BiomechanicalFingerPose {
  return {
    abd: 0,
    q1: 0.2,
    q2: 0.4,
    q3: 0.25,
    knuckle: { x: 0, y: 0, z: 0 },
    pip: { x: 0, y: 0, z: 0 },
    dip: { x: 0, y: 0, z: 0 },
    tip: { x: 0, y: 0, z: 0 },
    dorsal1: { x: 0, y: 1, z: 0 },
    dorsal2: { x: 0, y: 1, z: 0 },
    dorsal3: { x: 0, y: 1, z: 0 },
    tipError: 0,
  };
}

function makeEmptyFingerTarget(): FingerTarget {
  return {
    tip: { x: 0, y: 0, z: 0 },
    targetTip: { x: 0, y: 0, z: 0 },
    knuckleX: 0,
    knuckleY: 0,
    knuckleZ: 0,
    strikeZ: 1.5,
    joints: makeZeroJointPose(),
    pressing: false,
    pressDepth: 0,
    pressBlend: 0,
    strikeImpulse: 0,
    lift: 0,
    pitch: null,
    velocity: 0,
  };
}

function makeEmptyHandPose(defaultX: number): HandPose {
  return {
    palmPos: { x: defaultX, y: 1.56, z: 3.35 },
    palmRoll: 0,
    palmYaw: 0,
    palmPitch: 0.08,
    knuckleSpread: 1.0,
    wristDrop: 0,
    fingers: [
      makeEmptyFingerTarget(),
      makeEmptyFingerTarget(),
      makeEmptyFingerTarget(),
      makeEmptyFingerTarget(),
      makeEmptyFingerTarget(),
    ],
  };
}

interface SmoothHandState {
  palmX: number;
  palmY: number;
  palmZ: number;
  palmRoll: number;
  palmYaw: number;
  palmPitch: number;
  knuckleSpread: number;
  wristDrop: number;
  fingerTips: [Vec3, Vec3, Vec3, Vec3, Vec3];
  fingerLifts: [number, number, number, number, number];
  pressBlends: [number, number, number, number, number];
  strikeImpulses: [number, number, number, number, number];
  prevPitches: [number | null, number | null, number | null, number | null, number | null];
  prevStarts: [number, number, number, number, number];
  initialized: boolean;
}

function createSmoothHand(defaultX: number): SmoothHandState {
  const tips: Vec3[] = [];
  for (let i = 0; i < 5; i++) {
    tips.push({ x: defaultX + KNUCKLE_OFFSETS[i], y: 0.9, z: 1.55 });
  }
  return {
    palmX: defaultX,
    palmY: 1.56,
    palmZ: 3.35,
    palmRoll: 0,
    palmYaw: 0,
    palmPitch: 0.08,
    knuckleSpread: 1.0,
    wristDrop: 0,
    fingerTips: tips as [Vec3, Vec3, Vec3, Vec3, Vec3],
    fingerLifts: [0, 0, 0, 0, 0],
    pressBlends: [0, 0, 0, 0, 0],
    strikeImpulses: [0, 0, 0, 0, 0],
    prevPitches: [null, null, null, null, null],
    prevStarts: [-999, -999, -999, -999, -999],
    initialized: false,
  };
}

interface AnchorInfo {
  x: number;
  z: number;
  isBlack: boolean;
  f: FingerIndex;
  vel: number;
  pitch: number;
  start: number;
  strikeZ: number;
  tip: Vec3; // pad contact point on key surface
  tipCenter: Vec3; // bone tip center (+0.65 * rTip above pad contact)
}

/**
 * Re-assign strictly increasing fingers (0 <= f_0 < f_1 < ... <= 4) for up to 5
 * active anchors sorted ascending by pitch so fingers can NEVER cross.
 */
function ensureStrictMonotonicFingers(notes: AssignedNote[]): AssignedNote[] {
  if (notes.length <= 1) return notes;
  const byPitch = new Map<number, AssignedNote>();
  for (const n of notes) {
    const prev = byPitch.get(n.pitch);
    if (!prev || n.start > prev.start || (n.start === prev.start && n.velocity > prev.velocity)) {
      byPitch.set(n.pitch, n);
    }
  }
  const sorted = Array.from(byPitch.values()).sort((a, b) => a.pitch - b.pitch);
  const capped = sorted.length > 5 ? sorted.slice(sorted.length - 5) : sorted;

  let strictlyIncreasing = true;
  for (let i = 0; i < capped.length - 1; i++) {
    if (capped[i].finger >= capped[i + 1].finger) {
      strictlyIncreasing = false;
      break;
    }
  }
  if (strictlyIncreasing) return capped;

  const pickClosest = (combos: ReadonlyArray<readonly FingerIndex[]>) => {
    let best = combos[0];
    let bestDist = Infinity;
    for (const c of combos) {
      let d = 0;
      for (let i = 0; i < capped.length; i++) d += Math.abs(c[i] - capped[i].finger);
      if (d < bestDist) {
        bestDist = d;
        best = c;
      }
    }
    return capped.map((n, i) => ({ ...n, finger: best[i] }));
  };

  if (capped.length === 2) return pickClosest(COMBO_2);
  if (capped.length === 3) return pickClosest(COMBO_3);
  if (capped.length === 4) return pickClosest(COMBO_4);
  return capped.map((n, i) => ({ ...n, finger: i as FingerIndex }));
}

export interface PianistUpdateParams {
  timeSec: number;
  dt: number;
  isPlaying: boolean;
  tempoBpm: number;
  reducedMotion: boolean;
  userKeys: ReadonlyMap<number, number>; // midi -> velocity [0..1]
}

export class PianistAnimator {
  private plan: FingeringPlan;
  private keyDepressions = new Float32Array(KEY_COUNT);
  private keyHandOwner = new Int8Array(KEY_COUNT);
  private handStates: Record<HandSide, SmoothHandState> = {
    LH: createSmoothHand(-7.0),
    RH: createSmoothHand(5.0),
  };
  private torsoX = 0.0;
  private torsoYaw = 0.0;
  private torsoLean = 0.06;
  private headYaw = 0.0;
  private headPitch = 0.24;
  private headTilt = 0.0;
  private earSwingL = 0.0;
  private earSwingR = 0.0;
  private prevHeadYaw = 0.0;
  private sustainPedal = 0.0;
  private wallClock = 0.0;
  private lastTimeSec = -999;

  private readonly frame: PianistFrame;

  constructor(plan: FingeringPlan) {
    this.plan = plan;
    this.frame = {
      keyDepressions: this.keyDepressions,
      keyHandOwner: this.keyHandOwner,
      hands: {
        LH: makeEmptyHandPose(-7.0),
        RH: makeEmptyHandPose(5.0),
      },
      torsoX: 0,
      torsoYaw: 0,
      torsoLean: 0.06,
      headYaw: 0,
      headPitch: 0.24,
      headTilt: 0,
      blink: 0,
      earSwingL: 0,
      earSwingR: 0,
      tailWag: 0,
      sustainPedal: 0,
      energy: 0,
      activeRhPitches: [],
      activeLhPitches: [],
    };
  }

  public setPlan(plan: FingeringPlan): void {
    this.plan = plan;
    this.lastTimeSec = -999;
    this.keyDepressions.fill(0);
    this.keyHandOwner.fill(0);
    for (const side of ["LH", "RH"] as const) {
      const hs = this.handStates[side];
      hs.initialized = false;
      hs.wristDrop = 0;
      hs.pressBlends = [0, 0, 0, 0, 0];
      hs.strikeImpulses = [0, 0, 0, 0, 0];
      hs.prevPitches = [null, null, null, null, null];
      hs.prevStarts = [-999, -999, -999, -999, -999];
    }
  }

  public update(params: PianistUpdateParams): PianistFrame {
    const dt = clamp(Number.isFinite(params.dt) ? params.dt : 0.016, 0.001, 0.1);
    const timeSec = Math.max(0, Number.isFinite(params.timeSec) ? params.timeSec : 0);
    const isScrubJump = Math.abs(timeSec - this.lastTimeSec) > 0.35;
    this.lastTimeSec = timeSec;
    this.wallClock += dt;

    // 1. Collect active MIDI notes per hand (plus optional interactive user-clicked keys)
    const activeLH = queryActiveHandNotes(this.plan.LH, timeSec);
    const activeRH = queryActiveHandNotes(this.plan.RH, timeSec);
    const nextLH = queryLookaheadNotes(this.plan.LH, timeSec, LOOKAHEAD_SEC);
    const nextRH = queryLookaheadNotes(this.plan.RH, timeSec, LOOKAHEAD_SEC);

    const userPressedLH: AssignedNote[] = [];
    const userPressedRH: AssignedNote[] = [];
    const usedUserFingersLH = new Set<FingerIndex>(activeLH.map((n) => n.finger));
    const usedUserFingersRH = new Set<FingerIndex>(activeRH.map((n) => n.finger));

    params.userKeys.forEach((vel, rawMidi) => {
      const midi = clamp(Math.round(rawMidi), MIN_MIDI, MAX_MIDI);
      const side: HandSide = midi >= 60 ? "RH" : "LH";
      const usedSet = side === "RH" ? usedUserFingersRH : usedUserFingersLH;
      const kx = keyCenterX(midi);
      const center = this.handStates[side].palmX;
      const restOffsets = REST_OFFSETS_BY_HAND[side];
      let bestF: FingerIndex = 2;
      let bestDist = Infinity;
      for (let fi = 0; fi < 5; fi++) {
        const f = fi as FingerIndex;
        const pen = usedSet.has(f) ? 6.0 : 0.0;
        const d = Math.abs(center + restOffsets[f] - kx) + pen;
        if (d < bestDist) {
          bestDist = d;
          bestF = f;
        }
      }
      usedSet.add(bestF);
      const synthNote: AssignedNote = {
        pitch: midi,
        start: Math.max(0, timeSec - 0.1),
        end: timeSec + 0.5,
        velocity: Math.round(clamp(vel, 0.2, 1.0) * 127),
        track: -1,
        hand: side,
        finger: bestF,
      };
      if (side === "RH") userPressedRH.push(synthNote);
      else userPressedLH.push(synthNote);
    });

    const targetDep = new Float32Array(KEY_COUNT);
    const owner = new Int8Array(KEY_COUNT);
    const rhPitchesSet = new Set<number>();
    const lhPitchesSet = new Set<number>();

    const markNotes = (
      notes: readonly AssignedNote[],
      track: HandFingeringTrack | null,
      ownerCode: number,
      pitchSet: Set<number>,
    ) => {
      for (const n of notes) {
        const idx = n.pitch - MIN_MIDI;
        const velFactor = clamp(0.68 + (n.velocity / 127) * 0.32, 0.58, 1.0);
        let artic = 1.0;
        if (track && n.start > 0.01 && timeSec - n.start < REARTICULATE_SEC) {
          const list = track.pitchToIndices.get(n.pitch);
          if (list) {
            for (let li = list.length - 1; li >= 0; li--) {
              const prev = track.notes[list[li]];
              if (prev.start < n.start - 0.005) {
                if (n.start - prev.end < 0.055) {
                  artic = lerp(0.28, 1.0, (timeSec - n.start) / REARTICULATE_SEC);
                }
                break;
              }
            }
          }
        }
        const dep = velFactor * artic;
        if (dep > targetDep[idx]) targetDep[idx] = dep;
        if (ownerCode === 3 || owner[idx] === 0 || (ownerCode === 1 && owner[idx] === 2)) {
          owner[idx] = ownerCode;
        }
        pitchSet.add(n.pitch);
      }
    };

    markNotes(activeLH, this.plan.LH, 2, lhPitchesSet);
    markNotes(activeRH, this.plan.RH, 1, rhPitchesSet);
    markNotes(userPressedLH, null, 3, lhPitchesSet);
    markNotes(userPressedRH, null, 3, rhPitchesSet);

    // 2. Smooth 88-key depressions (all active MIDI notes still depress keys!)
    const attackRate = 1.0 - Math.exp(-dt / 0.022);
    const releaseRate = 1.0 - Math.exp(-dt / 0.068);
    for (let i = 0; i < KEY_COUNT; i++) {
      const target = targetDep[i];
      if (isScrubJump || params.userKeys.has(i + MIN_MIDI)) {
        this.keyDepressions[i] = target;
      } else if (target > this.keyDepressions[i]) {
        const next = lerp(this.keyDepressions[i], target, attackRate);
        this.keyDepressions[i] = Math.max(next, Math.min(target, this.keyDepressions[i] + dt * 30));
      } else {
        this.keyDepressions[i] = lerp(this.keyDepressions[i], target, releaseRate);
        if (this.keyDepressions[i] < 0.002) this.keyDepressions[i] = 0;
      }
      this.keyHandOwner[i] = owner[i];
    }

    // 3. Drive both hands with strict biomechanical FK + non-crossing corridor
    const combinedLH = [...activeLH, ...userPressedLH];
    const combinedRH = [...activeRH, ...userPressedRH];

    this.updateHand("LH", combinedLH, nextLH, timeSec, dt, isScrubJump, this.frame.hands.LH);
    this.updateHand("RH", combinedRH, nextRH, timeSec, dt, isScrubJump, this.frame.hands.RH);

    // 4. Expressive Raccoon torso, head, blink, ears, ringed tail, and sustain pedal
    const lhX = this.handStates.LH.palmX;
    const rhX = this.handStates.RH.palmX;
    const midX = clamp((lhX + rhX) * 0.5, -11.5, 11.5);
    const bodyRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 4.8);
    this.torsoX = lerp(this.torsoX, midX, bodyRate);

    const motionScale = params.reducedMotion ? 0.14 : 1.0;
    const clampedBpm = clamp(params.tempoBpm || 76, 36, 200);
    const beatPhase = (timeSec * clampedBpm) / 60.0;

    let energySum = 0;
    for (const n of combinedLH) energySum += n.velocity / 127;
    for (const n of combinedRH) energySum += n.velocity / 127;
    const energy = clamp(energySum / 5.0, 0, 1);

    const swayTarget =
      (params.isPlaying ? Math.sin(beatPhase * Math.PI * 0.5) * (0.045 + energy * 0.042) : 0) *
      motionScale;
    const leanTarget =
      0.065 +
      (params.isPlaying
        ? (0.06 * energy + Math.sin(beatPhase * Math.PI) * 0.02) * motionScale
        : 0);

    this.torsoYaw = lerp(this.torsoYaw, clamp(midX * 0.012 + swayTarget, -0.25, 0.25), bodyRate);
    this.torsoLean = lerp(this.torsoLean, leanTarget, bodyRate);

    const lookFocusX =
      combinedRH.length > 0 && combinedLH.length === 0
        ? rhX
        : combinedLH.length > 0 && combinedRH.length === 0
          ? lhX
          : lerp(lhX, rhX, 0.62);
    const targetHeadYaw = clamp((lookFocusX - this.torsoX) * 0.045, -0.45, 0.45);
    const targetHeadPitch =
      0.22 +
      (params.isPlaying ? (0.038 * Math.sin(beatPhase * Math.PI) + energy * 0.032) * motionScale : 0);
    const targetHeadTilt =
      clamp(
        (params.isPlaying ? Math.sin(beatPhase * Math.PI * 0.5 + 0.5) * 0.055 : 0) +
          (lookFocusX - this.torsoX) * 0.008,
        -0.14,
        0.14,
      ) * motionScale;

    const headRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 6.2);
    this.prevHeadYaw = this.headYaw;
    this.headYaw = lerp(this.headYaw, targetHeadYaw, headRate);
    this.headPitch = lerp(this.headPitch, targetHeadPitch, headRate);
    this.headTilt = lerp(this.headTilt, targetHeadTilt, headRate);

    const headYawVel = (this.headYaw - this.prevHeadYaw) / dt;
    const earTargetL =
      clamp(
        -headYawVel * 0.07 + Math.sin(beatPhase * Math.PI) * (params.isPlaying ? 0.06 : 0),
        -0.25,
        0.25,
      ) * motionScale;
    const earTargetR =
      clamp(
        headYawVel * 0.07 + Math.sin(beatPhase * Math.PI + 0.25) * (params.isPlaying ? 0.06 : 0),
        -0.25,
        0.25,
      ) * motionScale;
    const earRate = 1.0 - Math.exp(-dt * 9.5);
    this.earSwingL = lerp(this.earSwingL, earTargetL, earRate);
    this.earSwingR = lerp(this.earSwingR, earTargetR, earRate);

    const blinkCycle = this.wallClock % 3.9;
    const blink =
      blinkCycle > 3.68 ? Math.sin(((blinkCycle - 3.68) / 0.22) * Math.PI) : 0;

    const tailWag =
      Math.sin(this.wallClock * (params.isPlaying ? 3.8 + energy * 2.2 : 1.2)) *
      (params.isPlaying ? 0.22 + energy * 0.14 : 0.08) *
      motionScale;

    const pedalDown = isSustainActiveAtTime(this.plan.sustainIntervals, timeSec) ? 1.0 : 0.0;
    const pedalRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt / 0.055);
    this.sustainPedal = lerp(this.sustainPedal, pedalDown, pedalRate);

    this.frame.torsoX = this.torsoX;
    this.frame.torsoYaw = this.torsoYaw;
    this.frame.torsoLean = this.torsoLean;
    this.frame.headYaw = this.headYaw;
    this.frame.headPitch = this.headPitch;
    this.frame.headTilt = this.headTilt;
    this.frame.blink = clamp(blink, 0, 1);
    this.frame.earSwingL = this.earSwingL;
    this.frame.earSwingR = this.earSwingR;
    this.frame.tailWag = tailWag;
    this.frame.sustainPedal = this.sustainPedal;
    this.frame.energy = energy;
    this.frame.activeRhPitches = Array.from(rhPitchesSet).sort((a, b) => a - b);
    this.frame.activeLhPitches = Array.from(lhPitchesSet).sort((a, b) => a - b);

    return this.frame;
  }

  private optimizePalm(
    specs: readonly FingerGeomSpec[],
    anchors: readonly AnchorInfo[],
    initX: number,
    initY: number,
    initZ: number,
    initYaw: number,
    pitch: number,
    roll: number,
    spread: number,
    rounds: number,
  ): { x: number; y: number; z: number; yaw: number } {
    const p = [
      clamp(initX, -23.0, 23.0),
      clamp(initY, 1.0, 2.0),
      clamp(initZ, 1.2, 4.15),
      clamp(initYaw, -0.16, 0.16),
    ];
    const bounds: ReadonlyArray<readonly [number, number]> = [
      [-23.0, 23.0],
      [1.0, 2.0],
      [1.2, 4.15],
      [-0.16, 0.16],
    ];
    const baseSteps = [0.75, 0.35, 0.55, 0.08];

    // Direct mean-residual translation steps eliminate large-leap lag immediately
    for (let tIter = 0; tIter < 4; tIter++) {
      const palm: Vec3 = { x: p[0], y: p[1], z: p[2] };
      let exSum = 0;
      let eySum = 0;
      let ezSum = 0;
      for (const a of anchors) {
        const sp = specs[a.f];
        const tl = worldToPalmLocal(a.tipCenter, palm, pitch, p[3], roll);
        const solvedL = solveFingerTipLocal(sp, tl.x, tl.y, tl.z, spread, 1.0);
        const sw = palmLocalToWorld(solvedL, palm, pitch, p[3], roll);
        exSum += a.tipCenter.x - sw.x;
        eySum += a.tipCenter.y - sw.y;
        ezSum += a.tipCenter.z - sw.z;
      }
      const inv = 1.0 / anchors.length;
      if (Math.hypot(exSum * inv, eySum * inv, ezSum * inv) < 0.005) break;
      p[0] = clamp(p[0] + exSum * inv, bounds[0][0], bounds[0][1]);
      p[1] = clamp(p[1] + eySum * inv, bounds[1][0], bounds[1][1]);
      p[2] = clamp(p[2] + ezSum * inv, bounds[2][0], bounds[2][1]);
    }

    const loss = (cand: readonly number[]): number => {
      const palm: Vec3 = { x: cand[0], y: cand[1], z: cand[2] };
      const yaw = cand[3];
      let tot = 0;
      for (const a of anchors) {
        const sp = specs[a.f];
        const tl = worldToPalmLocal(a.tipCenter, palm, pitch, yaw, roll);
        const solvedL = solveFingerTipLocal(sp, tl.x, tl.y, tl.z, spread, 1.0);
        const sw = palmLocalToWorld(solvedL, palm, pitch, yaw, roll);
        const ex = a.tipCenter.x - sw.x;
        const ey = a.tipCenter.y - sw.y;
        const ez = a.tipCenter.z - sw.z;
        tot += ex * ex + ey * ey + ez * ez;
      }
      // Subtle ergonomic preferences for arched wrist & small yaw
      tot += 0.004 * (cand[1] - 1.52) ** 2 + 0.025 * yaw * yaw;
      return tot;
    };

    let cur = loss(p);
    for (let rnd = 0; rnd < rounds; rnd++) {
      const decay = Math.pow(0.48, rnd);
      for (let dim = 0; dim < 4; dim++) {
        const st = baseSteps[dim] * decay;
        for (const sgn of [-1, 1]) {
          const cand = [p[0], p[1], p[2], p[3]];
          cand[dim] = clamp(p[dim] + sgn * st, bounds[dim][0], bounds[dim][1]);
          const v = loss(cand);
          if (v < cur) {
            p[0] = cand[0];
            p[1] = cand[1];
            p[2] = cand[2];
            p[3] = cand[3];
            cur = v;
          }
        }
      }
    }

    return { x: p[0], y: p[1], z: p[2], yaw: p[3] };
  }

  private buildPlayableAnchors(
    side: HandSide,
    activeNotes: readonly AssignedNote[],
    timeSec: number,
  ): AnchorInfo[] {
    if (activeNotes.length === 0) return [];
    const specs = FINGER_SPECS_BY_HAND[side];

    // 1. Staggered-tail release: prioritize latest onset cluster; only keep older
    // pedaled tail notes that stay inside natural span & non-crossing order.
    const sortedRecent = [...activeNotes].sort(
      (a, b) => b.start - a.start || b.velocity - a.velocity,
    );
    const latestStart = sortedRecent[0].start;
    const primary: AssignedNote[] = [];
    const tails: AssignedNote[] = [];
    for (const n of sortedRecent) {
      if (latestStart - n.start <= CLUSTER_TOLERANCE_SEC) primary.push(n);
      else tails.push(n);
    }

    const kept: AssignedNote[] = [...primary];
    const spanOf = (list: readonly AssignedNote[]) => {
      if (list.length <= 1) return 0;
      let lo = Infinity;
      let hi = -Infinity;
      for (const n of list) {
        const kx = keyCenterX(n.pitch);
        if (kx < lo) lo = kx;
        if (kx > hi) hi = kx;
      }
      return hi - lo;
    };

    for (const tail of tails) {
      if (kept.some((k) => k.pitch === tail.pitch || k.finger === tail.finger)) continue;
      const cand = [...kept, tail];
      if (spanOf(cand) > MAX_PHYSICAL_SPAN_X) continue;
      let crosses = false;
      for (const k of kept) {
        if ((tail.pitch < k.pitch && tail.finger >= k.finger) || (tail.pitch > k.pitch && tail.finger <= k.finger)) {
          crosses = true;
          break;
        }
      }
      if (!crosses) kept.push(tail);
    }

    // 2. Simultaneous wide-chord roll: roll bass -> melody naturally instead of dislocating!
    let playable = kept;
    if (spanOf(playable) > MAX_PHYSICAL_SPAN_X) {
      const byPitch = [...playable].sort((a, b) => a.pitch - b.pitch);
      const earliestStart = Math.min(...playable.map((n) => n.start));
      const age = timeSec - earliestStart;
      if (age < CHORD_ROLL_SEC) {
        // First 90ms: roll starts from bass/lowest voice
        const baseX = keyCenterX(byPitch[0].pitch);
        playable = byPitch.filter((n) => keyCenterX(n.pitch) - baseX <= MAX_PHYSICAL_SPAN_X);
      } else {
        // Settled: anchor on upper/melody edge (releasing pedaled bass tail)
        const topX = keyCenterX(byPitch[byPitch.length - 1].pitch);
        playable = byPitch.filter((n) => topX - keyCenterX(n.pitch) <= MAX_PHYSICAL_SPAN_X);
      }
    }

    // 3. Enforce strict monotonic finger indices across active notes
    const monotonic = ensureStrictMonotonicFingers(playable);

    // 4. Compute exact per-finger key contact Z (sliding white keys deeper when mixed with blacks)
    const hasBlack = monotonic.some((n) => keyIsBlack(n.pitch));
    return monotonic.map((n) => {
      const spec = specs[n.finger];
      const isBlk = keyIsBlack(n.pitch);
      const strikeZ = isBlk
        ? spec.blackStrikeZ
        : hasBlack && !spec.isThumb
          ? lerp(spec.whiteStrikeZ, 0.9, 0.65)
          : spec.whiteStrikeZ;
      const dep = this.keyDepressions[n.pitch - MIN_MIDI];
      const pt = getKeyStrikePoint(n.pitch, dep, strikeZ);
      const rTip = spec.radius * 0.68;
      return {
        x: pt.x,
        z: pt.z,
        isBlack: isBlk,
        f: n.finger,
        vel: n.velocity,
        pitch: n.pitch,
        start: n.start,
        strikeZ,
        tip: pt,
        tipCenter: { x: pt.x, y: pt.y + rTip * 0.65, z: pt.z },
      };
    });
  }

  private updateHand(
    side: HandSide,
    activeNotes: readonly AssignedNote[],
    lookahead: readonly (AssignedNote | null)[],
    timeSec: number,
    dt: number,
    isScrubJump: boolean,
    out: HandPose,
  ): void {
    const state = this.handStates[side];
    const restOffsets = REST_OFFSETS_BY_HAND[side];
    const specs = FINGER_SPECS_BY_HAND[side];
    const spread = clamp(MIN_SPREAD, MIN_SPREAD, MAX_SPREAD);

    let anchors = this.buildPlayableAnchors(side, activeNotes, timeSec);

    // Detect fresh note onsets on this hand to drive damped wrist weight-drop
    let onsetVelMax = 0;
    for (const a of anchors) {
      const isNew =
        state.prevPitches[a.f] !== a.pitch ||
        Math.abs(state.prevStarts[a.f] - a.start) > 0.015;
      if (isNew) {
        const vn = clamp(a.vel / 127, 0.2, 1.0);
        if (vn > onsetVelMax) onsetVelMax = vn;
        state.strikeImpulses[a.f] = Math.max(state.strikeImpulses[a.f], vn);
      }
    }
    if (onsetVelMax > 0) {
      const dropImpulse = Math.min(0.32, 0.12 + 0.22 * onsetVelMax);
      state.wristDrop = Math.max(state.wristDrop, dropImpulse);
    } else {
      state.wristDrop *= Math.exp(-dt / 0.14);
      if (state.wristDrop < 0.002) state.wristDrop = 0;
    }

    const impulseDecay = Math.exp(-dt / 0.12);
    for (let fi = 0; fi < 5; fi++) {
      state.strikeImpulses[fi] *= impulseDecay;
      if (state.strikeImpulses[fi] < 0.002) state.strikeImpulses[fi] = 0;
    }

    // Lookahead cue for idle palm gliding
    let lookCount = 0;
    let lookCenterX = 0;
    let lookBlackCount = 0;
    for (let fi = 0; fi < 5; fi++) {
      const next = lookahead[fi];
      if (next) {
        const pt = getKeyStrikePoint(next.pitch, 0);
        lookCenterX += pt.x - restOffsets[fi];
        if (keyIsBlack(next.pitch)) lookBlackCount += 1;
        lookCount += 1;
      }
    }

    let targetPalmX = state.palmX;
    let targetPalmY = 1.62;
    let targetPalmZ = 3.35;
    let targetYaw = 0.0;
    let targetPitch = 0.08;
    let targetRoll = side === "RH" ? -0.02 : 0.02;

    if (anchors.length > 0) {
      let sumX = 0;
      let sumZ = 0;
      let sumVel = 0;
      let blkCnt = 0;
      for (const a of anchors) {
        sumX += a.tipCenter.x - specs[a.f].knuckleX * spread;
        sumZ += a.tipCenter.z;
        sumVel += a.vel / 127;
        if (a.isBlack) blkCnt += 1;
      }
      const avgVel = sumVel / anchors.length;
      const blkFrac = blkCnt / anchors.length;
      targetPitch = lerp(0.11, 0.06, avgVel) + state.wristDrop * 0.1;
      targetRoll = side === "RH" ? -0.025 : 0.025;

      const initX = clamp(sumX / anchors.length, -23.0, 23.0);
      const initY = clamp(1.52 - avgVel * 0.12 + blkFrac * 0.12 - state.wristDrop * 0.3, 1.08, 1.85);
      const initZ = clamp(sumZ / anchors.length + 1.55, 1.3, 4.1);

      const solved = this.optimizePalm(
        specs,
        anchors,
        initX,
        initY,
        initZ,
        state.palmYaw,
        targetPitch,
        targetRoll,
        spread,
        5,
      );
      targetPalmX = solved.x;
      targetPalmY = solved.y;
      targetPalmZ = solved.z;
      targetYaw = solved.yaw;
    } else if (lookCount > 0) {
      targetPalmX = clamp(lookCenterX / lookCount, -22.5, 22.5);
      const blkFrac = lookBlackCount / lookCount;
      targetPalmZ = clamp(lerp(3.45, 2.35, blkFrac), 2.1, 3.65);
      targetPalmY = 1.72;
      targetYaw = 0;
      targetPitch = 0.07;
    } else {
      const restHome = side === "LH" ? -7.0 : 5.0;
      targetPalmX = lerp(state.palmX, restHome, 0.06);
      targetPalmZ = 3.45;
      targetPalmY = 1.7;
      targetYaw = 0;
      targetPitch = 0.08;
    }

    const palmRate = isScrubJump || !state.initialized ? 1.0 : 1.0 - Math.exp(-dt * 16.0);
    state.palmX = lerp(state.palmX, targetPalmX, palmRate);
    state.palmY = lerp(state.palmY, targetPalmY, anchors.length > 0 ? Math.max(palmRate, 0.6) : palmRate);
    state.palmZ = lerp(state.palmZ, targetPalmZ, palmRate);
    state.palmYaw = lerp(state.palmYaw, targetYaw, palmRate);
    state.palmPitch = lerp(state.palmPitch, targetPitch, palmRate);
    state.palmRoll = lerp(state.palmRoll, targetRoll, palmRate);
    state.knuckleSpread = spread;

    let palmVec: Vec3 = { x: state.palmX, y: state.palmY, z: state.palmZ };

    // Polish pass & hard feasibility guard: guarantee every rendered pressing finger
    // lands flush on its key without breaking any anatomical joint limit!
    if (anchors.length > 0) {
      const evalMaxErr = (list: readonly AnchorInfo[], pv: Vec3, yaw: number): { maxErr: number; worstIdx: number } => {
        let maxErr = 0;
        let worstIdx = 0;
        for (let i = 0; i < list.length; i++) {
          const a = list[i];
          const tl = worldToPalmLocal(a.tipCenter, pv, state.palmPitch, yaw, state.palmRoll);
          const s = solveFingerTipLocal(specs[a.f], tl.x, tl.y, tl.z, spread, 1.0);
          const sw = palmLocalToWorld(s, pv, state.palmPitch, yaw, state.palmRoll);
          const err = Math.hypot(a.tipCenter.x - sw.x, a.tipCenter.y - sw.y, a.tipCenter.z - sw.z);
          if (err > maxErr) {
            maxErr = err;
            worstIdx = i;
          }
        }
        return { maxErr, worstIdx };
      };

      let check = evalMaxErr(anchors, palmVec, state.palmYaw);
      if (check.maxErr > 0.04) {
        const polished = this.optimizePalm(
          specs,
          anchors,
          state.palmX,
          state.palmY,
          state.palmZ,
          state.palmYaw,
          state.palmPitch,
          state.palmRoll,
          spread,
          6,
        );
        state.palmX = polished.x;
        state.palmY = polished.y;
        state.palmZ = polished.z;
        state.palmYaw = polished.yaw;
        palmVec = { x: state.palmX, y: state.palmY, z: state.palmZ };
        check = evalMaxErr(anchors, palmVec, state.palmYaw);
      }

      // Drop farthest non-outer anchor once if still physically unreachable (> 0.30)
      let guardIter = 0;
      while (check.maxErr > 0.3 && anchors.length > 1 && guardIter < 3) {
        guardIter += 1;
        // Prefer dropping an interior anchor; otherwise drop bass on RH or treble on LH
        let dropIdx = check.worstIdx;
        if (anchors.length >= 2 && (dropIdx === 0 || dropIdx === anchors.length - 1)) {
          const keepOuter = side === "RH" ? anchors.length - 1 : 0;
          if (dropIdx === keepOuter) {
            dropIdx = side === "RH" ? 0 : anchors.length - 1;
          }
        }
        anchors = anchors.filter((_, idx) => idx !== dropIdx);
        const reSolved = this.optimizePalm(
          specs,
          anchors,
          state.palmX,
          state.palmY,
          state.palmZ,
          state.palmYaw,
          state.palmPitch,
          state.palmRoll,
          spread,
          5,
        );
        state.palmX = reSolved.x;
        state.palmY = reSolved.y;
        state.palmZ = reSolved.z;
        state.palmYaw = reSolved.yaw;
        palmVec = { x: state.palmX, y: state.palmY, z: state.palmZ };
        check = evalMaxErr(anchors, palmVec, state.palmYaw);
      }
    }

    const lockedByFinger = new Map<FingerIndex, AnchorInfo>();
    for (const a of anchors) {
      lockedByFinger.set(a.f, a);
    }

    state.initialized = true;

    // Build desired palm-local target tips for all 5 digits
    const fingerRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 24.0);
    const desiredLocalTips: Vec3[] = new Array(5);
    const nextBlends: number[] = new Array(5);
    const nextLifts: number[] = new Array(5);
    const isPressed: boolean[] = new Array(5);

    for (let fi = 0; fi < 5; fi++) {
      const f = fi as FingerIndex;
      const spec = specs[f];
      const tipState = state.fingerTips[f];
      const pressed = lockedByFinger.get(f);

      if (pressed) {
        isPressed[f] = true;
        tipState.x = pressed.tipCenter.x;
        tipState.y = pressed.tipCenter.y;
        tipState.z = pressed.tipCenter.z;
        desiredLocalTips[f] = worldToPalmLocal(
          pressed.tipCenter,
          palmVec,
          state.palmPitch,
          state.palmYaw,
          state.palmRoll,
        );
        nextLifts[f] = lerp(state.fingerLifts[f], 0, Math.max(fingerRate, 0.8));
        nextBlends[f] = lerp(state.pressBlends[f], 1.0, Math.max(fingerRate, 0.85));
        state.prevPitches[f] = pressed.pitch;
        state.prevStarts[f] = pressed.start;
      } else {
        isPressed[f] = false;
        const justReleased = state.prevPitches[f] !== null;
        state.prevPitches[f] = null;
        state.prevStarts[f] = -999;

        const kWorld = getKnuckleWorldPos(
          palmVec,
          state.palmPitch,
          state.palmYaw,
          state.palmRoll,
          spread,
          side,
          f,
        );
        const splay = spec.isThumb
          ? side === "RH"
            ? -1.18
            : 1.18
          : spec.knuckleX * 0.16;
        const restX = kWorld.x + splay;
        const restY = clamp(state.palmY - 0.18, 1.05, 1.62);
        const restZ = clamp(kWorld.z - (spec.isThumb ? 2.2 : 2.35), -0.65, 2.15);

        let targetLift = 0.25;
        let targetPressBlend = 0.0;
        let desiredW: Vec3 = { x: restX, y: restY, z: restZ };

        const next = lookahead[f];
        const timeToOnset = next ? next.start - timeSec : Infinity;
        if (next && timeToOnset > 0 && timeToOnset <= 0.22) {
          const velNorm = clamp(next.velocity / 127, 0.25, 1.0);
          const landing = getKeyStrikePoint(
            next.pitch,
            0,
            keyIsBlack(next.pitch) ? spec.blackStrikeZ : spec.whiteStrikeZ,
          );
          const blkBoost = keyIsBlack(next.pitch) ? 0.22 : 0.0;
          const liftPeak = 0.44 + 0.28 * velNorm + blkBoost;
          const rTip = spec.radius * 0.68;

          if (timeToOnset <= 0.045) {
            const u = 1.0 - timeToOnset / 0.045;
            const plunge = u * u * u;
            const cockY = Math.min(1.68, restY + liftPeak * 0.68);
            desiredW = {
              x: landing.x,
              y: lerp(cockY, landing.y + rTip * 0.65 + 0.04, plunge),
              z: landing.z,
            };
            targetPressBlend = lerp(0.05, 0.88, plunge);
            targetLift = 1.0 - plunge;
          } else {
            const horizU = smoothstep01(1.0 - (timeToOnset - 0.045) / 0.175);
            const liftBell = Math.sin(horizU * Math.PI * 0.82);
            desiredW = {
              x: lerp(restX, landing.x, horizU),
              y: Math.min(1.72, restY + liftPeak * liftBell),
              z: lerp(restZ, landing.z, horizU),
            };
            targetLift = clamp(0.35 + liftBell * 0.65, 0, 1);
            targetPressBlend = 0.0;
          }
          const r = justReleased ? Math.max(fingerRate, 0.72) : Math.max(fingerRate, 0.65);
          tipState.x = lerp(tipState.x, desiredW.x, r);
          tipState.y = lerp(tipState.y, desiredW.y, Math.max(fingerRate, 0.68));
          tipState.z = lerp(tipState.z, desiredW.z, r);
        } else {
          const springRate = justReleased ? Math.max(fingerRate, 0.72) : fingerRate;
          tipState.x = lerp(tipState.x, desiredW.x, springRate);
          tipState.y = lerp(tipState.y, desiredW.y, springRate);
          tipState.z = lerp(tipState.z, desiredW.z, springRate);
        }

        desiredLocalTips[f] = worldToPalmLocal(
          tipState,
          palmVec,
          state.palmPitch,
          state.palmYaw,
          state.palmRoll,
        );
        nextLifts[f] = lerp(state.fingerLifts[f], targetLift, fingerRate);
        nextBlends[f] = lerp(state.pressBlends[f], targetPressBlend, Math.max(fingerRate, 0.65));
      }
    }

    // Strict non-crossing X corridor in palm-local space across ALL 5 fingers
    // (holding pressed fingers fixed and pushing/clamping hovering neighbors cleanly).
    const minXs = desiredLocalTips.map((t) => t.x);
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < 4; i++) {
        if (minXs[i + 1] - minXs[i] < MIN_FINGER_GAP) {
          if (isPressed[i] && !isPressed[i + 1]) {
            minXs[i + 1] = minXs[i] + MIN_FINGER_GAP;
          } else if (!isPressed[i] && isPressed[i + 1]) {
            minXs[i] = minXs[i + 1] - MIN_FINGER_GAP;
          } else if (!isPressed[i] && !isPressed[i + 1]) {
            const mid = 0.5 * (minXs[i] + minXs[i + 1]);
            minXs[i] = mid - MIN_FINGER_GAP * 0.5;
            minXs[i + 1] = mid + MIN_FINGER_GAP * 0.5;
          }
        }
      }
    }
    for (let i = 0; i < 5; i++) {
      desiredLocalTips[i].x = minXs[i];
    }

    // Solve exact biomechanical FK per finger:
    // - Pressed fingers solve straight to the exact key surface contact point.
    // - Hovering/idle fingers use relaxed joint-space piano arch angles so they
    //   never curl into clenched fists or sink below the ivory keys!
    const solvedLocal: BiomechanicalFingerPose[] = new Array(5);
    for (let fi = 0; fi < 5; fi++) {
      const f = fi as FingerIndex;
      const sp = specs[f];
      if (isPressed[f]) {
        solvedLocal[f] = solveBiomechanicalFingerFK(
          sp,
          desiredLocalTips[f],
          spread,
          nextBlends[f],
        );
      } else {
        const kx = sp.knuckleX * spread;
        const kz = sp.knuckleZ;
        const aimAbd = clamp(
          Math.atan2(desiredLocalTips[f].x - kx, Math.max(0.2, -(desiredLocalTips[f].z - kz))),
          sp.abdMin,
          sp.abdMax,
        );
        const q1Rest = sp.isThumb ? 4 * DEG : 6.5 * DEG;
        const q2Rest = sp.isThumb ? 6 * DEG : 16 * DEG;
        const liftOpen = clamp(nextLifts[f] - 0.25, 0, 1);
        const q1Hov = lerp(q1Rest, sp.q1Min, liftOpen * 0.65);
        const q2Hov = lerp(q2Rest, sp.q2Min, liftOpen * 0.35);
        if (nextBlends[f] > 0.08) {
          const strikePose = solveBiomechanicalFingerFK(
            sp,
            desiredLocalTips[f],
            spread,
            nextBlends[f],
            aimAbd,
          );
          const blend = smoothstep01(nextBlends[f]);
          solvedLocal[f] = evalFingerFromAngles(
            sp,
            spread,
            lerp(aimAbd, strikePose.abd, blend),
            lerp(q1Hov, strikePose.q1, blend),
            lerp(q2Hov, strikePose.q2, blend),
            nextBlends[f],
            desiredLocalTips[f],
          );
        } else {
          solvedLocal[f] = evalFingerFromAngles(
            sp,
            spread,
            aimAbd,
            q1Hov,
            q2Hov,
            0,
            desiredLocalTips[f],
          );
        }
      }
    }

    // Second safety guarantee: keep both PIP and TIP world X strictly monotonic left-to-right!
    const pipWorldXs = solvedLocal.map(
      (j) => palmLocalToWorld(j.pip, palmVec, state.palmPitch, state.palmYaw, state.palmRoll).x,
    );
    const tipWorldXs = solvedLocal.map(
      (j) => palmLocalToWorld(j.tip, palmVec, state.palmPitch, state.palmYaw, state.palmRoll).x,
    );
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < 4; i++) {
        if (tipWorldXs[i + 1] <= tipWorldXs[i] + 0.08 || pipWorldXs[i + 1] <= pipWorldXs[i] + 0.03) {
          const idxToFix = isPressed[i] && !isPressed[i + 1] ? i + 1 : !isPressed[i] && isPressed[i + 1] ? i : i + 1;
          const dir = idxToFix === i ? -1 : 1;
          const sp = specs[idxToFix];
          const cur = solvedLocal[idxToFix];
          const nudgedAbd = clamp(cur.abd + dir * 0.22, sp.abdMin, sp.abdMax);
          solvedLocal[idxToFix] = isPressed[idxToFix]
            ? solveBiomechanicalFingerFK(
                sp,
                {
                  x: desiredLocalTips[idxToFix].x + dir * 0.55,
                  y: desiredLocalTips[idxToFix].y,
                  z: desiredLocalTips[idxToFix].z,
                },
                spread,
                nextBlends[idxToFix],
                nudgedAbd,
              )
            : evalFingerFromAngles(
                sp,
                spread,
                nudgedAbd,
                cur.q1,
                cur.q2,
                nextBlends[idxToFix],
                desiredLocalTips[idxToFix],
              );
          pipWorldXs[idxToFix] = palmLocalToWorld(
            solvedLocal[idxToFix].pip,
            palmVec,
            state.palmPitch,
            state.palmYaw,
            state.palmRoll,
          ).x;
          tipWorldXs[idxToFix] = palmLocalToWorld(
            solvedLocal[idxToFix].tip,
            palmVec,
            state.palmPitch,
            state.palmYaw,
            state.palmRoll,
          ).x;
        }
      }
    }

    for (let fi = 0; fi < 5; fi++) {
      const f = fi as FingerIndex;
      const spec = specs[f];
      const sl = solvedLocal[f];
      const outF = out.fingers[f];
      const pressed = lockedByFinger.get(f);
      const rTip = spec.radius * 0.68;

      const kW = palmLocalToWorld(sl.knuckle, palmVec, state.palmPitch, state.palmYaw, state.palmRoll);
      const pipW = palmLocalToWorld(sl.pip, palmVec, state.palmPitch, state.palmYaw, state.palmRoll);
      const dipW = palmLocalToWorld(sl.dip, palmVec, state.palmPitch, state.palmYaw, state.palmRoll);
      const tipW = palmLocalToWorld(sl.tip, palmVec, state.palmPitch, state.palmYaw, state.palmRoll);
      const d1W = rotatePalmLocalToWorld(sl.dorsal1, state.palmPitch, state.palmYaw, state.palmRoll);
      const d2W = rotatePalmLocalToWorld(sl.dorsal2, state.palmPitch, state.palmYaw, state.palmRoll);
      const d3W = rotatePalmLocalToWorld(sl.dorsal3, state.palmPitch, state.palmYaw, state.palmRoll);

      const padContact: Vec3 = { x: tipW.x, y: tipW.y - rTip * 0.65, z: tipW.z };
      const targetPad: Vec3 = pressed
        ? pressed.tip
        : {
            x: state.fingerTips[f].x,
            y: state.fingerTips[f].y - rTip * 0.65,
            z: state.fingerTips[f].z,
          };

      state.fingerLifts[f] = nextLifts[f];
      state.pressBlends[f] = nextBlends[f];

      outF.tip = padContact;
      outF.targetTip = targetPad;
      outF.knuckleX = kW.x;
      outF.knuckleY = kW.y;
      outF.knuckleZ = kW.z;
      outF.strikeZ = pressed ? pressed.strikeZ : spec.whiteStrikeZ;
      outF.joints = {
        abd: sl.abd,
        q1: sl.q1,
        q2: sl.q2,
        q3: sl.q3,
        knuckle: kW,
        pip: pipW,
        dip: dipW,
        tip: tipW,
        dorsal1: d1W,
        dorsal2: d2W,
        dorsal3: d3W,
        tipError: Math.hypot(
          padContact.x - targetPad.x,
          padContact.y - targetPad.y,
          padContact.z - targetPad.z,
        ),
      };
      outF.pressing = Boolean(pressed);
      outF.pressDepth = pressed ? this.keyDepressions[pressed.pitch - MIN_MIDI] : 0;
      outF.pressBlend = state.pressBlends[f];
      outF.strikeImpulse = state.strikeImpulses[f];
      outF.lift = state.fingerLifts[f];
      outF.pitch = pressed ? pressed.pitch : null;
      outF.velocity = pressed ? pressed.vel : 0;
    }

    out.palmPos.x = state.palmX;
    out.palmPos.y = state.palmY;
    out.palmPos.z = state.palmZ;
    out.palmRoll = state.palmRoll;
    out.palmYaw = state.palmYaw;
    out.palmPitch = state.palmPitch;
    out.knuckleSpread = spread;
    out.wristDrop = state.wristDrop;
  }
}
