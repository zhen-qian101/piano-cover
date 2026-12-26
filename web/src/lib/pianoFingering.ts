/**
 * Deterministic 5-finger piano fingering planner and real-time non-stretching
 * pianist animator shared between the 2D suited Raccoon renderer and math tests.
 *
 * Hard invariants:
 * 1. Every active sounding MIDI pitch depresses its exact key on the 88-key bed.
 * 2. Every locked pressing finger lands strictly on `getKeyStrikePoint(pitch, dep)`
 *    with zero spatial drift.
 * 3. Every finger's knuckle-to-tip distance stays strictly bounded by
 *    `MAX_FINGER_REACH_WORLD` (zero rubber stretching!). When a rare external
 *    MIDI contains an impossible > 1-octave chord in a single hand, outer
 *    unreachable notes still depress their keys while fingers keep natural reach.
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

export const KNUCKLE_OFFSETS: readonly [number, number, number, number, number] = [
  -1.55,
  -0.78,
  0.0,
  0.78,
  1.55,
];
export const MAX_FINGER_LATERAL = 1.85; // white-key units from own knuckle
export const MAX_FINGER_REACH_WORLD = 3.25; // max 3D Euclidean knuckle-to-tip reach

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
  tip: Vec3;
  knuckleX: number;
  knuckleZ: number;
  pressing: boolean;
  pressDepth: number;
  lift: number;
  pitch: number | null;
  velocity: number;
}

export interface HandPose {
  palmPos: Vec3;
  palmRoll: number;
  palmPitch: number;
  knuckleSpread: number;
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
const MAX_SPREAD = 1.32;
const KNUCKLE_LOCAL_Z = -1.15;

// Comfortable rest tip offsets relative to palm center (slightly wider outer edge)
const REST_OFFSETS_BY_HAND: Record<HandSide, readonly [number, number, number, number, number]> = {
  LH: [-1.88, -0.94, 0.0, 0.94, 1.92], // 0=pinky .. 4=thumb
  RH: [-1.92, -0.94, 0.0, 0.94, 1.88], // 0=thumb .. 4=pinky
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
  [0, 2, 4],
  [1, 2, 4],
  [1, 3, 4],
  [0, 1, 4],
  [0, 3, 4],
];

const COMBO_4: ReadonlyArray<readonly [FingerIndex, FingerIndex, FingerIndex, FingerIndex]> = [
  [0, 1, 2, 3],
  [0, 1, 2, 4],
  [0, 1, 3, 4],
  [0, 2, 3, 4],
  [1, 2, 3, 4],
];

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

  const pickFromCombos = (
    combos: ReadonlyArray<readonly FingerIndex[]>,
    targetNotes: readonly MidiNote[],
  ): FingerIndex[] => {
    let bestCombo = combos[0];
    let bestCost = Infinity;
    for (const combo of combos) {
      let cost = 0;
      let centroidSum = 0;
      for (let i = 0; i < targetNotes.length; i++) {
        const kx = keyCenterX(targetNotes[i].pitch);
        const f = combo[i];
        centroidSum += kx - restOffsets[f];
        if (!isFree(f)) cost += 8.0;
        if (f === thumbFinger && keyIsBlack(targetNotes[i].pitch)) cost += 0.9;
      }
      const impliedCenter = centroidSum / targetNotes.length;
      cost += Math.abs(impliedCenter - handCenterX) * 0.65;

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
    }
  }

  return { assigned, nextCenterX };
}

function buildHandTrack(rawNotes: readonly MidiNote[], hand: HandSide): HandFingeringTrack {
  const sorted = [...rawNotes].sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const assignedNotes: AssignedNote[] = [];
  let handCenterX = hand === "LH" ? -8.5 : 3.5;
  const busyUntil = new Float64Array(5);

  let i = 0;
  while (i < sorted.length) {
    const t0 = sorted[i].start;
    let j = i + 1;
    while (j < sorted.length && sorted[j].start - t0 <= CLUSTER_TOLERANCE_SEC) {
      j += 1;
    }
    const cluster = sorted.slice(i, j);
    const res = assignClusterFingers(cluster, hand, handCenterX, busyUntil);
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

function makeEmptyFingerTarget(): FingerTarget {
  return {
    tip: { x: 0, y: 0, z: 0 },
    knuckleX: 0,
    knuckleZ: 0,
    pressing: false,
    pressDepth: 0,
    lift: 0,
    pitch: null,
    velocity: 0,
  };
}

function makeEmptyHandPose(defaultX: number): HandPose {
  return {
    palmPos: { x: defaultX, y: 2.05, z: 4.15 },
    palmRoll: 0,
    palmPitch: 0.14,
    knuckleSpread: 1.0,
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
  palmPitch: number;
  knuckleSpread: number;
  fingerTips: [Vec3, Vec3, Vec3, Vec3, Vec3];
  fingerLifts: [number, number, number, number, number];
  initialized: boolean;
}

function createSmoothHand(defaultX: number): SmoothHandState {
  const tips: Vec3[] = [];
  for (let i = 0; i < 5; i++) {
    tips.push({ x: defaultX + KNUCKLE_OFFSETS[i], y: 0.85, z: 1.85 });
  }
  return {
    palmX: defaultX,
    palmY: 2.05,
    palmZ: 4.15,
    palmRoll: 0,
    palmPitch: 0.14,
    knuckleSpread: 1.0,
    fingerTips: tips as [Vec3, Vec3, Vec3, Vec3, Vec3],
    fingerLifts: [0, 0, 0, 0, 0],
    initialized: false,
  };
}

/** Clamp a 3D point inside sphere of radius `maxR` around `(cx, cy, cz)`. */
function clampReach(
  tip: Vec3,
  kx: number,
  ky: number,
  kz: number,
  maxR: number,
): void {
  const dx = tip.x - kx;
  const dy = tip.y - ky;
  const dz = tip.z - kz;
  const d = Math.hypot(dx, dy, dz);
  if (d > maxR && d > 1e-4) {
    const s = maxR / d;
    tip.x = kx + dx * s;
    tip.y = ky + dy * s;
    tip.z = kz + dz * s;
  }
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
    this.handStates.LH.initialized = false;
    this.handStates.RH.initialized = false;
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

    // 2. Smooth 88-key depressions (crisp ~24ms attack, ~68ms release; instant on scrub jump)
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

    // 3. Combine per-hand active notes and update both hands with ZERO-STRETCH palm lock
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

    // Pick at most one primary note per finger (highest velocity wins)
    const fingerNote: Array<AssignedNote | null> = [null, null, null, null, null];
    for (const n of activeNotes) {
      const existing = fingerNote[n.finger];
      if (!existing || n.velocity >= existing.velocity) {
        fingerNote[n.finger] = n;
      }
    }

    const anchors: Array<{
      x: number;
      z: number;
      isBlack: boolean;
      f: FingerIndex;
      vel: number;
      pitch: number;
      tip: Vec3;
    }> = [];
    for (let fi = 0; fi < 5; fi++) {
      const n = fingerNote[fi];
      if (n) {
        const pt = getKeyStrikePoint(n.pitch, this.keyDepressions[n.pitch - MIN_MIDI]);
        anchors.push({
          x: pt.x,
          z: pt.z,
          isBlack: keyIsBlack(n.pitch),
          f: fi as FingerIndex,
          vel: n.velocity,
          pitch: n.pitch,
          tip: pt,
        });
      }
    }

    // Also inspect imminent lookahead notes so the palm/wrist glides smoothly BEFORE attacks
    let lookCount = 0;
    let lookCenterX = 0;
    let lookMinZ = Infinity;
    let lookBlackCount = 0;
    for (let fi = 0; fi < 5; fi++) {
      const next = lookahead[fi];
      if (next) {
        const pt = getKeyStrikePoint(next.pitch, 0);
        lookCenterX += pt.x - restOffsets[fi];
        if (pt.z < lookMinZ) lookMinZ = pt.z;
        if (keyIsBlack(next.pitch)) lookBlackCount += 1;
        lookCount += 1;
      }
    }

    let targetPalmX = state.palmX;
    let targetPalmZ = 3.9;
    let targetPalmY = 2.02;
    let targetSpread = MIN_SPREAD;
    let targetRoll = 0.0;
    let targetPitch = 0.14;

    if (anchors.length > 0) {
      let minX = Infinity;
      let maxX = -Infinity;
      let sumCenterX = 0;
      let minZ = Infinity;
      let maxZ = -Infinity;
      let blackCount = 0;
      let sumVel = 0;

      for (const a of anchors) {
        if (a.x < minX) minX = a.x;
        if (a.x > maxX) maxX = a.x;
        sumCenterX += a.x - KNUCKLE_OFFSETS[a.f];
        if (a.z < minZ) minZ = a.z;
        if (a.z > maxZ) maxZ = a.z;
        if (a.isBlack) blackCount += 1;
        sumVel += a.vel / 127;
      }

      const avgCenterX = sumCenterX / anchors.length;
      const boxCenterX = (minX + maxX) * 0.5;
      targetPalmX = anchors.length >= 2 ? lerp(avgCenterX, boxCenterX, 0.78) : avgCenterX;

      const span = maxX - minX;
      targetSpread = clamp(MIN_SPREAD + Math.max(0, span - 2.6) / 11.5, MIN_SPREAD, MAX_SPREAD);
      const blackFrac = blackCount / anchors.length;
      targetPalmZ = clamp(
        lerp(maxZ + 2.05, minZ + 2.05, blackFrac * 0.5 + 0.25),
        minZ + 1.55,
        Math.min(maxZ + 2.55, 4.15),
      );

      const avgVel = sumVel / anchors.length;
      targetPalmY = clamp(1.98 - avgVel * 0.2 + blackFrac * 0.18, 1.72, 2.28);
      targetPitch = lerp(0.16, 0.09, avgVel);
      targetRoll = clamp((side === "RH" ? -0.04 : 0.04) + (targetPalmX - avgCenterX) * -0.018, -0.12, 0.12);
    } else if (lookCount > 0) {
      targetPalmX = lookCenterX / lookCount;
      const blkFrac = lookBlackCount / lookCount;
      targetPalmZ = clamp(lerp(3.95, 2.75, blkFrac), 2.55, 4.15);
      targetPalmY = 2.38;
      targetPitch = 0.09;
    } else {
      const restHome = side === "LH" ? -7.0 : 5.0;
      targetPalmX = lerp(state.palmX, restHome, 0.06);
      targetPalmZ = 4.05;
      targetPalmY = 2.28;
      targetPitch = 0.12;
    }

    targetPalmX = clamp(targetPalmX, -22.5, 22.5);
    const palmRate = isScrubJump || !state.initialized ? 1.0 : 1.0 - Math.exp(-dt * 15.0);
    state.palmX = lerp(state.palmX, targetPalmX, palmRate);
    state.palmY = lerp(state.palmY, targetPalmY, palmRate);
    state.palmZ = lerp(state.palmZ, targetPalmZ, palmRate);
    state.palmRoll = lerp(state.palmRoll, targetRoll, palmRate);
    state.palmPitch = lerp(state.palmPitch, targetPitch, palmRate);
    state.knuckleSpread = lerp(state.knuckleSpread, targetSpread, palmRate);

    // HARD ZERO-STRETCH PALM CONSTRAINT:
    // Ensure palmX and palmZ IMMEDIATELY place every knuckle within natural reach of active keys.
    let feasibleAnchors = anchors;
    if (anchors.length > 0) {
      // Expand spread immediately if a chord needs it
      let neededSpread = state.knuckleSpread;
      if (anchors.length >= 2) {
        const minX = Math.min(...anchors.map((a) => a.x));
        const maxX = Math.max(...anchors.map((a) => a.x));
        neededSpread = clamp(
          MIN_SPREAD + Math.max(0, maxX - minX - 2.6) / 11.5,
          MIN_SPREAD,
          MAX_SPREAD,
        );
        state.knuckleSpread = Math.max(state.knuckleSpread, neededSpread);
      }

      const computeInterval = (list: typeof anchors) => {
        let minReq = -Infinity;
        let maxReq = Infinity;
        for (const a of list) {
          const kOff = KNUCKLE_OFFSETS[a.f] * state.knuckleSpread;
          minReq = Math.max(minReq, a.x - kOff - MAX_FINGER_LATERAL);
          maxReq = Math.min(maxReq, a.x - kOff + MAX_FINGER_LATERAL);
        }
        return { minReq, maxReq };
      };

      const { minReq, maxReq } = computeInterval(anchors);
      if (minReq <= maxReq) {
        state.palmX = clamp(state.palmX, minReq, maxReq);
      } else {
        // Rare > 1-octave impossible single-hand chord: center palm on largest reachable subset
        const sortedByX = [...anchors].sort((a, b) => a.x - b.x);
        const midX = (sortedByX[0].x + sortedByX[sortedByX.length - 1].x) * 0.5;
        state.palmX = clamp(midX, -22.5, 22.5);
        feasibleAnchors = anchors.filter((a) => {
          const kx = state.palmX + KNUCKLE_OFFSETS[a.f] * state.knuckleSpread;
          return Math.abs(a.x - kx) <= MAX_FINGER_LATERAL;
        });
      }

      // Immediately clamp palmZ so no finger stretches along Z to reach black vs white keys
      const minZ = Math.min(...feasibleAnchors.map((a) => a.z));
      const maxZ = Math.max(...feasibleAnchors.map((a) => a.z));
      const minReqZ = maxZ + 1.45;
      const maxReqZ = minZ + 2.55;
      if (minReqZ <= maxReqZ) {
        state.palmZ = clamp(state.palmZ, minReqZ, maxReqZ);
      } else {
        state.palmZ = clamp((minZ + maxZ) * 0.5 + 2.0, 2.35, 4.15);
      }
      // Keep palmY close enough so Euclidean 3D reach stays strictly <= MAX_FINGER_REACH_WORLD
      state.palmY = clamp(state.palmY, 1.45, 2.3);
    }

    const lockedByFinger = new Map<FingerIndex, (typeof anchors)[number]>();
    for (const a of feasibleAnchors) {
      lockedByFinger.set(a.f, a);
    }

    state.initialized = true;

    // 5. Update every finger strictly relative to its natural knuckle position
    const fingerRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 20.0);
    for (let fi = 0; fi < 5; fi++) {
      const f = fi as FingerIndex;
      const outF = out.fingers[f];
      const tipState = state.fingerTips[f];
      const kx = state.palmX + KNUCKLE_OFFSETS[f] * state.knuckleSpread;
      const kz = state.palmZ + KNUCKLE_LOCAL_Z;

      const pressed = lockedByFinger.get(f);
      if (pressed) {
        // Hard exact key strike point (0.00 drift!)
        const dep = this.keyDepressions[pressed.pitch - MIN_MIDI];
        const exact = getKeyStrikePoint(pressed.pitch, dep);
        tipState.x = exact.x;
        tipState.y = exact.y;
        tipState.z = exact.z;
        state.fingerLifts[f] = lerp(state.fingerLifts[f], 0, Math.max(fingerRate, 0.7));

        outF.tip.x = exact.x;
        outF.tip.y = exact.y;
        outF.tip.z = exact.z;
        outF.knuckleX = kx;
        outF.knuckleZ = kz;
        outF.pressing = true;
        outF.pressDepth = dep;
        outF.lift = state.fingerLifts[f];
        outF.pitch = pressed.pitch;
        outF.velocity = pressed.vel;
      } else {
        // Natural relaxed curl hanging just above the home key
        const restX = kx + (KNUCKLE_OFFSETS[f] * 0.14);
        const restY = Math.max(0.72, state.palmY - 1.15);
        const restZ = clamp(kz - 1.25, 0.35, 2.2);
        let targetLift = 0.12;

        const next = lookahead[f];
        if (next && next.start > timeSec && next.start - timeSec <= LOOKAHEAD_SEC) {
          const u = smoothstep01(1.0 - (next.start - timeSec) / LOOKAHEAD_SEC);
          const landing = getKeyStrikePoint(next.pitch, 0);
          const arch = Math.sin(u * Math.PI) * (0.58 + (keyIsBlack(next.pitch) ? 0.25 : 0.0));
          targetLift = clamp(arch / 0.85, 0, 1);
          const desired: Vec3 = {
            x: lerp(restX, landing.x, u),
            y: lerp(restY, landing.y + 0.16, u) + arch,
            z: lerp(restZ, landing.z, u),
          };
          clampReach(desired, kx, state.palmY, kz, MAX_FINGER_REACH_WORLD * 0.96);
          tipState.x = lerp(tipState.x, desired.x, Math.max(fingerRate, 0.55));
          tipState.y = lerp(tipState.y, desired.y, Math.max(fingerRate, 0.55));
          tipState.z = lerp(tipState.z, desired.z, Math.max(fingerRate, 0.55));
        } else {
          const desired: Vec3 = { x: restX, y: restY, z: restZ };
          clampReach(desired, kx, state.palmY, kz, MAX_FINGER_REACH_WORLD * 0.92);
          tipState.x = lerp(tipState.x, desired.x, fingerRate);
          tipState.y = lerp(tipState.y, desired.y, fingerRate);
          tipState.z = lerp(tipState.z, desired.z, fingerRate);
        }

        // Guarantee even unpressed trailing fingers never momentarily stretch after rapid jumps
        clampReach(tipState, kx, state.palmY, kz, MAX_FINGER_REACH_WORLD * 0.98);
        state.fingerLifts[f] = lerp(state.fingerLifts[f], targetLift, fingerRate);

        outF.tip.x = tipState.x;
        outF.tip.y = tipState.y;
        outF.tip.z = tipState.z;
        outF.knuckleX = kx;
        outF.knuckleZ = kz;
        outF.pressing = false;
        outF.pressDepth = 0;
        outF.lift = state.fingerLifts[f];
        outF.pitch = null;
        outF.velocity = 0;
      }
    }

    out.palmPos.x = state.palmX;
    out.palmPos.y = state.palmY;
    out.palmPos.z = state.palmZ;
    out.palmRoll = state.palmRoll;
    out.palmPitch = state.palmPitch;
    out.knuckleSpread = state.knuckleSpread;
  }
}
