/**
 * Deterministic 5-finger piano fingering planner and real-time articulated
 * Dalmatian pianist animator.
 *
 * Hard invariant: whenever finger `f` is pressing key `p`, `finger.tip` equals
 * `getKeyStrikePoint(p, keyDepressions[p - MIN_MIDI])` with zero drift.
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
  pressing: boolean;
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
  activeRhPitches: number[];
  activeLhPitches: number[];
}

const CLUSTER_TOLERANCE_SEC = 0.035;
const LOOKAHEAD_SEC = 0.24;
const REARTICULATE_SEC = 0.024;
const MIN_FINGER_OFFSETS = [-1.88, -0.94, 0.0, 0.94, 1.88] as const;

// Slightly wider pinky-side rest spacing on thumb-to-pinky span
const REST_OFFSETS_BY_HAND: Record<HandSide, readonly [number, number, number, number, number]> = {
  LH: [-1.95, -0.98, 0.0, 0.98, 2.02], // 0=pinky .. 4=thumb
  RH: [-2.02, -0.98, 0.0, 0.98, 1.95], // 0=thumb .. 4=pinky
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

  // Deduplicate simultaneous identical pitches keeping highest velocity / longest end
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
      // Fit cluster centroid softly near previous handCenterX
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

      // Penalize stretch/compression vs natural adjacent finger distances
      for (let i = 0; i < targetNotes.length - 1; i++) {
        const keyGap = keyCenterX(targetNotes[i + 1].pitch) - keyCenterX(targetNotes[i].pitch);
        const fingerGap = restOffsets[combo[i + 1]] - restOffsets[combo[i]];
        const expected = Math.max(0.75, fingerGap);
        const ratio = keyGap / expected;
        if (ratio > 2.35) {
          cost += (ratio - 2.35) * 4.2;
        } else if (ratio < 0.55) {
          cost += (0.55 - ratio) * 4.0;
        } else {
          cost += Math.abs(keyGap - fingerGap * 1.15) * 0.35;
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
      // Mild preference for central strong fingers when close
      cost += Math.abs(f - 2) * 0.08;
      if (cost < bestCost) {
        bestCost = cost;
        bestF = f;
      }
    }
    chosenFingers = [bestF];
    const impliedCenter = kx - restOffsets[bestF];
    const dist = Math.abs(impliedCenter - handCenterX);
    if (dist > 3.5) {
      nextCenterX = impliedCenter;
    } else {
      nextCenterX = lerp(handCenterX, impliedCenter, 0.45);
    }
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
    // Rare external MIDI > 5 notes simultaneously in one hand: keep outer & interior spread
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
  let handCenterX = hand === "LH" ? -9.0 : 3.0;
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
  return { tip: { x: 0, y: 0, z: 0 }, pressing: false, pitch: null, velocity: 0 };
}

function makeEmptyHandPose(defaultX: number): HandPose {
  return {
    palmPos: { x: defaultX, y: 2.55, z: 4.35 },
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
  initialized: boolean;
}

function createSmoothHand(defaultX: number): SmoothHandState {
  const tips: Vec3[] = [];
  for (let i = 0; i < 5; i++) {
    tips.push({ x: defaultX + MIN_FINGER_OFFSETS[i], y: 1.15, z: 1.9 });
  }
  return {
    palmX: defaultX,
    palmY: 2.55,
    palmZ: 4.35,
    palmRoll: 0,
    palmPitch: 0.14,
    knuckleSpread: 1.0,
    fingerTips: tips as [Vec3, Vec3, Vec3, Vec3, Vec3],
    initialized: false,
  };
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

    // Fold user-pressed interactive keys into RH (>= 60) or LH (< 60)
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
      if (side === "RH") {
        userPressedRH.push(synthNote);
      } else {
        userPressedLH.push(synthNote);
      }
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
        const velFactor = clamp(0.66 + (n.velocity / 127) * 0.34, 0.55, 1.0);
        // Brief re-articulation dip when repeated same-pitch note is immediately preceded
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

    // 2. Smooth 88-key depressions (fast ~28ms attack, ~75ms release; instant on scrub jump)
    const attackRate = 1.0 - Math.exp(-dt / 0.024);
    const releaseRate = 1.0 - Math.exp(-dt / 0.068);
    for (let i = 0; i < KEY_COUNT; i++) {
      const target = targetDep[i];
      if (isScrubJump || params.userKeys.has(i + MIN_MIDI)) {
        this.keyDepressions[i] = target;
      } else if (target > this.keyDepressions[i]) {
        const next = lerp(this.keyDepressions[i], target, attackRate);
        // Ensure active keys rapidly cross > 0.6 within ~30ms for crisp visual accuracy
        this.keyDepressions[i] = Math.max(next, Math.min(target, this.keyDepressions[i] + dt * 28));
      } else {
        this.keyDepressions[i] = lerp(this.keyDepressions[i], target, releaseRate);
        if (this.keyDepressions[i] < 0.002) this.keyDepressions[i] = 0;
      }
      this.keyHandOwner[i] = owner[i];
    }

    // 3. Combine per-hand active notes and update both hands with EXACT finger-to-key lock
    const combinedLH = [...activeLH, ...userPressedLH];
    const combinedRH = [...activeRH, ...userPressedRH];

    this.updateHand(
      "LH",
      combinedLH,
      nextLH,
      timeSec,
      dt,
      isScrubJump,
      this.frame.hands.LH,
    );
    this.updateHand(
      "RH",
      combinedRH,
      nextRH,
      timeSec,
      dt,
      isScrubJump,
      this.frame.hands.RH,
    );

    // 4. Expressive Dalmatian body, head, blink, ears, tail, and sustain pedal
    const lhX = this.handStates.LH.palmX;
    const rhX = this.handStates.RH.palmX;
    const midX = clamp((lhX + rhX) * 0.5, -11.5, 11.5);
    const bodyRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 4.5);
    this.torsoX = lerp(this.torsoX, midX, bodyRate);

    const motionScale = params.reducedMotion ? 0.12 : 1.0;
    const clampedBpm = clamp(params.tempoBpm || 76, 36, 200);
    const beatPhase = (timeSec * clampedBpm) / 60.0;

    let energySum = 0;
    for (const n of combinedLH) energySum += n.velocity / 127;
    for (const n of combinedRH) energySum += n.velocity / 127;
    const energy = clamp(energySum / 5.0, 0, 1);

    const swayTarget =
      (params.isPlaying ? Math.sin(beatPhase * Math.PI * 0.5) * (0.045 + energy * 0.04) : 0) *
      motionScale;
    const leanTarget =
      0.065 +
      (params.isPlaying
        ? (0.055 * energy + Math.sin(beatPhase * Math.PI) * 0.018) * motionScale
        : 0);

    this.torsoYaw = lerp(this.torsoYaw, clamp(midX * 0.012 + swayTarget, -0.25, 0.25), bodyRate);
    this.torsoLean = lerp(this.torsoLean, leanTarget, bodyRate);

    // Head looks slightly toward RH melody bias (or user-active side)
    const lookFocusX =
      combinedRH.length > 0 && combinedLH.length === 0
        ? rhX
        : combinedLH.length > 0 && combinedRH.length === 0
          ? lhX
          : lerp(lhX, rhX, 0.64);
    const targetHeadYaw = clamp((lookFocusX - this.torsoX) * -0.048, -0.48, 0.48);
    const targetHeadPitch =
      0.24 +
      (params.isPlaying ? (0.035 * Math.sin(beatPhase * Math.PI) + energy * 0.03) * motionScale : 0);
    const targetHeadTilt =
      clamp(
        (params.isPlaying ? Math.sin(beatPhase * Math.PI * 0.5 + 0.6) * 0.05 : 0) +
          (rhX - lookFocusX) * 0.008,
        -0.14,
        0.14,
      ) * motionScale;

    const headRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 6.0);
    this.prevHeadYaw = this.headYaw;
    this.headYaw = lerp(this.headYaw, targetHeadYaw, headRate);
    this.headPitch = lerp(this.headPitch, targetHeadPitch, headRate);
    this.headTilt = lerp(this.headTilt, targetHeadTilt, headRate);

    const headYawVel = (this.headYaw - this.prevHeadYaw) / dt;
    const earTargetL =
      clamp(-headYawVel * 0.08 + Math.sin(beatPhase * Math.PI) * (params.isPlaying ? 0.055 : 0), -0.28, 0.28) *
      motionScale;
    const earTargetR =
      clamp(headYawVel * 0.08 + Math.sin(beatPhase * Math.PI + 0.25) * (params.isPlaying ? 0.055 : 0), -0.28, 0.28) *
      motionScale;
    const earRate = 1.0 - Math.exp(-dt * 9.0);
    this.earSwingL = lerp(this.earSwingL, earTargetL, earRate);
    this.earSwingR = lerp(this.earSwingR, earTargetR, earRate);

    // Smooth periodic blink every ~3.8s
    const blinkCycle = this.wallClock % 3.85;
    let blink = 0;
    if (blinkCycle > 3.62) {
      blink = Math.sin(((blinkCycle - 3.62) / 0.23) * Math.PI);
    }

    const tailWag =
      Math.sin(this.wallClock * (params.isPlaying ? 4.8 + energy * 2.6 : 1.3)) *
      (params.isPlaying ? 0.26 + energy * 0.16 : 0.09) *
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

    // Assign at most one primary note per finger (highest velocity wins if >5 notes)
    const fingerNote: Array<AssignedNote | null> = [null, null, null, null, null];
    for (const n of activeNotes) {
      const existing = fingerNote[n.finger];
      if (!existing || n.velocity >= existing.velocity) {
        fingerNote[n.finger] = n;
      }
    }

    // Compute desired palm center X/Z/spread from active notes (or lookahead)
    const anchors: Array<{ x: number; z: number; isBlack: boolean; f: FingerIndex; vel: number }> = [];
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
        });
      }
    }

    let lookaheadCount = 0;
    let lookaheadCenterX = 0;
    let lookaheadBlackRatio = 0;
    for (let fi = 0; fi < 5; fi++) {
      const next = lookahead[fi];
      if (next) {
        const kx = keyCenterX(next.pitch);
        lookaheadCenterX += kx - restOffsets[fi];
        if (keyIsBlack(next.pitch)) lookaheadBlackRatio += 1;
        lookaheadCount += 1;
      }
    }

    let targetPalmX = state.palmX;
    let targetPalmZ = 4.18;
    let targetPalmY = 2.48;
    let targetSpread = 1.0;
    let targetRoll = 0.0;
    let targetPitch = 0.14;

    if (anchors.length > 0) {
      let minX = Infinity;
      let maxX = -Infinity;
      let sumCenterX = 0;
      let minZ = Infinity;
      let blackCount = 0;
      let sumVel = 0;

      for (const a of anchors) {
        if (a.x < minX) minX = a.x;
        if (a.x > maxX) maxX = a.x;
        sumCenterX += a.x - restOffsets[a.f];
        if (a.z < minZ) minZ = a.z;
        if (a.isBlack) blackCount += 1;
        sumVel += a.vel / 127;
      }

      const avgCenterX = sumCenterX / anchors.length;
      const boxCenterX = (minX + maxX) * 0.5;
      // Blend toward bounding-box center on wide chords so outer fingers always stay within IK reach
      targetPalmX = anchors.length >= 2 ? lerp(avgCenterX, boxCenterX, 0.72) : avgCenterX;

      const span = maxX - minX;
      targetSpread = clamp(1.0 + Math.max(0, span - 3.6) / 10.5, 1.0, 1.42);
      const blackFrac = blackCount / anchors.length;
      targetPalmZ = lerp(4.15, 2.95, blackFrac * 0.85 + (minZ < 0.8 ? 0.25 : 0));
      targetPalmZ = clamp(targetPalmZ, 2.85, 4.35);

      const avgVel = sumVel / anchors.length;
      targetPalmY = clamp(2.44 - avgVel * 0.24 + blackFrac * 0.18, 2.15, 2.75);
      targetPitch = lerp(0.16, 0.08, avgVel);
      targetRoll = clamp((side === "RH" ? -0.04 : 0.04) + (targetPalmX - avgCenterX) * -0.02, -0.14, 0.14);
    } else if (lookaheadCount > 0) {
      targetPalmX = lookaheadCenterX / lookaheadCount;
      const blkFrac = lookaheadBlackRatio / lookaheadCount;
      targetPalmZ = lerp(4.25, 3.15, blkFrac);
      targetPalmY = 2.88; // lifted gracefully preparing for upcoming phrase
      targetPitch = 0.09;
    } else {
      const restHome = side === "LH" ? -7.0 : 5.0;
      targetPalmX = lerp(state.palmX, restHome, 0.06);
      targetPalmZ = 4.35;
      targetPalmY = 2.78;
      targetPitch = 0.12;
    }

    targetPalmX = clamp(targetPalmX, -22.5, 22.5);
    const palmRate = isScrubJump || !state.initialized ? 1.0 : 1.0 - Math.exp(-dt * 12.0);
    state.palmX = lerp(state.palmX, targetPalmX, palmRate);
    state.palmY = lerp(state.palmY, targetPalmY, palmRate);
    state.palmZ = lerp(state.palmZ, targetPalmZ, palmRate);
    state.palmRoll = lerp(state.palmRoll, targetRoll, palmRate);
    state.palmPitch = lerp(state.palmPitch, targetPitch, palmRate);
    state.knuckleSpread = lerp(state.knuckleSpread, targetSpread, palmRate);

    // Guarantee every active anchor remains comfortably within knuckle-to-tip horizontal reach
    if (anchors.length > 0) {
      let minReq = -Infinity;
      let maxReq = Infinity;
      for (const a of anchors) {
        const kOff = restOffsets[a.f] * 0.62 * state.knuckleSpread;
        const maxReachX = 2.35;
        minReq = Math.max(minReq, a.x - kOff - maxReachX);
        maxReq = Math.min(maxReq, a.x - kOff + maxReachX);
      }
      if (minReq <= maxReq) {
        state.palmX = clamp(state.palmX, minReq, maxReq);
      }
    }

    state.initialized = true;

    // Update each of the 5 fingers
    const fingerRate = isScrubJump ? 1.0 : 1.0 - Math.exp(-dt * 18.0);
    for (let fi = 0; fi < 5; fi++) {
      const f = fi as FingerIndex;
      const pressed = fingerNote[f];
      const outF = out.fingers[f];
      const tipState = state.fingerTips[f];

      if (pressed) {
        // HARD ACCURACY INVARIANT: exact key strike point on the pivoted 3D key surface
        const dep = this.keyDepressions[pressed.pitch - MIN_MIDI];
        const exact = getKeyStrikePoint(pressed.pitch, dep);
        tipState.x = exact.x;
        tipState.y = exact.y;
        tipState.z = exact.z;
        outF.tip.x = exact.x;
        outF.tip.y = exact.y;
        outF.tip.z = exact.z;
        outF.pressing = true;
        outF.pitch = pressed.pitch;
        outF.velocity = pressed.velocity;
      } else {
        const restX = state.palmX + restOffsets[f] * state.knuckleSpread * 0.88;
        const restY = Math.max(0.95, state.palmY - 1.38);
        const restZ = Math.min(2.25, state.palmZ - 2.1);

        const next = lookahead[f];
        if (next && next.start > timeSec && next.start - timeSec <= LOOKAHEAD_SEC) {
          const u = smoothstep01(1.0 - (next.start - timeSec) / LOOKAHEAD_SEC);
          const landing = getKeyStrikePoint(next.pitch, 0);
          const arch = Math.sin(u * Math.PI) * (0.72 + (keyIsBlack(next.pitch) ? 0.35 : 0.0));
          const tx = lerp(restX, landing.x, u);
          const ty = lerp(restY, landing.y + 0.14, u) + arch;
          const tz = lerp(restZ, landing.z, u);
          tipState.x = lerp(tipState.x, tx, Math.max(fingerRate, 0.48));
          tipState.y = lerp(tipState.y, ty, Math.max(fingerRate, 0.48));
          tipState.z = lerp(tipState.z, tz, Math.max(fingerRate, 0.48));
        } else {
          tipState.x = lerp(tipState.x, restX, fingerRate);
          tipState.y = lerp(tipState.y, restY, fingerRate);
          tipState.z = lerp(tipState.z, restZ, fingerRate);
        }

        outF.tip.x = tipState.x;
        outF.tip.y = tipState.y;
        outF.tip.z = tipState.z;
        outF.pressing = false;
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
