/**
 * Versioned 60 fps biomechanical motion clip sampler & invariant validator.
 *
 * Bridges the TypeScript code-driven biomechanical FK & anticipation solver
 * (`pianoFingering.ts`) directly into offline renderers such as Unreal Engine 5
 * (Sequencer / Control Rig / Movie Render Queue) or Blender (`bpy`).
 */

import type { ParsedMidi } from "./midi";
import {
  FINGER_SPECS_BY_HAND,
  PianistAnimator,
  buildFingeringPlan,
  type FingerTarget,
  type HandPose,
  type HandSide,
  type KeyPressPhase,
} from "./pianoFingering";
import type { Vec3 } from "./pianoGeometry";

export const BIOMECH_SCHEMA_VERSION = "piano-cover.biomech.v1";
export const WHITE_KEY_WIDTH_METERS = 0.0235;

export interface ExportedFingerFrame {
  pitch: number | null;
  pressing: boolean;
  pressPhase: KeyPressPhase;
  pressDepth: number;
  knuckleProminence: number;
  padSquash: number;
  tendonEnslave: number;
  abd: number;
  q1: number;
  q2: number;
  q3: number;
  tipError: number;
  knuckle: [number, number, number];
  pip: [number, number, number];
  dip: [number, number, number];
  tip: [number, number, number];
  dorsal1: [number, number, number];
  dorsal2: [number, number, number];
  dorsal3: [number, number, number];
}

export interface ExportedHandFrame {
  palmPos: [number, number, number];
  palmPitch: number;
  palmYaw: number;
  palmRoll: number;
  forearmRoll: number;
  wristDrop: number;
  wristFlex: number;
  palmCup: number;
  elbowFlare: number;
  anticipLeapActive: boolean;
  fingers: [
    ExportedFingerFrame,
    ExportedFingerFrame,
    ExportedFingerFrame,
    ExportedFingerFrame,
    ExportedFingerFrame,
  ];
}

export interface ExportedBiomechanicalFrame {
  timeSec: number;
  torsoX: number;
  torsoYaw: number;
  torsoLean: number;
  torsoBreathY: number;
  shoulderShiftL: number;
  shoulderShiftR: number;
  headYaw: number;
  headPitch: number;
  headTilt: number;
  blink: number;
  tailWag: number;
  sustainPedal: number;
  energy: number;
  keyDepressions: number[];
  hands: Record<HandSide, ExportedHandFrame>;
}

export interface BiomechanicalMetrics {
  frameCount: number;
  noteCount: number;
  pressingSamples: number;
  meanTipErr: number;
  maxTipErr: number;
  backBends: number;
  abdViol: number;
  tipCross: number;
  pipCross: number;
  thumbUnderCount: number;
  maxForearmRollRad: number;
  maxWristFlexRad: number;
  maxKnuckleMorph: number;
  maxPadSquash: number;
  maxTorsoLeadX: number;
  anticipLeapFrames: number;
}

export interface BiomechanicalMotionClip {
  schemaVersion: typeof BIOMECH_SCHEMA_VERSION;
  fps: number;
  durationSec: number;
  tempoBpm: number;
  coordinateSystem: "threejs-yup-rh-whitekey-units";
  whiteKeyWidthMeters: number;
  metrics: BiomechanicalMetrics;
  frames: ExportedBiomechanicalFrame[];
}

function r4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function v3(p: Vec3): [number, number, number] {
  return [r4(p.x), r4(p.y), r4(p.z)];
}

function exportFinger(f: FingerTarget): ExportedFingerFrame {
  return {
    pitch: f.pitch,
    pressing: f.pressing,
    pressPhase: f.pressPhase,
    pressDepth: r4(f.pressDepth),
    knuckleProminence: r4(f.knuckleProminence),
    padSquash: r4(f.padSquash),
    tendonEnslave: r4(f.tendonEnslave),
    abd: r4(f.joints.abd),
    q1: r4(f.joints.q1),
    q2: r4(f.joints.q2),
    q3: r4(f.joints.q3),
    tipError: r4(f.joints.tipError),
    knuckle: v3(f.joints.knuckle),
    pip: v3(f.joints.pip),
    dip: v3(f.joints.dip),
    tip: v3(f.joints.tip),
    dorsal1: v3(f.joints.dorsal1),
    dorsal2: v3(f.joints.dorsal2),
    dorsal3: v3(f.joints.dorsal3),
  };
}

function exportHand(h: HandPose): ExportedHandFrame {
  return {
    palmPos: v3(h.palmPos),
    palmPitch: r4(h.palmPitch),
    palmYaw: r4(h.palmYaw),
    palmRoll: r4(h.palmRoll),
    forearmRoll: r4(h.forearmRoll),
    wristDrop: r4(h.wristDrop),
    wristFlex: r4(h.wristFlex),
    palmCup: r4(h.palmCup),
    elbowFlare: r4(h.elbowFlare),
    anticipLeapActive: h.anticipLeapActive,
    fingers: [
      exportFinger(h.fingers[0]),
      exportFinger(h.fingers[1]),
      exportFinger(h.fingers[2]),
      exportFinger(h.fingers[3]),
      exportFinger(h.fingers[4]),
    ],
  };
}

export interface SampleClipOptions {
  fps?: number;
  tempoBpm?: number;
  includeFrames?: boolean;
  durationSec?: number;
}

/**
 * Deterministically simulate the full song at fixed `fps` and audit every hard
 * biomechanical invariant (`backBends`, `abdViol`, `tipCross`, `pipCross`, `tipError`).
 */
export function sampleBiomechanicalClip(
  parsedMidi: ParsedMidi,
  opts: SampleClipOptions = {},
): BiomechanicalMotionClip {
  const fps = Math.max(12, Math.min(120, Math.round(opts.fps ?? 60)));
  const dt = 1 / fps;
  const tempoBpm = opts.tempoBpm ?? 76;
  const durationSec = Math.max(0.5, opts.durationSec ?? parsedMidi.durationSec);
  const includeFrames = opts.includeFrames ?? true;

  const plan = buildFingeringPlan(parsedMidi);
  const animator = new PianistAnimator(plan);
  const emptyKeys = new Map<number, number>();

  let thumbUnderCount = 0;
  for (const n of plan.LH.notes) if (n.crossingUnder) thumbUnderCount += 1;
  for (const n of plan.RH.notes) if (n.crossingUnder) thumbUnderCount += 1;

  const totalFrames = Math.ceil(durationSec * fps);
  const frames: ExportedBiomechanicalFrame[] = [];

  let pressingSamples = 0;
  let tipErrSum = 0;
  let maxTipErr = 0;
  let backBends = 0;
  let abdViol = 0;
  let tipCross = 0;
  let pipCross = 0;
  let maxForearmRollRad = 0;
  let maxWristFlexRad = 0;
  let maxKnuckleMorph = 0;
  let maxPadSquash = 0;
  let maxTorsoLeadX = 0;
  let anticipLeapFrames = 0;

  for (let idx = 0; idx < totalFrames; idx++) {
    const timeSec = idx * dt;
    const f = animator.update({
      timeSec,
      dt,
      isPlaying: true,
      tempoBpm,
      reducedMotion: false,
      userKeys: emptyKeys,
    });

    maxTorsoLeadX = Math.max(maxTorsoLeadX, Math.abs(f.torsoX));

    for (const side of ["LH", "RH"] as const) {
      const hand = f.hands[side];
      const specs = FINGER_SPECS_BY_HAND[side];
      maxForearmRollRad = Math.max(maxForearmRollRad, Math.abs(hand.forearmRoll));
      maxWristFlexRad = Math.max(maxWristFlexRad, Math.abs(hand.wristFlex));
      if (hand.anticipLeapActive) anticipLeapFrames += 1;

      for (let fi = 0; fi < 5; fi++) {
        const fg = hand.fingers[fi];
        const sp = specs[fi];
        const j = fg.joints;
        if (j.q1 < -1e-4 || j.q2 < -1e-4 || j.q3 < -1e-4) backBends += 1;
        if (j.abd < sp.abdMin - 1e-3 || j.abd > sp.abdMax + 1e-3) abdViol += 1;
        maxKnuckleMorph = Math.max(maxKnuckleMorph, fg.knuckleProminence);
        maxPadSquash = Math.max(maxPadSquash, fg.padSquash);
        if (fg.pressing) {
          pressingSamples += 1;
          tipErrSum += j.tipError;
          if (j.tipError > maxTipErr) maxTipErr = j.tipError;
        }
      }

      // Verify strict left->right non-crossing ordering across all 5 digits
      for (let i = 0; i < 4; i++) {
        if (hand.fingers[i + 1].joints.tip.x <= hand.fingers[i].joints.tip.x) tipCross += 1;
        if (hand.fingers[i + 1].joints.pip.x <= hand.fingers[i].joints.pip.x) pipCross += 1;
      }
    }

    if (includeFrames) {
      const deps: number[] = new Array(f.keyDepressions.length);
      for (let k = 0; k < f.keyDepressions.length; k++) {
        deps[k] = r4(f.keyDepressions[k]);
      }
      frames.push({
        timeSec: r4(timeSec),
        torsoX: r4(f.torsoX),
        torsoYaw: r4(f.torsoYaw),
        torsoLean: r4(f.torsoLean),
        torsoBreathY: r4(f.torsoBreathY),
        shoulderShiftL: r4(f.shoulderShiftL),
        shoulderShiftR: r4(f.shoulderShiftR),
        headYaw: r4(f.headYaw),
        headPitch: r4(f.headPitch),
        headTilt: r4(f.headTilt),
        blink: r4(f.blink),
        tailWag: r4(f.tailWag),
        sustainPedal: r4(f.sustainPedal),
        energy: r4(f.energy),
        keyDepressions: deps,
        hands: {
          LH: exportHand(f.hands.LH),
          RH: exportHand(f.hands.RH),
        },
      });
    }
  }

  return {
    schemaVersion: BIOMECH_SCHEMA_VERSION,
    fps,
    durationSec: r4(durationSec),
    tempoBpm: r4(tempoBpm),
    coordinateSystem: "threejs-yup-rh-whitekey-units",
    whiteKeyWidthMeters: WHITE_KEY_WIDTH_METERS,
    metrics: {
      frameCount: totalFrames,
      noteCount: parsedMidi.notes.length,
      pressingSamples,
      meanTipErr: pressingSamples > 0 ? r4(tipErrSum / pressingSamples) : 0,
      maxTipErr: r4(maxTipErr),
      backBends,
      abdViol,
      tipCross,
      pipCross,
      thumbUnderCount,
      maxForearmRollRad: r4(maxForearmRollRad),
      maxWristFlexRad: r4(maxWristFlexRad),
      maxKnuckleMorph: r4(maxKnuckleMorph),
      maxPadSquash: r4(maxPadSquash),
      maxTorsoLeadX: r4(maxTorsoLeadX),
      anticipLeapFrames,
    },
    frames,
  };
}
