/**
 * Single source of truth for the 88-key Concert Grand Piano geometry.
 * Shared verbatim between the Three.js keyboard meshes and the Dalmatian
 * articulated finger IK solver so every fingertip lands strictly on its key.
 */

export const MIN_MIDI = 21; // A0
export const MAX_MIDI = 108; // C8
export const KEY_COUNT = MAX_MIDI - MIN_MIDI + 1; // 88
export const WHITE_KEY_COUNT = 52;

/** World X span: 1.0 unit == 1 white key pitch step; centered between B3/C4..E4/F4. */
export const KEYBOARD_HALF_WIDTH = WHITE_KEY_COUNT / 2; // 26.0
export const KEY_BACK_Z = -3.1; // Balance-rail pivot axis

export const WHITE_KEY_WIDTH = 0.94;
export const WHITE_KEY_LENGTH = 6.2;
export const WHITE_KEY_HEIGHT = 0.72;
export const WHITE_KEY_TOP_Y = 0.0;
export const WHITE_KEY_CENTER_Z = 0.0;
export const WHITE_KEY_STRIKE_Z = 1.72;
export const WHITE_KEY_MAX_DIP_RAD = 0.095;

export const BLACK_KEY_WIDTH = 0.58;
export const BLACK_KEY_LENGTH = 3.95;
export const BLACK_KEY_HEIGHT = 0.54;
export const BLACK_KEY_TOP_Y = 0.52;
export const BLACK_KEY_CENTER_Z = -1.125;
export const BLACK_KEY_STRIKE_Z = 0.25;
export const BLACK_KEY_MAX_DIP_RAD = 0.088;

const BLACK_CLASSES = new Set([1, 3, 6, 8, 10]);

// Authentic acoustic grand piano ebony offsets relative to the crack between adjacent white keys
const BLACK_OFFSET_FRAC: Record<number, number> = {
  1: -0.09,
  3: 0.09,
  6: -0.11,
  8: 0.0,
  10: 0.11,
};

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface PianoKeyGeometry {
  midi: number;
  index: number; // 0..87
  whiteIndex: number; // nearest white key index for distance checks
  isBlack: boolean;
  centerX: number;
  width: number;
  length: number;
  height: number;
  topY: number;
  centerZ: number;
  strikeZ: number;
  maxDipRad: number;
}

function buildPianoKeys(): {
  all: PianoKeyGeometry[];
  whites: PianoKeyGeometry[];
  blacks: PianoKeyGeometry[];
  byMidi: Map<number, PianoKeyGeometry>;
} {
  const all: PianoKeyGeometry[] = [];
  const whites: PianoKeyGeometry[] = [];
  const blacks: PianoKeyGeometry[] = [];
  const byMidi = new Map<number, PianoKeyGeometry>();
  let whiteIdx = 0;

  for (let midi = MIN_MIDI; midi <= MAX_MIDI; midi++) {
    const pc = midi % 12;
    const isBlack = BLACK_CLASSES.has(pc);
    if (!isBlack) {
      const centerX = -KEYBOARD_HALF_WIDTH + whiteIdx + 0.5;
      const spec: PianoKeyGeometry = {
        midi,
        index: midi - MIN_MIDI,
        whiteIndex: whiteIdx,
        isBlack: false,
        centerX,
        width: WHITE_KEY_WIDTH,
        length: WHITE_KEY_LENGTH,
        height: WHITE_KEY_HEIGHT,
        topY: WHITE_KEY_TOP_Y,
        centerZ: WHITE_KEY_CENTER_Z,
        strikeZ: WHITE_KEY_STRIKE_Z,
        maxDipRad: WHITE_KEY_MAX_DIP_RAD,
      };
      all.push(spec);
      whites.push(spec);
      byMidi.set(midi, spec);
      whiteIdx += 1;
    } else {
      const crackX = -KEYBOARD_HALF_WIDTH + whiteIdx;
      const offset = BLACK_OFFSET_FRAC[pc] ?? 0;
      const spec: PianoKeyGeometry = {
        midi,
        index: midi - MIN_MIDI,
        whiteIndex: Math.max(0, whiteIdx - 0.5),
        isBlack: true,
        centerX: crackX + offset,
        width: BLACK_KEY_WIDTH,
        length: BLACK_KEY_LENGTH,
        height: BLACK_KEY_HEIGHT,
        topY: BLACK_KEY_TOP_Y,
        centerZ: BLACK_KEY_CENTER_Z,
        strikeZ: BLACK_KEY_STRIKE_Z,
        maxDipRad: BLACK_KEY_MAX_DIP_RAD,
      };
      all.push(spec);
      blacks.push(spec);
      byMidi.set(midi, spec);
    }
  }

  return { all, whites, blacks, byMidi };
}

const BUILT = buildPianoKeys();

export const PIANO_KEYS: readonly PianoKeyGeometry[] = BUILT.all;
export const WHITE_KEYS: readonly PianoKeyGeometry[] = BUILT.whites;
export const BLACK_KEYS: readonly PianoKeyGeometry[] = BUILT.blacks;
export const PIANO_KEY_BY_MIDI: ReadonlyMap<number, PianoKeyGeometry> = BUILT.byMidi;

/**
 * Exact rotated top-surface world point where a finger presses key `midi`
 * when pivoted around `KEY_BACK_Z` by `depression ∈ [0, 1]`.
 */
export function getKeyStrikePoint(
  midi: number,
  depression: number,
  customStrikeZ?: number,
): Vec3 {
  const clampedMidi = Math.max(MIN_MIDI, Math.min(MAX_MIDI, Math.round(midi)));
  const key = PIANO_KEY_BY_MIDI.get(clampedMidi) ?? PIANO_KEYS[39]; // fallback C4
  const dep = Math.max(0, Math.min(1, Number.isFinite(depression) ? depression : 0));
  const strikeZ =
    customStrikeZ !== undefined
      ? key.isBlack
        ? Math.max(-0.45, Math.min(0.62, customStrikeZ))
        : Math.max(0.75, Math.min(2.62, customStrikeZ))
      : key.strikeZ;
  const lever = strikeZ - KEY_BACK_Z;
  const angle = dep * key.maxDipRad;
  return {
    x: key.centerX,
    y: key.topY - Math.sin(angle) * lever,
    z: KEY_BACK_Z + Math.cos(angle) * lever,
  };
}

/** Convenience: map a world X coordinate directly to nearest MIDI key. */
export function getKeyRestX(midi: number): number {
  const clampedMidi = Math.max(MIN_MIDI, Math.min(MAX_MIDI, Math.round(midi)));
  return PIANO_KEY_BY_MIDI.get(clampedMidi)?.centerX ?? 0;
}
