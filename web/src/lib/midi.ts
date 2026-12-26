/**
 * Zero-dependency Standard MIDI File (SMF Format 0 & 1) parser,
 * note-density profile generator, fast playback note lookup, and cached fetcher.
 */

export interface MidiNote {
  pitch: number;
  start: number;
  end: number;
  velocity: number;
  track: number;
  hand: "RH" | "LH";
}

export interface MidiPedalInterval {
  start: number;
  end: number;
  value: number;
}

export interface ParsedMidi {
  notes: MidiNote[];
  durationSec: number;
  sustainIntervals: MidiPedalInterval[];
}

interface RawPedalInterval {
  startTick: number;
  endTick: number;
  value: number;
}

interface RawTrackNote {
  pitch: number;
  startTick: number;
  endTick: number;
  velocity: number;
}

interface ParsedTrack {
  name: string;
  notes: RawTrackNote[];
  sustain: RawPedalInterval[];
}

interface TempoEvent {
  tick: number;
  usPerBeat: number;
  order: number;
}

interface TempoSegment {
  tick: number;
  timeSec: number;
  usPerBeat: number;
}

interface NoteLookupIndex {
  isSorted: boolean;
  prefixMaxEnd: Float64Array;
}

const DEFAULT_US_PER_BEAT = 500_000; // 120 BPM
const MIN_PIANO_PITCH = 21; // A0
const MAX_PIANO_PITCH = 108; // C8
const MIN_NOTE_DURATION_SEC = 0.015;
const MAX_CACHE_ENTRIES = 32;

const LEFT_HAND_NAME_RE = /(?:^|[^a-z])(left|lh)(?:$|[^a-z])/i;
const RIGHT_HAND_NAME_RE = /(?:^|[^a-z])(right|rh)(?:$|[^a-z])/i;

const midiCache = new Map<string, ParsedMidi>();
const inFlightRequests = new Map<string, Promise<ParsedMidi>>();
const noteIndexCache = new WeakMap<readonly MidiNote[], NoteLookupIndex>();

function readUint16BE(bytes: Uint8Array, offset: number): number {
  return (bytes[offset] << 8) | bytes[offset + 1];
}

function readUint32BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>>
    0
  );
}

function readAscii(bytes: Uint8Array, start: number, end: number): string {
  const safeEnd = Math.min(bytes.length, end);
  if (safeEnd <= start) return "";
  if (typeof TextDecoder !== "undefined") {
    try {
      return new TextDecoder("utf-8", { fatal: false }).decode(
        bytes.subarray(start, safeEnd),
      );
    } catch {
      // Fall through to byte-by-byte ASCII decoding.
    }
  }
  let out = "";
  for (let i = start; i < safeEnd; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function readVlq(
  bytes: Uint8Array,
  start: number,
  limit: number,
): { value: number; next: number } {
  let value = 0;
  let pos = start;
  const maxEnd = Math.min(limit, start + 4);
  while (pos < maxEnd) {
    const byte = bytes[pos++];
    value = (value << 7) | (byte & 0x7f);
    if ((byte & 0x80) === 0) {
      break;
    }
  }
  return { value, next: pos };
}

function findHeaderOffset(bytes: Uint8Array): number {
  if (bytes.length < 14) return -1;
  if (
    bytes[0] === 0x4d &&
    bytes[1] === 0x54 &&
    bytes[2] === 0x68 &&
    bytes[3] === 0x64
  ) {
    return 0;
  }
  // Support RIFF/RMID or minor leading padding by scanning for "MThd".
  const limit = Math.min(bytes.length - 14, 1024);
  for (let i = 1; i <= limit; i++) {
    if (
      bytes[i] === 0x4d &&
      bytes[i + 1] === 0x54 &&
      bytes[i + 2] === 0x68 &&
      bytes[i + 3] === 0x64
    ) {
      return i;
    }
  }
  return -1;
}

function buildTempoSegments(
  events: TempoEvent[],
  ticksPerBeat: number,
): TempoSegment[] {
  if (events.length === 0) {
    return [{ tick: 0, timeSec: 0, usPerBeat: DEFAULT_US_PER_BEAT }];
  }

  const sorted = [...events].sort((a, b) => a.tick - b.tick || a.order - b.order);

  // Deduplicate same-tick tempo events, keeping the latest event at that tick.
  const deduped: TempoEvent[] = [];
  for (const ev of sorted) {
    if (deduped.length > 0 && deduped[deduped.length - 1].tick === ev.tick) {
      deduped[deduped.length - 1] = ev;
    } else {
      deduped.push(ev);
    }
  }

  const segments: TempoSegment[] = [];
  let startIdx = 0;

  if (deduped[0].tick === 0) {
    segments.push({ tick: 0, timeSec: 0, usPerBeat: deduped[0].usPerBeat });
    startIdx = 1;
  } else {
    segments.push({ tick: 0, timeSec: 0, usPerBeat: DEFAULT_US_PER_BEAT });
  }

  for (let i = startIdx; i < deduped.length; i++) {
    const prev = segments[segments.length - 1];
    const curr = deduped[i];
    const deltaTicks = Math.max(0, curr.tick - prev.tick);
    const deltaSec = (deltaTicks / ticksPerBeat) * (prev.usPerBeat / 1_000_000);
    segments.push({
      tick: curr.tick,
      timeSec: prev.timeSec + deltaSec,
      usPerBeat: curr.usPerBeat,
    });
  }

  return segments;
}

function createTickToSeconds(
  division: number,
  tempoEvents: TempoEvent[],
): (tick: number) => number {
  if ((division & 0x8000) !== 0) {
    // SMPTE division: upper byte is signed negative frames/sec, lower byte is ticks/frame.
    const rawFps = (division >> 8) & 0xff;
    const negFps = rawFps >= 128 ? rawFps - 256 : -rawFps;
    const absFps = Math.abs(negFps);
    const fps = absFps === 29 ? 29.97 : absFps || 24;
    const ticksPerFrame = (division & 0xff) || 1;
    const ticksPerSecond = fps * ticksPerFrame;
    return (tick: number) => Math.max(0, tick) / ticksPerSecond;
  }

  const ticksPerBeat = division > 0 ? division : 480;
  const segments = buildTempoSegments(tempoEvents, ticksPerBeat);

  return (tick: number): number => {
    const clampedTick = Math.max(0, tick);
    let lo = 0;
    let hi = segments.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (segments[mid].tick <= clampedTick) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const seg = segments[lo];
    return (
      seg.timeSec +
      ((clampedTick - seg.tick) / ticksPerBeat) * (seg.usPerBeat / 1_000_000)
    );
  };
}

function parseTrackChunk(
  bytes: Uint8Array,
  start: number,
  end: number,
  tempoEvents: TempoEvent[],
  nextTempoOrder: () => number,
): ParsedTrack {
  let pos = start;
  let tick = 0;
  let runningStatus = 0;
  let trackName = "";
  const notes: RawTrackNote[] = [];
  const sustain: RawPedalInterval[] = [];
  const activeNotes = new Map<number, Array<{ startTick: number; velocity: number }>>();
  const activeSustainByChannel = new Map<number, { startTick: number; value: number }>();

  while (pos < end) {
    const delta = readVlq(bytes, pos, end);
    pos = delta.next;
    tick += delta.value;

    if (pos >= end) break;

    let status = bytes[pos];
    if ((status & 0x80) !== 0) {
      pos += 1;
      if (status < 0xf0) {
        runningStatus = status;
      } else if (status === 0xf0 || status === 0xf7) {
        runningStatus = 0;
      }
    } else {
      if (runningStatus === 0) {
        // Corrupt/unknown orphan data byte; skip safely.
        pos += 1;
        continue;
      }
      status = runningStatus;
    }

    if (status === 0xff) {
      // Meta event
      if (pos >= end) break;
      const metaType = bytes[pos++];
      const metaLen = readVlq(bytes, pos, end);
      pos = metaLen.next;
      const dataStart = pos;
      const dataEnd = Math.min(end, dataStart + metaLen.value);

      if (metaType === 0x51 && dataEnd - dataStart >= 3) {
        const usPerBeat =
          (bytes[dataStart] << 16) |
          (bytes[dataStart + 1] << 8) |
          bytes[dataStart + 2];
        if (usPerBeat > 0) {
          tempoEvents.push({
            tick,
            usPerBeat,
            order: nextTempoOrder(),
          });
        }
      } else if (metaType === 0x03 && dataEnd > dataStart) {
        const decoded = readAscii(bytes, dataStart, dataEnd).trim();
        if (decoded && !trackName) {
          trackName = decoded;
        }
      } else if (metaType === 0x2f) {
        // End of track
        pos = dataEnd;
        break;
      }

      pos = dataEnd;
      continue;
    }

    if (status === 0xf0 || status === 0xf7) {
      // SysEx event
      const sysexLen = readVlq(bytes, pos, end);
      pos = Math.min(end, sysexLen.next + sysexLen.value);
      continue;
    }

    if (status >= 0xf1) {
      // Other system common / realtime messages
      if (status === 0xf1 || status === 0xf3) {
        pos = Math.min(end, pos + 1);
      } else if (status === 0xf2) {
        pos = Math.min(end, pos + 2);
      }
      continue;
    }

    const eventType = status & 0xf0;
    const channel = status & 0x0f;

    if (eventType === 0xc0 || eventType === 0xd0) {
      // 1-byte channel voice events: Program Change, Channel Pressure
      pos = Math.min(end, pos + 1);
      continue;
    }

    // 2-byte channel voice events: 0x80, 0x90, 0xA0, 0xB0, 0xE0
    if (pos + 2 > end) break;
    const data1 = bytes[pos++];
    const data2 = bytes[pos++];

    if (eventType === 0x90 && data2 > 0) {
      const key = (channel << 8) | data1;
      let stack = activeNotes.get(key);
      if (!stack) {
        stack = [];
        activeNotes.set(key, stack);
      }
      stack.push({ startTick: tick, velocity: data2 });
    } else if (eventType === 0x80 || (eventType === 0x90 && data2 === 0)) {
      const key = (channel << 8) | data1;
      const stack = activeNotes.get(key);
      if (stack && stack.length > 0) {
        const started = stack.shift()!;
        notes.push({
          pitch: data1,
          startTick: started.startTick,
          endTick: Math.max(started.startTick, tick),
          velocity: started.velocity,
        });
      }
    } else if (eventType === 0xb0 && data1 === 64) {
      if (data2 >= 64) {
        if (!activeSustainByChannel.has(channel)) {
          activeSustainByChannel.set(channel, { startTick: tick, value: data2 });
        } else {
          const cur = activeSustainByChannel.get(channel)!;
          if (data2 > cur.value) cur.value = data2;
        }
      } else {
        const open = activeSustainByChannel.get(channel);
        if (open) {
          activeSustainByChannel.delete(channel);
          if (tick > open.startTick) {
            sustain.push({
              startTick: open.startTick,
              endTick: tick,
              value: open.value,
            });
          }
        }
      }
    }
  }

  // Close any unterminated notes gracefully (e.g., truncated tracks).
  for (const [key, stack] of activeNotes.entries()) {
    const pitch = key & 0xff;
    for (const started of stack) {
      notes.push({
        pitch,
        startTick: started.startTick,
        endTick: Math.max(started.startTick, tick),
        velocity: started.velocity,
      });
    }
  }

  for (const open of activeSustainByChannel.values()) {
    if (tick > open.startTick) {
      sustain.push({
        startTick: open.startTick,
        endTick: tick,
        value: open.value,
      });
    }
  }

  return { name: trackName, notes, sustain };
}

function inferTrackHand(
  trackName: string,
  noteTrackIndex: number,
): "RH" | "LH" {
  if (LEFT_HAND_NAME_RE.test(trackName)) return "LH";
  if (RIGHT_HAND_NAME_RE.test(trackName)) return "RH";
  return noteTrackIndex === 0 ? "RH" : "LH";
}

function clampPitch(pitch: number): number {
  return Math.max(MIN_PIANO_PITCH, Math.min(MAX_PIANO_PITCH, Math.round(pitch)));
}

function clampVelocity(velocity: number): number {
  return Math.max(1, Math.min(127, Math.round(velocity)));
}

/**
 * Parse a Standard MIDI File (Format 0 or Format 1) ArrayBuffer into timed piano notes.
 * Gracefully tolerates unknown chunks/events and minor trailing or truncated bytes.
 */
export function parseMidiArrayBuffer(buffer: ArrayBuffer): ParsedMidi {
  if (!buffer || buffer.byteLength < 14) {
    return { notes: [], durationSec: 0, sustainIntervals: [] };
  }

  const bytes = new Uint8Array(buffer);
  const headerOffset = findHeaderOffset(bytes);
  if (headerOffset < 0 || headerOffset + 14 > bytes.length) {
    return { notes: [], durationSec: 0, sustainIntervals: [] };
  }

  const headerLength = readUint32BE(bytes, headerOffset + 4);
  if (headerLength < 6) {
    return { notes: [], durationSec: 0, sustainIntervals: [] };
  }

  // Bytes [8..10): format, [10..12): track count, [12..14): division
  const numTracks = readUint16BE(bytes, headerOffset + 10);
  const division = readUint16BE(bytes, headerOffset + 12);

  let offset = headerOffset + 8 + headerLength;
  const tempoEvents: TempoEvent[] = [];
  let tempoOrder = 0;
  const parsedTracks: ParsedTrack[] = [];

  while (offset + 8 <= bytes.length) {
    const chunkId = readAscii(bytes, offset, offset + 4);
    const chunkLength = readUint32BE(bytes, offset + 4);
    const dataStart = offset + 8;
    const dataEnd = Math.min(bytes.length, dataStart + chunkLength);

    if (chunkId === "MTrk") {
      parsedTracks.push(
        parseTrackChunk(
          bytes,
          dataStart,
          dataEnd,
          tempoEvents,
          () => tempoOrder++,
        ),
      );
      if (numTracks > 0 && parsedTracks.length >= numTracks) {
        // Stop once declared track count is reached if trailing junk exists.
        // Note: continue only if another MTrk immediately follows? Standard SMF ends here.
        break;
      }
    }

    offset = dataEnd;
    if (dataEnd >= bytes.length) break;
  }

  const noteBearingTracks = parsedTracks.filter((t) => t.notes.length > 0);
  if (noteBearingTracks.length === 0) {
    return { notes: [], durationSec: 0, sustainIntervals: [] };
  }

  const tickToSec = createTickToSeconds(division, tempoEvents);
  const hasMultipleNoteTracks = noteBearingTracks.length > 1;
  const notes: MidiNote[] = [];
  let durationSec = 0;

  for (let trackIdx = 0; trackIdx < noteBearingTracks.length; trackIdx++) {
    const track = noteBearingTracks[trackIdx];
    const trackHand = hasMultipleNoteTracks
      ? inferTrackHand(track.name, trackIdx)
      : null;

    for (const raw of track.notes) {
      const pitch = clampPitch(raw.pitch);
      const velocity = clampVelocity(raw.velocity);
      const start = tickToSec(raw.startTick);
      const rawEnd = tickToSec(raw.endTick);
      const end = rawEnd > start ? rawEnd : start + MIN_NOTE_DURATION_SEC;
      const hand: "RH" | "LH" =
        trackHand !== null ? trackHand : pitch >= 60 ? "RH" : "LH";

      if (end > durationSec) {
        durationSec = end;
      }

      notes.push({
        pitch,
        start,
        end,
        velocity,
        track: trackIdx,
        hand,
      });
    }
  }

  notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch || a.track - b.track);

  const rawSustainSec: MidiPedalInterval[] = [];
  for (const track of parsedTracks) {
    for (const iv of track.sustain) {
      const start = tickToSec(iv.startTick);
      const end = tickToSec(iv.endTick);
      if (end > start + 0.01) {
        rawSustainSec.push({ start, end, value: clampVelocity(iv.value) });
      }
    }
  }
  rawSustainSec.sort((a, b) => a.start - b.start || a.end - b.end);

  const sustainIntervals: MidiPedalInterval[] = [];
  for (const iv of rawSustainSec) {
    const prev = sustainIntervals[sustainIntervals.length - 1];
    if (prev && iv.start <= prev.end + 0.02) {
      if (iv.end > prev.end) prev.end = iv.end;
      if (iv.value > prev.value) prev.value = iv.value;
    } else {
      sustainIntervals.push({ start: iv.start, end: iv.end, value: iv.value });
    }
  }

  return { notes, durationSec, sustainIntervals };
}

/**
 * Compute a normalized [0, 1] density/velocity energy profile across `buckets` time slices.
 */
export function computeDensityProfile(
  notes: readonly MidiNote[],
  durationSec: number,
  buckets = 96,
): number[] {
  const count = Math.floor(buckets);
  if (count <= 0) return [];

  const profile = new Array<number>(count).fill(0);
  if (notes.length === 0) return profile;

  let effectiveDuration =
    Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  if (effectiveDuration <= 0) {
    for (let i = 0; i < notes.length; i++) {
      if (notes[i].end > effectiveDuration) {
        effectiveDuration = notes[i].end;
      }
    }
  }
  if (effectiveDuration <= 0) return profile;

  const bucketDuration = effectiveDuration / count;

  for (let i = 0; i < notes.length; i++) {
    const note = notes[i];
    const velWeight = clampVelocity(note.velocity) / 127;
    const startSec = Math.max(0, note.start);
    const endSec = Math.max(startSec, Math.min(effectiveDuration, note.end));

    // Attack impulse in the onset bucket gives crisp rhythmic phrasing.
    const startBucket = Math.min(
      count - 1,
      Math.max(0, Math.floor(startSec / bucketDuration)),
    );
    profile[startBucket] += 0.7 * velWeight;

    // Sustained energy proportional to overlap across spanned buckets.
    const endBucket = Math.min(
      count - 1,
      Math.max(startBucket, Math.floor(Math.max(startSec, endSec - 1e-6) / bucketDuration)),
    );
    for (let b = startBucket; b <= endBucket; b++) {
      const bStart = b * bucketDuration;
      const bEnd = bStart + bucketDuration;
      const overlap = Math.max(0, Math.min(endSec, bEnd) - Math.max(startSec, bStart));
      if (overlap > 0) {
        profile[b] += 0.3 * velWeight * (overlap / bucketDuration);
      }
    }
  }

  let maxVal = 0;
  for (let i = 0; i < count; i++) {
    if (profile[i] > maxVal) maxVal = profile[i];
  }
  if (maxVal <= 0) return profile;

  // Perceptual compression keeps pianissimo phrases legible while fortissimo hits 1.0.
  for (let i = 0; i < count; i++) {
    if (profile[i] > 0) {
      profile[i] = Math.min(1, Math.pow(profile[i] / maxVal, 0.78));
    }
  }

  return profile;
}

function getOrBuildNoteIndex(notes: readonly MidiNote[]): NoteLookupIndex {
  const cached = noteIndexCache.get(notes);
  if (cached) return cached;

  const len = notes.length;
  let isSorted = true;
  const prefixMaxEnd = new Float64Array(len);
  let runningMax = -Infinity;

  for (let i = 0; i < len; i++) {
    if (i > 0 && notes[i].start < notes[i - 1].start) {
      isSorted = false;
    }
    if (notes[i].end > runningMax) {
      runningMax = notes[i].end;
    }
    prefixMaxEnd[i] = runningMax;
  }

  const index: NoteLookupIndex = { isSorted, prefixMaxEnd };
  noteIndexCache.set(notes, index);
  return index;
}

function insertActiveNote(
  active: Map<number, { hand: "RH" | "LH"; velocity: number }>,
  note: MidiNote,
): void {
  const existing = active.get(note.pitch);
  if (!existing) {
    active.set(note.pitch, { hand: note.hand, velocity: note.velocity });
    return;
  }

  if (existing.hand !== note.hand) {
    if (note.hand === "RH") {
      active.set(note.pitch, { hand: "RH", velocity: note.velocity });
    }
    return;
  }

  if (note.velocity > existing.velocity) {
    active.set(note.pitch, { hand: note.hand, velocity: note.velocity });
  }
}

/**
 * Fast lookup of notes sounding at `timeSec` (`note.start <= timeSec < note.end`).
 * When duplicate pitches overlap, prefers `"RH"` over `"LH"`, then higher velocity.
 */
export function getActiveNotesAtTime(
  notes: readonly MidiNote[],
  timeSec: number,
): Map<number, { hand: "RH" | "LH"; velocity: number }> {
  const active = new Map<number, { hand: "RH" | "LH"; velocity: number }>();
  if (notes.length === 0 || !Number.isFinite(timeSec) || timeSec < 0) {
    return active;
  }

  const { isSorted, prefixMaxEnd } = getOrBuildNoteIndex(notes);

  if (!isSorted) {
    for (let i = 0; i < notes.length; i++) {
      const note = notes[i];
      if (note.start <= timeSec && timeSec < note.end) {
        insertActiveNote(active, note);
      }
    }
    return active;
  }

  // Upper bound: first index where notes[i].start > timeSec
  let lo = 0;
  let hi = notes.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (notes[mid].start <= timeSec) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  // Scan backwards only while prefixMaxEnd[i] > timeSec -> O(log N + active window)
  for (let i = lo - 1; i >= 0; i--) {
    if (prefixMaxEnd[i] <= timeSec) {
      break;
    }
    const note = notes[i];
    if (timeSec < note.end) {
      insertActiveNote(active, note);
    }
  }

  return active;
}

function createAbortError(signal?: AbortSignal): Error {
  if (signal?.reason instanceof Error) return signal.reason;
  if (typeof DOMException !== "undefined") {
    return new DOMException("The MIDI fetch was aborted.", "AbortError");
  }
  const err = new Error("The MIDI fetch was aborted.");
  err.name = "AbortError";
  return err;
}

function waitWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    return Promise.reject(createAbortError(signal));
  }

  return new Promise<T>((resolve, reject) => {
    const onAbort = () => {
      reject(createAbortError(signal));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
}

function setCachedMidi(url: string, parsed: ParsedMidi): void {
  if (midiCache.has(url)) {
    midiCache.delete(url);
  } else if (midiCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = midiCache.keys().next().value;
    if (oldestKey !== undefined) {
      midiCache.delete(oldestKey);
    }
  }
  midiCache.set(url, parsed);
}

/**
 * Fetch and parse a MIDI file URL with a bounded (32-entry) in-memory cache
 * and deduplication of concurrent in-flight requests.
 */
export async function fetchAndParseMidi(
  url: string,
  signal?: AbortSignal,
): Promise<ParsedMidi> {
  if (signal?.aborted) {
    throw createAbortError(signal);
  }

  const cached = midiCache.get(url);
  if (cached) {
    // Refresh recency for LRU eviction.
    setCachedMidi(url, cached);
    return cached;
  }

  let pending = inFlightRequests.get(url);
  if (!pending) {
    pending = (async () => {
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(
          `Failed to load MIDI (${response.status} ${response.statusText}): ${url}`,
        );
      }
      const buffer = await response.arrayBuffer();
      const parsed = parseMidiArrayBuffer(buffer);
      setCachedMidi(url, parsed);
      return parsed;
    })();

    inFlightRequests.set(url, pending);
    pending.finally(() => {
      if (inFlightRequests.get(url) === pending) {
        inFlightRequests.delete(url);
      }
    });
  }

  return waitWithSignal(pending, signal);
}

const NOTE_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"] as const;

export function formatMidiPitch(midi: number): string {
  const pc = ((Math.round(midi) % 12) + 12) % 12;
  const oct = Math.floor(Math.round(midi) / 12) - 1;
  return `${NOTE_NAMES[pc]}${oct}`;
}

/**
 * Binary-search whether the sustain pedal (CC64) is depressed at `timeSec`.
 */
export function isSustainActiveAtTime(
  intervals: readonly MidiPedalInterval[],
  timeSec: number,
): boolean {
  if (intervals.length === 0 || !Number.isFinite(timeSec) || timeSec < 0) {
    return false;
  }
  let lo = 0;
  let hi = intervals.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const iv = intervals[mid];
    if (timeSec < iv.start) {
      hi = mid - 1;
    } else if (timeSec >= iv.end) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}
