import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Keyboard, Minus, Plus, Usb } from "lucide-react";
import { FeltPianoSynth } from "../lib/pianoSynth";
import type { ActiveNoteInfo } from "./AcousticStringsCanvas";

interface InteractivePianoRibbonProps {
  activePlaybackNotes: Map<number, ActiveNoteInfo>;
  isPlaybackActive: boolean;
  dialogOpen: boolean;
  midiNoteCount: number;
}

interface PianoKeySpec {
  midi: number;
  isBlack: boolean;
  label: string;
  octaveLabel: string;
  leftPct: number;
  widthPct: number;
}

const NOTE_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"] as const;
const BLACK_CLASSES = new Set([1, 3, 6, 8, 10]);

// Subtle authentic acoustic-piano offset fractions for ebony sharps relative to the crack
const BLACK_OFFSET_FRAC: Record<number, number> = {
  1: -0.09,
  3: 0.09,
  6: -0.11,
  8: 0.0,
  10: 0.11,
};

const WHITE_KEY_COUNT = 52;
const WHITE_WIDTH_PCT = 100 / WHITE_KEY_COUNT;
const BLACK_WIDTH_PCT = WHITE_WIDTH_PCT * 0.62;

// Computer keyboard mapping (13 keys: C..C+1)
const QWERTY_MAP: ReadonlyArray<{ code: string; keycap: string; semitone: number }> = [
  { code: "KeyA", keycap: "A", semitone: 0 },
  { code: "KeyW", keycap: "W", semitone: 1 },
  { code: "KeyS", keycap: "S", semitone: 2 },
  { code: "KeyE", keycap: "E", semitone: 3 },
  { code: "KeyD", keycap: "D", semitone: 4 },
  { code: "KeyF", keycap: "F", semitone: 5 },
  { code: "KeyT", keycap: "T", semitone: 6 },
  { code: "KeyG", keycap: "G", semitone: 7 },
  { code: "KeyY", keycap: "Y", semitone: 8 },
  { code: "KeyH", keycap: "H", semitone: 9 },
  { code: "KeyU", keycap: "U", semitone: 10 },
  { code: "KeyJ", keycap: "J", semitone: 11 },
  { code: "KeyK", keycap: "K", semitone: 12 },
];

export function formatMidiPitch(midi: number): string {
  const pc = ((midi % 12) + 12) % 12;
  const oct = Math.floor(midi / 12) - 1;
  return `${NOTE_NAMES[pc]}${oct}`;
}

function build88Keys(): { whiteKeys: PianoKeySpec[]; blackKeys: PianoKeySpec[] } {
  const whiteKeys: PianoKeySpec[] = [];
  const blackKeys: PianoKeySpec[] = [];
  let whiteIdx = 0;

  for (let midi = 21; midi <= 108; midi++) {
    const pc = midi % 12;
    const isBlack = BLACK_CLASSES.has(pc);
    const label = formatMidiPitch(midi);
    if (!isBlack) {
      whiteKeys.push({
        midi,
        isBlack: false,
        label,
        octaveLabel: pc === 0 ? label : "",
        leftPct: whiteIdx * WHITE_WIDTH_PCT,
        widthPct: WHITE_WIDTH_PCT,
      });
      whiteIdx += 1;
    } else {
      const crackCenterPct = whiteIdx * WHITE_WIDTH_PCT;
      const offsetPct = (BLACK_OFFSET_FRAC[pc] ?? 0) * WHITE_WIDTH_PCT;
      blackKeys.push({
        midi,
        isBlack: true,
        label,
        octaveLabel: "",
        leftPct: crackCenterPct - BLACK_WIDTH_PCT / 2 + offsetPct,
        widthPct: BLACK_WIDTH_PCT,
      });
    }
  }
  return { whiteKeys, blackKeys };
}

const { whiteKeys: WHITE_KEYS, blackKeys: BLACK_KEYS } = build88Keys();

interface MidiMessageLike {
  data: Uint8Array | null;
}

interface MidiInputLike {
  onmidimessage: ((event: MidiMessageLike) => void) | null;
}

interface MidiAccessLike {
  inputs: {
    forEach: (cb: (input: MidiInputLike) => void) => void;
  };
  onstatechange: (() => void) | null;
}

export function InteractivePianoRibbon({
  activePlaybackNotes,
  isPlaybackActive,
  dialogOpen,
  midiNoteCount,
}: InteractivePianoRibbonProps) {
  const synthRef = useRef<FeltPianoSynth | null>(null);
  const scrollWrapRef = useRef<HTMLDivElement | null>(null);
  const draggingPointerIdRef = useRef<number | null>(null);
  const draggedPitchRef = useRef<number | null>(null);
  const lastPointerDownAtRef = useRef<number>(0);
  const heldQwertyRef = useRef<Map<string, number>>(new Map());
  const flashTimerRef = useRef<number | null>(null);
  const midiAccessRef = useRef<MidiAccessLike | null>(null);

  const [userActiveNotes, setUserActiveNotes] = useState<Set<number>>(() => new Set());
  const [recentStruckPitch, setRecentStruckPitch] = useState<number | null>(null);
  const [sustain, setSustain] = useState(false);
  const [octave, setOctave] = useState(4);
  const [qwertyEnabled, setQwertyEnabled] = useState(false);
  const [midiSupported] = useState(
    () => typeof navigator !== "undefined" && "requestMIDIAccess" in navigator,
  );
  const [midiStatus, setMidiStatus] = useState<"idle" | "connected" | "unavailable">("idle");
  const [midiDeviceCount, setMidiDeviceCount] = useState(0);

  const getSynth = useCallback((): FeltPianoSynth => {
    if (!synthRef.current) {
      synthRef.current = new FeltPianoSynth();
    }
    return synthRef.current;
  }, []);

  // Center keyboard scroll around Middle C on narrow touch screens.
  useEffect(() => {
    const el = scrollWrapRef.current;
    if (!el) return;
    if (el.scrollWidth > el.clientWidth) {
      el.scrollLeft = Math.max(0, (el.scrollWidth - el.clientWidth) * 0.44);
    }
  }, []);

  // Clean up synth & timers on unmount.
  useEffect(() => {
    return () => {
      if (flashTimerRef.current !== null) {
        window.clearTimeout(flashTimerRef.current);
      }
      if (midiAccessRef.current) {
        midiAccessRef.current.inputs.forEach((input) => {
          input.onmidimessage = null;
        });
        midiAccessRef.current.onstatechange = null;
      }
      synthRef.current?.dispose();
      synthRef.current = null;
    };
  }, []);

  const triggerUserNoteOn = useCallback(
    (midi: number, velocity = 0.78) => {
      if (midi < 21 || midi > 108) return;
      getSynth().noteOn(midi, velocity);
      setUserActiveNotes((prev) => {
        if (prev.has(midi)) return prev;
        const next = new Set(prev);
        next.add(midi);
        return next;
      });
      setRecentStruckPitch(midi);
      if (flashTimerRef.current !== null) {
        window.clearTimeout(flashTimerRef.current);
      }
      flashTimerRef.current = window.setTimeout(() => {
        setRecentStruckPitch(null);
        flashTimerRef.current = null;
      }, 2200);
    },
    [getSynth],
  );

  const triggerUserNoteOff = useCallback((midi: number) => {
    if (midi < 21 || midi > 108) return;
    synthRef.current?.noteOff(midi);
    setUserActiveNotes((prev) => {
      if (!prev.has(midi)) return prev;
      const next = new Set(prev);
      next.delete(midi);
      return next;
    });
  }, []);

  const toggleSustain = () => {
    setSustain((prev) => {
      const next = !prev;
      getSynth().setSustain(next);
      return next;
    });
  };

  // Optional computer keyboard piano mode (`A W S E D F T G Y H U J K`)
  useEffect(() => {
    if (!qwertyEnabled || dialogOpen) {
      // Release any held computer-keyboard notes when disabling or opening dialog
      if (heldQwertyRef.current.size > 0) {
        heldQwertyRef.current.forEach((pitch) => triggerUserNoteOff(pitch));
        heldQwertyRef.current.clear();
      }
      return;
    }

    const baseMidi = (octave + 1) * 12; // C4 = 60
    const codeToSemitone = new Map(QWERTY_MAP.map((item) => [item.code, item.semitone]));

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === "Space") return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.tagName === "BUTTON" ||
          target.tagName === "A" ||
          target.tagName === "VIDEO" ||
          target.isContentEditable)
      ) {
        return;
      }
      const semi = codeToSemitone.get(e.code);
      if (semi === undefined) return;
      e.preventDefault();
      const pitch = baseMidi + semi;
      if (pitch < 21 || pitch > 108) return;
      if (!heldQwertyRef.current.has(e.code)) {
        heldQwertyRef.current.set(e.code, pitch);
        triggerUserNoteOn(pitch, 0.8);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      const pitch = heldQwertyRef.current.get(e.code);
      if (pitch === undefined) return;
      heldQwertyRef.current.delete(e.code);
      triggerUserNoteOff(pitch);
    };

    const onBlur = () => {
      heldQwertyRef.current.forEach((pitch) => triggerUserNoteOff(pitch));
      heldQwertyRef.current.clear();
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [qwertyEnabled, dialogOpen, octave, triggerUserNoteOn, triggerUserNoteOff]);

  // Optional Web MIDI controller connection (user-initiated button only)
  const connectWebMidi = async () => {
    if (!midiSupported) return;
    try {
      const requestMidi = (
        navigator as unknown as { requestMIDIAccess?: () => Promise<MidiAccessLike> }
      ).requestMIDIAccess;
      if (typeof requestMidi !== "function") {
        setMidiStatus("unavailable");
        return;
      }
      const access = await requestMidi.call(navigator);
      midiAccessRef.current = access;

      const bindInputs = () => {
        let count = 0;
        access.inputs.forEach((input) => {
          count += 1;
          input.onmidimessage = (event) => {
            const data = event.data;
            if (!data || data.length < 2) return;
            const status = data[0] & 0xf0;
            const d1 = data[1];
            const d2 = data.length > 2 ? data[2] : 0;
            if (status === 0x90 && d2 > 0) {
              triggerUserNoteOn(d1, Math.max(0.2, Math.min(1, d2 / 127)));
            } else if (status === 0x80 || (status === 0x90 && d2 === 0)) {
              triggerUserNoteOff(d1);
            } else if (status === 0xb0 && d1 === 64) {
              const ped = d2 >= 64;
              setSustain(ped);
              getSynth().setSustain(ped);
            }
          };
        });
        setMidiDeviceCount(count);
        setMidiStatus("connected");
      };

      bindInputs();
      access.onstatechange = bindInputs;
    } catch {
      setMidiStatus("unavailable");
    }
  };

  // Pointer helpers for click & drag-glissando across all 88 keys
  const resolveKeyFromPoint = (
    clientX: number,
    clientY: number,
  ): { midi: number; velocity: number } | null => {
    const el = document.elementFromPoint(clientX, clientY) as HTMLElement | null;
    const keyEl = el?.closest<HTMLElement>("[data-midi]");
    if (!keyEl) return null;
    const midi = Number(keyEl.dataset.midi);
    if (!Number.isFinite(midi)) return null;
    const rect = keyEl.getBoundingClientRect();
    const yRatio = rect.height > 0 ? Math.min(1, Math.max(0, (clientY - rect.top) / rect.height)) : 0.6;
    const velocity = 0.56 + yRatio * 0.34;
    return { midi, velocity };
  };

  const handleBedPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const hit = resolveKeyFromPoint(e.clientX, e.clientY);
    if (!hit) return;
    lastPointerDownAtRef.current = performance.now();
    draggingPointerIdRef.current = e.pointerId;
    draggedPitchRef.current = hit.midi;
    e.currentTarget.setPointerCapture(e.pointerId);
    triggerUserNoteOn(hit.midi, hit.velocity);
  };

  const handleBedClick = (e: React.MouseEvent<HTMLDivElement>) => {
    // Fallback for programmatic .click() calls that do not emit PointerEvents.
    if (performance.now() - lastPointerDownAtRef.current < 250) return;
    const target = e.target as HTMLElement | null;
    const keyEl = target?.closest<HTMLElement>("[data-midi]");
    if (!keyEl) return;
    const midi = Number(keyEl.dataset.midi);
    if (!Number.isFinite(midi)) return;
    triggerUserNoteOn(midi, 0.78);
    window.setTimeout(() => {
      triggerUserNoteOff(midi);
    }, 240);
  };

  const handleBedPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingPointerIdRef.current !== e.pointerId) return;
    const hit = resolveKeyFromPoint(e.clientX, e.clientY);
    const prev = draggedPitchRef.current;
    if (!hit) {
      if (prev !== null) {
        triggerUserNoteOff(prev);
        draggedPitchRef.current = null;
      }
      return;
    }
    if (hit.midi !== prev) {
      if (prev !== null) triggerUserNoteOff(prev);
      draggedPitchRef.current = hit.midi;
      triggerUserNoteOn(hit.midi, hit.velocity);
    }
  };

  const releaseDraggedKey = (e: React.PointerEvent<HTMLDivElement>) => {
    if (draggingPointerIdRef.current !== e.pointerId) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (draggedPitchRef.current !== null) {
      triggerUserNoteOff(draggedPitchRef.current);
      draggedPitchRef.current = null;
    }
    draggingPointerIdRef.current = null;
  };

  // Map MIDI pitch -> QWERTY keycap label when qwertyEnabled
  const keycapByMidi = useMemo(() => {
    if (!qwertyEnabled) return new Map<number, string>();
    const baseMidi = (octave + 1) * 12;
    const map = new Map<number, string>();
    for (const item of QWERTY_MAP) {
      map.set(baseMidi + item.semitone, item.keycap);
    }
    return map;
  }, [qwertyEnabled, octave]);

  // Compute live note readout string
  const activeReadout = useMemo(() => {
    const pitches = new Set<number>();
    userActiveNotes.forEach((p) => pitches.add(p));
    if (isPlaybackActive) {
      activePlaybackNotes.forEach((_, p) => pitches.add(p));
    }
    if (pitches.size > 0) {
      return Array.from(pitches)
        .sort((a, b) => a - b)
        .slice(0, 8)
        .map(formatMidiPitch)
        .join(" · ");
    }
    if (recentStruckPitch !== null) {
      return `${formatMidiPitch(recentStruckPitch)} · FELT GRAND`;
    }
    return "";
  }, [userActiveNotes, activePlaybackNotes, isPlaybackActive, recentStruckPitch]);

  const renderKey = (spec: PianoKeySpec) => {
    const playbackInfo = isPlaybackActive ? activePlaybackNotes.get(spec.midi) : undefined;
    const isUserHeld = userActiveNotes.has(spec.midi);
    const state = isUserHeld
      ? "user"
      : playbackInfo
        ? playbackInfo.hand === "RH"
          ? "rh"
          : "lh"
        : "idle";
    const keycap = keycapByMidi.get(spec.midi);

    return (
      <div
        key={spec.midi}
        role="button"
        tabIndex={-1}
        data-midi={spec.midi}
        data-note={spec.label}
        data-state={state}
        aria-label={`Piano key ${spec.label}`}
        aria-pressed={state !== "idle"}
        className={spec.isBlack ? "piano-key piano-key--black" : "piano-key piano-key--white"}
        style={{
          left: `${spec.leftPct.toFixed(4)}%`,
          width: `${spec.widthPct.toFixed(4)}%`,
        }}
      >
        {keycap ? <span className="piano-keycap">{keycap}</span> : null}
        {spec.octaveLabel ? <span className="piano-octave-mark">{spec.octaveLabel}</span> : null}
      </div>
    );
  };

  return (
    <section
      className="piano-ribbon"
      data-piano-qwerty={qwertyEnabled ? "true" : "false"}
      aria-label="Interactive 88-key grand piano ribbon"
    >
      <div className="piano-ribbon-bar shell-wide">
        <div className="piano-ribbon-left">
          <span className="eyebrow">88-Key Concert Keyboard</span>
          <span className="piano-bar-sep" aria-hidden="true">
            /
          </span>
          <span
            className={`piano-readout${activeReadout ? " is-active" : ""}`}
            aria-live="polite"
            data-testid="piano-note-readout"
          >
            {activeReadout ||
              (midiNoteCount > 0
                ? `A0 – C8 · ${midiNoteCount} MIDI events synced · Click or drag to play`
                : "A0 – C8 · Click or drag keys to play felt piano")}
          </span>
        </div>

        <div className="piano-ribbon-right">
          <div className="piano-legend" aria-hidden="true">
            <span className="piano-legend-item">
              <span className="piano-swatch piano-swatch--rh" />
              <span>RH</span>
            </span>
            <span className="piano-legend-item">
              <span className="piano-swatch piano-swatch--lh" />
              <span>LH</span>
            </span>
          </div>

          <div className="piano-controls">
            <button
              type="button"
              className="piano-ctrl-btn"
              aria-pressed={sustain}
              onClick={toggleSustain}
            >
              Sustain{sustain ? " · On" : ""}
            </button>

            <button
              type="button"
              className="piano-ctrl-btn"
              aria-pressed={qwertyEnabled}
              title="Toggle computer keyboard play (A–K). Disable to use [F] Focus Mode."
              onClick={() => setQwertyEnabled((v) => !v)}
            >
              <Keyboard size={12} strokeWidth={1.5} aria-hidden="true" />
              <span>Keys{qwertyEnabled ? ` · C${octave}` : ""}</span>
            </button>

            {qwertyEnabled ? (
              <div className="piano-octave-group" role="group" aria-label="Keyboard octave">
                <button
                  type="button"
                  className="piano-oct-btn"
                  aria-label="Lower octave"
                  disabled={octave <= 2}
                  onClick={() => setOctave((o) => Math.max(2, o - 1))}
                >
                  <Minus size={11} strokeWidth={1.5} />
                </button>
                <span className="piano-oct-val">C{octave}</span>
                <button
                  type="button"
                  className="piano-oct-btn"
                  aria-label="Raise octave"
                  disabled={octave >= 6}
                  onClick={() => setOctave((o) => Math.min(6, o + 1))}
                >
                  <Plus size={11} strokeWidth={1.5} />
                </button>
              </div>
            ) : null}

            {midiSupported ? (
              <button
                type="button"
                className="piano-ctrl-btn"
                aria-pressed={midiStatus === "connected"}
                onClick={() => void connectWebMidi()}
              >
                <Usb size={12} strokeWidth={1.5} aria-hidden="true" />
                <span>
                  {midiStatus === "connected"
                    ? `MIDI (${midiDeviceCount})`
                    : midiStatus === "unavailable"
                      ? "No MIDI"
                      : "MIDI In"}
                </span>
              </button>
            ) : null}
          </div>
        </div>
      </div>

      <div ref={scrollWrapRef} className="piano-keys-scroll">
        <div
          className="piano-keys-bed"
          role="application"
          aria-label="88 piano keys from A0 to C8"
          onPointerDown={handleBedPointerDown}
          onPointerMove={handleBedPointerMove}
          onPointerUp={releaseDraggedKey}
          onPointerCancel={releaseDraggedKey}
          onClick={handleBedClick}
        >
          {WHITE_KEYS.map(renderKey)}
          {BLACK_KEYS.map(renderKey)}
        </div>
      </div>
    </section>
  );
}
