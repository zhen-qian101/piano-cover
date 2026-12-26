import { useEffect, useMemo, useRef, useState } from "react";
import { Building2, Coffee, Home, Lamp, Play, Sparkles } from "lucide-react";
import { formatMidiPitch, type ParsedMidi } from "../lib/midi";
import { PianistAnimator, buildFingeringPlan } from "../lib/pianoFingering";
import { FeltPianoSynth } from "../lib/pianoSynth";
import {
  BACKDROP_OPTIONS,
  BACKDROP_STORAGE_KEY,
  type BackdropId,
  type CameraAngle,
} from "../lib/raccoonBackgrounds";
import { RaccoonPianoRenderer } from "../lib/raccoonRenderer";
import type { ThemeMode } from "../types";

interface RaccoonPianoStageProps {
  parsedMidi: ParsedMidi | null;
  getPlaybackTime: () => number;
  isPlaying: boolean;
  hasAudio: boolean;
  tempoBpm: number;
  theme: ThemeMode;
  focusMode: boolean;
  onTogglePlay: () => void;
}

const ANGLE_OPTIONS: ReadonlyArray<{ id: CameraAngle; label: string }> = [
  { id: "stage", label: "Stage" },
  { id: "hands", label: "Hands" },
  { id: "overhead", label: "Overhead" },
  { id: "side", label: "Side" },
];

const BACKDROP_IDS = new Set<string>(BACKDROP_OPTIONS.map((b) => b.id));

function readInitialBackdrop(): BackdropId {
  try {
    const saved = localStorage.getItem(BACKDROP_STORAGE_KEY);
    if (saved && BACKDROP_IDS.has(saved)) return saved as BackdropId;
  } catch {
    // Ignore storage access errors in private browsing.
  }
  return "concert";
}

function getPrefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function renderBackdropIcon(id: BackdropId) {
  switch (id) {
    case "living_room":
      return <Home size={11} strokeWidth={1.6} aria-hidden="true" />;
    case "rooftop":
      return <Building2 size={11} strokeWidth={1.6} aria-hidden="true" />;
    case "studio":
      return <Lamp size={11} strokeWidth={1.6} aria-hidden="true" />;
    case "cafe":
      return <Coffee size={11} strokeWidth={1.6} aria-hidden="true" />;
    case "concert":
    default:
      return <Sparkles size={11} strokeWidth={1.6} aria-hidden="true" />;
  }
}

export function RaccoonPianoStage({
  parsedMidi,
  getPlaybackTime,
  isPlaying,
  hasAudio,
  tempoBpm,
  theme,
  focusMode,
  onTogglePlay,
}: RaccoonPianoStageProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<RaccoonPianoRenderer | null>(null);
  const animatorRef = useRef<PianistAnimator | null>(null);
  const synthRef = useRef<FeltPianoSynth | null>(null);
  const userKeysRef = useRef<Map<number, number>>(new Map());
  const pressedKeyRef = useRef<number | null>(null);
  const getTimeRef = useRef(getPlaybackTime);
  const isPlayingRef = useRef(isPlaying);
  const tempoRef = useRef(tempoBpm);
  const themeRef = useRef(theme);
  const reducedMotionRef = useRef(getPrefersReducedMotion());
  const lastHudSigRef = useRef("");

  const [angle, setAngle] = useState<CameraAngle>("stage");
  const [backdrop, setBackdrop] = useState<BackdropId>(readInitialBackdrop);
  const [hud, setHud] = useState<{ rh: string; lh: string; pedal: boolean }>({
    rh: "",
    lh: "",
    pedal: false,
  });

  const angleRef = useRef(angle);
  const backdropRef = useRef(backdrop);
  getTimeRef.current = getPlaybackTime;
  isPlayingRef.current = isPlaying;
  tempoRef.current = tempoBpm;
  themeRef.current = theme;
  angleRef.current = angle;
  backdropRef.current = backdrop;

  const plan = useMemo(() => buildFingeringPlan(parsedMidi), [parsedMidi]);

  useEffect(() => {
    try {
      localStorage.setItem(BACKDROP_STORAGE_KEY, backdrop);
    } catch {
      // Ignore storage access errors in private browsing.
    }
  }, [backdrop]);

  useEffect(() => {
    if (!animatorRef.current) {
      animatorRef.current = new PianistAnimator(plan);
    } else {
      animatorRef.current.setPlan(plan);
    }
    lastHudSigRef.current = "";
    setHud({ rh: "", lh: "", pedal: false });
  }, [plan]);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => {
      reducedMotionRef.current = mq.matches;
    };
    onChange();
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!animatorRef.current) animatorRef.current = new PianistAnimator(plan);
    if (!rendererRef.current) rendererRef.current = new RaccoonPianoRenderer();

    const syncCanvasSize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(1, wrap.clientWidth);
      const ch = Math.max(1, wrap.clientHeight);
      const pw = Math.round(cw * dpr);
      const ph = Math.round(ch * dpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      return { cw, ch, dpr };
    };

    const ro = new ResizeObserver(() => {
      syncCanvasSize();
    });
    ro.observe(wrap);

    let rafId = 0;
    let lastNow = performance.now();
    let hidden = typeof document !== "undefined" ? document.hidden : false;

    const tick = (now: number) => {
      if (hidden) {
        rafId = 0;
        return;
      }
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;
      const timeSec = getTimeRef.current();
      const frame = animatorRef.current!.update({
        timeSec,
        dt,
        isPlaying: isPlayingRef.current,
        tempoBpm: tempoRef.current,
        reducedMotion: reducedMotionRef.current,
        userKeys: userKeysRef.current,
      });

      const { cw, ch, dpr } = syncCanvasSize();
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      rendererRef.current!.render(ctx, cw, ch, frame, {
        angle: angleRef.current,
        backdrop: backdropRef.current,
        theme: themeRef.current,
        timeSec: now / 1000,
        dt,
        reducedMotion: reducedMotionRef.current,
      });
      ctx.restore();

      const rhSig = frame.activeRhPitches.slice(0, 5).join(",");
      const lhSig = frame.activeLhPitches.slice(0, 5).join(",");
      const ped = frame.sustainPedal >= 0.45;
      const sig = `${rhSig}|${lhSig}|${ped ? 1 : 0}`;
      if (sig !== lastHudSigRef.current) {
        lastHudSigRef.current = sig;
        setHud({
          rh: frame.activeRhPitches.slice(0, 5).map(formatMidiPitch).join(" "),
          lh: frame.activeLhPitches.slice(0, 5).map(formatMidiPitch).join(" "),
          pedal: ped,
        });
      }

      rafId = window.requestAnimationFrame(tick);
    };

    const onVisibility = () => {
      hidden = document.hidden;
      if (hidden && rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      } else if (!hidden && !rafId) {
        lastNow = performance.now();
        rafId = window.requestAnimationFrame(tick);
      }
    };

    document.addEventListener("visibilitychange", onVisibility);
    if (!hidden) {
      rafId = window.requestAnimationFrame(tick);
    }

    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      if (rafId) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      synthRef.current?.dispose();
      synthRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const releasePressedKey = () => {
    const prev = pressedKeyRef.current;
    if (prev !== null) {
      pressedKeyRef.current = null;
      synthRef.current?.noteOff(prev);
      userKeysRef.current.delete(prev);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const hit = rendererRef.current?.hitTestKey(e.clientX - rect.left, e.clientY - rect.top);
    if (hit === null || hit === undefined) return;
    if (!synthRef.current) synthRef.current = new FeltPianoSynth();
    releasePressedKey();
    pressedKeyRef.current = hit;
    synthRef.current.noteOn(hit, 0.8);
    userKeysRef.current.set(hit, 0.8);
  };

  const midiCount = parsedMidi?.notes.length ?? 0;

  return (
    <section
      className={`raccoon-stage${focusMode ? " is-focus" : ""}`}
      data-testid="raccoon-piano-stage"
      aria-label="2D illustrated raccoon in a suit playing 88-key concert grand piano"
    >
      <div className="raccoon-toolbar">
        <div className="raccoon-hud-left">
          <span className="eyebrow raccoon-eyebrow">Raccoon Recital</span>
          <span className="raccoon-sep" aria-hidden="true">
            /
          </span>
          <span className="raccoon-readout" aria-live="polite" data-testid="raccoon-readout">
            {hud.rh || hud.lh ? (
              <>
                {hud.lh ? (
                  <span className="raccoon-voice raccoon-voice--lh">LH {hud.lh}</span>
                ) : null}
                {hud.rh ? (
                  <span className="raccoon-voice raccoon-voice--rh">RH {hud.rh}</span>
                ) : null}
              </>
            ) : midiCount > 0 ? (
              <span className="raccoon-idle-meta">{midiCount} MIDI notes synced</span>
            ) : (
              <span className="raccoon-idle-meta">Loading MIDI performance…</span>
            )}
          </span>
          {hud.pedal ? <span className="raccoon-ped-badge">PED</span> : null}
        </div>

        <div className="raccoon-hud-right">
          <div className="raccoon-legend" aria-hidden="true">
            <span className="raccoon-legend-item">
              <span className="raccoon-swatch raccoon-swatch--rh" />
              <span>RH</span>
            </span>
            <span className="raccoon-legend-item">
              <span className="raccoon-swatch raccoon-swatch--lh" />
              <span>LH</span>
            </span>
          </div>

          <div className="raccoon-cam-group" role="group" aria-label="Camera angle">
            {ANGLE_OPTIONS.map((a) => (
              <button
                key={a.id}
                type="button"
                className="raccoon-cam-btn"
                aria-pressed={angle === a.id}
                onClick={() => setAngle(a.id)}
              >
                {a.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="raccoon-backdrop-bar" role="group" aria-label="Scene background">
        <span className="raccoon-backdrop-label">Scene</span>
        <div className="raccoon-backdrop-list">
          {BACKDROP_OPTIONS.map((b) => (
            <button
              key={b.id}
              type="button"
              className="raccoon-backdrop-btn"
              aria-pressed={backdrop === b.id}
              onClick={() => setBackdrop(b.id)}
            >
              {renderBackdropIcon(b.id)}
              <span>{b.label}</span>
            </button>
          ))}
        </div>
      </div>

      <div ref={wrapRef} className="raccoon-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="raccoon-canvas"
          aria-label="Animated raccoon in a suit playing 88 piano keys in sync with MIDI"
          onPointerDown={handlePointerDown}
          onPointerUp={releasePressedKey}
          onPointerCancel={releasePressedKey}
          onPointerLeave={releasePressedKey}
        />

        {hasAudio && !isPlaying ? (
          <button
            type="button"
            className="raccoon-play-overlay"
            aria-label="Start raccoon piano recital"
            onClick={onTogglePlay}
          >
            <span className="raccoon-play-circle">
              <Play size={16} strokeWidth={1.7} fill="currentColor" aria-hidden="true" />
            </span>
            <span className="raccoon-play-label">Play Recital</span>
          </button>
        ) : null}

        <div className="raccoon-hint" aria-hidden="true">
          Click keys to play · 88-key MIDI sync
        </div>
      </div>
    </section>
  );
}
