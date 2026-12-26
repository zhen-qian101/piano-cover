import { useEffect, useMemo, useRef, useState } from "react";
import { Building2, Coffee, Home, Lamp, Play, RotateCcw, Sparkles } from "lucide-react";
import { formatMidiPitch, type ParsedMidi } from "../lib/midi";
import { PianistAnimator, buildFingeringPlan, type PianistFrame } from "../lib/pianoFingering";
import { BLACK_KEYS, KEYBOARD_HALF_WIDTH, WHITE_KEYS } from "../lib/pianoGeometry";
import { FeltPianoSynth } from "../lib/pianoSynth";
import {
  BACKDROP_OPTIONS,
  BACKDROP_STORAGE_KEY,
  type BackdropId,
  type CameraAngle,
} from "../lib/raccoonEnvironments";
import { RaccoonPianoScene } from "../lib/raccoonScene";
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

/** Graceful 2D Canvas fallback only if WebGL cannot be initialized. */
function renderFallback2D(
  canvas: HTMLCanvasElement,
  frame: PianistFrame,
  theme: ThemeMode,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, canvas.clientWidth);
  const h = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.save();
  ctx.scale(dpr, dpr);

  const isDark = theme === "dark";
  ctx.fillStyle = isDark ? "#120d10" : "#e8e1d5";
  ctx.fillRect(0, 0, w, h);

  const padX = Math.max(14, w * 0.04);
  const kbW = w - padX * 2;
  const kbH = Math.min(130, h * 0.42);
  const kbY = h - kbH - Math.max(24, h * 0.12);
  const scaleX = kbW / (KEYBOARD_HALF_WIDTH * 2);
  const worldToX = (wx: number) => padX + (wx + KEYBOARD_HALF_WIDTH) * scaleX;

  for (const wk of WHITE_KEYS) {
    const dep = frame.keyDepressions[wk.index];
    const owner = frame.keyHandOwner[wk.index];
    const x = worldToX(wk.centerX - wk.width * 0.5);
    const kw = wk.width * scaleX;
    ctx.fillStyle =
      owner === 1
        ? isDark
          ? "#f0c263"
          : "#d8a84a"
        : owner === 2
          ? isDark
            ? "#889cb0"
            : "#6f7e8d"
          : isDark
            ? "#ece8df"
            : "#fcfaf4";
    ctx.fillRect(x, kbY + dep * 4, kw, kbH - dep * 2);
    ctx.strokeStyle = isDark ? "#232320" : "#cfc9bc";
    ctx.lineWidth = 0.7;
    ctx.strokeRect(x, kbY + dep * 4, kw, kbH - dep * 2);
  }

  for (const bk of BLACK_KEYS) {
    const dep = frame.keyDepressions[bk.index];
    const owner = frame.keyHandOwner[bk.index];
    const x = worldToX(bk.centerX - bk.width * 0.5);
    const kw = bk.width * scaleX;
    ctx.fillStyle =
      owner === 1
        ? isDark
          ? "#f6d383"
          : "#e8c16c"
        : owner === 2
          ? isDark
            ? "#a4b8cc"
            : "#8da0b2"
          : "#141413";
    ctx.fillRect(x, kbY + dep * 3.5, kw, kbH * 0.62);
  }

  ctx.fillStyle = isDark ? "rgba(244,243,238,0.7)" : "rgba(11,11,11,0.7)";
  ctx.font = "11px 'IBM Plex Mono', monospace";
  ctx.textAlign = "center";
  ctx.fillText("2D keyboard fallback active (WebGL unavailable)", w * 0.5, 28);
  ctx.restore();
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
  const hostRef = useRef<HTMLDivElement | null>(null);
  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sceneRef = useRef<RaccoonPianoScene | null>(null);
  const animatorRef = useRef<PianistAnimator | null>(null);
  const synthRef = useRef<FeltPianoSynth | null>(null);
  const userKeysRef = useRef<Map<number, number>>(new Map());
  const getTimeRef = useRef(getPlaybackTime);
  const isPlayingRef = useRef(isPlaying);
  const tempoRef = useRef(tempoBpm);
  const themeRef = useRef(theme);
  const reducedMotionRef = useRef(getPrefersReducedMotion());
  const lastHudSigRef = useRef("");

  const [angle, setAngle] = useState<CameraAngle>("stage");
  const [backdrop, setBackdrop] = useState<BackdropId>(readInitialBackdrop);
  const [isManualOrbit, setIsManualOrbit] = useState(false);
  const [webglFailed, setWebglFailed] = useState(false);
  const [hud, setHud] = useState<{ rh: string; lh: string; pedal: boolean }>({
    rh: "",
    lh: "",
    pedal: false,
  });

  const backdropRef = useRef(backdrop);
  getTimeRef.current = getPlaybackTime;
  isPlayingRef.current = isPlaying;
  tempoRef.current = tempoBpm;
  themeRef.current = theme;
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

  // Sync theme, backdrop, and camera angle into live WebGL scene without recreating context
  useEffect(() => {
    sceneRef.current?.setTheme(theme);
  }, [theme]);

  useEffect(() => {
    sceneRef.current?.setBackdrop(backdrop);
  }, [backdrop]);

  useEffect(() => {
    sceneRef.current?.setCameraPreset(angle);
  }, [angle]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    if (!animatorRef.current) animatorRef.current = new PianistAnimator(plan);

    let scene: RaccoonPianoScene | null = null;
    try {
      scene = new RaccoonPianoScene(host, themeRef.current, backdropRef.current, {
        onKeyDown: (midi, vel) => {
          if (!synthRef.current) synthRef.current = new FeltPianoSynth();
          synthRef.current.noteOn(midi, vel);
          userKeysRef.current.set(midi, vel);
        },
        onKeyUp: (midi) => {
          synthRef.current?.noteOff(midi);
          userKeysRef.current.delete(midi);
        },
        onManualOrbitChange: (manual) => {
          setIsManualOrbit(manual);
        },
      });
      scene.snapCameraNow();
      sceneRef.current = scene;
      setWebglFailed(false);
    } catch {
      sceneRef.current = null;
      setWebglFailed(true);
    }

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

      if (sceneRef.current) {
        sceneRef.current.render(frame, dt, now / 1000, reducedMotionRef.current);
      } else if (fallbackCanvasRef.current) {
        renderFallback2D(fallbackCanvasRef.current, frame, themeRef.current);
      }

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
      sceneRef.current?.dispose();
      sceneRef.current = null;
      synthRef.current?.dispose();
      synthRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const midiCount = parsedMidi?.notes.length ?? 0;

  return (
    <section
      className={`raccoon-stage${focusMode ? " is-focus" : ""}`}
      data-testid="raccoon-piano-stage"
      aria-label="3D suited raccoon playing 88-key concert grand piano"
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
                aria-pressed={angle === a.id && !isManualOrbit}
                onClick={() => {
                  setAngle(a.id);
                  setIsManualOrbit(false);
                  sceneRef.current?.setCameraPreset(a.id);
                }}
              >
                {a.label}
              </button>
            ))}
            {isManualOrbit ? (
              <button
                type="button"
                className="raccoon-cam-btn raccoon-reset-btn"
                aria-label="Reset camera view"
                onClick={() => {
                  setIsManualOrbit(false);
                  sceneRef.current?.resetCamera();
                }}
              >
                <RotateCcw size={11} strokeWidth={1.7} aria-hidden="true" />
                <span>Reset</span>
              </button>
            ) : null}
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

      <div ref={hostRef} className="raccoon-canvas-wrap">
        {webglFailed ? (
          <canvas
            ref={fallbackCanvasRef}
            className="raccoon-canvas"
            aria-label="2D fallback piano keyboard"
          />
        ) : null}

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
          Drag to orbit · Click keys to play
        </div>
      </div>
    </section>
  );
}
