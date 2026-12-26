import { useEffect, useMemo, useRef, useState } from "react";
import { Play, RotateCcw } from "lucide-react";
import { DalmatianPianoScene, type CameraPreset } from "../lib/dalmatianScene";
import { formatMidiPitch, type ParsedMidi } from "../lib/midi";
import { PianistAnimator, buildFingeringPlan, type PianistFrame } from "../lib/pianoFingering";
import { BLACK_KEYS, KEYBOARD_HALF_WIDTH, WHITE_KEYS } from "../lib/pianoGeometry";
import { FeltPianoSynth } from "../lib/pianoSynth";
import type { ThemeMode } from "../types";

interface DalmatianPianoStageProps {
  parsedMidi: ParsedMidi | null;
  getPlaybackTime: () => number;
  isPlaying: boolean;
  hasAudio: boolean;
  tempoBpm: number;
  theme: ThemeMode;
  focusMode: boolean;
  onTogglePlay: () => void;
}

const CAMERA_PRESETS: ReadonlyArray<{ id: CameraPreset; label: string }> = [
  { id: "stage", label: "Stage" },
  { id: "hands", label: "Hands" },
  { id: "overhead", label: "Overhead" },
  { id: "profile", label: "Side" },
];

function getPrefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** Graceful 2D Canvas fallback if WebGL is unavailable on a device. */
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
  ctx.fillStyle = isDark ? "#0c0c0b" : "#f1eee7";
  ctx.fillRect(0, 0, w, h);

  const padX = Math.max(14, w * 0.04);
  const kbW = w - padX * 2;
  const kbH = Math.min(130, h * 0.42);
  const kbY = h - kbH - Math.max(24, h * 0.12);
  const scaleX = kbW / (KEYBOARD_HALF_WIDTH * 2);
  const worldToX = (wx: number) => padX + (wx + KEYBOARD_HALF_WIDTH) * scaleX;

  // Draw white keys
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

  // Draw black keys
  for (const bk of BLACK_KEYS) {
    const dep = frame.keyDepressions[bk.index];
    const owner = frame.keyHandOwner[bk.index];
    const x = worldToX(bk.centerX - bk.width * 0.5);
    const kw = bk.width * scaleX;
    const bh = kbH * 0.62;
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
    ctx.fillRect(x, kbY + dep * 3.5, kw, bh);
  }

  // Draw Dalmatian spotted paw circles pressing exact active finger X positions
  for (const side of ["LH", "RH"] as const) {
    const hand = frame.hands[side];
    const px = worldToX(hand.palmPos.x);
    const py = kbY - 46 + (hand.palmPos.y - 2.4) * 14;

    ctx.strokeStyle = isDark ? "rgba(255,255,255,0.28)" : "rgba(0,0,0,0.22)";
    ctx.lineWidth = 1.6;
    for (const f of hand.fingers) {
      const fx = worldToX(f.tip.x);
      const fy = f.pressing ? kbY + (f.tip.y > 0.2 ? kbH * 0.42 : kbH * 0.72) : kbY - 12;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(fx, fy);
      ctx.stroke();

      ctx.fillStyle = side === "RH" ? "#d8a84a" : "#6f7e8d";
      ctx.beginPath();
      ctx.arc(fx, fy, f.pressing ? 6 : 3.5, 0, Math.PI * 2);
      ctx.fill();
      if (f.pressing) {
        ctx.strokeStyle = "#111";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }

    ctx.fillStyle = "#faf8f4";
    ctx.strokeStyle = "#111110";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.ellipse(px, py, 22, 12, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#111110";
    ctx.beginPath();
    ctx.arc(px - 7, py - 2, 3.2, 0, Math.PI * 2);
    ctx.arc(px + 8, py + 2, 2.6, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = isDark ? "rgba(244,243,238,0.65)" : "rgba(11,11,11,0.65)";
  ctx.font = "11px 'IBM Plex Mono', monospace";
  ctx.textAlign = "center";
  ctx.fillText("2D fallback active (WebGL unavailable) · Exact 88-key finger sync", w * 0.5, 24);
  ctx.restore();
}

export function DalmatianPianoStage({
  parsedMidi,
  getPlaybackTime,
  isPlaying,
  hasAudio,
  tempoBpm,
  theme,
  focusMode,
  onTogglePlay,
}: DalmatianPianoStageProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sceneRef = useRef<DalmatianPianoScene | null>(null);
  const synthRef = useRef<FeltPianoSynth | null>(null);
  const animatorRef = useRef<PianistAnimator | null>(null);
  const userKeysRef = useRef<Map<number, number>>(new Map());
  const getTimeRef = useRef(getPlaybackTime);
  const isPlayingRef = useRef(isPlaying);
  const tempoRef = useRef(tempoBpm);
  const themeRef = useRef(theme);
  const reducedMotionRef = useRef(getPrefersReducedMotion());
  const lastHudSigRef = useRef("");

  getTimeRef.current = getPlaybackTime;
  isPlayingRef.current = isPlaying;
  tempoRef.current = tempoBpm;
  themeRef.current = theme;

  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("stage");
  const [isManualOrbit, setIsManualOrbit] = useState(false);
  const [webglFailed, setWebglFailed] = useState(false);
  const [hud, setHud] = useState<{ rh: string; lh: string; pedal: boolean }>({
    rh: "",
    lh: "",
    pedal: false,
  });

  const plan = useMemo(() => buildFingeringPlan(parsedMidi), [parsedMidi]);

  // Keep animator in sync whenever track MIDI changes
  useEffect(() => {
    if (!animatorRef.current) {
      animatorRef.current = new PianistAnimator(plan);
    } else {
      animatorRef.current.setPlan(plan);
    }
    lastHudSigRef.current = "";
    setHud({ rh: "", lh: "", pedal: false });
  }, [plan]);

  // Watch prefers-reduced-motion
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

  // Mount Three.js scene + run visibility-aware 60fps animation loop
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    if (!animatorRef.current) {
      animatorRef.current = new PianistAnimator(plan);
    }

    let scene: DalmatianPianoScene | null = null;
    let useFallback = false;

    try {
      scene = new DalmatianPianoScene(host, themeRef.current, {
        onKeyDown: (midi, velocity) => {
          if (!synthRef.current) synthRef.current = new FeltPianoSynth();
          synthRef.current.noteOn(midi, velocity);
          userKeysRef.current.set(midi, velocity);
        },
        onKeyUp: (midi) => {
          synthRef.current?.noteOff(midi);
          userKeysRef.current.delete(midi);
        },
        onManualOrbitChange: (manual) => setIsManualOrbit(manual),
      });
      scene.snapCameraNow();
      sceneRef.current = scene;
      setWebglFailed(false);
    } catch {
      useFallback = true;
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
      const animator = animatorRef.current!;
      const frame = animator.update({
        timeSec: getTimeRef.current(),
        dt,
        isPlaying: isPlayingRef.current,
        tempoBpm: tempoRef.current,
        reducedMotion: reducedMotionRef.current,
        userKeys: userKeysRef.current,
      });

      if (scene && !useFallback) {
        scene.render(frame, dt);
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
      scene?.dispose();
      sceneRef.current = null;
      synthRef.current?.dispose();
      synthRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Theme updates without rebuilding WebGL context
  useEffect(() => {
    sceneRef.current?.setTheme(theme);
  }, [theme]);

  const handleSelectCamera = (preset: CameraPreset) => {
    setCameraPreset(preset);
    setIsManualOrbit(false);
    sceneRef.current?.setCameraPreset(preset);
  };

  const handleResetCamera = () => {
    setIsManualOrbit(false);
    sceneRef.current?.resetCamera();
  };

  const midiCount = parsedMidi?.notes.length ?? 0;

  return (
    <section
      className={`dalmatian-stage${focusMode ? " is-focus" : ""}`}
      data-testid="dalmatian-piano-stage"
      aria-label="3D Dalmatian playing 88-key concert grand piano"
    >
      <div className="dalmatian-toolbar">
        <div className="dalmatian-hud-left">
          <span className="eyebrow dalmatian-eyebrow">Dalmatian Recital</span>
          <span className="dalmatian-sep" aria-hidden="true">
            /
          </span>
          <span className="dalmatian-readout" aria-live="polite" data-testid="dalmatian-readout">
            {hud.rh || hud.lh ? (
              <>
                {hud.lh ? (
                  <span className="dalmatian-voice dalmatian-voice--lh">LH {hud.lh}</span>
                ) : null}
                {hud.rh ? (
                  <span className="dalmatian-voice dalmatian-voice--rh">RH {hud.rh}</span>
                ) : null}
              </>
            ) : midiCount > 0 ? (
              <span className="dalmatian-idle-meta">{midiCount} MIDI notes synced</span>
            ) : (
              <span className="dalmatian-idle-meta">Loading MIDI performance…</span>
            )}
          </span>
          {hud.pedal ? <span className="dalmatian-ped-badge">PED</span> : null}
        </div>

        <div className="dalmatian-hud-right">
          <div className="dalmatian-legend" aria-hidden="true">
            <span className="dalmatian-legend-item">
              <span className="dalmatian-swatch dalmatian-swatch--rh" />
              <span>RH</span>
            </span>
            <span className="dalmatian-legend-item">
              <span className="dalmatian-swatch dalmatian-swatch--lh" />
              <span>LH</span>
            </span>
          </div>

          {!webglFailed ? (
            <div className="dalmatian-cam-group" role="group" aria-label="Camera angle">
              {CAMERA_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className="dalmatian-cam-btn"
                  aria-pressed={!isManualOrbit && cameraPreset === p.id}
                  onClick={() => handleSelectCamera(p.id)}
                >
                  {p.label}
                </button>
              ))}
              {isManualOrbit ? (
                <button
                  type="button"
                  className="dalmatian-cam-btn dalmatian-cam-btn--reset"
                  aria-label="Reset camera view"
                  onClick={handleResetCamera}
                >
                  <RotateCcw size={11} strokeWidth={1.6} aria-hidden="true" />
                  <span>Reset</span>
                </button>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>

      <div className="dalmatian-canvas-wrap">
        <div ref={hostRef} className="dalmatian-canvas-host" hidden={webglFailed} />
        {webglFailed ? (
          <canvas
            ref={fallbackCanvasRef}
            className="dalmatian-fallback-canvas"
            aria-label="2D fallback piano animation synced to MIDI"
          />
        ) : null}

        {hasAudio && !isPlaying ? (
          <button
            type="button"
            className="dalmatian-play-overlay"
            aria-label="Start Dalmatian piano recital"
            onClick={onTogglePlay}
          >
            <span className="dalmatian-play-circle">
              <Play size={18} strokeWidth={1.7} fill="currentColor" aria-hidden="true" />
            </span>
            <span className="dalmatian-play-label">Play Recital</span>
          </button>
        ) : null}

        <div className="dalmatian-hint" aria-hidden="true">
          {webglFailed ? "2D fallback · Exact 88-key sync" : "Drag to orbit · Click keys to play"}
        </div>
      </div>
    </section>
  );
}
