import { useEffect, useRef, useState } from "react";
import { attachMediaAnalyser, type MediaAnalyserHandle } from "../lib/pianoSynth";
import type { ThemeMode } from "../types";

export interface ActiveNoteInfo {
  hand: "RH" | "LH";
  velocity: number;
}

interface AcousticStringsCanvasProps {
  audioEl: HTMLAudioElement | null;
  isPlaying: boolean;
  activeNotes: Map<number, ActiveNoteInfo>;
  theme: ThemeMode;
  tempoBpm: number;
}

interface StringVoice {
  energy: number;
  phase: number;
  freq: number;
  pluckX: number;
}

const STRING_COUNT = 5;
const STRING_FREQS = [1.85, 2.35, 2.95, 3.6, 4.35];
// Register boundaries (top string = high soprano, bottom string = bass)
const REGISTER_BANDS: ReadonlyArray<readonly [number, number]> = [
  [80, 108],
  [68, 79],
  [57, 67],
  [45, 56],
  [21, 44],
];

function getPrefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function AcousticStringsCanvas({
  audioEl,
  isPlaying,
  activeNotes,
  theme,
  tempoBpm,
}: AcousticStringsCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const analyserRef = useRef<MediaAnalyserHandle | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastTimeRef = useRef<number>(0);
  const lastPointerYRef = useRef<number | null>(null);
  const isPlayingRef = useRef(isPlaying);
  const activeNotesRef = useRef(activeNotes);
  const reducedMotionRef = useRef(getPrefersReducedMotion());
  const [reducedMotion, setReducedMotion] = useState(getPrefersReducedMotion);

  isPlayingRef.current = isPlaying;
  activeNotesRef.current = activeNotes;

  const stringsRef = useRef<StringVoice[]>(
    Array.from({ length: STRING_COUNT }, (_, i) => ({
      energy: 0,
      phase: i * 1.15,
      freq: STRING_FREQS[i],
      pluckX: 0.5,
    })),
  );

  // Track reduced-motion media query live.
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => {
      reducedMotionRef.current = mq.matches;
      setReducedMotion(mq.matches);
    };
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  // Lazily attach analyser once playback actually starts.
  useEffect(() => {
    if (!isPlaying || !audioEl) return;
    if (!analyserRef.current) {
      analyserRef.current = attachMediaAnalyser(audioEl);
    }
    void analyserRef.current?.resume().catch(() => {});
  }, [isPlaying, audioEl]);

  const drawFrameRef = useRef<(timestamp: number, singleStatic?: boolean) => void>(() => {});

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const readColors = () => {
      const style = getComputedStyle(document.documentElement);
      return {
        ink: style.getPropertyValue("--ink").trim() || (theme === "dark" ? "#F4F3EE" : "#0B0B0B"),
        secondary:
          style.getPropertyValue("--ink-secondary").trim() ||
          (theme === "dark" ? "#9E9C95" : "#4D4C48"),
        border:
          style.getPropertyValue("--border-strong").trim() ||
          (theme === "dark" ? "#3E3D39" : "#B5B1A6"),
        subtle:
          style.getPropertyValue("--border").trim() || (theme === "dark" ? "#242422" : "#DCD9D0"),
      };
    };

    const syncSize = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(1, Math.round(rect.width));
      const height = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(width * dpr);
      const targetH = Math.round(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      return { width, height, dpr };
    };

    const drawFrame = (timestamp: number, singleStatic = false) => {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const { width, height, dpr } = syncSize();
      const colors = readColors();

      const dt = lastTimeRef.current
        ? Math.min(0.05, Math.max(0.001, (timestamp - lastTimeRef.current) / 1000))
        : 1 / 60;
      lastTimeRef.current = timestamp;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const padX = Math.min(28, Math.max(14, width * 0.025));
      const span = Math.max(1, width - padX * 2);
      const topY = height * 0.2;
      const bottomY = height * 0.8;
      const stepY = (bottomY - topY) / (STRING_COUNT - 1);

      // Subtle architectural measure barlines at 25%, 50%, 75%
      ctx.strokeStyle = colors.subtle;
      ctx.lineWidth = 1;
      for (const frac of [0.25, 0.5, 0.75]) {
        const bx = Math.round(padX + span * frac) + 0.5;
        ctx.beginPath();
        ctx.moveTo(bx, topY - 4);
        ctx.lineTo(bx, bottomY + 4);
        ctx.stroke();
      }

      // Left & right bridge pin end-posts
      ctx.strokeStyle = colors.border;
      ctx.beginPath();
      ctx.moveTo(Math.round(padX) + 0.5, topY - 7);
      ctx.lineTo(Math.round(padX) + 0.5, bottomY + 7);
      ctx.moveTo(Math.round(width - padX) + 0.5, topY - 7);
      ctx.lineTo(Math.round(width - padX) + 0.5, bottomY + 7);
      ctx.stroke();

      const playing = isPlayingRef.current && !reducedMotionRef.current;
      const analyser = playing ? analyserRef.current : null;
      const timeDomain = analyser ? analyser.getTimeDomain() : null;
      const audioEnergy = analyser ? analyser.getEnergy() : 0;

      // Per-band excitation from synchronized MIDI notes
      const bandEnergy = [0, 0, 0, 0, 0];
      if (playing && activeNotesRef.current.size > 0) {
        activeNotesRef.current.forEach((info, pitch) => {
          const velNorm = Math.min(1, Math.max(0.15, info.velocity / 127));
          for (let b = 0; b < REGISTER_BANDS.length; b++) {
            const [lo, hi] = REGISTER_BANDS[b];
            if (pitch >= lo && pitch <= hi) {
              bandEnergy[b] = Math.min(1, bandEnergy[b] + velNorm * 0.65);
              break;
            }
          }
        });
      }

      const strings = stringsRef.current;
      let anyActive = false;

      for (let i = 0; i < STRING_COUNT; i++) {
        const s = strings[i];
        const y0 = topY + i * stepY;

        if (!singleStatic && !reducedMotionRef.current) {
          if (playing) {
            const target = Math.min(1, audioEnergy * 2.1 + bandEnergy[i] * 0.58 + 0.04);
            s.energy += (target - s.energy) * Math.min(1, dt * 11);
            s.phase += dt * (7.5 + s.freq * 2.6);
          } else {
            // Natural exponential string damping after pointer pluck
            s.energy *= Math.exp(-dt * 3.1);
            s.phase += dt * (11.5 + s.freq * 4.2);
          }
          if (s.energy > 0.0025) {
            anyActive = true;
          } else if (!playing) {
            s.energy = 0;
          }
        }

        const amp = reducedMotionRef.current ? 0 : s.energy * Math.min(13.5, stepY * 0.85);
        const isExcited = amp > 0.25;

        // Draw faint harmonic ghost overtone when excited
        if (isExcited) {
          ctx.beginPath();
          ctx.strokeStyle = colors.secondary;
          ctx.globalAlpha = Math.min(0.28, s.energy * 0.34);
          ctx.lineWidth = 0.85;
          const segments = 64;
          for (let step = 0; step <= segments; step++) {
            const u = step / segments;
            const x = padX + u * span;
            const env = Math.sin(Math.PI * u);
            const harmonic2 = Math.sin(Math.PI * 2 * u) * Math.sin(s.phase * 1.55 + i);
            const dy = harmonic2 * env * amp * 0.48;
            if (step === 0) ctx.moveTo(x, y0 + dy);
            else ctx.lineTo(x, y0 + dy);
          }
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        // Primary taut piano wire
        ctx.beginPath();
        ctx.strokeStyle = isExcited ? colors.ink : colors.border;
        ctx.lineWidth = isExcited ? 1.25 : 1;

        if (!isExcited) {
          const py = Math.round(y0) + 0.5;
          ctx.moveTo(padX, py);
          ctx.lineTo(width - padX, py);
        } else {
          const segments = 88;
          for (let step = 0; step <= segments; step++) {
            const u = step / segments;
            const x = padX + u * span;
            const env = Math.sin(Math.PI * u);

            // Pluck localization Gaussian when idle-strummed
            const dist = u - s.pluckX;
            const localEnv = playing ? 1 : 0.45 + 0.55 * Math.exp(-dist * dist * 6.5);

            // Standing-wave fundamental + subtle 3rd harmonic
            let wave =
              Math.sin(s.phase + u * 0.7) * 0.78 +
              Math.sin(Math.PI * 3 * u) * Math.cos(s.phase * 2.1) * 0.16;

            // Blend real Web Audio time-domain waveform when playing
            if (timeDomain && timeDomain.length > 0) {
              const tdIdx = Math.min(
                timeDomain.length - 1,
                Math.floor(((u + i * 0.11) % 1) * timeDomain.length),
              );
              wave = wave * 0.55 + timeDomain[tdIdx] * 2.6;
            }

            const dy = env * localEnv * wave * amp;
            if (step === 0) ctx.moveTo(x, y0 + dy);
            else ctx.lineTo(x, y0 + dy);
          }
        }
        ctx.stroke();

        // Tiny bridge-pin dots at both ends
        ctx.fillStyle = isExcited ? colors.ink : colors.border;
        ctx.beginPath();
        ctx.arc(padX, y0, 1.6, 0, Math.PI * 2);
        ctx.arc(width - padX, y0, 1.6, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.restore();

      if (!singleStatic && !reducedMotionRef.current && (playing || anyActive)) {
        rafRef.current = window.requestAnimationFrame((t) => drawFrame(t, false));
      } else {
        rafRef.current = null;
        lastTimeRef.current = 0;
      }
    };

    drawFrameRef.current = drawFrame;

    const ro = new ResizeObserver(() => {
      if (rafRef.current === null) {
        drawFrame(performance.now(), true);
      }
    });
    ro.observe(container);

    // Paint initial static architectural staff immediately
    drawFrame(performance.now(), true);

    return () => {
      ro.disconnect();
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [theme]);

  // Kick off rAF when playback begins; when stopped, let strings naturally damp to stillness.
  useEffect(() => {
    if (reducedMotion) {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      drawFrameRef.current(performance.now(), true);
      return;
    }

    if (isPlaying && rafRef.current === null) {
      lastTimeRef.current = performance.now();
      rafRef.current = window.requestAnimationFrame((t) => drawFrameRef.current(t, false));
    }
  }, [isPlaying, reducedMotion]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (reducedMotionRef.current) return;
    const container = containerRef.current;
    if (!container) return;

    const rect = container.getBoundingClientRect();
    if (rect.height <= 0 || rect.width <= 0) return;

    const relX = Math.min(0.95, Math.max(0.05, (e.clientX - rect.left) / rect.width));
    const relY = (e.clientY - rect.top) / rect.height;
    const prevY = lastPointerYRef.current;
    lastPointerYRef.current = relY;

    const topFrac = 0.2;
    const bottomFrac = 0.8;
    const stepFrac = (bottomFrac - topFrac) / (STRING_COUNT - 1);
    let plucked = false;

    for (let i = 0; i < STRING_COUNT; i++) {
      const lineY = topFrac + i * stepFrac;
      const crossed =
        prevY !== null &&
        ((prevY <= lineY && relY >= lineY) || (prevY >= lineY && relY <= lineY));
      const close = Math.abs(relY - lineY) < 0.055;
      if (crossed || close) {
        const speedBoost = prevY !== null ? Math.min(0.85, Math.abs(relY - prevY) * 8 + 0.35) : 0.45;
        const s = stringsRef.current[i];
        s.energy = Math.max(s.energy, speedBoost);
        s.pluckX = relX;
        plucked = true;
      }
    }

    if (plucked && rafRef.current === null) {
      lastTimeRef.current = performance.now();
      rafRef.current = window.requestAnimationFrame((t) => drawFrameRef.current(t, false));
    }
  };

  const handlePointerLeave = () => {
    lastPointerYRef.current = null;
  };

  const statusText = reducedMotion
    ? "STATIC STAFF"
    : isPlaying
      ? `LIVE · ${Math.round(tempoBpm || 72)} BPM`
      : "GLIDE TO PLUCK";

  return (
    <div className="strings-panel">
      <div className="strings-bar">
        <span className="strings-label">
          <span
            className={`strings-dot${isPlaying && !reducedMotion ? " is-live" : ""}`}
            aria-hidden="true"
          />
          <span>Acoustic Strings</span>
        </span>
        <span className="strings-status">{statusText}</span>
      </div>
      <div
        ref={containerRef}
        className="strings-canvas-wrap"
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
      >
        <canvas ref={canvasRef} className="strings-canvas" aria-hidden="true" />
      </div>
    </div>
  );
}
