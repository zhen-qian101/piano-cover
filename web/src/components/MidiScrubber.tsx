import { useMemo, useRef, useState } from "react";
import { formatTime } from "../api";

interface MidiScrubberProps {
  density: readonly number[];
  currentTime: number;
  duration: number;
  disabled?: boolean;
  onScrubStart: () => void;
  onScrubPreview: (timeSec: number) => void;
  onScrubCommit: (timeSec: number) => void;
}

const FALLBACK_BARS = 96;

export function MidiScrubber({
  density,
  currentTime,
  duration,
  disabled = false,
  onScrubStart,
  onScrubPreview,
  onScrubCommit,
}: MidiScrubberProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const [hoverRatio, setHoverRatio] = useState<number | null>(null);

  const safeDuration = Number.isFinite(duration) && duration > 0 ? duration : 0;
  const ratio =
    safeDuration > 0 ? Math.min(1, Math.max(0, currentTime / safeDuration)) : 0;

  const bars = useMemo(() => {
    if (density.length > 0) return density;
    // Calm uniform architectural baseline while MIDI parses or if unavailable
    return Array.from({ length: FALLBACK_BARS }, () => 0.08);
  }, [density]);

  const computeRatioFromClientX = (clientX: number): number => {
    const el = trackRef.current;
    if (!el) return 0;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return 0;
    return Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || safeDuration <= 0) return;
    if (e.button !== 0 && e.pointerType === "mouse") return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    const nextRatio = computeRatioFromClientX(e.clientX);
    setHoverRatio(nextRatio);
    onScrubStart();
    onScrubPreview(nextRatio * safeDuration);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || safeDuration <= 0) return;
    const nextRatio = computeRatioFromClientX(e.clientX);
    setHoverRatio(nextRatio);
    if (draggingRef.current) {
      onScrubPreview(nextRatio * safeDuration);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const nextRatio = computeRatioFromClientX(e.clientX);
    onScrubCommit(nextRatio * safeDuration);
  };

  const handlePointerCancel = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    onScrubCommit(ratio * safeDuration);
  };

  const handlePointerLeave = () => {
    if (!draggingRef.current) {
      setHoverRatio(null);
    }
  };

  const handleRangeChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (disabled || safeDuration <= 0) return;
    const nextRatio = Number(e.target.value) / 1000;
    onScrubStart();
    onScrubPreview(nextRatio * safeDuration);
  };

  const handleRangeCommit = (e: React.FormEvent<HTMLInputElement>) => {
    if (disabled || safeDuration <= 0) return;
    const nextRatio = Number((e.target as HTMLInputElement).value) / 1000;
    onScrubCommit(nextRatio * safeDuration);
  };

  const barCount = bars.length;
  const viewW = 1000;
  const viewH = 38;
  const midY = viewH / 2;
  const stepX = viewW / barCount;
  const barWidth = Math.max(2.6, stepX * 0.44);

  const clampedTooltipPct =
    hoverRatio !== null ? Math.min(95, Math.max(5, hoverRatio * 100)) : 0;

  return (
    <div
      ref={trackRef}
      className={`midi-scrubber${disabled ? " is-disabled" : ""}`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerCancel}
      onPointerLeave={handlePointerLeave}
    >
      {/* Floating hover timestamp tooltip */}
      {hoverRatio !== null && safeDuration > 0 ? (
        <>
          <span
            className="midi-scrubber-hover-line"
            style={{ left: `${(hoverRatio * 100).toFixed(2)}%` }}
            aria-hidden="true"
          />
          <span
            className="midi-scrubber-tooltip"
            style={{ left: `${clampedTooltipPct.toFixed(2)}%` }}
            aria-hidden="true"
          >
            {formatTime(hoverRatio * safeDuration)}
          </span>
        </>
      ) : null}

      {/* Architectural vertical-hairline MIDI density waveform */}
      <svg
        className="midi-scrubber-svg"
        viewBox={`0 0 ${viewW} ${viewH}`}
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <line
          x1="0"
          y1={midY}
          x2={viewW}
          y2={midY}
          className="midi-scrubber-axis"
        />
        {bars.map((val, idx) => {
          const clamped = Number.isFinite(val) ? Math.min(1, Math.max(0, val)) : 0;
          const barCenterRatio = (idx + 0.5) / barCount;
          const played = barCenterRatio <= ratio;
          const h = Math.max(2.2, 2.2 + clamped * (viewH - 6));
          const x = idx * stepX + (stepX - barWidth) / 2;
          const y = midY - h / 2;
          return (
            <rect
              key={idx}
              x={x.toFixed(2)}
              y={y.toFixed(2)}
              width={barWidth.toFixed(2)}
              height={h.toFixed(2)}
              className={played ? "midi-bar midi-bar--played" : "midi-bar"}
            />
          );
        })}
      </svg>

      {/* Playhead hairline */}
      <span
        className="midi-scrubber-playhead"
        style={{ left: `${(ratio * 100).toFixed(2)}%` }}
        aria-hidden="true"
      />

      {/* Keyboard-accessible range control */}
      <input
        type="range"
        className="midi-scrubber-range"
        min={0}
        max={1000}
        step={1}
        disabled={disabled || safeDuration <= 0}
        value={Math.round(ratio * 1000)}
        aria-label="Seek audio playback"
        aria-valuetext={`${formatTime(currentTime)} of ${formatTime(safeDuration)}`}
        onChange={handleRangeChange}
        onKeyUp={handleRangeCommit}
        onMouseUp={handleRangeCommit}
        onTouchEnd={handleRangeCommit}
      />
    </div>
  );
}
