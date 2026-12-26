import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, m } from "motion/react";
import {
  ArrowDown,
  ArrowUpRight,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  FileText,
  Minimize2,
  Pause,
  Play,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  formatBpm,
  formatIndex,
  formatKey,
  formatTime,
  formatTrackTag,
  sanitizeUrl,
} from "../api";
import {
  computeDensityProfile,
  fetchAndParseMidi,
  getActiveNotesAtTime,
  type ParsedMidi,
} from "../lib/midi";
import type { ThemeMode, Track, ViewMode } from "../types";
import { AcousticStringsCanvas, type ActiveNoteInfo } from "./AcousticStringsCanvas";
import { MidiScrubber } from "./MidiScrubber";

const DalmatianPianoStage = lazy(() =>
  import("./DalmatianPianoStage").then((mod) => ({ default: mod.DalmatianPianoStage })),
);

interface EntryStageProps {
  track: Track;
  index: number;
  totalTracks: number;
  mode: ViewMode;
  theme: ThemeMode;
  focusMode: boolean;
  dialogOpen: boolean;
  canDelete: boolean;
  isDeleting: boolean;
  deleteError: string;
  onModeChange: (mode: ViewMode) => void;
  onToggleFocus: () => void;
  onPlayingChange: (playing: boolean) => void;
  onDelete: (track: Track) => Promise<boolean>;
  stageRef: React.RefObject<HTMLElement | null>;
}

function mapsEqual(
  a: Map<number, ActiveNoteInfo>,
  b: Map<number, ActiveNoteInfo>,
): boolean {
  if (a.size !== b.size) return false;
  for (const [k, v] of a) {
    const bv = b.get(k);
    if (!bv || bv.hand !== v.hand) return false;
  }
  return true;
}

function isWideScoreViewport(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(min-width: 1280px)").matches;
}

export function EntryStage({
  track,
  index,
  totalTracks,
  mode,
  theme,
  focusMode,
  dialogOpen,
  canDelete,
  isDeleting,
  deleteError,
  onModeChange,
  onToggleFocus,
  onPlayingChange,
  onDelete,
  stageRef,
}: EntryStageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const isSeekingRef = useRef(false);
  const scrubPreviewTimeRef = useRef(0);
  const activeNotesRef = useRef<Map<number, ActiveNoteInfo>>(new Map());
  const prevModeRef = useRef<ViewMode>(mode);

  const [audioEl, setAudioEl] = useState<HTMLAudioElement | null>(null);
  const [pageIndex, setPageIndex] = useState(0);
  const [isWideViewport, setIsWideViewport] = useState(isWideScoreViewport);
  const [preferSpread, setPreferSpread] = useState(true);
  const [leftLoaded, setLeftLoaded] = useState(false);
  const [leftError, setLeftError] = useState(false);
  const [rightLoaded, setRightLoaded] = useState(false);
  const [rightError, setRightError] = useState(false);

  const [isAudioPlaying, setIsAudioPlaying] = useState(false);
  const [isVideoPlaying, setIsVideoPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(track.duration_sec || 0);
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const [parsedMidi, setParsedMidi] = useState<ParsedMidi | null>(null);
  const [activePlaybackNotes, setActivePlaybackNotes] = useState<Map<number, ActiveNoteInfo>>(
    () => new Map(),
  );

  const videoUrl = sanitizeUrl(track.video_url);
  const posterUrl = sanitizeUrl(track.poster_url);
  const audioUrl = sanitizeUrl(track.audio_url);
  const midiUrl = sanitizeUrl(track.midi_url);
  const pdfUrl = sanitizeUrl(track.pdf_url);
  const musicxmlUrl = sanitizeUrl(track.musicxml_url);

  const svgPages = useMemo(
    () =>
      Array.isArray(track.svg_urls)
        ? track.svg_urls.map((u) => sanitizeUrl(u)).filter(Boolean)
        : [],
    [track.svg_urls],
  );

  const isSpreadMode = isWideViewport && preferSpread && svgPages.length > 1;
  const maxPageIdx = Math.max(0, svgPages.length - 1);
  const safePageIndex =
    svgPages.length > 0
      ? isSpreadMode
        ? Math.min(Math.floor(Math.max(0, pageIndex) / 2) * 2, maxPageIdx)
        : Math.min(Math.max(0, pageIndex), maxPageIdx)
      : 0;
  const rightPageIndex =
    isSpreadMode && safePageIndex + 1 < svgPages.length ? safePageIndex + 1 : -1;

  const leftSvgUrl = svgPages[safePageIndex] ?? "";
  const rightSvgUrl = rightPageIndex >= 0 ? (svgPages[rightPageIndex] ?? "") : "";

  const isAnyPlaying = isAudioPlaying || isVideoPlaying;

  // Notify parent header about live playback state.
  useEffect(() => {
    onPlayingChange(isAnyPlaying);
  }, [isAnyPlaying, onPlayingChange]);

  // Watch wide viewport media query for 2-page open-book score spread.
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(min-width: 1280px)");
    const update = () => setIsWideViewport(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);

  // Fetch & parse real Standard MIDI File for live 88-key sync + waveform density.
  useEffect(() => {
    if (!midiUrl) {
      setParsedMidi(null);
      return;
    }
    const controller = new AbortController();
    fetchAndParseMidi(midiUrl, controller.signal)
      .then((parsed) => {
        if (!controller.signal.aborted) {
          setParsedMidi(parsed);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setParsedMidi(null);
        }
      });
    return () => controller.abort();
  }, [midiUrl]);

  // Reset playback and score state on track change.
  useEffect(() => {
    setPageIndex(0);
    setLeftLoaded(false);
    setLeftError(false);
    setRightLoaded(false);
    setRightError(false);
    setIsAudioPlaying(false);
    setIsVideoPlaying(false);
    setCurrentTime(0);
    setDuration(track.duration_sec || 0);
    isSeekingRef.current = false;
    activeNotesRef.current = new Map();
    setActivePlaybackNotes(new Map());

    const v = videoRef.current;
    if (v) {
      v.pause();
      v.load();
    }
    const a = audioRef.current;
    if (a) {
      a.pause();
      a.load();
    }
  }, [track.id, track.duration_sec]);

  // Reset inline delete confirmation when track or admin status changes.
  useEffect(() => {
    setConfirmingDelete(false);
  }, [track.id, canDelete]);

  // Reset score loading states when SVG URLs change.
  useEffect(() => {
    setLeftError(false);
    setLeftLoaded(false);
  }, [leftSvgUrl]);

  useEffect(() => {
    setRightError(false);
    setRightLoaded(false);
  }, [rightSvgUrl]);

  // Pause only when crossing between Video and shared Audio modes (Recital <-> Score keeps audio alive!).
  useEffect(() => {
    const prev = prevModeRef.current;
    prevModeRef.current = mode;
    if (prev === mode) return;
    if (mode === "video") {
      audioRef.current?.pause();
      setIsAudioPlaying(false);
    } else if (prev === "video") {
      videoRef.current?.pause();
      setIsVideoPlaying(false);
    }
  }, [mode]);

  // 60fps MIDI-to-keyboard sync loop strictly while audio or video is actively playing.
  useEffect(() => {
    if (!isAnyPlaying) {
      if (activeNotesRef.current.size > 0) {
        const empty = new Map<number, ActiveNoteInfo>();
        activeNotesRef.current = empty;
        setActivePlaybackNotes(empty);
      }
      return;
    }

    let rafId = 0;
    let lastTimeSync = 0;

    const tick = (now: number) => {
      const mediaEl = isAudioPlaying ? audioRef.current : videoRef.current;
      if (mediaEl) {
        const t = mediaEl.currentTime || 0;
        if (isAudioPlaying && !isSeekingRef.current && now - lastTimeSync >= 50) {
          lastTimeSync = now;
          setCurrentTime(t);
        }
        if (parsedMidi && parsedMidi.notes.length > 0) {
          const nextNotes = getActiveNotesAtTime(parsedMidi.notes, t);
          if (!mapsEqual(activeNotesRef.current, nextNotes)) {
            activeNotesRef.current = nextNotes;
            setActivePlaybackNotes(nextNotes);
          }
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isAnyPlaying, isAudioPlaying, parsedMidi]);

  // Spacebar play/pause in Recital & Score modes + ArrowLeft/ArrowRight score page turns in Score mode.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (dialogOpen || mode === "video") return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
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

      if (event.code === "Space") {
        event.preventDefault();
        const a = audioRef.current;
        if (!a || !audioUrl) return;
        if (a.paused) {
          void a.play().catch(() => {});
        } else {
          a.pause();
        }
      } else if (mode === "audio" && event.code === "ArrowLeft" && svgPages.length > 1) {
        event.preventDefault();
        const step = isSpreadMode ? 2 : 1;
        setPageIndex((p) => Math.max(0, p - step));
      } else if (mode === "audio" && event.code === "ArrowRight" && svgPages.length > 1) {
        event.preventDefault();
        const step = isSpreadMode ? 2 : 1;
        setPageIndex((p) => {
          const next = p + step;
          return next <= svgPages.length - 1 ? next : p;
        });
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [dialogOpen, mode, audioUrl, svgPages.length, isSpreadMode]);

  const toggleAudio = useCallback(() => {
    const a = audioRef.current;
    if (!a || !audioUrl) return;
    if (a.paused) {
      void a.play().catch(() => {});
    } else {
      a.pause();
    }
  }, [audioUrl]);

  const getPlaybackTime = useCallback(() => {
    if (isSeekingRef.current) return scrubPreviewTimeRef.current;
    return audioRef.current?.currentTime ?? 0;
  }, []);

  const toggleMute = () => {
    const a = audioRef.current;
    if (!a) return;
    a.muted = !a.muted;
    setIsMuted(a.muted);
  };

  const activeDuration =
    duration > 0
      ? duration
      : parsedMidi && parsedMidi.durationSec > 0
        ? parsedMidi.durationSec
        : track.duration_sec || 0;

  const densityProfile = useMemo(() => {
    if (!parsedMidi || parsedMidi.notes.length === 0) return [];
    const dur = activeDuration > 0 ? activeDuration : parsedMidi.durationSec;
    return computeDensityProfile(parsedMidi.notes, dur, 112);
  }, [parsedMidi, activeDuration]);

  const handleScrubStart = () => {
    isSeekingRef.current = true;
    scrubPreviewTimeRef.current = audioRef.current?.currentTime ?? currentTime;
  };

  const handleScrubPreview = (timeSec: number) => {
    scrubPreviewTimeRef.current = timeSec;
    setCurrentTime(timeSec);
  };

  const handleScrubCommit = (timeSec: number) => {
    const a = audioRef.current;
    if (a && Number.isFinite(timeSec)) {
      const maxT = Number.isFinite(a.duration) && a.duration > 0 ? a.duration : activeDuration;
      const clamped = Math.min(maxT || timeSec, Math.max(0, timeSec));
      a.currentTime = clamped;
      scrubPreviewTimeRef.current = clamped;
      setCurrentTime(clamped);
    } else {
      scrubPreviewTimeRef.current = timeSec;
      setCurrentTime(timeSec);
    }
    isSeekingRef.current = false;
  };

  const downloads = [
    { label: "MP3", url: audioUrl, download: true },
    { label: "MP4", url: videoUrl, download: true },
    { label: "MIDI", url: midiUrl, download: true },
    { label: "PDF", url: pdfUrl, download: false },
    { label: "MusicXML", url: musicxmlUrl, download: true },
  ].filter((item) => Boolean(item.url));

  const hasNoteCounts =
    Number.isFinite(track.rh_notes) && Number.isFinite(track.lh_notes);
  const trackTag = formatTrackTag(track);
  const clampedBpm =
    Number.isFinite(track.tempo_bpm) && track.tempo_bpm > 0
      ? Math.min(240, Math.max(36, track.tempo_bpm))
      : 72;
  const beatDurationSec = (60 / clampedBpm).toFixed(3);

  const pageStep = isSpreadMode ? 2 : 1;
  const canGoPrev = safePageIndex > 0;
  const canGoNext = isSpreadMode
    ? safePageIndex + 2 < svgPages.length
    : safePageIndex < svgPages.length - 1;
  const pageIndicatorLabel =
    svgPages.length === 0
      ? "0 / 0"
      : rightPageIndex >= 0
        ? `${safePageIndex + 1}–${rightPageIndex + 1} / ${svgPages.length}`
        : `${safePageIndex + 1} / ${svgPages.length}`;

  const renderModeSwitcher = (idPrefix: string) => (
    <div className="mode-switch" role="group" aria-label="Media view">
      <button
        type="button"
        className="mode-btn"
        aria-pressed={mode === "recital"}
        onClick={() => onModeChange("recital")}
      >
        {mode === "recital" ? (
          <m.span
            layoutId={`${idPrefix}-mode-pill`}
            className="mode-pill-bg"
            transition={{ type: "spring", stiffness: 440, damping: 36, mass: 0.75 }}
            aria-hidden="true"
          />
        ) : null}
        <span className="mode-btn-label">Dalmatian</span>
      </button>
      <button
        type="button"
        className="mode-btn"
        aria-pressed={mode === "audio"}
        onClick={() => onModeChange("audio")}
      >
        {mode === "audio" ? (
          <m.span
            layoutId={`${idPrefix}-mode-pill`}
            className="mode-pill-bg"
            transition={{ type: "spring", stiffness: 440, damping: 36, mass: 0.75 }}
            aria-hidden="true"
          />
        ) : null}
        <span className="mode-btn-label">Score</span>
      </button>
      <button
        type="button"
        className="mode-btn"
        aria-pressed={mode === "video"}
        onClick={() => onModeChange("video")}
      >
        {mode === "video" ? (
          <m.span
            layoutId={`${idPrefix}-mode-pill`}
            className="mode-pill-bg"
            transition={{ type: "spring", stiffness: 440, damping: 36, mass: 0.75 }}
            aria-hidden="true"
          />
        ) : null}
        <span className="mode-btn-label">Video</span>
      </button>
    </div>
  );

  const renderAudioConsole = () => (
    <div className="audio-console">
      <button
        type="button"
        className="play-btn"
        disabled={!audioUrl}
        aria-label={isAudioPlaying ? "Pause audio" : "Play audio"}
        onClick={toggleAudio}
      >
        {isAudioPlaying ? (
          <Pause size={14} strokeWidth={1.75} fill="currentColor" aria-hidden="true" />
        ) : (
          <Play size={14} strokeWidth={1.75} fill="currentColor" aria-hidden="true" />
        )}
      </button>

      <MidiScrubber
        density={densityProfile}
        currentTime={currentTime}
        duration={activeDuration}
        disabled={!audioUrl}
        onScrubStart={handleScrubStart}
        onScrubPreview={handleScrubPreview}
        onScrubCommit={handleScrubCommit}
      />

      <div className="timecode">
        <strong>{formatTime(currentTime)}</strong>
        <span className="timecode-sep">/</span>
        <span>{formatTime(activeDuration)}</span>
      </div>

      <button
        type="button"
        className="mute-btn"
        aria-label={isMuted ? "Unmute audio" : "Mute audio"}
        onClick={toggleMute}
      >
        {isMuted ? (
          <VolumeX size={15} strokeWidth={1.5} aria-hidden="true" />
        ) : (
          <Volume2 size={15} strokeWidth={1.5} aria-hidden="true" />
        )}
      </button>
    </div>
  );

  return (
    <article
      ref={stageRef}
      className={`entry-stage${focusMode ? " is-focus" : ""}`}
      data-focus-mode={focusMode ? "true" : "false"}
      aria-label={track.title}
    >
      <div className="stage-grid shell-wide">
        {/* Left Editorial Program Panel (~34% width on desktop; collapses in Focus Mode) */}
        <aside className="stage-editorial" hidden={focusMode} aria-hidden={focusMode || undefined}>
          <div className="editorial-sticky">
            <div className="editorial-top">
              <div className="folio-bar">
                <span className="folio-number">
                  {formatIndex(index)}
                  <span className="folio-slash" aria-hidden="true">
                    {" / "}
                  </span>
                  {formatIndex(Math.max(0, totalTracks - 1))}
                </span>
                {trackTag ? <span className="folio-tag">{trackTag}</span> : null}
              </div>

              <div key={track.id} className="title-curtain-group">
                <h1 className="entry-title">{track.title}</h1>
                {track.subtitle ? <p className="entry-subtitle">{track.subtitle}</p> : null}
                {track.description ? <p className="entry-prose">{track.description}</p> : null}
              </div>
            </div>

            <div className="editorial-lower">
            {/* Swiss Technical Ledger (2x2 hairline grid) */}
            <dl className="tech-ledger" aria-label="Musical specification">
              <div className="ledger-cell">
                <dt className="ledger-label">Key &amp; Meter</dt>
                <dd className="ledger-value">
                  {formatKey(track.key_signature)}
                  {track.time_signature ? (
                    <span className="ledger-sub"> · {track.time_signature}</span>
                  ) : null}
                </dd>
              </div>

              <div
                className={`ledger-cell ledger-cell--tempo${isAnyPlaying ? " is-playing" : ""}`}
                style={{ "--beat-duration": `${beatDurationSec}s` } as React.CSSProperties}
              >
                <dt className="ledger-label">
                  <span>Tempo</span>
                  <span className="metronome-dot" aria-hidden="true" />
                </dt>
                <dd className="ledger-value">{formatBpm(track.tempo_bpm)}</dd>
                <span className="tempo-pulse-hairline" aria-hidden="true" />
              </div>

              <div className="ledger-cell">
                <dt className="ledger-label">Duration</dt>
                <dd className="ledger-value">{formatTime(activeDuration)}</dd>
              </div>

              <div className="ledger-cell">
                <dt className="ledger-label">Voices (RH / LH)</dt>
                <dd className="ledger-value">
                  {hasNoteCounts ? `${track.rh_notes} / ${track.lh_notes}` : "Solo Grand"}
                </dd>
              </div>
            </dl>

            {/* Shared-Element Spring Mode Switcher */}
            <div className="stage-controls-row">
              {renderModeSwitcher("editorial")}
              {svgPages.length > 0 ? (
                <span className="stage-pages-meta">
                  {svgPages.length} {svgPages.length === 1 ? "plate" : "plates"}
                </span>
              ) : null}
            </div>

            {/* Downloads & Admin Delete Hairline Strip */}
            {downloads.length > 0 || canDelete ? (
              <div
                className="downloads-strip"
                aria-label={downloads.length > 0 ? "Downloads" : "Entry actions"}
              >
                {downloads.length > 0 ? (
                  <div className="downloads-group">
                    <span className="eyebrow">Archive Files</span>
                    <div className="download-links">
                      {downloads.map((item) => (
                        <a
                          key={item.label}
                          className="dl-link"
                          href={item.url}
                          download={item.download ? "" : undefined}
                          target={item.download ? undefined : "_blank"}
                          rel={item.download ? undefined : "noopener noreferrer"}
                        >
                          <span>{item.label}</span>
                          {item.download ? (
                            <ArrowDown size={11} strokeWidth={1.5} className="dl-icon" aria-hidden="true" />
                          ) : (
                            <ArrowUpRight size={11} strokeWidth={1.5} className="dl-icon" aria-hidden="true" />
                          )}
                        </a>
                      ))}
                    </div>
                  </div>
                ) : null}

                {canDelete ? (
                  <div className="entry-delete-controls">
                    {isDeleting ? (
                      <span className="delete-prompt">Deleting…</span>
                    ) : confirmingDelete ? (
                      <>
                        <span className="delete-prompt">Delete entry?</span>
                        <button
                          type="button"
                          className="delete-confirm-btn"
                          onClick={() => {
                            setConfirmingDelete(false);
                            void onDelete(track);
                          }}
                        >
                          Confirm
                        </button>
                        <button
                          type="button"
                          className="delete-cancel-btn"
                          onClick={() => setConfirmingDelete(false)}
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="entry-delete-btn"
                        aria-label={`Delete ${track.title}`}
                        onClick={() => setConfirmingDelete(true)}
                      >
                        Delete
                      </button>
                    )}
                  </div>
                ) : null}
              </div>
            ) : null}

            {deleteError ? (
              <p className="entry-delete-error" role="alert">
                {deleteError}
              </p>
            ) : null}
            </div>
          </div>
        </aside>

        {/* Right Expansive Performance Stage (~66% width normally; 100% width in Focus Mode) */}
        <section className="stage-performance" aria-label="Performance stage">
          {focusMode ? (
            <div className="focus-bar">
              <div className="focus-bar-title-group">
                <span className="folio-number">{formatIndex(index)}</span>
                <span className="focus-bar-title">{track.title}</span>
                <span className="focus-bar-meta">
                  {formatKey(track.key_signature)} · {formatBpm(track.tempo_bpm)}
                </span>
              </div>
              <div className="focus-bar-actions">
                {renderModeSwitcher("focus")}
                <button
                  type="button"
                  className="focus-exit-btn"
                  onClick={onToggleFocus}
                >
                  <Minimize2 size={12} strokeWidth={1.5} aria-hidden="true" />
                  <span>Exit Focus</span>
                  <kbd className="nav-kbd">Esc</kbd>
                </button>
              </div>
            </div>
          ) : null}

          {/* Shared <audio> element stays mounted across Dalmatian & Score modes for seamless playback */}
          <audio
            ref={(node) => {
              audioRef.current = node;
              setAudioEl((prev) => (prev === node ? prev : node));
            }}
            preload="metadata"
            src={audioUrl || undefined}
            onLoadedMetadata={(e) => {
              const d = e.currentTarget.duration;
              if (Number.isFinite(d) && d > 0) setDuration(d);
            }}
            onTimeUpdate={(e) => {
              if (!isSeekingRef.current) setCurrentTime(e.currentTarget.currentTime || 0);
            }}
            onPlay={() => {
              videoRef.current?.pause();
              setIsVideoPlaying(false);
              setIsAudioPlaying(true);
            }}
            onPause={() => setIsAudioPlaying(false)}
            onEnded={() => {
              setIsAudioPlaying(false);
              setCurrentTime(activeDuration);
            }}
          />

          {/* Dalmatian 3D Concert Recital mode (default) */}
          <div className="recital-panel" hidden={mode !== "recital"}>
            {mode === "recital" ? (
              <Suspense
                fallback={
                  <div className="dalmatian-stage dalmatian-loading" aria-busy="true">
                    <span className="eyebrow">Preparing 3D Concert Grand Stage…</span>
                  </div>
                }
              >
                <DalmatianPianoStage
                  parsedMidi={parsedMidi}
                  getPlaybackTime={getPlaybackTime}
                  isPlaying={isAudioPlaying}
                  hasAudio={Boolean(audioUrl)}
                  tempoBpm={clampedBpm}
                  theme={theme}
                  focusMode={focusMode}
                  onTogglePlay={toggleAudio}
                />
              </Suspense>
            ) : null}

            <div className="recital-console-wrap">{renderAudioConsole()}</div>
          </div>

          {/* Video mode */}
          <div className="video-stage" hidden={mode !== "video"}>
            <div className="media-frame video-frame">
              <video
                ref={videoRef}
                className="video-player"
                controls
                playsInline
                preload="metadata"
                poster={posterUrl || undefined}
                src={videoUrl || undefined}
                onPlay={() => {
                  audioRef.current?.pause();
                  setIsAudioPlaying(false);
                  setIsVideoPlaying(true);
                }}
                onPause={() => setIsVideoPlaying(false)}
                onEnded={() => setIsVideoPlaying(false)}
              />
            </div>

            <div className="video-caption-bar">
              <span className="video-caption-left">
                {isVideoPlaying
                  ? "LIVE SYNC · FALLING-NOTES THEATER"
                  : "FALLING-NOTES PERFORMANCE · 16:9 HIGH-CONTRAST RENDER"}
              </span>
              <button
                type="button"
                className="video-switch-hint"
                onClick={() => onModeChange("recital")}
              >
                Watch Dalmatian 3D Recital →
              </button>
            </div>
          </div>

          {/* Audio & Score mode */}
          <div className="audio-panel" hidden={mode !== "audio"}>
            {/* 1. Acoustic Strings Canvas (5-wire Web Audio / pointer resonance) */}
            <AcousticStringsCanvas
              audioEl={audioEl}
              isPlaying={isAudioPlaying}
              activeNotes={activePlaybackNotes}
              theme={theme}
              tempoBpm={clampedBpm}
            />

            {/* 2. Architectural Transport Console + MIDI Note-Density Scrubber */}
            {renderAudioConsole()}

            {/* 3. Open-Book Concert Score Spread */}
            <div className="score-frame">
              <div className="score-toolbar">
                <div className="score-controls">
                  <span className="eyebrow">Engraved Score</span>
                  {isWideViewport && svgPages.length > 1 ? (
                    <button
                      type="button"
                      className="score-layout-btn"
                      aria-pressed={preferSpread}
                      onClick={() => setPreferSpread((v) => !v)}
                    >
                      {preferSpread ? (
                        <>
                          <BookOpen size={12} strokeWidth={1.5} aria-hidden="true" />
                          <span>Spread</span>
                        </>
                      ) : (
                        <>
                          <FileText size={12} strokeWidth={1.5} aria-hidden="true" />
                          <span>Single</span>
                        </>
                      )}
                    </button>
                  ) : null}
                  {pdfUrl ? (
                    <a
                      className="page-btn score-pdf-link"
                      href={pdfUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <span>PDF</span>
                      <ArrowUpRight size={11} strokeWidth={1.5} aria-hidden="true" />
                    </a>
                  ) : null}
                </div>

                <div className="score-controls">
                  <button
                    type="button"
                    className="page-btn"
                    aria-label="Previous score page"
                    disabled={!canGoPrev}
                    onClick={() => setPageIndex((p) => Math.max(0, p - pageStep))}
                  >
                    <ChevronLeft size={13} strokeWidth={1.5} aria-hidden="true" />
                    <span>Prev</span>
                  </button>
                  <span className="page-indicator">{pageIndicatorLabel}</span>
                  <button
                    type="button"
                    className="page-btn"
                    aria-label="Next score page"
                    disabled={!canGoNext}
                    onClick={() =>
                      setPageIndex((p) => {
                        const next = p + pageStep;
                        return next <= maxPageIdx ? next : p;
                      })
                    }
                  >
                    <span>Next</span>
                    <ChevronRight size={13} strokeWidth={1.5} aria-hidden="true" />
                  </button>
                </div>
              </div>

              <div className="score-canvas">
                {leftSvgUrl && !leftError ? (
                  <AnimatePresence mode="wait" initial={false}>
                    <m.div
                      key={`${track.id}:${safePageIndex}:${isSpreadMode ? "spread" : "single"}`}
                      className={`score-spread${rightSvgUrl ? " is-two-page" : " is-single-page"}`}
                      initial={{ opacity: 0, y: 4 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -4 }}
                      transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                    >
                      <figure className="score-leaf">
                        <img
                          className="score-page-img"
                          src={leftSvgUrl}
                          alt={`${track.title} — Sheet music page ${safePageIndex + 1} of ${svgPages.length}`}
                          loading="eager"
                          decoding="async"
                          style={{ opacity: leftLoaded ? 1 : 0.25 }}
                          onLoad={() => setLeftLoaded(true)}
                          onError={() => setLeftError(true)}
                        />
                        <figcaption className="score-leaf-folio">
                          p. {safePageIndex + 1}
                        </figcaption>
                      </figure>

                      {rightSvgUrl ? (
                        <figure className="score-leaf score-leaf--right">
                          {!rightError ? (
                            <img
                              className="score-page-img"
                              src={rightSvgUrl}
                              alt={`${track.title} — Sheet music page ${rightPageIndex + 1} of ${svgPages.length}`}
                              loading="eager"
                              decoding="async"
                              style={{ opacity: rightLoaded ? 1 : 0.25 }}
                              onLoad={() => setRightLoaded(true)}
                              onError={() => setRightError(true)}
                            />
                          ) : (
                            <p className="score-empty">Unable to load page {rightPageIndex + 1}.</p>
                          )}
                          <figcaption className="score-leaf-folio">
                            p. {rightPageIndex + 1}
                          </figcaption>
                        </figure>
                      ) : null}
                    </m.div>
                  </AnimatePresence>
                ) : (
                  <p className="score-empty">
                    {leftError
                      ? "Unable to load this engraved score page."
                      : "Engraved score pages are unavailable for this entry."}
                  </p>
                )}
              </div>
            </div>
          </div>
        </section>
      </div>
    </article>
  );
}
