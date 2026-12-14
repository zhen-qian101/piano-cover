import { useEffect, useMemo, useRef, useState } from "react";
import {
  formatBpm,
  formatIndex,
  formatKey,
  formatTime,
  formatTrackTag,
  sanitizeUrl,
} from "../api";
import type { Track, ViewMode } from "../types";

interface EntryStageProps {
  track: Track;
  index: number;
  mode: ViewMode;
  dialogOpen: boolean;
  canDelete: boolean;
  isDeleting: boolean;
  deleteError: string;
  onModeChange: (mode: ViewMode) => void;
  onDelete: (track: Track) => Promise<boolean>;
  stageRef: React.RefObject<HTMLElement | null>;
}

function PlayIcon() {
  return (
    <svg viewBox="0 0 14 14" width="12" height="12" fill="currentColor" aria-hidden="true">
      <path d="M3.25 1.85L11.75 7L3.25 12.15V1.85Z" />
    </svg>
  );
}

function PauseIcon() {
  return (
    <svg viewBox="0 0 14 14" width="12" height="12" fill="currentColor" aria-hidden="true">
      <rect x="3" y="2" width="2.6" height="10" rx="0.4" />
      <rect x="8.4" y="2" width="2.6" height="10" rx="0.4" />
    </svg>
  );
}

function VolumeIcon({ muted }: { muted: boolean }) {
  return (
    <svg viewBox="0 0 18 18" width="15" height="15" fill="none" aria-hidden="true">
      <path
        d="M3 7H5.8L9.8 3.6V14.4L5.8 11H3V7Z"
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />
      {muted ? (
        <path
          d="M12.2 6.8L15.8 11.2M15.8 6.8L12.2 11.2"
          stroke="currentColor"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
      ) : (
        <path
          d="M12.5 6.4C13.6 7.5 13.6 10.5 12.5 11.6"
          stroke="currentColor"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
      )}
    </svg>
  );
}

export function EntryStage({
  track,
  index,
  mode,
  dialogOpen,
  canDelete,
  isDeleting,
  deleteError,
  onModeChange,
  onDelete,
  stageRef,
}: EntryStageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const isSeekingRef = useRef(false);

  const [pageIndex, setPageIndex] = useState(0);
  const [scoreLoaded, setScoreLoaded] = useState(false);
  const [scoreError, setScoreError] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(track.duration_sec || 0);
  const [confirmingDelete, setConfirmingDelete] = useState(false);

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

  const safePageIndex =
    svgPages.length > 0 ? Math.min(Math.max(0, pageIndex), svgPages.length - 1) : 0;
  const currentSvgUrl = svgPages[safePageIndex] ?? "";

  // Reset playback and score state on track change.
  useEffect(() => {
    setPageIndex(0);
    setScoreLoaded(false);
    setScoreError(false);
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(track.duration_sec || 0);
    isSeekingRef.current = false;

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

  // Reset score loading indicator when SVG URL changes.
  useEffect(() => {
    setScoreError(false);
    setScoreLoaded(false);
  }, [currentSvgUrl]);

  // Pause both players when switching view modes.
  useEffect(() => {
    videoRef.current?.pause();
    audioRef.current?.pause();
  }, [mode]);

  // Spacebar play/pause in Audio & Score mode.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (dialogOpen || mode !== "audio" || event.code !== "Space") return;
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
      event.preventDefault();
      const a = audioRef.current;
      if (!a || !audioUrl) return;
      if (a.paused) {
        void a.play().catch(() => {});
      } else {
        a.pause();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [dialogOpen, mode, audioUrl]);

  const toggleAudio = () => {
    const a = audioRef.current;
    if (!a || !audioUrl) return;
    if (a.paused) {
      void a.play().catch(() => {});
    } else {
      a.pause();
    }
  };

  const toggleMute = () => {
    const a = audioRef.current;
    if (!a) return;
    a.muted = !a.muted;
    setIsMuted(a.muted);
  };

  const handleScrubInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    isSeekingRef.current = true;
    const ratio = Number(e.target.value) / 1000;
    const activeDur = duration > 0 ? duration : track.duration_sec || 0;
    setCurrentTime(ratio * activeDur);
  };

  const handleScrubCommit = (e: React.FormEvent<HTMLInputElement>) => {
    const ratio = Number((e.target as HTMLInputElement).value) / 1000;
    const a = audioRef.current;
    const activeDur =
      a && Number.isFinite(a.duration) && a.duration > 0
        ? a.duration
        : track.duration_sec || 0;
    if (a && activeDur > 0) {
      a.currentTime = ratio * activeDur;
    }
    isSeekingRef.current = false;
  };

  const activeDuration = duration > 0 ? duration : track.duration_sec || 0;
  const scrubRatio =
    activeDuration > 0 ? Math.min(1, Math.max(0, currentTime / activeDuration)) : 0;

  const metaParts = [
    `No. ${formatIndex(index)}`,
    formatKey(track.key_signature),
    formatBpm(track.tempo_bpm),
    formatTime(track.duration_sec),
    formatTrackTag(track),
  ].filter((part) => part && part !== "—");

  const downloads = [
    { label: "MP3", url: audioUrl, download: true },
    { label: "MP4", url: videoUrl, download: true },
    { label: "MIDI", url: midiUrl, download: true },
    { label: "PDF", url: pdfUrl, download: false },
    { label: "MusicXML", url: musicxmlUrl, download: true },
  ].filter((item) => Boolean(item.url));

  const noteSummary =
    Number.isFinite(track.rh_notes) && Number.isFinite(track.lh_notes)
      ? `RH ${track.rh_notes} · LH ${track.lh_notes}`
      : "";

  return (
    <article ref={stageRef} className="entry" aria-label={track.title}>
      <p className="entry-meta">{metaParts.join(" · ")}</p>
      <h1 className="entry-title">{track.title}</h1>
      {track.subtitle ? <p className="entry-subtitle">{track.subtitle}</p> : null}
      {track.description ? <p className="entry-prose">{track.description}</p> : null}

      <div className="entry-toolbar">
        <div className="mode-switch" role="group" aria-label="Media view">
          <button
            type="button"
            className="mode-btn"
            aria-pressed={mode === "video"}
            onClick={() => onModeChange("video")}
          >
            Video
          </button>
          <button
            type="button"
            className="mode-btn"
            aria-pressed={mode === "audio"}
            onClick={() => onModeChange("audio")}
          >
            Audio &amp; Score
          </button>
        </div>
        {noteSummary ? <span className="entry-notes-meta">{noteSummary}</span> : null}
      </div>

      {/* Video mode */}
      <div className="media-frame video-frame" hidden={mode !== "video"}>
        <video
          ref={videoRef}
          className="video-player"
          controls
          playsInline
          preload="metadata"
          poster={posterUrl || undefined}
          src={videoUrl || undefined}
          onPlay={() => audioRef.current?.pause()}
        />
      </div>

      {/* Audio & Score mode */}
      <div className="audio-panel" hidden={mode !== "audio"}>
        <audio
          ref={audioRef}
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
            setIsPlaying(true);
          }}
          onPause={() => setIsPlaying(false)}
          onEnded={() => {
            setIsPlaying(false);
            setCurrentTime(activeDuration);
          }}
        />

        <div className="audio-console">
          <button
            type="button"
            className="play-btn"
            disabled={!audioUrl}
            aria-label={isPlaying ? "Pause audio" : "Play audio"}
            onClick={toggleAudio}
          >
            {isPlaying ? <PauseIcon /> : <PlayIcon />}
          </button>

          <div className="scrub-wrap">
            <div className="scrub-track">
              <div
                className="scrub-progress"
                style={{ width: `${(scrubRatio * 100).toFixed(2)}%` }}
              />
            </div>
            <input
              type="range"
              className="scrub-input"
              min={0}
              max={1000}
              step={1}
              value={Math.round(scrubRatio * 1000)}
              aria-label="Seek audio playback"
              onChange={handleScrubInput}
              onMouseUp={handleScrubCommit}
              onTouchEnd={handleScrubCommit}
              onKeyUp={handleScrubCommit}
            />
          </div>

          <div className="timecode">
            <strong>{formatTime(currentTime)}</strong>
            {" / "}
            <span>{formatTime(activeDuration)}</span>
          </div>

          <button
            type="button"
            className="mute-btn"
            aria-label={isMuted ? "Unmute audio" : "Mute audio"}
            onClick={toggleMute}
          >
            <VolumeIcon muted={isMuted} />
          </button>
        </div>

        <div className="score-frame">
          <div className="score-toolbar">
            <div className="score-controls">
              <span className="eyebrow">Score</span>
              {pdfUrl ? (
                <a
                  className="page-btn"
                  href={pdfUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  PDF
                </a>
              ) : null}
            </div>

            <div className="score-controls">
              <button
                type="button"
                className="page-btn"
                aria-label="Previous score page"
                disabled={safePageIndex <= 0}
                onClick={() => setPageIndex((p) => Math.max(0, p - 1))}
              >
                Prev
              </button>
              <span className="page-indicator">
                {svgPages.length > 0 ? `${safePageIndex + 1} / ${svgPages.length}` : "0 / 0"}
              </span>
              <button
                type="button"
                className="page-btn"
                aria-label="Next score page"
                disabled={safePageIndex >= svgPages.length - 1}
                onClick={() =>
                  setPageIndex((p) => Math.min(Math.max(0, svgPages.length - 1), p + 1))
                }
              >
                Next
              </button>
            </div>
          </div>

          <div className="score-canvas">
            {currentSvgUrl && !scoreError ? (
              <img
                key={currentSvgUrl}
                className="score-page-img"
                src={currentSvgUrl}
                alt={`${track.title} — Sheet music page ${safePageIndex + 1} of ${svgPages.length}`}
                loading="eager"
                decoding="async"
                style={{ opacity: scoreLoaded ? 1 : 0.25 }}
                onLoad={() => setScoreLoaded(true)}
                onError={() => setScoreError(true)}
              />
            ) : (
              <p className="score-empty">
                {scoreError
                  ? "Unable to load this engraved score page."
                  : "Engraved score pages are unavailable for this entry."}
              </p>
            )}
          </div>
        </div>
      </div>

      {downloads.length > 0 || canDelete ? (
        <div className="downloads-strip" aria-label={downloads.length > 0 ? "Downloads" : "Entry actions"}>
          {downloads.length > 0 ? (
            <>
              <span className="eyebrow">Files</span>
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
                    <span className="dl-arrow" aria-hidden="true">
                      {item.download ? "↓" : "↗"}
                    </span>
                  </a>
                ))}
              </div>
            </>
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
    </article>
  );
}
