import { useEffect, useState } from "react";
import { formatBpm, formatIndex, formatKey, formatTime, sanitizeUrl } from "../api";
import type { Track } from "../types";

interface ArchiveListProps {
  tracks: Track[];
  activeId: string;
  canDelete: boolean;
  deletingTrackId: string | null;
  onSelect: (track: Track) => void;
  onDelete: (track: Track) => Promise<boolean>;
}

function getAvailableFormatLabels(track: Track): string[] {
  const labels: string[] = [];
  if (sanitizeUrl(track.audio_url)) labels.push("MP3");
  if (sanitizeUrl(track.video_url)) labels.push("MP4");
  if (sanitizeUrl(track.midi_url)) labels.push("MIDI");
  if (sanitizeUrl(track.pdf_url)) labels.push("PDF");
  const svgCount = Array.isArray(track.svg_urls)
    ? track.svg_urls.filter((u) => Boolean(sanitizeUrl(u))).length
    : 0;
  if (svgCount > 0) labels.push(`SVG ×${svgCount}`);
  return labels;
}

export function ArchiveList({
  tracks,
  activeId,
  canDelete,
  deletingTrackId,
  onSelect,
  onDelete,
}: ArchiveListProps) {
  const [confirmingId, setConfirmingId] = useState<string | null>(null);

  useEffect(() => {
    if (!canDelete) {
      setConfirmingId(null);
    }
  }, [canDelete]);

  const countLabel =
    tracks.length === 1 ? "01 entry" : `${formatIndex(tracks.length - 1)} entries`;

  return (
    <section id="archive" className="archive shell-wide" aria-label="Repertoire archive">
      <div className="archive-head">
        <div className="archive-head-left">
          <h2 className="eyebrow">Repertoire Index</h2>
          <span className="archive-head-sub">Solo piano monographs &amp; engraved editions</span>
        </div>
        <span className="archive-count">{countLabel}</span>
      </div>

      <div className="archive-table-head" aria-hidden="true">
        <span>No.</span>
        <span>Work &amp; Program Note</span>
        <span>Specification</span>
        <span>Archival Formats</span>
      </div>

      <ul className="archive-list">
        {tracks.map((track, idx) => {
          const isCurrent = track.id === activeId;
          const isDeletingThis = deletingTrackId === track.id;
          const isConfirmingThis = confirmingId === track.id;
          const note = track.subtitle || track.description;
          const metaParts = [
            formatKey(track.key_signature),
            formatBpm(track.tempo_bpm),
            formatTime(track.duration_sec),
          ].filter((part) => part && part !== "—");
          const voiceSummary =
            Number.isFinite(track.rh_notes) && Number.isFinite(track.lh_notes)
              ? `RH ${track.rh_notes} · LH ${track.lh_notes}`
              : "";
          const formats = getAvailableFormatLabels(track);

          return (
            <li
              key={track.id}
              className={`archive-item${isCurrent ? " is-current" : ""}`}
            >
              <button
                type="button"
                className="archive-btn"
                aria-current={isCurrent ? "true" : "false"}
                onClick={() => onSelect(track)}
              >
                <span className="archive-num">{formatIndex(idx)}</span>

                <span className="archive-main">
                  <span className="archive-title">{track.title}</span>
                  {note ? <span className="archive-note">{note}</span> : null}
                </span>

                <span className="archive-spec">
                  <span className="archive-meta">{metaParts.join(" · ")}</span>
                  {voiceSummary ? (
                    <span className="archive-voices">{voiceSummary}</span>
                  ) : null}
                </span>

                <span className="archive-formats" aria-hidden="true">
                  {formats.map((fmt) => (
                    <span key={fmt} className="format-chip">
                      {fmt}
                    </span>
                  ))}
                </span>
              </button>

              {canDelete ? (
                <div className="archive-actions">
                  {isDeletingThis ? (
                    <span className="archive-deleting">Deleting…</span>
                  ) : isConfirmingThis ? (
                    <>
                      <button
                        type="button"
                        className="delete-confirm-btn"
                        onClick={() => {
                          setConfirmingId(null);
                          void onDelete(track);
                        }}
                      >
                        Confirm
                      </button>
                      <button
                        type="button"
                        className="delete-cancel-btn"
                        onClick={() => setConfirmingId(null)}
                      >
                        Cancel
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className="archive-delete-btn"
                      aria-label={`Delete ${track.title}`}
                      disabled={Boolean(deletingTrackId)}
                      onClick={() => setConfirmingId(track.id)}
                    >
                      Delete
                    </button>
                  )}
                </div>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
