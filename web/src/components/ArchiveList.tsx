import { useEffect, useState } from "react";
import { formatBpm, formatIndex, formatKey, formatTime } from "../api";
import type { Track } from "../types";

interface ArchiveListProps {
  tracks: Track[];
  activeId: string;
  canDelete: boolean;
  deletingTrackId: string | null;
  onSelect: (track: Track) => void;
  onDelete: (track: Track) => Promise<boolean>;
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
    <section id="archive" className="archive" aria-label="Archive">
      <div className="archive-head">
        <h2 className="eyebrow">Archive</h2>
        <span className="archive-count">{countLabel}</span>
      </div>

      <ul className="archive-list">
        {tracks.map((track, idx) => {
          const isCurrent = track.id === activeId;
          const isDeletingThis = deletingTrackId === track.id;
          const isConfirmingThis = confirmingId === track.id;
          const note = track.subtitle || track.description;
          const meta = [
            formatKey(track.key_signature),
            formatBpm(track.tempo_bpm),
            formatTime(track.duration_sec),
          ]
            .filter((part) => part && part !== "—")
            .join(" · ");

          return (
            <li key={track.id} className="archive-item">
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
                <span className="archive-meta">{meta}</span>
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
