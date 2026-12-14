import { formatBpm, formatIndex, formatKey, formatTime } from "../api";
import type { Track } from "../types";

interface ArchiveListProps {
  tracks: Track[];
  activeId: string;
  onSelect: (track: Track) => void;
}

export function ArchiveList({ tracks, activeId, onSelect }: ArchiveListProps) {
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
            </li>
          );
        })}
      </ul>
    </section>
  );
}
