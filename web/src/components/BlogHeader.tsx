import { ArrowUpRight, Contrast, Maximize2, Minimize2 } from "lucide-react";
import { REPO_URL, formatIndex } from "../api";
import type { ThemeMode } from "../types";

interface BlogHeaderProps {
  theme: ThemeMode;
  activeRequestCount: number;
  trackCount: number;
  activeTrackTitle: string;
  isPlaying: boolean;
  focusMode: boolean;
  onToggleTheme: () => void;
  onToggleFocus: () => void;
  onOpenRequest: () => void;
}

export function BlogHeader({
  theme,
  activeRequestCount,
  trackCount,
  activeTrackTitle,
  isPlaying,
  focusMode,
  onToggleTheme,
  onToggleFocus,
  onOpenRequest,
}: BlogHeaderProps) {
  const worksLabel =
    trackCount > 0
      ? `${formatIndex(trackCount - 1)} ${trackCount === 1 ? "WORK" : "WORKS"}`
      : "MONOGRAPH";

  return (
    <header className={`blog-header${focusMode ? " is-focus-dimmed" : ""}`}>
      <div className="masthead-bar shell-wide">
        <div className="masthead-left">
          <a className="masthead" href="#top" aria-label="Piano Notes home">
            <span className="masthead-title">Piano Notes</span>
            <span className="masthead-sep" aria-hidden="true">
              /
            </span>
            <span className="masthead-author">zhen</span>
          </a>

          <span className="masthead-divider" aria-hidden="true" />

          <div className="masthead-status" aria-live="polite">
            <span
              className={`masthead-status-dot${isPlaying ? " is-playing" : ""}`}
              aria-hidden="true"
            />
            <span className="masthead-status-text">
              {isPlaying && activeTrackTitle
                ? `PERFORMING · ${activeTrackTitle}`
                : `SOLO PIANO MONOGRAPH · ${worksLabel}`}
            </span>
          </div>
        </div>

        <nav className="blog-nav" aria-label="Primary navigation">
          <a className="nav-link" href="#archive">
            Repertoire
          </a>

          <button
            type="button"
            className="nav-link nav-request-btn"
            aria-haspopup="dialog"
            aria-controls="request-cover-dialog"
            aria-label={
              activeRequestCount > 0
                ? `Request (${activeRequestCount} active)`
                : "Request a cover"
            }
            onClick={onOpenRequest}
          >
            <span>Request</span>
            {activeRequestCount > 0 ? (
              <span className="nav-active-indicator" aria-hidden="true">
                <span className="nav-active-dot" />
                <span className="nav-active-count">{activeRequestCount}</span>
              </span>
            ) : null}
          </button>

          <a
            className="nav-link nav-link--external"
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
          >
            <span>GitHub</span>
            <ArrowUpRight size={12} strokeWidth={1.5} aria-hidden="true" />
          </a>

          <span className="nav-divider" aria-hidden="true" />

          <button
            type="button"
            className="nav-action-btn"
            aria-pressed={focusMode}
            aria-label={focusMode ? "Exit focus mode" : "Enter concert-hall focus mode"}
            title="Concert-Hall Focus Mode [F]"
            onClick={onToggleFocus}
          >
            {focusMode ? (
              <Minimize2 size={12} strokeWidth={1.5} aria-hidden="true" />
            ) : (
              <Maximize2 size={12} strokeWidth={1.5} aria-hidden="true" />
            )}
            <span>Focus</span>
            <kbd className="nav-kbd">F</kbd>
          </button>

          <button
            type="button"
            className="nav-action-btn nav-invert-btn"
            aria-label={
              theme === "dark" ? "Invert to light mode" : "Invert to dark mode"
            }
            onClick={onToggleTheme}
          >
            <Contrast size={12} strokeWidth={1.5} aria-hidden="true" />
            <span>Invert</span>
          </button>
        </nav>
      </div>
    </header>
  );
}
