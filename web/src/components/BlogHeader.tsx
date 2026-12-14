import { REPO_URL } from "../api";
import type { ThemeMode } from "../types";

interface BlogHeaderProps {
  theme: ThemeMode;
  activeRequestCount: number;
  onToggleTheme: () => void;
  onOpenRequest: () => void;
}

export function BlogHeader({
  theme,
  activeRequestCount,
  onToggleTheme,
  onOpenRequest,
}: BlogHeaderProps) {
  return (
    <header className="blog-header shell">
      <div className="masthead-row">
        <a className="masthead" href="#top" aria-label="Piano Notes home">
          <span className="masthead-title">Piano Notes</span>
          <span className="masthead-sep" aria-hidden="true">
            /
          </span>
          <span className="masthead-author">zhen</span>
        </a>

        <nav className="blog-nav" aria-label="Primary navigation">
          <a className="nav-link" href="#archive">
            Archive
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
            className="nav-link"
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub
          </a>
          <button
            type="button"
            className="nav-link nav-invert-btn"
            aria-label={
              theme === "dark" ? "Invert to light mode" : "Invert to dark mode"
            }
            onClick={onToggleTheme}
          >
            Invert
          </button>
        </nav>
      </div>

      <p className="blog-bio">
        A minimalist notebook of solo piano covers, transcriptions, and engraved scores.
      </p>
    </header>
  );
}
