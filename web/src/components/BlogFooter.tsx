import { DOC_LINKS } from "../api";

export function BlogFooter() {
  return (
    <footer className="blog-footer shell">
      <p className="colophon-note">
        <strong>Piano Notes</strong> publishes solo piano arrangements built with{" "}
        <code>piano-cover</code> — combining Pop2Piano, transkun v2, music21, symusic
        SoundFonts, Verovio Grand Staff engraving, and FFmpeg video rendering.
      </p>
      <div className="colophon-links">
        {DOC_LINKS.map((item) => (
          <a
            key={item.href}
            className="colophon-link"
            href={item.href}
            target="_blank"
            rel="noopener noreferrer"
          >
            {item.label}
          </a>
        ))}
      </div>
    </footer>
  );
}
