import { ArrowUpRight } from "lucide-react";
import { DOC_LINKS } from "../api";

export function BlogFooter() {
  return (
    <footer className="blog-footer">
      <div className="blog-footer-grid shell-wide">
        <div className="colophon-col">
          <p className="eyebrow">Colophon</p>
          <p className="colophon-note">
            <strong>Piano Notes</strong> publishes solo piano arrangements built with{" "}
            <code>piano-cover</code> — combining Pop2Piano, transkun v2, music21, symusic
            SoundFonts, Verovio Grand Staff engraving, and FFmpeg falling-notes video rendering.
          </p>
        </div>

        <div className="colophon-col">
          <p className="eyebrow">Instrument &amp; Controls</p>
          <dl className="colophon-specs">
            <div className="colophon-spec-row">
              <dt>Playback</dt>
              <dd>Live MIDI-synced 3D suited raccoon pianist &amp; 5-wire acoustic strings</dd>
            </div>
            <div className="colophon-spec-row">
              <dt>Synth</dt>
              <dd>Zero-sample Web Audio API felt piano (click any key on stage to play)</dd>
            </div>
            <div className="colophon-spec-row">
              <dt>Shortcuts</dt>
              <dd>
                <code>F</code> Focus · <code>Space</code> Play/Pause · <code>← / →</code> Score
              </dd>
            </div>
          </dl>
        </div>

        <div className="colophon-col colophon-col--links">
          <p className="eyebrow">Documentation</p>
          <div className="colophon-links">
            {DOC_LINKS.map((item) => (
              <a
                key={item.href}
                className="colophon-link"
                href={item.href}
                target="_blank"
                rel="noopener noreferrer"
              >
                <span>{item.label}</span>
                <ArrowUpRight size={11} strokeWidth={1.5} aria-hidden="true" />
              </a>
            ))}
          </div>
        </div>
      </div>
    </footer>
  );
}
