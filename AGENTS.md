# AGENTS.md — `piano-cover`

Shared engineering contract, architecture overview, and invariants for all contributors and AI coding agents working in this repository.

See also:
- [docs/RESEARCH.md](./docs/RESEARCH.md) — model/library investigation & compatibility notes.
- [docs/VIDEO_AND_AUDIO_RENDERING.md](./docs/VIDEO_AND_AUDIO_RENDERING.md) — piano audio synthesis & minimalist video rendering evaluation.
- [docs/GOOGLE_FLOW_FEASIBILITY.md](./docs/GOOGLE_FLOW_FEASIBILITY.md) — Google Flow / Veo / Lyria feasibility report.
- [docs/REQUEST_QUEUE.md](./docs/REQUEST_QUEUE.md) — Cloudflare D1 + R2 login-gated request queue & local `agy` poller.
- [docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md](./docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md) — expressive piano listening audit, SOTA research & hybrid Gemini loop.
- [docs/SPOTIFY_SETUP.md](./docs/SPOTIFY_SETUP.md) — Spotify PKCE + PipeWire setup.
- [GEMINI.md](./GEMINI.md) — Antigravity / Gemini workstation & workflow notes.

## Architecture & Module Map

```text
src/piano_cover/
├── __init__.py          # Package version
├── config.py            # Pydantic BaseSettings (.env, device auto-detect)
├── models.py            # Shared enums & dataclasses/Pydantic models
├── pipeline.py          # End-to-end orchestration (convert_song)
├── cli.py               # Typer + Rich CLI (`piano-cover`)
├── ingest/
│   ├── media.py         # ffmpeg / imageio-ffmpeg extraction, yt-dlp URL fetch
│   ├── score.py         # music21 score loader & classifier (lead_sheet/piano/multi_part)
│   └── spotify.py       # spotipy PKCE client + PipeWire loopback recorder
├── omr/
│   └── recognizer.py    # pypdfium2 PDF rasterize + homr / audiveris OMR wrapper
├── arrange/
│   ├── hands.py         # Hand splitting (hysteresis), hand-span clamping, transposition
│   ├── styles.py        # Chord voicing & idiomatic LH/RH accompaniment patterns
│   └── arranger.py      # PianoArranger (lead_sheet, multi_part reduction, refine)
├── audio/
│   ├── beats.py         # beat_this (neural) / librosa beat & downbeat tracking
│   ├── chords.py        # Beat-sync CQT chroma + Viterbi HMM chord estimator
│   ├── stems.py         # audio-separator (BS-RoFormer) / demucs / librosa HPSS
│   ├── transcribe.py    # torchfcpe / librosa.pyin melody + transkun solo-piano AMT
│   ├── pop2piano.py     # Essentia-free Pop2Piano extractor + HF model wrapper
│   └── hybrid.py        # Default local audio -> PianoArrangement pipeline
└── render/
    ├── midi.py          # 2-track PrettyMIDI writer (RH/LH + CC64 sustain pedal)
    ├── audio.py         # symusic C++ / fluidsynth / additive WAV + MP3 encoding
    ├── sheet.py         # music21 Grand Staff MusicXML + verovio SVG + cairosvg/pypdf PDF
    └── video.py         # Optional Pillow + ffmpeg falling-notes MP4 visualization
```

```text
web/                     # Vite + React + TS minimalist B&W personal blog + Cloudflare Worker (D1 + R2)
scripts/                 # Showcase renderers, Cloudflare API client & local `agy` request poller
```

Live showcase: `https://piano-cover.theoddssinging.workers.dev` (public streaming/downloads + login-gated song-request workflow backed by Cloudflare D1, R2, and `scripts/request_daemon.py`).

## Hard Invariants

1. **Python >= 3.12** — Required for `librosa>=1.0` and modern wheels across all extras.
2. **Never add `essentia` or `basic-pitch` to core dependencies** — `essentia` lacks Linux Python 3.12 PyPI wheels (replaced by `EssentiaFreePop2PianoExtractor`), and `basic-pitch 0.4.0` pins `tensorflow<2.15.1` (incompatible with Python 3.12).
3. **Playability invariants** — All emitted piano notes stay within MIDI `[21, 108]` (88-key range). Simultaneous hand clusters respect `max_span` semitones (default `12`) while preserving the outer voice (highest note in RH, lowest note in LH).
4. **Optional heavy deps are strictly lazy-imported** — Importing `piano_cover` or running `hybrid` / sheet-music conversion / tests must NEVER fail when `torch`, `transformers`, `transkun`, `beat_this`, `audio_separator`, `demucs`, `homr`, `spotipy`, or `yt_dlp` are absent.
5. **No DRM bypass** — Spotify integration uses official PKCE metadata APIs (respecting 2026 Personal-tier limits: no `audio-features`/`preview_url`, search `limit <= 10`) and local PipeWire loopback recording only.
6. **Offline-safe default test suite** — `pytest` must pass completely offline with zero network calls, zero GPU requirement, and zero external CLI binaries (`ffmpeg`/`fluidsynth`/`musescore`).
7. **Never commit secrets or large runtime artifacts** — Keep `.env`, `.spotify_cache`, `outputs/`, `models/`, `soundfonts/`, `web/public/media/`, `web/dist/`, `web/node_modules/`, `web/.wrangler/`, audio/video renders, and model checkpoints git-ignored.
8. **Pin `symusic>=0.5,<0.6`** — Avoids the `symusic 0.6.0` Eigen return-type crash in `synth.render`.

## Standard Commands

```bash
# Lint & format check
ruff check .
ruff format --check .

# Tests
pytest -v

# Diagnostics & style catalog
piano-cover doctor
piano-cover styles

# Convert examples
piano-cover convert score.musicxml -o outputs --style ballad
piano-cover convert song.mp3 -o outputs --engine hybrid --mp3
piano-cover convert song.mp3 -o outputs --engine pop2piano --composer composer1
piano-cover listen --spotify --duration 120 -o outputs
```
