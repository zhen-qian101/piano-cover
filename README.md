# piano-cover

Convert songs into playable **piano covers** — producing **2-track MIDI (with sustain pedal)**, **rendered piano WAV/MP3**, **engraved Grand Staff MusicXML / SVG / PDF sheet music**, and optional **falling-notes MP4 video** — from:

- **Sheet music** (symbolic `.musicxml`, `.mxl`, `.mid`, `.abc`, `.krn`, plus scanned/PDF scores via OMR)
- **Audio & video** (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.mp4`, `.mkv`, `.webm`, and user-supplied URLs)
- **Live Spotify playback** (ToS- & DRM-compliant PKCE metadata + PipeWire loopback recording)

> Full technical investigation of models, APIs, compatibility notes, and roadmap: **[docs/RESEARCH.md](./docs/RESEARCH.md)**.

## Pipeline Architecture

```mermaid
flowchart LR
    A["Sheet Music\n(MusicXML / MIDI / ABC)"] --> C["Score Parser\n(music21)"]
    B["PDF / Scanned Score"] --> D["OMR\n(homr / Audiveris)"] --> C
    E["Audio / Video / URL"] --> F["Audio Extract\n(ffmpeg / yt-dlp)"]
    G["Spotify Live\n(PKCE + PipeWire)"] --> F
    C --> H["PianoArranger\n(styles, difficulty,\nhand split & span)"]
    F --> I{"Audio Engine"}
    I -->|hybrid| J["Stems + Beats +\nMelody + Chords"] --> H
    I -->|pop2piano| K["Pop2Piano\n(Essentia-free T5)"]
    I -->|transkun| L["Transkun v2\n(Solo Piano AMT)"]
    H --> M["Outputs"]
    K --> M
    L --> M
    M --> O1["MIDI (.mid + CC64)"]
    M --> O2["Audio (.wav / .mp3)"]
    M --> O3["Sheet (.musicxml / .svg / .pdf)"]
    M --> O4["Video (.mp4 piano roll)"]
```

## Features

- **Zero heavy system dependencies for core usage:**
  - `verovio` + `cairosvg` + `pypdf` for Grand Staff SVG/PDF engraving (no MuseScore or LilyPond binary required).
  - `symusic` C++ SoundFont synthesizer for MIDI->WAV rendering (no `fluidsynth` binary required), with an automatic offline additive fallback.
  - `imageio-ffmpeg` fallback when system `ffmpeg` is not installed.
- **Playability-aware arranging:**
  - Five styles: `ballad`, `pop`, `classical`, `minimal`, `virtuoso`.
  - Three difficulty levels: `beginner`, `intermediate`, `advanced`.
  - Automatic RH/LH hand splitting with hysteresis, configurable hand-span clamping (default 12 semitones, preserving outer voices), transposition, and chord-aligned sustain pedal CC64.
- **Essentia-free `Pop2Piano` integration:** Reimplements Hugging Face's `Pop2PianoFeatureExtractor` using `numpy`, `scipy`, `librosa`, and optional `beat-this` so `sweetcocoa/pop2piano` runs cleanly on Python 3.12 without `essentia`.
- **Optional GPU ML upgrades:** Automatic detection and activation of `beat-this`, `audio-separator` (BS-RoFormer), `demucs`, `torchfcpe`, `sweetcocoa/pop2piano`, `transkun` v2, and `homr`.

## Quickstart

### Installation

Requires **Python 3.12+** (and `libcairo2` on Linux for PDF export).

```bash
git clone https://github.com/zhen-qian101/piano-cover.git
cd piano-cover

# Core + Spotify + URL support
pip install -e ".[spotify,url]"

# Optional: GPU ML / stem separation / OMR extras
pip install -e ".[ml,stems,omr]"

# Check environment & available backends
piano-cover doctor
```

### Usage Examples

```bash
# List arrangement styles, difficulty levels, and Pop2Piano composer presets
piano-cover styles

# Sheet music (lead sheet, orchestral score, or piano score) -> MIDI + WAV + PDF
piano-cover convert my_score.musicxml -o outputs --style ballad --difficulty intermediate

# Audio / video file (default hybrid engine)
piano-cover convert song.mp3 -o outputs --style pop --mp3

# Audio file with neural Pop2Piano arranger (requires [ml])
piano-cover convert song.mp3 -o outputs --engine pop2piano --composer composer1

# Solo piano recording -> faithful MIDI + sheet music via Transkun v2 (requires [ml])
piano-cover convert piano_solo.wav -o outputs --engine transkun

# Transpose + render a falling-notes MP4 piano roll video
piano-cover convert song.musicxml -o outputs --transpose -2 --video

# Live Spotify playback capture via PipeWire (see docs/SPOTIFY_SETUP.md)
piano-cover listen --spotify --duration 120 -o outputs --style ballad
```

## Outputs

Every conversion writes a clean bundle to `--output-dir` (default `outputs/`):

| File | Description |
| :--- | :--- |
| `<name>.mid` | 2-track MIDI (Right Hand + Left Hand, Acoustic Grand Piano, CC64 sustain pedal) |
| `<name>.wav` | Rendered stereo piano audio (44.1 kHz via `symusic`, `fluidsynth`, or `additive`) |
| `<name>.mp3` | Optional MP3 encoding (`--mp3`) |
| `<name>.musicxml` | Engraved 2-staff Grand Staff MusicXML (treble + bass clef, tempo, key, time sig) |
| `<name>_page_*.svg` | Scalable vector sheet music pages rendered by Verovio |
| `<name>.pdf` | Merged multi-page printable sheet music PDF (`--no-pdf` to skip) |
| `<name>.mp4` | Optional falling-notes piano roll visualization (`--video`) |

## Development

```bash
pip install -e ".[dev,spotify,url]"
ruff check .
ruff format --check .
pytest -v
```

## License

[MIT](./LICENSE) — Copyright (c) 2026 zhen-qian101.
