# piano-cover

[![CI](https://github.com/zhen-qian101/piano-cover/actions/workflows/ci.yml/badge.svg)](https://github.com/zhen-qian101/piano-cover/actions/workflows/ci.yml)
[![Deploy Web](https://github.com/zhen-qian101/piano-cover/actions/workflows/deploy-web.yml/badge.svg)](https://github.com/zhen-qian101/piano-cover/actions/workflows/deploy-web.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](./LICENSE)
[![Live Showcase](https://img.shields.io/badge/live-piano--cover.theoddssinging.workers.dev-111111)](https://piano-cover.theoddssinging.workers.dev)

Convert songs into playable, expressive **piano covers** — producing **2-track MIDI (with CC64 sustain pedal)**, **studio-rendered piano WAV/MP3**, **engraved Grand Staff MusicXML / SVG / PDF sheet music**, and optional **1080p60 HDR GPU or CPU falling-notes MP4 video** — from:

- **Sheet music** (symbolic `.musicxml`, `.mxl`, `.mid`, `.abc`, `.krn`, plus scanned/PDF scores via OMR)
- **Audio & video** (`.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.mp4`, `.mkv`, `.webm`, and user-supplied URLs via `ffmpeg` / `yt-dlp`)
- **Live Spotify playback** (ToS- & DRM-compliant PKCE metadata + local PipeWire loopback recording)

> **Live Showcase — *Piano Notes / zhen*:** **[piano-cover.theoddssinging.workers.dev](https://piano-cover.theoddssinging.workers.dev)**
> Monochrome personal monograph built with Vite + React 19 + TypeScript + Motion + Three.js, featuring a wax-crayon **Raccoon Recital** stage synced to real MIDI fingering, Verovio score spreads, downloadable archive bundles, and a login-gated song-request queue backed by Cloudflare D1 + R2.
>
> **Docs:** [AGENTS.md](./AGENTS.md) · [RESEARCH.md](./docs/RESEARCH.md) · [VIDEO_AND_AUDIO_RENDERING.md](./docs/VIDEO_AND_AUDIO_RENDERING.md) · [GOOGLE_FLOW_FEASIBILITY.md](./docs/GOOGLE_FLOW_FEASIBILITY.md) · [REQUEST_QUEUE.md](./docs/REQUEST_QUEUE.md) · [HUMAN_EXPRESSIVE_PIANO_RESEARCH.md](./docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md) · [SPOTIFY_SETUP.md](./docs/SPOTIFY_SETUP.md)

## Pipeline Architecture

```mermaid
flowchart LR
    A["Sheet Music<br/>MusicXML / MIDI / ABC"] --> C["Score Parser<br/>(music21)"]
    B["PDF / Scanned Score"] --> D["OMR<br/>(homr / Audiveris)"] --> C
    E["Audio / Video / URL"] --> F["Audio Extract<br/>(ffmpeg / yt-dlp)"]
    G["Spotify Live<br/>(PKCE + PipeWire)"] --> F

    C --> H["PianoArranger<br/>(styles, difficulty,<br/>hand split & span)"]
    F --> I{"Audio Engine"}
    I -->|"hybrid"| J["3-Stage RoFormer Stems +<br/>beat-this + torchfcpe + Chords +<br/>Locked-Vocal Composer"] --> H
    I -->|"pop2piano"| K["Pop2Piano<br/>(Essentia-free T5)"]
    I -->|"transkun"| L["Transkun v2<br/>(Solo Piano AMT)"]

    H --> X["Expressive Performance<br/>(Vocal-Breath Rubato / Caesura +<br/>optional SyMuPe/PianoFlow-base)"]
    K --> X
    L --> X

    X --> O1["MIDI<br/>(.mid + CC64)"]
    X --> O2["Audio<br/>(pysfizz SFZ / symusic<br/>WAV & MP3)"]
    X --> O3["Sheet Music<br/>(.musicxml / Verovio .svg / .pdf)"]
    X --> O4["Video<br/>(ModernGL HDR or Pillow MP4)"]
    X --> O5["Web Showcase<br/>(Raccoon Recital +<br/>Cloudflare D1 / R2)"]
```

## Live Showcase & Raccoon Recital Stage (`web/`)

Explore the deployed site at **[https://piano-cover.theoddssinging.workers.dev](https://piano-cover.theoddssinging.workers.dev)** — a full-page minimalist monochrome concert monograph built with **Vite + React 19 + TypeScript + Motion + Three.js**:

- **Editorial monograph UX:** Light/dark **Invert** toggle, Concert-Hall **Focus** mode (`[F]`), interactive MIDI note-density scrubber, acoustic-string canvas visualizer, and responsive desktop + mobile (portrait & landscape) layouts.
- **Wax-Crayon Raccoon Recital Stage (`RaccoonPianoStage`):**
  - Hybrid Three.js + 2D Canvas painterly compositor combining a matte wax-crayon 88-key 3D grand piano, Nano Banana storybook raccoon sprites (body, blinking head, animated tail, overhead view), articulated 2D hands, pastel chalk flecks, and a cold-press sketchbook paper-tooth multiply finish.
  - **4 static camera angles:** `Stage`, `Hands`, `Overhead`, and `Side`.
  - **5 illustrated backdrops:** `Concert`, `Living Room`, `Rooftop`, `Studio`, and `Café` (persisted in local storage), plus clickable live piano keys powered by `FeltPianoSynth`.
  - **Real-time biomechanical fingering & FK solver** (`web/src/lib/pianoFingering.ts`) driving finger motion directly from the MIDI track with physiological joint ROM limits, non-crossing finger corridors, wide-chord rolling, and depressed-key pad contact.
- **Three track plates & downloads:** Switch between `Raccoon` (live recital stage), `Score` (Verovio SVG single-page / wide spread viewer), and `Video` (falling-notes playback), and download `MP3`, `MP4`, `MIDI`, `PDF`, and `MusicXML` archive files.
- **Login-gated song request queue & automated publishing:**
  - Powered by **Cloudflare Workers + Static Assets + D1 + R2** (`web/worker/index.ts`), with a request dialog featuring live search preview (sheet catalog / YouTube / song lookup), optional sheet-only mode, a multi-stage progress tracker (`queued` → `claimed` → `searching_sheet` → `converting` → `uploading` → `completed`), and admin-only track deletion with D1 tombstones.
  - Polled every minute locally (`scripts/run_request_poller.sh` → `scripts/request_daemon.py` → `scripts/fulfill_request.py`): searches legal sheet music first before falling back to vocal-forward audio-to-piano conversion (or `transkun` v2 for solo-piano requests), uploads rendered artifacts to R2, and registers the track in D1. Derived/copyrighted media stays git-ignored under `web/public/media/`. See **[docs/REQUEST_QUEUE.md](./docs/REQUEST_QUEUE.md)**.

## Key Features

- **Zero heavy system dependencies for core usage:**
  - `verovio` + `cairosvg` + `pypdf` for Grand Staff SVG/PDF engraving (no MuseScore or LilyPond binary required).
  - `symusic>=0.5,<0.6` C++ SoundFont synthesizer for MIDI → WAV rendering (no `fluidsynth` binary required), with an automatic offline `additive` NumPy fallback.
  - `imageio-ffmpeg` fallback when system `ffmpeg` is not installed.
- **Playability-aware arranging & vocal-standout composition:**
  - Five arrangement styles (`ballad`, `pop`, `classical`, `minimal`, `virtuoso`) and three difficulty levels (`beginner`, `intermediate`, `advanced`).
  - Automatic RH/LH hand splitting with hysteresis, 88-key `[21, 108]` pitch clamping, configurable hand-span clamping (`--max-span`, default `12` semitones preserving outer voices), transposition, and chord-aligned CC64 sustain pedal.
  - 3-stage RoFormer vocal isolation (`audio-separator`: BS-RoFormer, Mel-Band Karaoke, and Dereverb), melody-aware locked-vocal composer (`src/piano_cover/arrange/composer.py`) with 12 real-pianist textures (`src/piano_cover/arrange/textures.py`), and optional `faster-whisper` lyric/syllable alignment (`src/piano_cover/audio/lyrics.py`).
  - Vocal-breath-locked expressive performance engine (`src/piano_cover/arrange/express.py`) with monotonic rubato/caesura insertions, vocal-RMS dynamics, agogic hesitations, selective melody lead, and AR(1) humanization — plus an optional lazy-imported `SyMuPe/PianoFlow-base` neural performance blend (`src/piano_cover/arrange/neural_express.py`; weights are CC-BY-NC-SA 4.0 non-commercial).
- **Studio piano audio & 1080p60 HDR GPU video:**
  - Optional streaming `pysfizz` SFZ grand-piano synthesis (e.g., Accurate-Salamander SFZ) with stereo concert-hall IR convolution (`[express]`).
  - Optional headless **1080p60 HDR** GPU falling-notes renderer via `ModernGL` + EGL + GLSL (`src/piano_cover/render/gpu_video.py`, `[video-gpu]`) featuring linear `RGBA16F` rendering, 4-level Dual Kawase optical bloom, 3 presets (`obsidian-gold`, `aurora-embers`, `nocturne-amber`), audio-reactive lighting, ember/sustain particles, and ACES filmic tonemapping — alongside the Pillow CPU renderer (`src/piano_cover/render/video.py`).
- **Essentia-free `Pop2Piano` & lazy-loaded GPU ML extras:**
  - Reimplements Hugging Face's `Pop2PianoFeatureExtractor` using `numpy`, `scipy`, `librosa`, and optional `beat-this` so `sweetcocoa/pop2piano` runs cleanly on Python 3.12 without `essentia` or `basic-pitch`.
  - Strictly lazy-imports optional heavy backends so CLI/tests stay fast and lightweight; auto-detects `beat-this`, `audio-separator`, `demucs`, `torchfcpe`, `swift-f0`, `sweetcocoa/pop2piano`, `transkun` v2, and `homr`.

## Quickstart

### Installation

Requires **Python 3.12+** (and `libcairo2` on Linux for PDF export).

```bash
git clone https://github.com/zhen-qian101/piano-cover.git
cd piano-cover

# Core + Spotify + URL support
pip install -e ".[spotify,url]"

# Optional: GPU ML, stem separation, and OMR extras
pip install -e ".[ml,stems,omr]"

# Optional: streaming SFZ/IR audio, faster-whisper alignment, and HDR GPU video
pip install -e ".[express,video-gpu]"

# Or install all optional extras at once
pip install -e ".[all]"

# Check environment, GPU, and available backends
piano-cover doctor
```

### CLI Usage Examples

```bash
# List arrangement styles, difficulty levels, and Pop2Piano composer presets
piano-cover styles

# Sheet music (lead sheet, orchestral score, or piano score) -> MIDI + WAV + PDF
piano-cover convert my_score.musicxml -o outputs --style ballad --difficulty intermediate

# Audio / video file (default hybrid engine) + MP3 export
piano-cover convert song.mp3 -o outputs --style pop --mp3

# Audio file with neural Pop2Piano arranger (requires [ml])
piano-cover convert song.mp3 -o outputs --engine pop2piano --composer composer1

# Solo piano recording -> faithful MIDI + sheet music via Transkun v2 (requires [ml])
piano-cover convert piano_solo.wav -o outputs --engine transkun

# Transpose + render a falling-notes MP4 piano roll video
piano-cover convert song.musicxml -o outputs --transpose -2 --video

# Live Spotify playback capture via PipeWire (see docs/SPOTIFY_SETUP.md)
piano-cover listen --spotify --duration 120 -o outputs --style ballad

# Spotify PKCE metadata helpers (search capped at 10 per Personal-tier API limits)
piano-cover spotify status
piano-cover spotify search "Clair de Lune" --limit 5
piano-cover spotify playlists
```

## Outputs

Every conversion writes a clean bundle to `--output-dir` (default `outputs/`):

| File | Description |
| :--- | :--- |
| `<name>.mid` | 2-track MIDI (Right Hand + Left Hand, Acoustic Grand Piano, CC64 sustain pedal) |
| `<name>.wav` | Rendered stereo piano audio (`pysfizz` SFZ, `symusic`, `fluidsynth`, or offline `additive`) |
| `<name>.mp3` | Optional MP3 encoding (`--mp3`) |
| `<name>.musicxml` | Engraved 2-staff Grand Staff MusicXML (treble + bass clef, tempo, key, time sig) |
| `<name>_page_*.svg` | Scalable vector sheet music pages rendered by Verovio |
| `<name>.pdf` | Merged multi-page printable sheet music PDF (`--no-pdf` to skip) |
| `<name>.mp4` | Optional falling-notes piano roll visualization (`--video`; CPU Pillow or GPU HDR) |

## Repository Structure

```text
piano-cover/
├── src/piano_cover/
│   ├── ingest/          # media/URL extract (ffmpeg/yt-dlp), music21 loader, Spotify PKCE + PipeWire
│   ├── omr/             # pypdfium2 rasterizer + homr / Audiveris OMR wrapper
│   ├── arrange/         # hand split/span, styles, textures, locked-vocal composer, rubato/neural express
│   ├── audio/           # beat_this, chords, 3-stage RoFormer stems, torchfcpe/transkun, pop2piano, lyrics
│   └── render/          # MIDI writer, pysfizz/symusic audio synth, Verovio/PDF engraving, CPU/GPU video
├── web/
│   ├── src/             # Vite + React 19 + TS monograph UI, Three.js + 2D wax-crayon RaccoonPianoStage
│   ├── worker/          # Cloudflare Worker API (auth, requests, search preview, D1 + R2 media)
│   ├── migrations/      # Cloudflare D1 SQL schema migrations
│   └── public/stage/    # Wax-crayon backdrops, raccoon sprites, articulated 2D hands, piano textures
├── scripts/             # Cloudflare API client, request poller daemon, fulfillment & showcase scripts
├── docs/                # Research reports, architecture specs, and setup guides
├── tests/               # Offline-safe pytest suite
└── .github/workflows/   # ci.yml (Python + Web checks) and deploy-web.yml (Cloudflare auto-deploy)
```

## Development & CI/CD

### Local Checks

The Python test suite runs completely offline with zero network calls, zero GPU requirement, and zero external CLI binaries (`ffmpeg`, `fluidsynth`, `musescore`).

```bash
# Python package, linting, formatting, and tests
pip install -e ".[dev,spotify,url]"
ruff check .
ruff format --check .
pytest -v

# Web app development, typecheck/build, and dry-run bundle check
cd web
npm ci
npm run dev
npm run build
npm run deploy:dry-run
```

### GitHub Actions

- **[`.github/workflows/ci.yml`](./.github/workflows/ci.yml)** — Runs on pushes and pull requests to `main`:
  - `test`: Python 3.12 (`libcairo2`, `ruff check .`, `ruff format --check .`, `pytest -q`).
  - `web`: Node 22 (`npm ci`, `npm run build` covering `tsconfig.json`, `tsconfig.worker.json`, and Vite).
- **[`.github/workflows/deploy-web.yml`](./.github/workflows/deploy-web.yml)** — Runs on pushes to `main` touching `web/**` (plus manual `workflow_dispatch`): builds `web/`, deploys to Cloudflare Workers via `cloudflare/wrangler-action@v4` (requires `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` repository secrets), and smoke-tests `/` and `/api/tracks` on the live site.

## Documentation

| Document | Topic |
| :--- | :--- |
| [AGENTS.md](./AGENTS.md) | Shared engineering contract, architecture map, and hard invariants |
| [docs/RESEARCH.md](./docs/RESEARCH.md) | Model/library investigation, Essentia-free Pop2Piano, compatibility notes |
| [docs/VIDEO_AND_AUDIO_RENDERING.md](./docs/VIDEO_AND_AUDIO_RENDERING.md) | Piano audio synthesis (`pysfizz`/SFZ, `symusic`, Pianoteq) & HDR video rendering |
| [docs/GOOGLE_FLOW_FEASIBILITY.md](./docs/GOOGLE_FLOW_FEASIBILITY.md) | Evaluation of Google Flow / Veo / Lyria vs. deterministic MIDI pipelines |
| [docs/REQUEST_QUEUE.md](./docs/REQUEST_QUEUE.md) | Cloudflare D1 + R2 login-gated song-request queue & local `agy` poller |
| [docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md](./docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md) | 《晚风》 listening/MIDI audit, SOTA expressive piano research, Gemini closed-loop design |
| [docs/SPOTIFY_SETUP.md](./docs/SPOTIFY_SETUP.md) | Spotify PKCE + PipeWire loopback setup |

## License

[MIT](./LICENSE) — Copyright (c) 2026 zhen-qian101.
