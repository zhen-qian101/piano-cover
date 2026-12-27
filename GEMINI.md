# GEMINI.md — `piano-cover`

Shared project architecture, module map, invariants, and standard commands live in **[AGENTS.md](./AGENTS.md)**. Technical reports: [docs/RESEARCH.md](./docs/RESEARCH.md), [docs/VIDEO_AND_AUDIO_RENDERING.md](./docs/VIDEO_AND_AUDIO_RENDERING.md), [docs/GOOGLE_FLOW_FEASIBILITY.md](./docs/GOOGLE_FLOW_FEASIBILITY.md), [docs/REQUEST_QUEUE.md](./docs/REQUEST_QUEUE.md), and [docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md](./docs/HUMAN_EXPRESSIVE_PIANO_RESEARCH.md).

## Workstation Environment

- **Conda environment:** `/home/zhen/anaconda3/envs/piano-cover` (Python 3.12). Always invoke Python/pip/CLI/pytest/ruff from this env (or `conda activate piano-cover`).
- **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM, CUDA 13.2 driver, compute capability `sm_120`).
- **System media binaries:** `ffmpeg`, `fluidsynth`, `musescore`, `lilypond`, and `java` are intentionally NOT assumed installed via `apt`.
  - Audio/video conversion uses `imageio-ffmpeg` fallback automatically.
  - MIDI->WAV uses `symusic` C++ `Synthesizer` (pinned `symusic>=0.5,<0.6` to avoid the `0.6.0` Eigen return-type crash in `synth.render`), with `additive` NumPy fallback for offline tests.
  - Sheet engraving uses `verovio` -> `cairosvg` (`libcairo2` is installed) -> `pypdf`.
- **Audio subsystem:** PipeWire is active (`pw-record`, `wpctl`, `pw-dump`, `pw-cli` available) for ToS-compliant Spotify live loopback capture.

## Installing Optional GPU / ML Extras

```bash
# Core dev + Spotify + URL support (default setup)
pip install -e ".[dev,spotify,url]"

# Neural audio engines (Pop2Piano, Transkun v2, beat-this, torchfcpe)
# On RTX 5090 (sm_120), install a CUDA 12.8/13.0+ PyTorch build first if needed:
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[ml,stems,omr]"
```

## Live Showcase & Request Queue

- **URL:** `https://piano-cover.theoddssinging.workers.dev` (Vite + React + TypeScript black-and-white minimalist personal blog under `web/`, deployed on Cloudflare Workers with Static Assets, D1, and R2).
- **Request workflow:** Login-gated submission stored in D1 (`POST /api/requests`), fulfilled locally by the 1-minute cron poller (`scripts/run_request_poller.sh` -> `scripts/request_daemon.py`) spawning a scoped headless `agy -p` session per request (with direct fallback), uploading artifacts to R2, and registering the track in D1. See [docs/REQUEST_QUEUE.md](./docs/REQUEST_QUEUE.md).
- **Media hygiene:** `web/public/media/` is git-ignored so derived copyrighted MIDI/MusicXML/SVG/PDF/audio/video stay local and on Cloudflare Assets/R2 rather than the public GitHub repo.

## GitHub & Contributor Attribution

- **Account:** `zhen-qian101` (`qianzhen0203@gmail.com` is the primary verified private email; local git uses `90771509+zhen-qian101@users.noreply.github.com`).
- **Co-author trailer:** `.gitmessage` is configured as the local commit template and includes:
  ```text
  Co-authored-by: Gemini <176961590+gemini-code-assist[bot]@users.noreply.github.com>
  ```
  Preserve this trailer on Gemini/Antigravity-authored commits and squash-merge bodies.
