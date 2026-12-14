# GEMINI.md — `piano-cover`

Shared project architecture, module map, invariants, and standard commands live in **[AGENTS.md](./AGENTS.md)**. Model/library evaluation notes live in **[docs/RESEARCH.md](./docs/RESEARCH.md)**.

## Workstation Environment

- **Conda environment:** `/home/zhen/anaconda3/envs/piano-cover` (Python 3.12). Always invoke Python/pip/CLI/pytest/ruff from this env (or `conda activate piano-cover`).
- **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM, CUDA 13.2 driver, compute capability `sm_120`).
- **System media binaries:** `ffmpeg`, `fluidsynth`, `musescore`, `lilypond`, and `java` are intentionally NOT assumed installed via `apt`.
  - Audio/video conversion uses `imageio-ffmpeg` fallback automatically.
  - MIDI->WAV uses `symusic` C++ `Synthesizer` (with `additive` NumPy fallback for offline tests).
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

## GitHub & Contributor Attribution

- **Account:** `zhen-qian101` (`qianzhen0203@gmail.com` is the primary verified private email; local git uses `90771509+zhen-qian101@users.noreply.github.com`).
- **Co-author trailer:** `.gitmessage` is configured as the local commit template and includes:
  ```text
  Co-authored-by: Gemini <176961590+gemini-code-assist[bot]@users.noreply.github.com>
  ```
  Preserve this trailer on Gemini/Antigravity-authored commits and squash-merge bodies.
