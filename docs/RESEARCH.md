# Technical Research: Converting Songs to Piano Covers

This document captures the technical investigation performed for `piano-cover` across **Optical Music Recognition (OMR)**, **beat tracking**, **source separation**, **audio-to-piano cover generation**, **automatic music transcription (AMT)**, **symbolic piano arrangement/reduction**, **audio synthesis & sheet music engraving**, and **Spotify integration**.

Last verified: **December 2026** (target workstation: Ubuntu 24.04 x86_64, Intel i9-10900X, 125 GB RAM, NVIDIA GeForce RTX 5090 32 GB VRAM, CUDA 13.2 driver, Python 3.12).

---

## 1. Problem Taxonomy

"Convert a song into a piano cover" covers four distinct technical paths depending on the input:

| Input | Goal | Primary Pipeline |
| :--- | :--- | :--- |
| **Symbolic sheet music** (`.musicxml`, `.mxl`, `.mid`, `.abc`, `.krn`) | Lead sheet -> full cover, orchestral score -> playable reduction, or solo piano -> refined/transposed cover | `music21` parsing -> `PianoArranger` -> MIDI / Grand Staff / WAV |
| **Scanned / PDF sheet music** (`.pdf`, `.png`, `.jpg`, `.webp`) | Convert page images into symbolic notation, then arrange | `pypdfium2` rasterize -> OMR (`homr` / `Audiveris`) -> MusicXML -> `PianoArranger` |
| **Audio / Video** (`.mp3`, `.wav`, `.flac`, `.mp4`, `.mkv`, `.webm`, URLs) | Either (a) idiomatic pop-to-piano cover arrangement, (b) faithful solo-piano AMT, or (c) lightweight stem-based melody + harmony arrangement | `hybrid` (default), `pop2piano` (neural arranger), or `transkun` (solo piano AMT) |
| **Spotify playback** | Listen to a song playing in the user's Spotify client and generate a piano cover **without bypassing DRM** | `spotipy` PKCE metadata + PipeWire loopback (`pw-record`) -> audio pipeline |

---

## 2. Layer-by-Layer Tool & Model Evaluation

### 2.1 Optical Music Recognition (OMR)

| Tool / Model | Architecture | Strengths | Limitations | Python 3.12 / CUDA | License | Install |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`homr` (primary)** | UNet segmentation + Vision Transformer semantic decoder | Native Python package, handles camera photos & PDFs via `pypdfium2`, outputs clean MusicXML directly | Best on clean printed scores; heavy orchestral layouts can still need manual touch-up | Yes (`homr 1.0.0`, `py>=3.11,<3.16`, ONNX CPU / CUDA GPU) | MIT | `pip install "piano-cover[omr]"` (`homr[cuda]` for GPU) |
| **Sheet Music Transformer / SMT++** (`PRAIG/smt-fp-grandstaff`) | End-to-end Vision-to-Sequence Transformer with curriculum learning | Strong on full-page piano grand-staff scores without fragile multi-stage staff removal | Research checkpoints; requires custom post-processing to MusicXML | Yes (PyTorch / Transformers) | MIT / Academic | Hugging Face `PRAIG/smt-fp-grandstaff` |
| **Audiveris (optional CLI)** | Classical image processing + Tesseract OCR + neural shape classifier | Gold standard open-source desktop engine with built-in interactive editor for complex multi-staff orchestral scores | Requires Java runtime (or Docker); not pure Python | Via system Java / Docker | AGPL-3.0 | Docker or Audiveris 5.11+ release |
| **`oemer`** | UNet segmentation + ConvNeXt/classical decoding | Good historical Python baseline | Largely superseded in speed and accuracy by `homr` | Yes | MIT | `pip install oemer` |

**Decision:** Primary backend is `homr` (with `pypdfium2` PDF rasterization). Optional `audiveris` CLI hook is supported when present on `PATH`.

---

### 2.2 Beat & Rhythm Tracking

| Tool | Architecture | Strengths | Limitations | Python 3.12 | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`beat-this` (preferred neural)** | CPJKU Transformer beat/downbeat tracker | SOTA generalization across genres, outputs both beats and downbeats without needing a DBN | Requires PyTorch | Yes (`1.1.0`) | MIT |
| **`librosa.beat.beat_track` (default fallback)** | Dynamic-programming tempo/onset tracker | Zero model downloads, pure CPU, fast | Less accurate on rubato or syncopated tracks; no downbeat model | Yes (`1.0.1`, requires `py>=3.12`) | ISC |
| **`essentia` (EXCLUDED)** | C++ MIR library (`RhythmExtractor2013`) | Used upstream by HF `Pop2PianoFeatureExtractor` | No modern Linux Python 3.12 PyPI wheels; frequent build failures | **No** | AGPL-3.0 |

**Decision:** Core dependencies use `librosa.beat.beat_track`, automatically upgrading to `beat-this` when `[ml]` is installed. Our `EssentiaFreePop2PianoExtractor` replaces `essentia` entirely (see Section 2.4).

---

### 2.3 Audio Source Separation

| Tool / Model | Architecture | Strengths | Limitations | Python 3.12 / GPU | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`audio-separator` (BS-RoFormer / Mel-Band RoFormer)** | Band-Split RoPE Transformer | Highest vocal/instrumental SDR in open source; wide UVR checkpoint catalog | Heavy checkpoints (~300–600 MB); best on GPU | Yes (`0.49.1`, `py>=3.10`) | MIT |
| **`demucs` (`htdemucs_6s`)** | Hybrid Transformer Demucs | 6 stems including dedicated `piano`, `guitar`, `vocals`, `bass`, `drums`, `other` | Slightly lower vocal SDR than BS-RoFormer | Yes (`4.1.0`) | MIT |
| **`librosa.effects.hpss` (default fallback)** | Median-filtering Harmonic-Percussive Source Separation | Instant, zero download, always available | Removes percussion only; does not isolate vocals from chords | Yes | ISC |

**Decision:** Auto-selects `audio-separator` -> `demucs` -> `librosa` HPSS depending on installed extras.

---

### 2.4 Audio-to-Piano Cover Generation (Arrangement)

| Model / Approach | Architecture | Strengths | Limitations | Integration |
| :--- | :--- | :--- | :--- | :--- |
| **`sweetcocoa/pop2piano` (neural engine)** | T5 Encoder-Decoder Transformer mapping log-mel beat segments -> MIDI tokens | Purpose-built for *playable* pop piano covers; **21 distinct composer styles** (`composer1`..`composer21`) | Upstream HF `Pop2PianoFeatureExtractor` hard-requires `essentia` | Implemented with **`EssentiaFreePop2PianoExtractor`** using `numpy`/`scipy`/`librosa`/`beat-this` (100% Python 3.12 compatible) |
| **Stem-separated Hybrid Pipeline (`hybrid`, default)** | Stems/HPSS -> beats -> F0 melody + beat-sync chroma-Viterbi chords -> symbolic `PianoArranger` | Always runnable offline with zero large downloads; explicit style/difficulty/hand-span control; clean MusicXML quantization | Simpler texture than end-to-end neural arrangers on dense polyphonic songs without stems | Implemented as default engine |
| **`PiCoGen` / `PiCoGen2`** | Transfer learning from lead-sheet encoder features -> piano cover decoder | Strong preservation of song structure and melody vs naive note remapping | Research repo (`tanchihpin0517/PiCoGen`), not packaged on PyPI | Phase 2 roadmap |
| **`anime-song/tsumugi-piano-cover`** | Transformer mapping multi-instrument transcription -> piano performance | Tailored for anime/J-pop arrangements | Requires multi-instrument MT3 preprocessing | Phase 2 roadmap |
| **`ItsCats/band-to-piano-cover`** | Separation + arrangement pipeline | Interesting community Hugging Face space | Less mature than Pop2Piano | Reference only |

**Why we built `EssentiaFreePop2PianoExtractor`:** Inspecting `transformers.models.pop2piano.feature_extraction_pop2piano` confirms `essentia` is *only* called in `extract_rhythm()` to compute `beat_times` via `RhythmExtractor2013`. Everything else (`mel_filter_bank` HTK with `window_size=4096`, `hop_length=1024`, `feature_size=512`, `min_frequency=10.0`, `sr=22050`, `num_bars=2`, `scipy.interpolate.interp1d`, `np.log(np.clip(mel, 1e-6))`) uses only `numpy`, `scipy`, and `librosa`. Substituting `beat_this` / `librosa.beat.beat_track` eliminates the broken `essentia` wheel dependency while preserving exact tensor shapes and semantics.

---

### 2.5 Automatic Music Transcription (AMT) & Vocal Melody Extraction

| Tool / Model | Target | Architecture | Strengths | Python 3.12 / Compatibility |
| :--- | :--- | :--- | :--- | :--- |
| **`transkun` v2 (`transkun` engine)** | Solo piano recordings | Transformer + Neural Semi-CRF | SOTA note onset/offset/velocity/pedal precision on solo piano | Yes (`2.0.1`, pure PyTorch/CUDA) |
| **EleutherAI `aria-amt`** | Solo piano (bulk/long-form) | Whisper-style Encoder-Decoder Transformer | Robust on long recordings; used to build Aria-MIDI dataset | Yes (PyTorch) — Phase 2 |
| **ByteDance/Kong `piano_transcription_inference`** | Solo piano | High-res CRNN | Strong classic baseline for explicit sustain pedal tracking | Older package; slight bitrot on PyTorch 2.x |
| **`YourMT3+`** | Full multi-instrument band mix | Hierarchical Attention Transformer + MoE | Transcribes drums, bass, vocals, guitar, and keys simultaneously | Research repo (`mimbres/YourMT3`) — Phase 2 |
| **`torchfcpe` (preferred vocal F0)** | Vocal/lead melody | Context-based PyTorch pitch estimator | Fast, accurate, clean CUDA inference | Yes (`>=0.0.4`) |
| **`torchcrepe` / `rmvpe-onnx`** | Vocal/lead melody | CNN / Deep U-Net + BiGRU | RMVPE excels on noisy polyphonic mixes | Yes (optional Phase 2) |
| **`librosa.pyin` (default fallback)** | Monophonic lead/vocal | Probabilistic YIN | Zero model downloads, reliable on clean leads/stems | Yes |
| **Spotify `basic-pitch 0.4.0` (EXCLUDED)** | General polyphonic audio | Lightweight CNN | Fast general transcription + pitch bends | **No in core deps:** pins `tensorflow<2.15.1` on Linux Python >= 3.11 (incompatible with Python 3.12) |

---

### 2.6 Symbolic Arrangement, Reduction & Datasets

- **Core symbolic libraries:**
  - `music21` (`>=9.1`, tested on `10.5.2`): score parsing (`.musicxml`, `.mxl`, `.mid`, `.abc`, `.krn`), key analysis, harmony `ChordSymbol` extraction, Grand Staff MusicXML generation.
  - `pretty-midi` (`>=0.2.10`) & `mido` (`>=1.3`): clean multi-track MIDI writing with CC64 sustain pedal control changes.
  - `symusic` (`>=0.5`, tested on `0.6.0`): ultra-fast C++ MIDI representation AND built-in SoundFont synthesizer.
  - `partitura` (optional reference): CPJKU library for score-to-performance alignment and MIR note arrays.
- **Playability constraints implemented in `piano_cover.arrange`:**
  - Right-Hand / Left-Hand splitting with hysteresis (`split_pitch=60`, `hysteresis=4`) to prevent constant hand crossings.
  - Simultaneous onset clustering (`30 ms`) + hand-span clamping (`max_span` semitones, preserving top melody note in RH and lowest bass note in LH).
  - Five idiomatic styles (`ballad`, `pop`, `classical`, `minimal`, `virtuoso`) across three difficulties (`beginner`, `intermediate`, `advanced`).
  - Automatic sustain pedal CC64 changes aligned to chord boundaries.
- **Research models & datasets for Phase 2 neural symbolic arranging:**
  - **Datasets:** `POP909` (909 arranged pop MIDI tracks with `MELODY`/`BRIDGE`/`PIANO` tracks), `POP909-CL` (chord labels), `POP1K7`, `EMOPIA`, `MAESTRO`, `ASAP`.
  - **Models:** `PianoBART` (melody-to-accompaniment & score completion), `Anticipatory Music Transformer` (`jthickstun/anticipation`), `NotaGen` (ABC-notation LLM with DPO), `Orchestral-Reduction-ML` (Random Forest + MDP orchestral-to-piano reduction).

---

### 2.7 Audio Synthesis, Sheet Engraving & Video Visualization

| Task | Primary Choice | Why | Optional / Fallback |
| :--- | :--- | :--- | :--- |
| **MIDI -> WAV synthesis** | `symusic` C++ `Synthesizer` (`BuiltInSF3.MuseScoreGeneral` or custom `.sf2`/`.sf3`) | Zero `libfluidsynth` binary required; very fast C++ engine; supports high-quality community SoundFonts like **Salamander Grand Piano** | `fluidsynth` CLI (if installed); pure-NumPy damped harmonic additive piano fallback (`backend="additive"`) for offline tests |
| **Audio/Video decoding & MP3 encoding** | System `ffmpeg` if present, else `imageio-ffmpeg` bundled binary | Works out of the box even without `sudo apt install ffmpeg` | `soundfile` direct pass-through for matching WAV |
| **Sheet music engraving (SVG)** | `verovio` (`>=4.3`, tested on `6.4.1`) | Official C++ Python wheel with built-in MusicXML importer and crisp scalable vector engraving — zero MuseScore/LilyPond binary required | MuseScore CLI (manual editing/engraving) |
| **Multi-page PDF export** | `cairosvg` + `pypdf` | Uses system `libcairo2`; stitches per-page SVGs into one printable PDF | Individual SVGs remain saved alongside `.musicxml` |
| **Falling-notes video (MP4)** | Pillow + `ffmpeg` stdin pipe | Synthesia-style piano roll muxed directly with rendered piano WAV | Optional (`--video` flag) |

---

### 2.8 Spotify Integration (2024–2026 API Reality & Compliance)

Spotify enacted major Web API restrictions between late 2024 and **February 2026**:

- **Removed / Restricted endpoints (HTTP 403 on Personal/Development apps):**
  - `GET /v1/audio-features`
  - `GET /v1/audio-analysis`
  - `GET /v1/recommendations`
  - `GET /v1/artists/{id}/related-artists`
  - `preview_url` stripped / deprecated from standard track responses
  - `/browse/new-releases`, artist top tracks, market lists, record labels, and bulk track endpoints restricted
- **Personal (formerly Development) tier rules:**
  - **Spotify Premium account required** for the developer account owner.
  - Maximum **5 test users** per app.
  - Search queries capped at **10 results per request**.
- **Web Playback SDK** strictly requires Spotify Premium and plays DRM-protected audio inside the client/browser.

**ToS- & DRM-compliant architecture in `piano-cover`:**
1. **`spotipy` PKCE OAuth** (no client secret needed) accesses only permitted endpoints: currently playing track, track search (`limit<=10`), user playlists, and playlist items.
2. **PipeWire desktop loopback (`pw-record`)** captures live audio playing on the user's own speaker/sink monitor while they listen to Spotify — **never** decrypting streams, scraping encrypted files, or bypassing DRM.
3. Supports optional track-change auto-stop so capturing a full song requires zero manual trimming.

See [SPOTIFY_SETUP.md](./SPOTIFY_SETUP.md) for step-by-step setup.

---

## 3. Recommended Phased Roadmap

### Phase 1 (Implemented in This Repository)
- Complete modular Python 3.12 package (`src/piano_cover`) and `piano-cover` CLI.
- Symbolic sheet music ingestion (`.musicxml`, `.mxl`, `.mid`, `.abc`, `.krn`) with lead-sheet arranging, multi-part orchestral reduction, and piano refinement.
- OMR integration (`homr` + `pypdfium2`, optional `audiveris` CLI).
- Hybrid audio/video-to-piano pipeline (HPSS / `audio-separator` / `demucs` -> `beat_this` / `librosa` -> `torchfcpe` / `librosa.pyin` + Viterbi chroma chords -> `PianoArranger`).
- Neural audio engine wrappers: `EssentiaFreePop2PianoExtractor` + `sweetcocoa/pop2piano` and `transkun` v2.
- Full export stack: 2-track MIDI (CC64 pedal), WAV (via `symusic` / `fluidsynth` / `additive`), MP3, Grand Staff MusicXML, `verovio` SVGs, `cairosvg`+`pypdf` multi-page PDF, and optional falling-notes MP4 video.
- ToS-compliant Spotify PKCE metadata client + PipeWire live loopback recorder.
- Offline unit/integration test suite + GitHub Actions CI.

### Phase 2 (Next Iterations on RTX 5090 32 GB)
- Benchmark and fine-tune `beat-this`, `BS-RoFormer`, `htdemucs_6s`, `Pop2Piano` (all 21 composer styles), `transkun` v2, and `homr[cuda]` on PyTorch CUDA 13.
- Add **Salamander Grand Piano** SF2/SF3 download helper (`piano-cover download-soundfont`).
- Add **`Aria-AMT`** and **`YourMT3+`** multi-instrument transcription adapters.
- Add **SMT++** (`PRAIG/smt-fp-grandstaff`) grand-staff OMR adapter alongside `homr`.
- Add neural symbolic arranger backend (**`PianoBART`** / **`Anticipatory Music Transformer`**) and ML orchestral reduction (RF + MDP / voice-leading optimizer).
- Add optional web UI (FastAPI + Verovio live score viewer + audio player).
