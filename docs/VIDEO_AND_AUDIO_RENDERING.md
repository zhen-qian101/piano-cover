# Piano Audio & Music Video Rendering: Tooling & Model Evaluation

This report evaluates the strongest tools, engines, and models (as of **December 2026**) for turning `piano-cover` outputs (2-track MIDI with CC64 sustain pedal, `PianoArrangement` note timelines, and Verovio Grand Staff SVGs) into publication-grade **piano audio** and **minimalism-styled music videos** — both on the target workstation (**Ubuntu 24.04 x86_64, NVIDIA GeForce RTX 5090 32 GB VRAM, Python 3.12**) and for **CI / offline / Cloudflare web delivery (`< 25 MiB` static assets)**.

Last verified: **December 2026**. See also [RESEARCH.md](./RESEARCH.md) (transcription, OMR, arrangement, Spotify) and [GOOGLE_FLOW_FEASIBILITY.md](./GOOGLE_FLOW_FEASIBILITY.md) (Google Flow / Veo / Lyria deep dive).

---

## Executive Recommendations

| Goal | Primary Recommendation | Why | Fallback / Upgrade |
| :--- | :--- | :--- | :--- |
| **Piano audio (local high-fidelity, open source)** | **`sfizz-render` (or `pysfizz`) + Salamander Grand Piano SFZ** | Native SFZ v2 opcode support (`trigger=release` damper/hammer noises, 16 velocity layers, Yamaha C5 samples); permissive BSD-2-Clause engine + CC-BY-3.0 samples | **`Pianoteq 9 --headless`** (commercial gold standard, tiny footprint, unmatched dynamics & sympathetic resonance) |
| **Piano audio (zero-setup core / CI)** | **`symusic` C++ `prestosynth` + `MuseScoreGeneral` SF3** (already implemented in [`src/piano_cover/render/audio.py`](../src/piano_cover/render/audio.py)) | MIT-licensed pure wheel, zero system `libfluidsynth` binary required, very fast C++ synthesis; supports custom `.sf2`/`.sf3` | Pure-NumPy damped harmonic **`additive`** fallback (100% offline, zero downloads, used in `pytest`) |
| **Mastering & spatial finish** | **`scipy.signal.fftconvolve` (IR reverb) + `pyloudnorm` (`-14 LUFS`, `-1.0 dBTP`)** | MIT/BSD compatible with `piano-cover`'s MIT license; crisp, deterministic room acoustics + streaming loudness compliance | **`spotify/pedalboard`** *only* as an optional external CLI/plugin (**GPLv3** — do not bundle in core MIT deps) |
| **Minimalist piano video (primary)** | **HyperFrames (HTML/CSS/GSAP) + FFmpeg** *or* **upgraded Pillow/Cairo + FFmpeg** | Frame-accurate MIDI sync, editorial typography, crisp hairlines, warm paper palette, Apache 2.0 / pure Python, renders in seconds to minutes, compresses to **3–12 MiB** for 3–5 min songs | **Three.js / WebGL headless shaders** (Playwright deterministic frame-stepping) for tactile light/shadow minimalism |
| **Atmospheric B-roll (optional accent)** | **Silent 6–15 s loops from LTX-2.3 (local RTX 5090 FP8) or Veo 3.1 Lite API** | Composited *behind* a translucent paper mask and deterministic piano layer — never showing mismatched hands on keys | Pure procedural SVG/Canvas grain & light (zero AI artifacts, zero API cost) |

---

## 1. Piano Audio Rendering

Rendering MIDI to realistic acoustic piano audio requires faithful handling of **velocity-layered timbre**, **sustain pedal (CC64) sympathetic resonance**, **key-release / damper noises**, and **stereo hammer-to-bass imaging** — followed by tasteful room acoustics and loudness normalization.

### 1.1 SoundFont / SFZ Sample Engines

| Engine / Instrument | Format & Size | Acoustic Quality | Licensing | Python 3.12 / Linux Headless | Notes for `piano-cover` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`symusic` (`prestosynth`) + `BuiltInSF3.MuseScoreGeneral`** *(current default)* | SF3 built-in (auto-downloaded) | Good (clean GM piano, slightly drier / fewer velocity layers than Salamander) | Engine: **MIT** | Native Python wheel (`>=0.5`, **pin `0.5.9`** — `0.6.0` hits an Eigen return-type crash in `synth.render`); fast C++ backend; zero system deps | Ideal zero-friction default and CI/web baseline. Also accepts custom `.sf2`/`.sf3` paths. |
| **`symusic` / `FluidSynth` + Salamander Grand Piano (SF2/SF3)** | `.sf2` ~650 MB–1.2 GB (or light `.sf2` ~10–25 MB) | Very good on full SF2; compromised on heavily pruned light variants | FluidSynth: **LGPL-2.1**; Salamander: **CC-BY-3.0** (attribution to Alexander Holm) | `symusic` wheel works directly; `fluidsynth -ni` CLI supported if installed | SF2 conversion loses some SFZ opcodes (especially `trigger=release` hammer/damper mechanical noise and subtle envelope behavior). |
| **`sfizz` (`sfizz-render` / `pysfizz`) + Salamander Grand Piano (SFZ)** | Original 24-bit/48 kHz WAV SFZ: ~1.2–1.6 GB; FLAC/optimized ("Slender" / "Accurate"): ~300–394 MB | **Best open-source sampled piano** — 16 velocity layers, real Yamaha C5 samples, release triggers & damper noise | `sfizz` / `pysfizz`: **BSD-2-Clause**; Salamander: **CC-BY-3.0** | `sfizz-render --wav out.wav --sfz ... --midi ...` CLI or `pysfizz` Python bindings | Recommended workstation upgrade over SF2/FluidSynth because `sfizz` natively implements SFZ v1/v2 opcodes. |
| **Pure-NumPy `additive` piano** *(current offline fallback)* | 0 MB | Synthetic (damped harmonics + CC64 release lengthening + stereo key pan) | **MIT** (in-repo) | Always available (NumPy + `soundfile`) | Strictly for offline CI tests and environments without SoundFonts or downloads. |

> **SFZ vs. SF2 takeaway:** Converting Salamander Grand Piano from SFZ to SF2 (e.g., via Polyphone) strips or breaks `trigger=release` opcodes that supply realistic key-off and damper sounds. Prefer **`sfizz` + SFZ** on the local workstation, and keep **`symusic` + `.sf3`** for zero-binary portability and fast batch rendering.

### 1.2 Physical Modeling

| Engine | Approach | Pricing & License | Linux Headless CLI | Acoustic Strengths & Limits |
| :--- | :--- | :--- | :--- | :--- |
| **Modartt Pianoteq 9** | Real-time mathematical physical modeling (strings, soundboard, duplex scale, hammers, mics, sympathetic resonance) | Commercial, proprietary: **Stage €139**, **Standard €269**, **Pro €399** (upgrades from v8 discounted, e.g., ~€29) | **First-class native Linux binary** (x86_64 & ARM) with `--headless --midi --wav --rate --bit-depth --preset --normalize --normalize-db` | **Best overall acoustic realism per byte** (~tens of MB install vs multi-GB samples); continuous velocity/half-pedal response; Standard adds up to 8 virtual mics; Pro adds 192 kHz internal sample rate and per-note tuning. Cannot be redistributed in CI/repo due to proprietary license. |

Example headless render command on Ubuntu 24.04:

```bash
pianoteq --headless \
  --preset "Steinway D Classical" \
  --rate 48000 --bit-depth 24 \
  --midi arrangement.mid \
  --wav raw_piano.wav
```

### 1.3 Neural Piano Audio Synthesis & Generative Audio Models

| Model / Project | Direction & Architecture | Note-for-Note MIDI Accuracy? | Hardware / Maturity | Verdict for `piano-cover` |
| :--- | :--- | :--- | :--- | :--- |
| **`DDSP-Piano` / `MIDI-DDSP`** | **MIDI → Audio**; Differentiable DSP (additive oscillators + filtered noise + reverb) steered by lightweight neural nets | **Yes** (conditioned on MIDI note/velocity/pedal events) | Runs easily on CPU or single GPU; research repos | Promising Phase 2 experiment for tiny, expressive, interpretable neural piano rendering; currently trails Salamander SFZ / Pianoteq 9 in studio polish and drop-in packaging. |
| **`PerformanceNet`** | **Score/MIDI → Audio**; multi-band convolutional residual network predicting spectrograms/waveforms | **Yes** (score-aligned) | Older research baseline | Superseded in acoustic fidelity by modern sample/physical engines and DDSP hybrids; not recommended for production renders. |
| **`MusicGen` (Meta AudioCraft)** | **Text / Melody audio → Audio**; autoregressive Transformer over EnCodec audio tokens | **No** (melody conditioning guides contour, *not* exact polyphonic notes) | RTX 5090 handles effortlessly | Unsuitable for faithful MIDI-to-audio piano cover rendering; useful only for free-form stylistic inspiration. |
| **Google `Lyria 2` / `Lyria 3` / `Lyria 3.5`** | **Text / lyrics / reference → Full stereo audio** (48 kHz; Lyria 3/3.5 adds multi-minute song structure) | **No** (probabilistic music generation, SynthID-watermarked) | Cloud API / Vertex AI / Flow Music | Unsuitable for deterministic MIDI rendering; see [GOOGLE_FLOW_FEASIBILITY.md](./GOOGLE_FLOW_FEASIBILITY.md). |
| **`NeuralNote` / `Basic Pitch`** *(clarification)* | **Audio → MIDI** (inverse direction!) | N/A — transcription, not synthesis | `basic-pitch 0.4.0` is **excluded** from `piano-cover` core due to `tensorflow<2.15.1` pinning | Do not confuse `Sound2MIDI` / transcription tools with `Midi2Audio` renderers. |

> **Core insight:** For solo piano synthesis from an accurate MIDI file, **sample libraries (`sfizz` + Salamander SFZ) and physical modeling (`Pianoteq 9`) still beat end-to-end generative neural audio models in 2026** on harmonic cleanliness, dynamic consistency, tuning accuracy, latency, and absence of codec/diffusion shimmer.

### 1.4 Mastering, Reverb & Loudness Post-Processing

Raw close-miked SoundFont renders often sound dry and slightly sterile compared to studio piano recordings. A minimal, tasteful mastering chain lifts perceived realism dramatically:

1. **Gentle EQ / warmth:** Subtle high-shelf attenuation (e.g., `-1.0` to `-1.5 dB` above 6–8 kHz) on overly bright SF2 samples; gentle low-cut around `25–30 Hz` to remove pedal/sub rumble.
2. **Convolution reverb (small recital hall / wooden room IR):** Wet mix `12%–22%` for intimate minimalist covers — keeps inner voices clear without smearing fast arpeggios.
3. **True-peak limiting & loudness normalization:** Target **`-14.0 LUFS` integrated** (Spotify/YouTube streaming norm) and **`-1.0 dBTP` true peak** (or `-16 LUFS` for classical/dynamic minimal tracks to preserve soft *pp* passages).

| Tool | Capabilities | License | Python 3.12 | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **`scipy.signal.fftconvolve` + `pyloudnorm`** | Fast FFT stereo IR convolution + ITU-R BS.1770-4 / EBU R128 loudness metering & normalization | `scipy`: **BSD-3**; `pyloudnorm`: **MIT** | Prebuilt wheels, zero native build friction | **Recommended default** — matches `piano-cover`'s **MIT** license and uses `scipy` (already a core dep). |
| **`ffmpeg` `loudnorm` filter** | Two-pass EBU R128 normalization + `alimiter` + MP3/AAC encoding | Bundled via `imageio-ffmpeg` (check build flags) | Already used in `encode_audio()` | Great zero-dep CLI alternative inside the existing encode pass. |
| **`spotify/pedalboard`** | JUCE-backed C++ DSP: `Convolution`, `Reverb`, `Limiter`, `Compressor`, VST3/AU plugin hosting | **GPLv3** (via JUCE!) | Prebuilt wheels on PyPI for Python 3.12 | **Keep strictly out of core dependencies.** Linking/distributing GPLv3 code inside an MIT package creates licensing friction; acceptable only as a user-installed optional plugin or standalone workstation script. |

### 1.5 Concrete Audio Pipeline: Local Workstation vs. CI / Web Delivery

- **Local RTX 5090 Workstation (Ubuntu 24.04, Conda Python 3.12):**
  1. Generate `arrangement.mid` via `piano-cover` (2-track RH/LH, CC64 sustain pedal, MIDI `[21, 108]`).
  2. Render 48 kHz / 24-bit WAV via **`sfizz-render` + Salamander Grand Piano SFZ** (CC-BY-3.0, FLAC-compressed ~300–394 MB or full 1.2–1.6 GB), *or* **`Pianoteq 9 --headless`** if licensed.
  3. Apply small-room IR convolution (`scipy.signal.fftconvolve`, ~15–20% wet) + **`pyloudnorm`** normalization to `-14 LUFS` (peak-capped at `-1.0 dBTP`).
  4. Encode web delivery assets via `ffmpeg`: **MP3 192 kbps CBR** (universal download, ~4.1 MiB for 3 min) and **AAC 128–160 kbps** inside MP4 (for video muxing, ~2.8–3.4 MiB for 3 min).
- **CI / Offline Tests / Zero-Setup Users:**
  - Keep `symusic` (`BuiltInSF3.MuseScoreGeneral`) as `backend="auto"` primary (with `additive` fallback when offline), zero mandatory external binaries, and zero large soundfonts committed to Git.

---

## 2. Piano Music Video Rendering

Piano cover videos fall into two fundamentally different paradigms: **deterministic programmatic engines** (driven directly by MIDI timestamps and note geometry) and **generative AI video models** (probabilistic pixel/audio diffusion).

### 2.1 Deterministic Programmatic Video Engines

| Engine | Stack & License | Sync Accuracy | Minimalist Visual Ceiling | Render Speed (3 min, 1080p30) | Complexity & Fit for `piano-cover` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HyperFrames** *(HeyGen)* | HTML + CSS + GSAP / Lottie → headless Chrome → FFmpeg (**Apache 2.0**) | **Frame-accurate** (seekable `data-start` / `data-duration` timelines, paused deterministic clock) | **Very high** — native web typography (serif/mono), subtle CSS grain, SVG score highlights, hairline piano rolls, paper palettes | ~1–4 min (depends on Chrome frame complexity & blur filters) | **Top pick for editorial minimalism.** No React bundler step, permissive Apache 2.0 license, first-class agent workflow. |
| **Remotion** | React + TypeScript → headless Chrome → FFmpeg (**Free for ≤ 3 people** incl. founders/employees/contractors; paid Company License for 4+) | **Frame-accurate** (`useCurrentFrame()`) | **Very high** — identical browser rendering capabilities plus mature component ecosystem | ~1–4 min (supports AWS Lambda fan-out) | Great for React-first teams, but adds Node/bundler overhead and source-available license threshold that HyperFrames avoids. |
| **Pillow / Cairo + FFmpeg** *(current repo baseline)* | Pure Python (`src/piano_cover/render/video.py`) piping `rgb24` frames into `ffmpeg` stdin (**MIT**) | **Frame-accurate** (`t_now = frame_idx / fps`) | **High (clean geometric)** — razor-sharp hairlines, minimalist key highlights, progress bar, title/BPM/key metadata, subtle background gradients; harder for rich CSS typography or soft blur | **Very fast** (~15–45 s on i9-10900X for 720p30) | **Simplest & fastest zero-browser path.** Upgrading the current dark-neon Synthesia colors in `video.py` to a warm paper/ink minimalist aesthetic takes <100 lines and needs no Node/Chrome. |
| **Three.js / WebGL Shaders** | Three.js/GLSL → headless Playwright/Puppeteer (`window.setFrameTime(f)`) → FFmpeg (**MIT**) | **Frame-accurate** (deterministic `uTime` uniform, never `requestAnimationFrame`) | **Highest (tactile/atmospheric)** — soft caustic light ripples per note, paper shaders, frosted glass shadows, gentle depth-of-field | ~2–8 min (GPU ANGLE on RTX 5090 is fast; SwiftShader CPU fallback is slow) | Set `renderer.setPixelRatio(1)` and avoid real-time screen capture (`puppeteer-stream` drops frames). Best for flagship visualizers once core pipeline is stable. |
| **Manim** | Python + Cairo/OpenGL (**MIT**) | **Frame-accurate** | High for mathematical/harmonic geometry (pitch-class circles, chord lattices, voice-leading arcs) | ~1–5 min | Niche: best used to render short analytical/harmony inserts rather than full cover visualizers. |

### 2.2 Generative AI Video Models (Late 2026)

| Model | Provider / License | Max Single Clip & Resolution | Local RTX 5090 (32 GB) Fit? | Native Audio? | Can It Sync to Exact MIDI Key Strikes? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Veo 3.1** (Lite / Fast / Standard) | Google DeepMind (proprietary; API + consumer Flow — note Fast & Quality retired from consumer Flow on Dec 5, 2026; Lite remains) | 4 / 6 / 8 s base; **148 s max** chained extend at 720p (API); 1080p/4K base | Cloud only | **Yes** (ambient, SFX, music) | **No** — cannot condition on external MIDI or guarantee accurate hand/key motion. |
| **Wan 2.2** (`A14B` MoE, `TI2V-5B`, `S2V-14B`) | Alibaba Tongyi Lab (**Apache 2.0** open weights) | Short clips (~5–10 s), native 480p / 720p | **Yes (FP8 / offload):** 14B FP8 fits ~22–26 GB VRAM; full BF16 needs 65–80 GB; 5B runs easily | **No** (visual only; separate audio model needed) | **No** — excels as silent minimalist B-roll textures generated locally at $0 marginal cost. |
| **LTX-2.3** (22B DiT + Gemma 3 12B) | Lightricks (LTX-2 Community License) | ~10–20 s clips, up to **4K @ 50 fps** (with upscaler) | **Yes (FP8 / Distilled):** ~18–20 GB VRAM; full BF16 needs 32 GB+ | **Yes** (single-pass audio+video) | **No** — strongest local open-weights video model for ambient loops (audio track should be stripped/muted for piano covers). |
| **Kling 3.0 / 4.0** | Kuaishou (proprietary SaaS / third-party API) | Kling 4.0 up to **30 s** per clip; 720p–1080p (+ Dolby Vision options) | Cloud only | **Yes** (SFX, ambience, lip-sync) | **No** — longer uninterrupted camera pans than Veo, still probabilistic. |
| **Runway Gen-4 / Gen-4.5** | Runway (proprietary SaaS / API) | 5 s / 10 s clips; 1080p / ProRes & 4K upscale on higher tiers | Cloud only | Limited (visual-first; external audio/integrations typical) | **No** — best-in-class physical sim and shot continuity for post-production B-roll. |
| **Sora 2 / Sora 2 Pro** | OpenAI (proprietary API / enterprise; consumer app wind-down & API churn in 2026) | Base 720p 10–12 s; Pro 1080p up to **25 s** | Cloud only | **Yes** (synchronized dialogue/music/SFX) | **No** — avoid building hard dependencies given 2026 consumer/API path changes. |

> **Why generative models fail for primary piano cover visuals:** Showing AI-generated fingers hitting a piano keyboard while playing a real cover track immediately triggers the uncanny valley — wrong chord shapes, extra/melting keys, and off-beat strikes break the musical illusion. **Generative AI belongs solely in abstract atmospheric backgrounds** (light through blinds, linen shadows, gentle rain, concrete geometry), *never* as the primary note-rendering layer.

### 2.3 Minimalism Aesthetic & Cloudflare Static Assets (`< 25 MiB`) Budget

Minimalism (Dieter Rams / Japanese editorial paper gallery) is uniquely advantageous for **both taste and compression**:

- **Palette:** Warm off-white paper ground (`#F8F7F4`), crisp ink (`#161616`), muted warm gray (`#6B6A66`), hairline dividers (`#E5E3DD`), and restrained single-accent hand differentiation (e.g., muted slate/charcoal for RH, warm stone/taupe for LH) — replacing high-saturation neon Synthesia bars.
- **Layout:** Clean 16:9 canvas with generous negative space, editorial serif title + tabular monospace BPM/key/timecode header, hairline rising/falling note bars, crisp 88-key tactile strip, optional synced Verovio measure strip, and quiet footer progress rule.
- **Why this crushes file-size limits:** H.264 inter-frame compression (`libx264`) encodes flat paper backgrounds and thin moving bars at dramatically lower bitrates than noisy, panning generative video.

#### Cloudflare Workers Static Assets Constraints (Verified 2026)

1. **Per-file limit: 25 MiB hard ceiling** on Cloudflare Workers Static Assets (and Pages). Assets exceeding 25 MiB must move to **Cloudflare R2** (zero egress) or **Cloudflare Stream**.
2. **Range requests (`206 Partial Content`) caveat:** When serving `<video>` / `<audio>` files directly from Workers Static Assets without custom interception, Cloudflare's default static asset layer can return **`200 OK` (full body)** without `Content-Range` / `Accept-Ranges` headers on byte-range requests — which breaks seeking on Safari and some mobile players. If reliable seeking is required for `< 25 MiB` media in Workers Static Assets, enable **`run_worker_first`** for `/media/*` routes and slice bytes from `env.ASSETS.fetch(request)` returning **`206 Partial Content`** with `Content-Range` and `Accept-Ranges: bytes` (or serve from **R2**, which supports Range natively).

#### Target Bitrate & File-Size Budget (H.264 + AAC MP4)

| Track Length | 720p30 Minimalist Vector (300 kbps avg V + 128 kbps A) | 1080p30 Minimalist Vector (500 kbps avg V + 160 kbps A) | 1080p30 Full-Motion Generative Video (2.5 Mbps V + 160 kbps A) |
| :--- | :--- | :--- | :--- |
| **1 min** | ~3.1 MiB | ~4.7 MiB | ~19.0 MiB |
| **3 min** | **~9.2 MiB** ✅ | **~14.2 MiB** ✅ | ~57.1 MiB ❌ *(exceeds 25 MiB)* |
| **5 min** | **~15.3 MiB** ✅ | **~23.6 MiB** *(borderline)* | ~95.1 MiB ❌ *(exceeds 25 MiB)* |

Recommended web-optimized FFmpeg encode flags (note `-movflags +faststart` so metadata loads before full download):

```bash
ffmpeg -y -i raw_video.mkv -i mastered_piano.wav \
  -c:v libx264 -preset slow -crf 25 -tune animation \
  -maxrate 650k -bufsize 1300k \
  -pix_fmt yuv420p -g 60 \
  -c:a aac -b:a 128k -ar 48000 \
  -movflags +faststart -shortest \
  output_minimal.mp4
```

*(`-tune animation` preserves sharp hairlines and clean text; `-maxrate` prevents bitrate spikes; `-g 60` ensures crisp 2-second keyframe seeking at 30 fps.)*

### 2.4 Recommended Video Pipeline Decision Matrix

1. **Best immediate / CI / zero-browser pipeline:** **Upgraded `src/piano_cover/render/video.py` (Pillow/Cairo + `imageio-ffmpeg`)** — warm paper background, delicate rounded hairline notes, subtle ink velocity shading, serif/mono typography, rendered in ~20–40 s per track and typically **4–10 MiB** per 3-minute piece.
2. **Best flagship / editorial showcase pipeline:** **HyperFrames (Apache 2.0 HTML/CSS/GSAP + FFmpeg)** — combines live **Verovio SVG** score excerpts, editorial webfonts, smooth GSAP easing on note impacts/pedal swells, and subtle paper grain texture. Deterministically seek-safe, zero React boilerplate.
3. **Best atmospheric luxury upgrade (optional):** **LTX-2.3 FP8** (local RTX 5090, $0/clip) or **Veo 3.1 Lite silent loop** (API) generating a single slow 8–15 s minimalist background loop (e.g., dappled morning sunlight drifting across plaster wall), crossfaded seamlessly beneath a 70–85% opaque paper overlay inside HyperFrames/FFmpeg, then encoded with CRF 26–28 to remain safely `< 20 MiB`.

---

## 3. Summary Comparison: Workstation vs. CI / Web

| Concern | Local Workstation (RTX 5090 32 GB, Ubuntu 24.04) | CI / Headless / Cloudflare Static Showcase |
| :--- | :--- | :--- |
| **Piano Synth** | `sfizz-render` + Salamander Grand Piano SFZ (or `Pianoteq 9 --headless`) | `symusic` C++ `prestosynth` + `MuseScoreGeneral` SF3 (`additive` in unit tests) |
| **Post / Master** | `scipy.signal.fftconvolve` IR reverb + `pyloudnorm` (`-14 LUFS`, `-1.0 dBTP`) | Optional `ffmpeg` `loudnorm`; skip heavy IR files in repo |
| **Video Engine** | HyperFrames (editorial flagship) or Three.js shader pass; optional LTX-2.3 / Wan 2.2 FP8 silent B-roll | Lightweight Pillow/Cairo + FFmpeg (`-tune animation -movflags +faststart`) |
| **Delivery Format** | 24-bit 48 kHz WAV master + 1080p30 archival MP4 | 192 kbps MP3 + 720p/1080p30 MP4 **< 25 MiB** (use R2/Stream if > 25 MiB; handle `206` Range) |
| **License Hygiene** | MIT core + BSD-2 (`sfizz`) + CC-BY-3.0 (Salamander); keep `pedalboard` (GPLv3) external | Strict MIT/BSD/Apache 2.0/CC-BY-3.0 only |

---

## 4. Sources & References

- **`symusic` & `prestosynth`** — PyPI / GitHub (`Yikai-Liao/symusic`, MIT License)
- **`sfizz` & `pysfizz`** — SFZ Tools / `sfizz.tools` & GitHub (BSD-2-Clause License); **Salamander Grand Piano** by Alexander Holm (CC-BY-3.0)
- **FluidSynth** — `fluidsynth.org` (LGPL-2.1)
- **Modartt Pianoteq 9** — `modartt.com` (headless CLI flags documentation & Stage/Standard/Pro tier pricing)
- **DDSP-Piano / MIDI-DDSP** — Google Magenta / GitHub (`magenta/midi-ddsp`) and HAL academic literature
- **Meta AudioCraft / MusicGen** — `ai.meta.com` / GitHub (`facebookresearch/audiocraft`)
- **Spotify Pedalboard** — `github.com/spotify/pedalboard` (JUCE-backed, GPLv3 License)
- **`pyloudnorm`** — `github.com/csteinmetz1/pyloudnorm` (ITU-R BS.1770-4, MIT License)
- **HyperFrames** — HeyGen open-source HTML-to-video framework (Apache 2.0)
- **Remotion** — `remotion.dev/license` (Free for ≤ 3 headcount; Company License for 4+)
- **Wan 2.2** — Alibaba Tongyi Lab (Apache 2.0 open weights; `A14B`, `TI2V-5B`, `S2V-14B`)
- **LTX-2.3** — Lightricks (22B DiT, Gemma 3 12B encoder, LTX-2 Community License)
- **Veo 3.1 / Runway Gen-4.5 / Kling 3.0–4.0 / Sora 2** — vendor docs & late-2026 release coverage
- **Cloudflare Workers Static Assets** — `developers.cloudflare.com/workers/static-assets/` (25 MiB per-asset limit; `run_worker_first` Range `206` handling; R2 / Stream alternatives)
