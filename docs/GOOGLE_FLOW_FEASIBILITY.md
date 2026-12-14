# Google Flow Feasibility Report: Piano Cover Audio & Music Videos

This report evaluates whether **Google Flow** (Google Labs' AI creative workspace powered by Veo, Gemini Omni, and companion Google Labs tools) can produce **both the piano cover music and the music video** for `piano-cover`, covering current late-2026 capabilities, the **December 5, 2026 model restructuring**, clip/extension limits, pricing & credit economics, API vs. web-app access, copyright/SynthID constraints, and a concrete recommended hybrid workflow.

Last verified: **December 2026**. See also [VIDEO_AND_AUDIO_RENDERING.md](./VIDEO_AND_AUDIO_RENDERING.md) for the full engine comparison.

---

## Executive Verdict

| Question | Verdict | Summary |
| :--- | :--- | :--- |
| **Can Google Flow generate an accurate note-for-note piano cover of a specific song or sheet music?** | **NO** | Neither **Google Flow** (Veo / Gemini Omni native audio) nor **Google Flow Music** (Lyria 3.5) performs deterministic MIDI/MusicXML rendering or faithful melody-to-piano arrangement. Outputs hallucinate harmony/voicing/timing, cannot enforce playability invariants (`[21, 108]`, `max_span=12`), and hit copyright filters on protected songs. |
| **Can Google Flow ingest an externally generated piano cover WAV/MP3 and generate beat-synchronized video around it?** | **NO for frame-accurate sync** *(Partial for loose mood/music video)* | **Vertex AI / Gemini API Veo 3.1** accepts text, up to 3 reference images, and prior Veo clips — *not* an external audio track for conditioning. **Google Flow Music** accepts custom audio uploads (MP3/WAV) to drive edits and pair loosely with Veo scenes, but cannot guarantee frame-accurate piano-key/finger hits or locked beat cuts without external NLE/FFmpeg editing. |
| **Does Google Flow have an official public API?** | **NO** | Google Labs Flow (`labs.google/fx/tools/flow`) is **web-app-only**. Programmatic pipelines must call the underlying models (**Veo 3.1** via `google-genai` SDK on **Gemini API / Vertex AI**), billed per second rather than Flow subscription credits. |
| **Best role for Google Flow / Veo in `piano-cover`?** | **Optional atmospheric B-roll only** | Use `piano-cover` + SoundFont/SFZ/Pianoteq for **100% accurate piano audio**, optionally generate 2–4 short **silent** minimalist B-roll loops via Flow/Veo API (no hands on keys!), and composite/mux deterministically with **HyperFrames / Pillow + FFmpeg**. |

---

## 1. Ecosystem Clarification: Google Flow vs. Google Flow Music

Google Labs operates **two distinct but related creative studios** under `labs.google` — conflating them is a common source of confusion:

1. **Google Flow (Video & Visual Studio — `labs.google/fx/tools/flow`):**
   - Built for filmmakers and visual storytellers.
   - Combines **Veo 3.1 Lite** (shorter clips), **Gemini Omni 1.2 Flash** (longer multi-turn video editing & references), and **Nano Banana** (image generation).
   - Core workflows: **Text-to-Video**, **Frames-to-Video** (start/end frame pinning), **Ingredients-to-Video** (reference-image style/character consistency), **Scene Builder** (timeline sequencing of clips), **Character Arc**, and conversational **Spaces** mini-tools.
   - Generates **native audio** (dialogue, ambient noise, SFX, simple music cues) inside the video pass from text prompts.
2. **Google Flow Music (Audio & Song Studio):**
   - Powered by **Lyria 3.5** (Google DeepMind's music model) plus a **Gemini chat producer** interface.
   - Supports full-length song creation (lyrics/style → multi-minute tracks with verse/chorus/bridge structure), conversational edits (*Cover*, *Replace*, *Extend*), custom audio/image/text reference uploads, **Spaces** (custom audio plugin prototyping exportable as VST3/AU), and an integrated bridge to direct Veo music videos alongside a finished track.

---

## 2. Late-2026 Model Restructuring (Important December 2026 Update)

On **December 5, 2026**, Google significantly restructured the models available inside the consumer **Google Flow** web app (following the retirement of the standalone legacy *Veo Extend* tool ~one month earlier):

- **Retired from consumer Google Flow:**
  - `Veo 3.1 Quality`
  - `Veo 3.1 Fast`
  - `Gemini Omni Flash 1.1`
- **Currently available in consumer Google Flow:**
  - **`Veo 3.1 Lite`:** Cost-effective workhorse for **4 s, 6 s, or 8 s** clips at **720p** (start-frame animation, rapid B-roll).
  - **`Gemini Omni 1.2 Flash`** *(launched Nov 2026)*: Primary flagship model in Flow — supports up to **15-second** clips with native sound, conversational multi-turn video editing, up to **6 reference images** for subject/style continuity, plus extension and upscaling.
- **Outside consumer Flow (Developer / Cloud):**
  - Full **Veo 3.1** tiers (`Lite`, `Fast`, `Standard / Quality`) remain documented across **Vertex AI / Gemini API** (subject to evolving preview deprecation schedules toward unified Gemini Omni endpoints) and select partner studios (e.g., Leonardo.Ai).

---

## 3. Clip Duration & Extension Limits

| Surface / Model | Base Clip Duration | Extension Mechanism | Max Continuous Duration | Resolution Constraints | Reference Inputs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Flow Web App — `Veo 3.1 Lite`** | 4 s, 6 s, or 8 s | Scene Builder sequencing (stitch discrete clips) | Multi-shot timeline; no single-pass 3-min song | 720p base (upscaling on higher plans) | Start frame / Ingredients |
| **Flow Web App — `Gemini Omni 1.2 Flash`** | Up to **15 s** | Multi-turn edit & extend within Flow | Chained multi-shot sequences | Up to 1080p / upscaling tiers | Up to **6 reference images** |
| **Gemini API / Vertex AI — `veo-3.1`** | 4 s, 6 s, or 8 s *(8 s required for 1080p/4K, refs, or extend)* | Iterative extension: **+7 s per hop**, up to **20 hops**, input clip must be Veo 3.1-generated within **~2-day retention** (max 141 s input) | **`8 s + 20 × 7 s = 148 s`** (~2 min 28 s) | Base: `720p`, `1080p`, or `4k` (`16:9` / `9:16`); **extended outputs drop to `720p`** | Up to **3 reference images** (`reference_images`, raw payload) |

> **Practical implication for 3–5 minute piano covers:** Even chaining the maximum 20 API extensions on Veo 3.1 stops at **148 seconds** — shorter than a typical 3–4 minute pop or classical piano piece — and degrades extended output resolution to **720p**. Scene-by-scene generation + external editing/looping is mandatory.

---

## 4. Pricing, Credit System & API Economics

### 4.1 Consumer Google Flow Plans (Google One / Google AI, US late 2026)

Every Google account receives **50 free daily Flow credits** (non-rollover). Paid Google AI subscriptions add monthly Flow credit pools (also non-rollover) plus standalone top-up eligibility on Pro and Ultra:

| Plan | Monthly Price (US) | Daily Free Credits | Extra Monthly Flow Credits | Approximate Storage & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Free** | $0 | 50 / day | 0 | Subject to peak-hour throttling; ~5 `Veo 3.1 Lite` clips/day |
| **Google AI Plus** | $4.99 / mo | 50 / day | 200 / mo | 400 GB storage |
| **Google AI Pro** | $19.99 / mo ($199.99/yr) | 50 / day | 1,000 / mo | 5 TB storage; credit top-ups available |
| **Google AI Ultra (5x)** | $99.99 / mo | 50 / day | 10,000 / mo | 20 TB storage; discounted per-clip cost & 4K upscaling |
| **Google AI Ultra (20x)** | $199.99 / mo *(down from initial $249.99/mo)* | 50 / day | 25,000 / mo | Up to 30 TB storage; includes 0-credit lower-priority mode for `Veo 3.1 Lite` |

*Per-clip Flow credit burn (baseline):*
- **`Veo 3.1 Lite` (720p, 4–8 s):** **10 credits** per generation on standard plans (**5 credits** on Ultra; 0 credits in Ultra 20x lower-priority queue).
- **`Gemini Omni 1.2 Flash`:** First 1–10 s cost **1 credit/s** (360p draft) or **3 credits/s** (720p); extra seconds 11–15 (Plus/Pro/Ultra) cost **2 credits/s** (360p) or **6 credits/s** (720p); extensions (3–10 s) cost **1 credit/s** (360p) or **3 credits/s** (720p).
- Failed generations tripping safety/audio quality filters (*"Audio Generation Failed"*) typically refund credits automatically.

### 4.2 Programmatic Developer Pricing: Gemini API / Vertex AI (Per Second)

API billing is **completely separate** from consumer Flow subscription credits and charges **per output second**:

| Model Tier | 720p (Video Only / With Audio) | 1080p (Video Only / With Audio) | 4K (Video Only / With Audio) |
| :--- | :--- | :--- | :--- |
| **Veo 3.1 Lite** | ~$0.03/s / **$0.05/s** | ~$0.05/s / **$0.08/s** | N/A |
| **Veo 3.1 Fast** | ~$0.08/s / **$0.10/s** | ~$0.10/s / **$0.12/s** | ~$0.25/s / **$0.30/s** |
| **Veo 3.1 Standard / Quality** | ~$0.20/s / **$0.40/s** | ~$0.20/s / **$0.40/s** | ~$0.40/s / **$0.60/s** |

*(Prices verified against late-2026 published Vertex AI / Gemini API rate tables; verify current regional SKUs in Google Cloud Billing before running batch jobs.)*

---

## 5. API vs. Web-App-Only Access

- **Google Labs Flow UI:** **No official public API.** There are no sanctioned Flow API keys, SDKs, or credit-spending endpoints. Unofficial GitHub wrappers that automate headless browser cookies against consumer Google AI accounts violate ToS, break whenever UI markup rotates, and risk account suspension — **do not integrate them into `piano-cover`**.
- **Official Programmatic Path (`google-genai` SDK):** Use `client.models.generate_videos()` via **Gemini API (Google AI Studio)** or **Google Cloud Vertex AI** (`veo-3.1-*` endpoints). Pay-per-second billing applies, and note that consumer **Flow** features like *Scene Builder* and *Spaces* do not exist identically in the API — orchestration, concatenation, and FFmpeg muxing happen in your own code.

---

## 6. Core Feasibility Deep Dive for Piano Covers

### 6.1 Generating Accurate Note-for-Note Piano Covers

**Verdict: Not feasible.**

1. **No symbolic note-to-audio engine:** Veo 3.1 generates audio jointly with video from text prompts (optimized for foley, ambience, speech, and loose mood cues). It cannot parse `.musicxml`, `.mid`, or chord symbols to render exact pitches, inversions, pedaling, or tempo maps.
2. **Melody & arrangement unfaithfulness:** Even inside **Google Flow Music (Lyria 3.5)**, prompt/reference conditioning creates *stylistic reinterpretations*, not faithful note-for-note transcriptions or playable 2-hand piano arrangements. There is no guarantee of preserving every melody note, harmonic turn, or dynamic phrasing — and **no MusicXML/MIDI/Grand Staff sheet export** for learning the cover.
3. **Zero playability guarantees:** `piano-cover` strictly enforces 88-key range (`MIDI 21–108`), hand-splitting hysteresis, and simultaneous cluster span limits (`max_span=12`). Generative audio models have no notion of human hand anatomy or playable fingerings.
4. **Copyright guardrails & ownership nuance:**
   - Prompts requesting recognizable copyrighted songs, lyrics, or protected artist styles frequently trigger **safety/copyright filter rejections** (*"Audio Generation Failed"* or blocked prompts).
   - **SynthID watermarking:** Both **Veo 3.1** (frames + audio) and **Lyria 3/3.5** embed imperceptible, compression-resilient **SynthID** watermarks tagging output as AI-generated.
   - *"Google does not claim ownership"* **≠ legal clearance for covers:** Uploading a copyrighted pop melody/audio file into Flow Music's *Cover*/*Replace* tools does **not** clear underlying composition rights; distributing or monetizing derivative covers still requires appropriate mechanical/sync licensing regardless of AI subscription tier.

### 6.2 Ingesting External Piano Cover Audio for Beat-Synchronized Video

**Verdict: Not feasible for frame-accurate sync; partially feasible only for loose atmospheric edits.**

- **Gemini API / Vertex AI (`veo-3.1`):** There is **no audio-file conditioning input** in `GenerateVideosConfig`. Audio cues are driven strictly through text prompts (or continuation of a prior Veo clip's own audio). You cannot pass `cover.wav` into the Veo API to drive camera cuts or keyboard strikes.
- **Google Flow (Video App):** Built around native synthesized audio per clip; manual timeline alignment in Scene Builder is coarse and unsuitable for 1/30 s musical transient sync.
- **Google Flow Music + Veo bridge:** Supports uploading custom MP3/WAV tracks as project references to guide song generation/editing and build an accompanying Veo music video. However, cuts and motion still align *semantically/loosely* (mood and broad pacing cues like *"slow minimalist camera push"*) rather than locking to exact MIDI onsets, downbeats, or piano key depressions.
- **Bottom line:** Even professional AI music-video creators export raw Veo clips and perform final beat-matching, cutting, and muxing externally in **DaVinci Resolve**, **CapCut**, or programmatic compositors (**FFmpeg / HyperFrames**).

---

## 7. Cost Comparison: 3-Minute Minimalist Piano Cover Video

| Approach | Piano Audio Accuracy | Visual Sync & Taste | Estimated Cost per 3-min Track | File Size (1080p/720p MP4) |
| :--- | :--- | :--- | :--- | :--- |
| **A. Pure local deterministic** (`piano-cover` + `sfizz`/Salamander + HyperFrames or Pillow/FFmpeg) | **100% note-accurate** + MIDI/PDF/SVG sheet music | **Frame-accurate** editorial minimalism | **$0.00** (local compute) | **~8–15 MiB** ✅ (`< 25 MiB` Cloudflare) |
| **B. Hybrid (Recommended w/ AI accent)** (`piano-cover` audio + 3× 8 s *silent* `Veo 3.1 Lite` 720p B-roll loops + FFmpeg/HyperFrames composite) | **100% note-accurate** | **Frame-accurate** foreground notes/type over serene slow-moving atmospheric loops | **~$0.72** API (24 s × $0.03/s video-only) or **30 Flow credits** (15 on Ultra) — **$0** with local `LTX-2.3` / `Wan 2.2` FP8 | **~12–20 MiB** ✅ *(if masked & CRF 26–28)* |
| **C. Naive full-song Veo 3.1 Standard API** (23× 8 s = 184 s w/ audio, stitched) | **0%** (unusable hallucinated melody; copyright blocks) | **No beat/key sync**, 720p cap on chained extensions, capped at **148 s** | **$73.60** per draft (184 s × $0.40/s, *before retries!*) | **~50–100+ MiB** ❌ *(exceeds 25 MiB)* |

*(Even cheaper in Approach B: turning off native audio via video-only pricing saves **40%–50%** on Veo 3.1 Lite/Standard API calls because you discard Veo's audio anyway!)*

---

## 8. Recommended Practical Hybrid Workflow

For users who want Google Flow / Veo's serene cinematography **without sacrificing musical accuracy or minimalism**:

```text
[Song / Sheet Music / Spotify Loopback]
              │
              ▼
   piano-cover pipeline (local)
   ├── playable 2-track MIDI (CC64 sustain)
   └── Grand Staff MusicXML / Verovio SVG / PDF
              │
              ▼
   Audio Master (local, accurate)
   ├── sfizz-render + Salamander Grand Piano SFZ (or Pianoteq 9 --headless)
   └── scipy IR convolution reverb (15–20% wet) + pyloudnorm (-14 LUFS, -1 dBTP)
              │
              │       ┌── Option 1: Consumer Google Flow web UI (Veo 3.1 Lite / Omni 1.2 Flash)
              │       ├── Option 2: Vertex AI / Gemini API (video-only, silent, no audio charge)
              │       └── Option 3: Local RTX 5090 (LTX-2.3 / Wan 2.2 FP8, $0/clip)
              │                     │
              │                     ▼
              │       2–4 silent 8–15 s minimalist B-roll clips
              │       (sunlit linen shadows, frosted glass rain, concrete & dust motes —
              │        NEVER close-ups of hands pressing piano keys)
              │                     │
              ▼                     ▼
   Deterministic Compositor (HyperFrames or Pillow/Cairo + FFmpeg)
   ├── Seamless loop & slow crossfade of silent B-roll behind 75–85% opaque paper mask
   ├── Frame-accurate minimalist piano roll / hairline key illumination from MIDI
   ├── Editorial serif title + tabular mono key/BPM/timecode + optional Verovio SVG strip
   └── Encode H.264 (-tune animation -crf 26 -movflags +faststart) + AAC 128 kbps
              │
              ▼
   Final Web-Ready MP4 (< 20 MiB, Cloudflare Static Assets compatible)
```

### Prompt Guidelines for Minimalist Silent B-Roll in Flow / Veo

- **Do:** *"Static locked-off camera, soft warm morning sunlight casting slowly drifting window-frame shadows across textured off-white plaster wall, minimalist Japanese architecture aesthetic, shallow depth of field, subtle film grain, calm slow motion, no text, no people."*
- **Do NOT:** Ask for *"hands playing the exact chords of [Song Title] on a grand piano"* — triggers both copyright guardrails and visibly wrong finger/key timing.
- **Always mute/replace** Veo's native audio track during final FFmpeg muxing (`-map 0:v:0 -map 1:a:0`) so zero synthetic ambient hiss or SynthID-marked audio collides with your mastered piano performance.

---

## 9. Sources & References

- **Google Labs Flow & Google Flow Music** — `labs.google` / `blog.google` (Scene Builder, Frames-to-Video, Ingredients-to-Video, Spaces, Lyria 3.5 integration)
- **December 5, 2026 Flow model restructuring** — late-2026 release coverage documenting retirement of `Veo 3.1 Fast` / `Quality` / `Gemini Omni Flash 1.1` from consumer Flow and rollout of `Gemini Omni 1.2 Flash` alongside `Veo 3.1 Lite`
- **Google AI Studio / Gemini API & Vertex AI Veo 3.1 documentation** — `ai.google.dev` & `cloud.google.com/vertex-ai` (`google-genai` SDK, `durationSeconds`, `reference_images` limit of 3, +7 s × 20 extension hops = 148 s max at 720p, per-second billing tiers)
- **Google One / Google AI subscription plans** — `one.google.com` & `support.google.com` (Free 50 daily, Plus $4.99 / 200, Pro $19.99 / 1,000, Ultra $99.99 / 10,000 & $199.99 / 25,000 monthly Flow credits)
- **Google DeepMind SynthID** — `deepmind.google` (invisible video & audio provenance watermarking for Veo 3.1 and Lyria)
- **Flow API status** — no official public Flow UI endpoint; only Vertex AI / Gemini API model endpoints are officially supported
