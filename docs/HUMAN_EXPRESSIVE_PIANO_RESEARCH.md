# Human-Like Expressive Piano Covers: Audio Audit, SOTA Research & Gemini-in-the-Loop Evaluation

Date: **December 2026**  
Case Study: **Lu Han (鹿晗) — 《晚风》 (*Evening Breeze*)**, track `wanfeng-luhan` (Chorus 2: Bars 28–35, `28.02 s`)  
Related docs: [RESEARCH.md](./RESEARCH.md) · [VIDEO_AND_AUDIO_RENDERING.md](./VIDEO_AND_AUDIO_RENDERING.md) · [AGENTS.md](../AGENTS.md)

---

## Executive Summary

1. **Why 《晚风》 still does not sound vocal-forward or human:** After actually listening side-by-side to Chorus 2 of (a) the original recording, (b) the isolated Demucs vocal stem, and (c) the current piano cover — and cross-checking the MIDI and code — the problem is **not** raw volume balance (the cover already boosts vocal RMS `+6.5 dB` over accompaniment). It fails because of **timbre, clutter, phrasing, and micro-bugs**:
   - `MuseScoreGeneral.sf3` uses **1 flat velocity layer** per note; pushing the melody to `vel 102–124` plus a `+2.8 dB @ 3 kHz` shelf makes it sound brittle and *clangy*, not *singing*.
   - **`Pop2Piano` (`composer3`)** injects **9.9 accompaniment notes/s** (`276` LH notes vs `72` RH notes in 28 s, `116` of them `≥ C4`, up to `A#5`) at constant raw velocity `77`, turning an intimate R&B ballad into a busy, pedaled midrange haze.
   - Blind legato overlap (`+28 ms` in `scripts/generate_wanfeng.py:739`) collides on repeated pitches, creating **11 exact `28.0 ms` ghost re-triggers** across the track, while wet reverb and backing-harmony bleed in `htdemucs_6s/vocals.wav` fracture falsetto melismas.
   - Dynamics inside Chorus 2 lead notes are cramped to **`vel 108–120` (`std = 2.40`)**, tempo is metronomic (`bar_dur std = 9.5 ms`), `RH–LH` timing lacks intentional melody lead (`median = -4.0 ms`), sustain pedaling is binary (`[0, 108, 116, 118, 120]`), and hall reverb uses white-noise impulse responses.
2. **Should we let Gemini listen to the audio and write the sheet music instead of MIR tools?**
   - **No, not from scratch.** Pure multimodal LLM listening catches *feel, phrasing, breathing, emotional arc, and clutter* effortlessly, yet benchmarks (e.g., `CMI-Bench`) and real-world listening confirm it lags specialized MIR models on exact millisecond onsets, polyphonic chord voicings, and micro-pitch accuracy.
   - **Yes, inside a Hybrid "AI Musician + MIR Precision" closed loop:** Let MIR handle **separation, beats, syllable-aligned F0, and harmony candidates**; let Gemini listen and **direct** the symbolic score (phrase boundaries, breath pauses, sparser voicing, rubato targets, melody articulation); render through an **expressive performance renderer + 16-layer `pysfizz` Salamander SFZ (or Pianoteq 9)**; then let Gemini **listen back and critique** iteratively.

---

## 1. Audio Listening Audit: Lu Han 《晚风》 (Chorus 2)

Three time-aligned `28.02 s` MP3 clips covering **Chorus 2 (Bars 28–35)** were audited directly by ear:

| Clip | Source File | Window | What Was Actually Heard |
| :--- | :--- | :--- | :--- |
| **1. Original Mix** | `outputs/wanfeng_src/wanfeng_full.wav` | `98.68–126.70 s` | Weightless, intimate 68 BPM half-time R&B ballad. Soft, breathy chest-voice pickups blooming into airy falsetto melismas (*"迎面的风 / 它的清香 / 那么温暖"* plus soaring *"wo-oh / ye-ah"* tails). Huge spacious pauses for breath between lines; lush pad/keys wash + deep sub-bass leave the center wide open for the voice. Laid-back, behind-the-beat R&B pocket. |
| **2. Isolated Vocals** | `outputs/wanfeng_src/stems/htdemucs_6s/wanfeng_full/vocals.wav` | `98.68–126.70 s` | Clean lead separation overall, **but** carries (a) **heavy wet vocal reverb tails**, (b) **layered backing-harmony bleed** on soaring phrase-ending melismas, and (c) **soft, smeared breathy consonant onsets**. All three directly confuse frame-level F0 + spectral-flux segmentation. |
| **3. Current Piano Cover** | `web/public/media/wanfeng-luhan/wanfeng-luhan.mp3` | `14.37–42.39 s` *(with `0.35 s` lead-in)* | Immediately sounds mechanical and glassy rather than vocal-forward or emotional. The melody pokes out as brittle, spiky GM-piano hits with chopped/stuttering repeats and flat loudness; underneath, a relentless, boxy, steady-8th/16th MIDI-comping accompaniment chugs through the midrange under a heavy, washed-out pedal haze. Zero breath pauses, zero rubato, zero concert-grand warmth or bloom. |

### Measured Acoustic & MIDI Evidence (Chorus 2 Unless Noted)

| Metric | Original (`wanfeng_full`) | Current Cover (`wanfeng-luhan`) | Why It Matters |
| :--- | :---: | :---: | :--- |
| RMS / Peak (dBFS) | `-12.5` / `0.0` | `-20.2` / `-6.0` | Cover is quiet overall (expected for solo piano headroom), yet feels harsher on attacks. |
| Spectral centroid (mean) | `1989 Hz` | `1057 Hz` | Cover sounds dull in upper "air"/resonance while retaining a brittle `3 kHz` SF3 hammer spike. |
| Short-term RMS spread (`p95 − p10`) | `7.7 dB` | `12.9 dB` | Large gap comes from note-attack spikes vs decays, **not** musical phrase swells. |
| RH notes / LH notes (Chorus 2, 28 s) | — | `72` (`2.6/s`) / `276` (`9.9/s`) | Accompaniment is **3.8× denser** than the vocal melody (full track: `295` RH vs `869` LH). |
| LH notes `≥ C4` (MIDI `60+`) | — | `116` *(max `A#5`, `125` in Final Chorus)* | Backing constantly crowds the singing register between phrases and vocal dips. |
| Lead melody velocity (Chorus 2) | — | `108–120` (`p10=112.0`, `p90=117.3`, **`std=2.40`**) | Almost zero dynamic phrasing across an entire 8-bar chorus (`p10–p90` spans only `5` vel steps). |
| Full-track lead velocity range | — | `102–124` (`std=6.03`) | Never drops to tender `pp/mp` (`45–75`) for intimate pickups or sighs. |
| `Pop2Piano` raw output velocity | — | **`77–77`** (`880` notes, B24–50) | Completely flat constant velocity from `sweetcocoa/pop2piano` before hand-crafted scaling. |
| Bar duration `std` (Bars 24–50) | — | **`9.5 ms`** (`3.480–3.520 s`) | Strictly metronomic grid — no phrase-arch rubato, ritardando, or breath stretch. |
| `RH–LH` onset delta (`<50 ms` pairs, n=170) | — | `mean=+0.9 ms`, `median=-4.0 ms` (`p10=-32.4`, `p90=+36.0`) | Symmetric F0-vs-grid jitter; no intentional `+15–30 ms` **melody-lead** voice projection. |
| RH notes `<50 ms` (full track) | — | **`11` exact `28.0 ms` notes** | Audible stuttering/choked re-attacks (e.g., `G5` at `15.096 s`, `D#5` at `22.658 s`). |
| LH notes `<50 ms` (full track) | — | `2` (`4 ms`, `8 ms` at `42.83 s`, `44.58 s`) | Truncated MIDI overlap artifacts in the accompaniment. |
| `CC64` sustain pedal values | — | `[0, 108, 116, 118, 120]` (`0` on RH track!) | Binary on/off pedaling only (no half-/flutter-pedal). Saved `.mid` has `cc=0` on `Right Hand`. |

---

## 2. Root-Cause Diagnosis: Seven Concrete Failures

Ranked from highest to lowest perceptual impact on why the vocal does not sing out:

1. **Single-velocity-layer synthesis (`MuseScoreGeneral.sf3`).**  
   `src/piano_cover/render/audio.py:29` and `scripts/generate_wanfeng.py:1449–1450` render via `symusic`'s built-in `MuseScoreGeneral.sf3`. Its General MIDI Acoustic Grand Piano (Program 0) has **1 velocity zone** — louder notes simply multiply amplitude instead of switching to brighter, richer felt-hammer recordings. Compensating with `vel 102–124` and a `+2.8 dB @ 3.0 kHz` shelf (`scripts/generate_wanfeng.py:1476–1480`) creates a sharp, glassy, poking tone with zero sympathetic string resonance, key-release noise, or woody body bloom.
2. **Hyperactive `Pop2Piano` accompaniment fighting an intimate ballad.**  
   `sweetcocoa/pop2piano` (`composer3`, run double-time at `136 BPM`, `scripts/generate_wanfeng.py:385–426`) is trained on busy pop piano covers and emits flat `vel=77` patterns. Layering `276` LH notes in 28 seconds (`9.9 notes/s`, including `116` notes `≥ C4` and occasional `G5`/`A#5` peaks inside tiny gaps) destroys the spacious "evening breeze" aesthetic of 《晚风》. Even capped at `vel 46–70`, high transient density steals auditory attention through rhythmic masking and muddy pedaled overlap.
3. **Same-pitch legato overlap bug causing `28.0 ms` ghost re-triggers.**  
   `scripts/generate_wanfeng.py:735–739` blindly extends every syllable by `en_rel = max(en_rel, next_st_rel + 0.028)` whenever the gap is `≤ 120 ms` — **even when the next note has the identical pitch** (e.g., `G5 → G5` at `14.648 → 15.096 s`, `D#5 → D#5` at `36.274 → 36.714 s`). In standard MIDI, the first note's delayed Note-Off (`15.124 s`) terminates the second note (`15.096 s`), producing **11 exact `28.0 ms` choked strikes** across the track (plus `2` simultaneous `A#4`/`A#5` climax doubles).
4. **Raw F0 + spectral-flux segmentation without lyric/syllable boundaries or dereverb.**  
   Because `vocals.wav` contains wet reverb tails and backing harmonies, `torchfcpe` + `librosa.onset.onset_detect` (`scripts/generate_wanfeng.py:583–670`) relies on arbitrary thresholds (`rms_gate=0.032`, `delta=0.14`, pitch step `≥ 0.72 st`). Breathy scoops get smeared, melismas chop unevenly, and occasional jumps slip through (e.g., `A#5 → D5` in `148 ms` at `32.81 s`, `D#5 → D#4` in `60 ms` at `36.71 s`).
5. **Cramped phrasing dynamics (`std = 2.40` in Chorus 2).**  
   Clamping all lead vocal notes to `[102, 124]` (`scripts/generate_wanfeng.py:458–475, 729`) trades away expressive shading. Human ballad singing spans intimate whispered pickups (`pp/mp`, piano `vel 62–78`), rising lyrical arches (`mf/f`, `vel 88–108`), and rare soaring peaks (`ff`, `vel 110–118`) — contrast, not constant loudness, makes a melody command the room.
6. **Metronomic grid, zero breath pauses, and zero intentional melody lead.**  
   Every bar sits within `±20 ms` of strict tempo (`std = 9.5 ms`). Real pianists articulate ballads via **phrase-arch rubato**, slight **hesitations/breath gaps** before phrases like *"迎面的风"*, **rolled chords** (`20–50 ms` arpeggiation from bass up), and **melody lead** (striking the singing top note `15–30 ms` before its accompanying chord tones so the ear isolates it effortlessly without needing brutal volume gaps).
7. **Binary `CC64` pedaling + synthetic white-noise reverb IR.**  
   `scripts/generate_wanfeng.py:1226–1237` only toggles `CC64` between `0` and `108–120` (no half-pedaling `40–75` or flutter changes during harmonic color shifts). Worse, `_apply_hall_reverb` (`scripts/generate_wanfeng.py:1359–1402`) convolves the dry piano with `rng.standard_normal` exponentially decaying noise — washing clarity without real piano soundboard/hall reflections. Note also that the published `.mid` omits `CC64` on the `Right Hand` channel (`cc=0`), though stem rendering applies it internally.

---

## 3. Late-2026 SOTA Tools & Models for Human-Like Emotional Piano Covers

Environment context: **Python 3.12**, **RTX 5090 (32 GB VRAM, CUDA 13.2 driver)**; currently installed: `torch`, `symusic`, `demucs`, `beat_this`, `torchfcpe`, `transformers`, `music21`, `pretty_midi`, `librosa`; **not yet installed**: `pysfizz`/`sfizz_render`, `audio_separator`, `whisperx`, `mfa`, `pianoteq`, `rmvpe`. All heavy optional dependencies must remain **lazy-imported** per [AGENTS.md](../AGENTS.md).

### 3.1 Expressive Performance Rendering (Score / MIDI → Human Performance)

| Tool / Framework | Repo / Source | Approach | Strengths | Limitations | Py 3.12 / RTX 5090 | License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PianistTransformer** | [`yhj137/PianistTransformer`](https://github.com/yhj137/PianistTransformer) | Asymmetric Transformer pretrained on billions of unlabeled MIDI tokens (ICML) | SOTA human-level velocity, micro-timing & pedal nuance; DAW-editable MIDI output | Primarily trained on classical repertoire; check pop-ballad rubato scaling | PyTorch 2.x CUDA (upstream env lists Py 3.10/3.11; test in 3.12) | Apache-2.0 |
| **VirtuosoNet** | [`jdasam/virtuosoNet`](https://github.com/jdasam/virtuosoNet) | Hierarchical RNN + GNN predicting timing, velocity, articulation & pedal from MusicXML | Actively maintained; RenCon winner; clean Hugging Face pretrained weights & `--composer` style control | Requires clean quantized MusicXML input; classical phrasing bias (Chopin/Debussy best for ballads) | PyTorch 2.x CUDA (may need isolated venv or pin checks for Py 3.12) | CC BY 4.0 |
| **DExter** | [`anusfoil/DExter`](https://github.com/anusfoil/DExter) | Diffusion model for continuous expression control (style transfer & guidance) | Controllable expressiveness intensity & style guidance; trained on ATEPP/ASAP | Research repo; slower diffusion sampling; classical-focused | PyTorch CUDA | MIT |
| **S2A** | [`tangjjbetsy/S2A`](https://github.com/tangjjbetsy/S2A) | End-to-end score-to-performance + neural audio synth (ICASSP) | Joint symbolic + acoustic phrasing research benchmark | Narrow timbre flexibility vs Salamander/Pianoteq | PyTorch CUDA | Academic / verify repo |
| **KTH Performance Rules** (*Director Musices* principles) | Sundberg, Friberg & Bresin (KTH Stockholm) | Deterministic rule engine on phrase/harmony/meter annotations | **Zero GPU/deps**, 100% predictable & pop-ballad safe: phrase-arch rubato, **melody lead (`15–30 ms`)**, chord rolling, punctuation breath pauses, duration contrast, harmonic/melodic charge | Less organic than neural models on solo classical rubato — best paired with or used as guardrails on neural renderers | **Pure Python (`piano-cover` core)** | Public academic rules |

**Key paired datasets:**
- **ASAP** ([`fosfrancesco/asap-dataset`](https://github.com/fosfrancesco/asap-dataset)): aligned MusicXML scores, human MIDI/audio performances, beats & downbeats.
- **ATEPP** ([`BetsyTang/ATEPP`](https://github.com/BetsyTang/ATEPP)): ~1,000 hours (`~11,700+` tracks) of automatically transcribed virtuoso classical piano performances.
- **POP909** ([`music-x-lab/POP909-Dataset`](https://github.com/music-x-lab/POP909-Dataset)): 909 pop songs separated into `MELODY`, `BRIDGE`, and `PIANO` tracks with beats & chord labels — much closer to Mandopop/R&B ballad phrasing than classical-only corpora.

### 3.2 Emotional Acoustic Piano Synthesis (Replacing `MuseScoreGeneral.sf3`)

| Engine / Library | Specs & Acoustic Realism | Linux Headless / Python 3.12 | Size | Cost / License | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pysfizz` + Salamander Grand Piano v3 SFZ** | Yamaha C5 grand (2× AKG C414 AB mics). **16 velocity layers**, chromatic key-release hammer noises, 3-layer string resonance, ARIA controls for resonance/hammer/pedal noise & CC64 continuous release shaping. | **Yes — prebuilt PyPI wheels for Py 3.9–3.14** (`pip install pysfizz`), C++ `sfizz` backend, outputs stereo NumPy arrays directly. | `~394 MB` (44.1/16 WAV) or `~1.18 GB` (48/24 WAV; `~400 MB` `.tar.bz2`) | `pysfizz`: **BSD-2-Clause**; Salamander v3: **CC-BY-3.0** (free, attribute Alexander Holm) | **#1 open-source upgrade.** Massive leap over 1-layer `sf3` with zero commercial licensing barriers. |
| **Modartt Pianoteq 9** | Pure **physical modeling**: real-time string inharmonicity, **sympathetic & duplex-scale resonance**, true continuous half-pedaling, dynamic soundboard model (revamped in v9), felt/"Sombre" ballad presets, mic placement. | **Yes — native Linux binary**: `pianoteq --headless --midi in.mid --wav out.wav` | **~50 MB** | Commercial: Stage **`$139`**, Standard **`$269`**, PRO **`$399`** (free trial exists) | **#1 overall realism & emotion per MB.** Best optional user-installed backend for studio-grade felt/concert covers. |
| **DDSP-Piano** ([`lrenault/ddsp-piano`](https://github.com/lrenault/ddsp-piano) / [`ddsp-piano-pytorch`](https://github.com/ytsrt66589/ddsp-piano-pytorch)) | Neural polyphonic synthesizer modeling string inharmonicity & beatings via DDSP. | Python/PyTorch (community PyTorch port available; verify Py 3.12 ops) | Small checkpoints | Open-source research | Promising R&D option, though less consistent across full 88-key dynamic extremes than Salamander/Pianoteq. |
| **Commercial felt / concert sample libraries** (e.g., Kontakt/VST felt & Steinway libraries) | Deepest studio character (close-mic felt intimacy, mechanical keybed creaks). | Poor native Linux headless CLI automation (Wine/yabridge friction). | `5–80+ GB` | `$50–$400+`, proprietary EULA | Great for manual DAW export via our `.mid`, impractical for automated Linux CI/daemon rendering. |
| **`MuseScoreGeneral.sf3`** *(current)* | General MIDI set, **1 velocity layer** on Program 0, zero release/sympathetic samples. | Bundled via `symusic` | Tiny | MIT / bundled | Keep only as zero-download fallback & offline CI test backend. |

> **Why convolution IR matters alongside the sampler:** Even a real 16-layer piano sounds slightly clinical bone-dry; replace the synthetic Gaussian-noise IR (`_apply_hall_reverb`) with a real CC-licensed **recital hall / intimate studio stereo impulse response** (`.wav`), using a single shared acoustic space for both melody and accompaniment (instead of splitting melody dry vs backing wet, which makes them sound like *two pianos in different rooms*!).

### 3.3 Vocal-First Extraction & Melody-Conditioned Arrangement

| Stage | Current (`wanfeng-luhan`) | Late-2026 Upgrade | Why It Specifically Fixes 《晚风》 | License / Py 3.12 Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Vocal + Lead Isolation & Dereverb** | `demucs` (`htdemucs_6s`) single pass -> heavy reverb & harmony bleed | **`audio-separator`** chained: (1) `model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt` (vocal/inst) → (2) `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` (**lead vs backing harmonies**) → (3) `deverb_bs_roformer_8_384dim_10depth.ckpt` (**dry lead**) | Strips the wet reverb tails and falsetto harmony doubles we *directly heard* polluting `vocals.wav`, dramatically cleaning note offsets and rests. | `audio-separator`: **MIT**, Py 3.10+/3.12 (`0.49.1` noted in [RESEARCH.md](./RESEARCH.md)); checkpoints ~300–600 MB on RTX 5090. |
| **Pitch Tracking** | `torchfcpe` alone | **`RMVPE` + `torchfcpe` hybrid** | `RMVPE` resists octave flips on high falsetto/breaks; `torchfcpe` keeps crisp temporal tracking on R&B runs/glides. Combining both keeps stability *and* nuance. | Keep optional & lazy-imported. |
| **Syllable / Note-Level Singing Transcription** | Raw F0 + `librosa.onset.onset_detect` heuristics | **Option 1 (zero lyrics needed):** [`RickyL-2000/ROSVOT`](https://github.com/RickyL-2000/ROSVOT) (AST U-Net + RMVPE) or [`gwx314/STARS`](https://github.com/gwx314/STARS) (unified alignment + note + technique/falsetto annotation).  <br>**Option 2 (lyric-guided):** **WhisperX** line/word anchors → **MFA** (Mandarin Initial/Final) → 1-note-per-syllable collapse (splitting melismas only on sustained `≥ 1.5 st` stable plateaus). | Converts breathy Mandarin R&B phrasing into clean, *singable* notes locked to real syllable attacks rather than chopping glides or merging soft consonants. `STARS` even tags **falsetto & vibrato**, guiding piano `una corda` / softer touch! | `ROSVOT`: **MIT** (repo targets Py 3.9/Torch 2.1 — test or run in worker env). `STARS`: **MIT** code *(verify HF checkpoint terms + bundled RMVPE license before redistribution)*. `MFA` requires Kaldi/conda. |
| **Melody-Conditioned Arrangement** | Unconditioned `Pop2Piano` (`composer3`, `9.9 notes/s`, flat `vel 77`) | **[`AccoMontage`](https://github.com/zhaojw1998/AccoMontage) / [`AccoMontage2`](https://github.com/billyblu2000/AccoMontage2)** (phrase-retrieval texture from POP909 ballads), **[`PianoBART`](https://github.com/Audio-Visual-Scripting-Group/PianoBART)** (melody-to-accomp pre-trained on POP909/EMOPIA/MAESTRO), or **[`PiCoGen` / `PiCoGen2`](https://github.com/tanchihpin0517/PiCoGen)** | Generates accompaniment **conditioned on the extracted vocal melody, chords, and sparse ballad style** — respecting vocal rests, avoiding register collisions *by design*, and echoing motifs instead of chugging incessantly underneath. | Research repos (MIT/academic — verify exact checkpoint licenses & Py 3.12 compatibility). POP909 ballad textures directly match Mandopop/R&B. |

---

## 4. Can Gemini Listen and Write the Sheet Music Directly?

> *"Do you think if we let you listen to the audio and write down the sheet music, will it be in better quality than using any other tools?"*

### Honest Verdict: **No for raw transcription from scratch — Yes as Director + Critic in a closed loop.**

This matches **both** published multimodal benchmarks (e.g., `CMI-Bench` and perception-vs-symbolic evaluations showing near-ceiling symbolic MIDI reasoning in Gemini alongside sharp accuracy drops on raw audio polyphonic timing/voicing) **and** our own direct listening test on Chorus 2 of 《晚风》:

- During our listening test, listening natively made it **instantaneously obvious** that: the song needs airy silence before *"迎面的风"*, the accompaniment is hyperactive typing-like clutter, the `sf3` tone is glassy/brittle, and the falsetto melismas soar dynamically.
- Yet **without** running `beat_this` + `demucs` + `torchfcpe` + Python MIDI inspection, pure listening **cannot** guarantee sample-accurate `10 ms` note-on/off timestamps, exact polyphonic bass-plus-extension voicings across 27 bars, zero enharmonic/octave slips, or even 100% certain Mandarin lyrics on heavily reverberated opening syllables.

| Dimension | (a) Pure Multimodal LLM Listening (from scratch) | (b) Pure MIR Pipeline (current `generate_wanfeng.py` style) | (c) **Hybrid "AI Musician + MIR Precision" Closed Loop** |
| :--- | :--- | :--- | :--- |
| **Exact beat grid & note timing** | Weak (drifts over 30–180 s; quantized hallucinations) | **Excellent** (`beat_this`, `±10–20 ms`) | **Excellent** (MIR anchors time) |
| **Exact pitch & octave fidelity** | Weak–Moderate (polyphonic & transposition errors) | **Strong** (`BS-RoFormer` + `RMVPE/FCPE` + `ROSVOT`) | **Strong** (verified F0 + LLM catches musical wrong notes) |
| **Lyric-aware breath & phrasing** | **Strong** (hears breaths, melismas, soaring peaks) | Weak (blind RMS/flux thresholds) | **Strong** (WhisperX/MFA + LLM breath/slur markup) |
| **Emotional arc & sparse taste** | **Strong** (knows a dreamy ballad needs *space*) | Weak (Pop2Piano dumps `9.9 notes/s` blindly) | **Strong** (LLM picks sparse texture, dynamic curve, climaxes) |
| **Playability & invariants** | Unreliable (invents unreachable chords/spans) | **Guaranteed** (`enforce_hand_span`, `[21, 108]`) | **Guaranteed** (hard Python invariant gate) |
| **Self-correction loop** | Blind after first write | Blind to how ugly the WAV actually sounds | **Closes the loop** (listens to rendered MP3 & refines MIDI/params!) |
| **Speed & offline repeatability** | API-bound, non-deterministic | Fast, offline, reproducible | Fast local base + optional API polish pass |

### Recommended Hybrid Closed-Loop Architecture

```mermaid
flowchart TD
    A["Source Audio (WAV/MP3)"] --> B["MIR Separation Chain: Mel-Band RoFormer + Karaoke + De-Reverb"]
    B --> C["Dry Lead Vocal Stem"]
    B --> D["Instrumental / Bass Stems"]
    A --> E["beat_this Downbeats + Tempo Curve"]
    C --> F["RMVPE + torchfcpe Hybrid F0 + ROSVOT / WhisperX+MFA Syllables"]
    D --> G["Beat-Sync Chroma + Bass Roots -> Chord Sequence"]
    E --> F
    E --> G
    F --> H["Structured Symbolic Draft (Melody + Chords + Lyrics + Rests)"]
    G --> H
    H --> I["Gemini Musician Pass (hears orig + dry vocal + reads JSON/MusicXML)"]
    I --> J["Refined Score Directives: Breath Pauses, Sparse Ballad Texture, Dynamic Arc, Rubato"]
    J --> K["Melody-Conditioned Arranger (AccoMontage / POP909 / PianoBART)"]
    K --> L["Playability Gate (MIDI 21-108, max_span <= 12, zero same-pitch overlap)"]
    L --> M["Expressive Renderer (KTH Rules + Optional PianistTransformer / VirtuosoNet)"]
    M --> N["Acoustic Synthesis: pysfizz + Salamander 16-Layer SFZ (or Pianoteq 9) + Real Hall IR"]
    N --> O["Rendered Cover MP3"]
    O --> P{"Gemini Audio Critic (compares orig vs cover MP3)"}
    P -- "Clutter / harshness / flat phrasing?" --> J
    P -- "Approved" --> Q["Final Cover Artifacts (MIDI, MusicXML, PDF, MP3, MP4)"]
```

**Why this works so well practically:**
1. Gemini **never hallucinates raw timing** — it edits structured, beat-indexed symbolic JSON/MusicXML (`phrase_id`, `bar.beat`, `velocity_curve`, `breath_pause_ms`, `texture_density: "sparse_ballad" | "arp_open" | "chorus_swell"`, `rubato_k`, `pedal_depth`, `drop_notes`).
2. Gemini **directly closes the acoustic feedback gap** that ruined 《晚风》: hearing its own rendered MP3 next to the original immediately flags harsh velocity spikes, dense backing chatter, choked repeats, and missing rests.
3. Because the core remains pure MIR + Python, `piano-cover` **stays 100% offline-capable** when no LLM API key is configured.

---

## 5. Ranked Engineering Roadmap for `piano-cover`

All phases preserve repository invariants ([AGENTS.md](../AGENTS.md)): Python `>= 3.12`, lazy-imported optional deps, no `essentia`/`basic-pitch` in core deps, MIDI `[21, 108]`, `max_span <= 12`, offline `pytest`, and git-ignored large artifacts (`soundfonts/`, `models/`, `outputs/`).

### Phase A — Quick Wins on Current Stack (Hours, Zero New Heavy Dependencies)

| Priority | Change | Expected Impact |
| :---: | :--- | :--- |
| **A1** | **Fix same-pitch legato overlap bug** in `scripts/generate_wanfeng.py:735–739`: only apply `+28 ms` overlap when `next_pitch != cur_pitch`; on repeated pitches, end `20–35 ms` *early* for a crisp re-attack. Add a MIDI invariant test asserting zero `< 45 ms` unintended truncated notes. | Immediately kills all **11 `28.0 ms` ghost re-triggers** heard in Chorus 2/Final Chorus. |
| **A2** | **Thin & calm the ballad accompaniment:** prune `Pop2Piano` notes during active vocal phrases (target `≤ 3–4 notes/s` in Verse/Chorus 2 vs current `9.9/s`), hard-cap backing ceiling below `Eb4` during singing phrases (move color extensions down, never leak `G5`/`A#5`), and replace constant `vel 77` shaping with warm rolled bass + sparse sustained voicings. | Huge jump in vocal clarity *before* changing synths — lets 《晚风》 breathe like a ballad. |
| **A3** | **Expand vocal dynamic arc + add KTH core micro-expressiveness** (`src/piano_cover/arrange/express.py`, pure NumPy/Python): wide lead range (`pp 66` pickups → `f 108–116` peaks, not cramped `108–120`), **melody lead** (advance melody `15–25 ms` relative to simultaneous LH attacks), **phrase-arch rubato** (`±3–6%` tempo curve per 4-bar phrase + ritardando at bar 39/47/50), and **breath pauses** (shorten phrase-final notes `10–15%` before rests). | Biggest humanization leap achievable purely in MIDI timing & velocity. |
| **A4** | **Continuous `CC64` half-/flutter-pedaling + unified acoustic space:** emit `CC64` on both tracks (including `Right Hand` in the published `.mid`), use `48–85` half-pedal values on dense harmony bars and lift cleanly on melody leaps/phrase ends; replace the `rng.standard_normal` noise IR with one real CC0/CC-BY recital-room stereo IR shared by both stems (melody still subtly closer via pre-delay/early-reflection mix, not two mismatched rooms). Drop the harsh `+2.8 dB @ 3 kHz` EQ boost once a real sampler is enabled. | Eliminates muddy grey pedal wash and "two-room" split feel. |

### Phase B — Acoustic Realism, Clean Vocals & Syllable Alignment (1–3 Days, Optional Extras)

| Priority | Change | Expected Impact |
| :---: | :--- | :--- |
| **B1** | **Add `pysfizz` + Salamander Grand Piano v3 SFZ backend** (`render/audio.py`, optional `[sfz]` extra + `piano-cover download-soundfont --salamander`): 16 velocity layers, release hammer noise, 3-layer string resonance, `CC64` release scaling. Keep `symusic` + `additive` fallbacks. | **Single largest sonic upgrade in the whole pipeline.** Transforms glassy GM toy piano into a real breathing Yamaha C5 grand. |
| **B2** | **Add optional `pianoteq` CLI backend** (`backend="pianoteq"` invoking `pianoteq --headless --midi ... --wav ...`) for users who own Pianoteq 9 Stage/Standard/PRO. Support felt / "Sombre" preset flag for intimate ballads. | Unlocks physical-modeled sympathetic resonance, duplex scale, and true continuous half-pedaling in `50 MB`. |
| **B3** | **Upgrade vocal separation chain via `audio-separator`** (optional `[stems]`): `Mel-Band RoFormer` vocal isolation → `mel_band_roformer_karaoke` (lead vs backing harmonies) → `deverb_bs_roformer` (dry lead). | Eliminates the wet reverb tails & harmony bleed directly heard in `htdemucs_6s/vocals.wav`. |
| **B4** | **Hybrid `RMVPE + torchfcpe` + syllable-aligned note segmentation:** integrate `ROSVOT` (or `STARS` for falsetto/vibrato tags, checking HF checkpoint license terms) and optional `WhisperX` lyric anchoring to emit clean 1-note-per-syllable vocal MIDI with genuine falsetto dynamic softening. | Turns fragmented R&B F0 contours into effortlessly singable, lyric-faithful sheet music & MIDI. |

### Phase C — Melody-Conditioned Arrangement & Gemini Closed-Loop Critic (1–2 Weeks)

| Priority | Change | Expected Impact |
| :---: | :--- | :--- |
| **C1** | **Melody-conditioned ballad arranger backend** (`AccoMontage` / `POP909` texture retrieval or `PianoBART`) replacing unconditioned `Pop2Piano` on vocal-led ballads (`--style ballad`). Reserve `Pop2Piano` for upbeat/dense instrumental tracks. | Accompaniment *supports* the vocal line structurally — echoing motifs during rests and leaving space while singing. |
| **C2** | **Optional neural expressive renderer** (`VirtuosoNet` or `PianistTransformer` in isolated extra/worker) layered *under* KTH melody-lead guardrails and playability checks. | Organic phrase micro-timing, rubato, and left-hand shading learned from real concert pianists. |
| **C3** | **Gemini Closed-Loop Producer/Critic CLI (`--critic gemini`):** feed original + dry vocal + structured MusicXML/JSON → get validated directive patch (breath pauses, sparse bar flags, velocity curve, texture shifts) → render via B1/B2 → feed original vs cover MP3 back for 1–2 critique iterations. | Captures human musical taste & perceptual QA directly in the loop without sacrificing MIR timing/pitch accuracy. |

---

## 6. Verification Metrics for Every Upgrade

When iterating on 《晚风》 (and future tracks), verify **both** quantitative metrics and a fresh side-by-side listening check of the same 28 s Chorus 2 clip:

- **Zero choked artifacts:** `0` RH/LH notes `< 45 ms` caused by same-pitch overlap truncation.
- **Vocal-to-accompaniment texture ratio:** Chorus 2 LH density `≤ 4.0 notes/s` (down from `9.9/s`), `0` backing notes `≥ min_active_vocal_pitch - 3 st` during sung phrases (and `0` stray `≥ C5` peaks).
- **Phrasing dynamic range:** Lead vocal velocity `std ≥ 8.0` (up from `2.40` in Chorus 2), spanning `pp` breath pickups (`~66–80`) to soaring peaks (`~108–118`).
- **Melody lead & rubato:** Simultaneous `RH–LH` pairs show `median(RH − LH) ∈ [-28, -12] ms` (melody slightly *ahead* of chords, opposite of accidental jitter); phrase bar-duration `std ∈ [35, 110] ms` on ballads (`9.5 ms` = robotic).
- **Pedaling & loudness:** Continuous `CC64` including half-pedal levels (`40–85`) present on both piano tracks; decoded MP3/AAC true peak `≤ -1.0 dBTP`.
- **Blind listening check:** Can a listener hum the exact 《晚风》 chorus back after one play without hearing any mechanical hammering, stuttering repeats, or background typing clutter?
