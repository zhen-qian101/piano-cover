#!/usr/bin/env python3
"""Generate the vocal-forward concert R&B-jazz piano cover for Lu Han's 《晚风》 (Evening Breeze).

Source audio:
    Official DistroKid/YouTube Topic release (`l8Ic7fbYul4`, 2026-11-25, 185.1 s, Eb major,
    68.18 BPM half-time / 136.36 BPM double-time).

Pipeline (cached under `outputs/wanfeng_src/`):
    1. Unauthenticated `yt-dlp` fetch of `l8Ic7fbYul4` + decode to 44.1 kHz stereo WAV.
    2. `demucs` (`htdemucs_6s`) stem separation -> isolated vocals & bass stems.
    3. `beat_this` neural beat/downbeat tracking (68.18 BPM, 4/4, 52 bars).
    4. `torchfcpe` neural vocal F0 contour extraction + STFT octave verification, RMS noise
       gating, phrase-consistent octave smoothing, fixed-anchor syllable segmentation
       (>= 80 ms), vocal spectral-flux onset alignment, and Eb-major / Abm9 borrowed-iv Cb
       harmony validation -> placed cleanly in the singing soprano register (`+12` st).
    5. `sweetcocoa/pop2piano` (`composer3`, double-time 136 BPM grid via
       `EssentiaFreePop2PianoExtractor` on RTX 5090).
    6. Vocal-forward concert R&B-jazz arrangement on Bars 24-50
       (Pre-Chorus -> Chorus 2 -> Bridge -> Final Chorus Climax -> Outro + rolled Ebmaj9 coda):
       - Lush R&B-jazz accompaniment (`Pop2Piano composer3` + verified bass roots + deep
         climax bass octaves + Neo-Soul syncopated LH motion + extended `maj9`/`m9`/`m11`/
         `13sus4` color voicings + 4 phrase-seam 16th-note harp fills inside vocal rests).
       - Strict masking window: during active vocal phrases, accompaniment notes at/above
         the vocal pitch (or within < 3 semitones below) are transposed down an octave or
         dropped; pedal-rolled LH bass/voicing timing preserves full lush chord richness
         while honoring `max_span <= 12`.
       - Wide concert-pianist dynamic separation: lead vocal melody velocity `102-124`
         (soft lower-octave climax doubling `88-96`), accompaniment `40-66` (LH bass `<= 74`).
       - Clean 2-track MIDI (`Right Hand`: vocal melody + climax octave + rest-gap harp fills;
         `Left Hand`: full lush accompaniment + CC64 sustain pedal pairs).
    7. Separate stem acoustic rendering via `symusic` 0.5.9 `BuiltInSF3.MuseScoreGeneral`:
       - Melody stem: +2.8 dB gentle high-shelf presence (3 kHz), closer/drier hall reverb.
       - Accompaniment stem: -1.5 dB soft high-shelf (3.2 kHz), deeper/warmer hall reverb.
       - Calibrated +6.5 dB vocal lead RMS prominence during active vocal phrases, summed
         with true-peak headroom limiting so decoded MP3 & AAC stay strictly <= -1.0 dBTP.
    8. Visual vocal separation in MP4 (1280x720 30 fps H.264 `yuv420p` + AAC + `+faststart`)
       and `poster.png`: luminous warm champagne-gold (`#F2E2BE`) vocal melody ribbons against
       muted slate-indigo/charcoal-silver (`#525D73` / `#667085`) accompaniment ribbons.
    9. Update ONLY index 0 (`wanfeng-luhan`) in `web/public/media/tracks.json`.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import median_filter
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from piano_cover.arrange.hands import enforce_hand_span, group_onset_clusters
from piano_cover.ingest.media import resolve_ffmpeg
from piano_cover.models import (
    ArrangementStyle,
    ChordEvent,
    Difficulty,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    SongMetadata,
    clamp_piano_pitch,
)
from piano_cover.render.audio import encode_audio, render_midi_to_wav
from piano_cover.render.midi import write_midi
from piano_cover.render.sheet import render_sheet_music

REPO_ROOT = Path(__file__).resolve().parent.parent
MEDIA_ROOT = REPO_ROOT / "web" / "public" / "media"
SRC_DIR = REPO_ROOT / "outputs" / "wanfeng_src"

TRACK_ID = "wanfeng-luhan"
SOURCE_VIDEO_ID = "l8Ic7fbYul4"
SOURCE_URL = f"https://www.youtube.com/watch?v={SOURCE_VIDEO_ID}"
COMPOSER_ID = "composer3"

# Continuous arc: Bars 24..50 inclusive (Pre-Chorus -> Chorus 2 -> Bridge -> Final Chorus -> Outro)
SLICE_START_BAR = 24
SLICE_END_BAR = 51  # exclusive end downbeat (Bar 51 starts at 179.26s)

SAMPLE_RATE = 44100
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30
MARGIN_X = 64
CONTENT_W = VIDEO_WIDTH - 2 * MARGIN_X
HEADER_BOTTOM = 104
STAGE_TOP = 112
ROLL_BOTTOM = 562
KB_HEIGHT = 100
KB_BOTTOM = ROLL_BOTTOM + KB_HEIGHT
VIDEO_CRF = 22
LOOKAHEAD_SEC = 3.1
POSTER_FRACTION = 0.67  # Frames the Final Chorus climax (Abm9 / Ebmaj9) cleanly

# Stem mix targets: melody unmistakably in front while preserving lush warm backing
TARGET_VOCAL_LEAD_DB = 6.5
MASTER_WAV_CEILING_DB = -2.0
MAX_DECODED_TP_DB = -1.0

_BLACK_PCS = {1, 3, 6, 8, 10}
_PC_MAP = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}
_EB_MAJOR_PCS = {0, 2, 3, 5, 7, 8, 10}


@dataclass(frozen=True)
class Palette:
    """Museum-minimalism dusk twilight palette with unmistakable vocal/backing contrast."""

    bg: tuple[int, int, int]
    bg_edge: tuple[int, int, int]
    ink: tuple[int, int, int]
    muted: tuple[int, int, int]
    hairline: tuple[int, int, int]
    beat_line: tuple[int, int, int]
    bar_line: tuple[int, int, int]
    # Lead vocal melody (luminous warm champagne-gold, #F2E2BE family)
    vox_fill: tuple[int, int, int]
    vox_dark: tuple[int, int, int]
    vox_edge: tuple[int, int, int]
    vox_halo: tuple[int, int, int]
    # Soft climax lower-octave vocal doubling
    dbl_fill: tuple[int, int, int]
    dbl_dark: tuple[int, int, int]
    dbl_edge: tuple[int, int, int]
    # Accompaniment (muted slate-silver / slate-indigo, #667085 / #525D73)
    acc_fill: tuple[int, int, int]
    acc_dark: tuple[int, int, int]
    acc_edge: tuple[int, int, int]
    # Keyboard & chrome
    white_key: tuple[int, int, int]
    white_border: tuple[int, int, int]
    black_key: tuple[int, int, int]
    active_vox_white: tuple[int, int, int]
    active_acc_white: tuple[int, int, int]
    active_vox_black: tuple[int, int, int]
    active_acc_black: tuple[int, int, int]
    wave_idle: tuple[int, int, int]
    wave_active: tuple[int, int, int]
    pedal_idle: tuple[int, int, int]
    pedal_active: tuple[int, int, int]


PALETTE_DUSK = Palette(
    bg=(18, 20, 26),
    bg_edge=(11, 13, 18),
    ink=(238, 234, 226),
    muted=(132, 138, 152),
    hairline=(46, 50, 62),
    beat_line=(27, 30, 39),
    bar_line=(39, 43, 55),
    vox_fill=(242, 226, 190),  # #F2E2BE
    vox_dark=(222, 201, 154),
    vox_edge=(255, 246, 227),
    vox_halo=(242, 224, 180),
    dbl_fill=(212, 194, 158),
    dbl_dark=(186, 168, 134),
    dbl_edge=(236, 220, 186),
    acc_fill=(102, 112, 133),  # #667085
    acc_dark=(82, 93, 115),  # #525D73
    acc_edge=(138, 150, 173),
    white_key=(234, 231, 225),
    white_border=(56, 60, 72),
    black_key=(26, 29, 36),
    active_vox_white=(226, 206, 166),
    active_acc_white=(116, 128, 150),
    active_vox_black=(198, 176, 132),
    active_acc_black=(82, 93, 115),
    wave_idle=(52, 57, 70),
    wave_active=(234, 218, 184),
    pedal_idle=(34, 38, 48),
    pedal_active=(194, 180, 156),
)


@dataclass(frozen=True)
class BarChord:
    """Verified chord change entry anchored to a `beat_this` bar index."""

    bar: int
    half: float  # 0.0 for full bar or first half, 0.5 for second half
    root_name: str
    quality: str
    symbol: str
    bass_name: str
    inner_voicing: tuple[str, ...]


# Verified against demucs `bass.wav` + `other/guitar/piano` chroma & composer3 pitch classes.
_HARMONY_TABLE: list[BarChord] = [
    # Pre-Chorus / Verse 2 lift (Bars 24-27)
    BarChord(24, 0.0, "Eb", "maj7", "Ebmaj9", "Eb", ("G3", "Bb3", "D4", "F4")),
    BarChord(25, 0.0, "G", "m7", "Gm9", "G", ("F3", "A3", "Bb3", "D4")),
    BarChord(26, 0.0, "C", "m7", "Cm9", "C", ("G3", "Bb3", "D4", "Eb4")),
    BarChord(27, 0.0, "Ab", "m7", "Abm9", "Ab", ("Gb3", "Bb3", "B3", "Eb4")),
    BarChord(27, 0.5, "Bb", "sus4", "Bb13sus4", "Bb", ("Ab3", "C4", "Eb4", "G4")),
    # Chorus 2 (Bars 28-35): dreamy I - iii - IV - iv x2
    BarChord(28, 0.0, "Eb", "maj7", "Ebmaj9", "Eb", ("G3", "Bb3", "D4", "F4")),
    BarChord(29, 0.0, "G", "m7", "Gm11", "G", ("F3", "A3", "Bb3", "C4")),
    BarChord(30, 0.0, "Ab", "maj7", "Abmaj9", "Ab", ("G3", "Bb3", "C4", "Eb4")),
    BarChord(31, 0.0, "Ab", "m7", "Abm9", "Ab", ("Gb3", "Bb3", "B3", "Eb4")),
    BarChord(32, 0.0, "Eb", "maj7", "Ebmaj9", "Eb", ("G3", "Bb3", "D4", "F4")),
    BarChord(33, 0.0, "G", "m7", "Gm9", "G", ("F3", "A3", "Bb3", "D4")),
    BarChord(34, 0.0, "Ab", "maj7", "Abmaj9", "Ab", ("G3", "Bb3", "C4", "Eb4")),
    BarChord(35, 0.0, "Ab", "m7", "Abm9", "Ab", ("Gb3", "Bb3", "B3", "Eb4")),
    # Bridge (Bars 36-39): lush R&B ii - V - iii - vi - ii - IV - V13sus4
    BarChord(36, 0.0, "F", "m7", "Fm9", "F", ("Ab3", "C4", "Eb4", "G4")),
    BarChord(36, 0.5, "Bb", "7", "Bb9", "Bb", ("Ab3", "C4", "D4", "F4")),
    BarChord(37, 0.0, "G", "m7", "Gm9", "G", ("F3", "A3", "Bb3", "D4")),
    BarChord(37, 0.5, "C", "m7", "Cm9", "C", ("G3", "Bb3", "D4", "Eb4")),
    BarChord(38, 0.0, "F", "m7", "Fm9", "F", ("Ab3", "C4", "Eb4", "G4")),
    BarChord(38, 0.5, "Ab", "maj7", "Abmaj9", "Ab", ("G3", "Bb3", "C4", "Eb4")),
    BarChord(39, 0.0, "Bb", "sus4", "Bbm9", "Bb", ("Ab3", "C4", "Db4", "F4")),
    BarChord(39, 0.5, "Bb", "7", "Bb13sus4", "Bb", ("Ab3", "C4", "Eb4", "G4")),
    # Final Chorus Climax (Bars 40-47): full concert R&B-jazz intensity
    BarChord(40, 0.0, "Eb", "maj7", "Ebmaj9", "Eb", ("G3", "Bb3", "D4", "F4")),
    BarChord(41, 0.0, "G", "m7", "Gm9", "G", ("F3", "A3", "Bb3", "D4")),
    BarChord(42, 0.0, "Ab", "maj7", "Abmaj9", "Ab", ("G3", "Bb3", "C4", "Eb4")),
    BarChord(43, 0.0, "Ab", "m7", "Abm9", "Ab", ("Gb3", "Bb3", "B3", "Eb4")),
    BarChord(44, 0.0, "Eb", "maj7", "Ebmaj9", "Eb", ("G3", "Bb3", "D4", "F4")),
    BarChord(45, 0.0, "G", "m7", "Gm11", "G", ("F3", "A3", "Bb3", "C4")),
    BarChord(46, 0.0, "Ab", "maj7", "Abmaj9", "Ab", ("G3", "Bb3", "C4", "Eb4")),
    BarChord(47, 0.0, "Ab", "m7", "Abm9", "Ab", ("Gb3", "Bb3", "B3", "Eb4")),
    # Outro (Bars 48-50): drifting warm breeze dissolving to Ebmaj9
    BarChord(48, 0.0, "Eb", "maj7", "Ebmaj9", "Eb", ("G3", "Bb3", "D4", "F4")),
    BarChord(49, 0.0, "G", "m7", "Gm9", "G", ("F3", "A3", "Bb3", "D4")),
    BarChord(50, 0.0, "G", "sus4", "Gsus4", "G", ("F3", "C4", "D4", "G4")),
    BarChord(50, 0.5, "Ab", "maj7", "Abmaj9/Bb", "Bb", ("G3", "C4", "Eb4", "F4")),
]


def _midi(note_name: str) -> int:
    if len(note_name) >= 2 and note_name[1] in ("#", "b"):
        pc_str, oct_str = note_name[:2], note_name[2:]
    else:
        pc_str, oct_str = note_name[:1], note_name[1:]
    return 12 * (int(oct_str) + 1) + _PC_MAP[pc_str]


def _bass_midi(pc_name: str, octave: int = 2) -> int:
    return clamp_piano_pitch(12 * (octave + 1) + _PC_MAP[pc_name])


def _note_key(note: NoteEvent) -> tuple[int, int]:
    return (int(round(note.start * 1000.0)), note.pitch)


def _ensure_source_artifacts() -> tuple[Path, Path, Path, Path, Path]:
    """Ensure source audio, vocals stem, beat analysis, vocal F0, and Pop2Piano MIDI exist."""
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    full_wav = SRC_DIR / "wanfeng_full.wav"
    if not full_wav.exists():
        webm = SRC_DIR / "wanfeng.webm"
        if not webm.exists():
            yt_dlp = shutil.which("yt-dlp")
            if not yt_dlp:
                raise RuntimeError("yt-dlp is required to fetch 鹿晗《晚风》 audio.")
            subprocess.run(
                [
                    yt_dlp,
                    "--no-playlist",
                    "-f",
                    "bestaudio/best",
                    "-o",
                    str(webm),
                    SOURCE_URL,
                ],
                check=True,
            )
        ffmpeg_bin = resolve_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg (or imageio-ffmpeg) is required to decode source audio.")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(webm),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                str(full_wav),
            ],
            check=True,
        )

    beat_json = SRC_DIR / "beat_analysis.json"
    if not beat_json.exists():
        from beat_this.inference import File2Beats

        tracker = File2Beats(checkpoint_path="final0", dbn=False, device="cuda")
        beats, downbeats = tracker(str(full_wav))
        beats_arr = np.asarray(beats, dtype=np.float64)
        downbeats_arr = np.asarray(downbeats, dtype=np.float64)
        diffs = np.diff(beats_arr)
        med_ibi = float(np.median(diffs[(diffs > 0.2) & (diffs < 1.5)]))
        bpm = 60.0 / med_ibi
        beat_json.write_text(
            json.dumps(
                {
                    "bpm": bpm,
                    "bpb": 4,
                    "beats": beats_arr.tolist(),
                    "downbeats": downbeats_arr.tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    stem_dir = SRC_DIR / "stems" / "htdemucs_6s" / "wanfeng_full"
    vocals_wav = stem_dir / "vocals.wav"
    if not vocals_wav.exists():
        demucs_bin = shutil.which("demucs")
        if not demucs_bin:
            raise RuntimeError("demucs is required for stem separation.")
        subprocess.run(
            [
                demucs_bin,
                "-n",
                "htdemucs_6s",
                "-d",
                "cuda",
                "-o",
                str(SRC_DIR / "stems"),
                str(full_wav),
            ],
            check=True,
        )

    vocal_npz = SRC_DIR / "vocal_f0.npz"
    if not vocal_npz.exists():
        import torch
        from torchfcpe import spawn_bundled_infer_model

        y_vox, _ = librosa.load(str(vocals_wav), sr=16000, mono=True)
        model = spawn_bundled_infer_model(device="cuda")
        wav_t = torch.from_numpy(y_vox.astype(np.float32)).unsqueeze(0).unsqueeze(-1).to("cuda")
        with torch.inference_mode():
            f0 = model.infer(
                wav_t,
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=90.0,
                f0_max=1000.0,
            )
        f0_np = f0.squeeze().detach().cpu().numpy().astype(np.float64)
        hop_sec = (len(y_vox) / 16000.0) / max(1, len(f0_np))
        times = np.arange(len(f0_np)) * hop_sec
        rms_vox = librosa.feature.rms(
            y=y_vox, frame_length=1024, hop_length=int(round(hop_sec * 16000))
        )[0]
        n_min = min(len(f0_np), len(rms_vox), len(times))
        np.savez(vocal_npz, f0=f0_np[:n_min], times=times[:n_min], rms=rms_vox[:n_min])

    p2p_mid = SRC_DIR / "pop2piano" / f"wanfeng_136_{COMPOSER_ID}.mid"
    if not p2p_mid.exists():
        import torch
        from transformers import Pop2PianoForConditionalGeneration, Pop2PianoTokenizer

        from piano_cover.audio.pop2piano import EssentiaFreePop2PianoExtractor

        p2p_mid.parent.mkdir(parents=True, exist_ok=True)
        ba = json.loads(beat_json.read_text(encoding="utf-8"))
        b_raw = np.array(ba["beats"], dtype=np.float64)
        b_dbl = np.sort(np.concatenate([b_raw, 0.5 * (b_raw[:-1] + b_raw[1:])]))

        y_full, sr = librosa.load(str(full_wav), sr=44100, mono=True)
        extractor = EssentiaFreePop2PianoExtractor()
        wav = librosa.resample(y_full, orig_sr=sr, target_sr=extractor.sampling_rate)
        beatsteps = extractor.interpolate_beat_times(beat_times=b_dbl, steps_per_beat=2, n_extend=1)
        s0 = max(0, int(beatsteps[0] * extractor.sampling_rate))
        s1 = min(
            len(wav),
            max(s0 + extractor.window_size, int(beatsteps[-1] * extractor.sampling_rate)),
        )
        padded, ext = extractor._preprocess_mel(wav[s0:s1], beatsteps - beatsteps[0])
        mel = extractor._mel_spectrogram_batch(padded)
        log_mel = np.log(np.clip(mel, 1e-6, None)).astype(np.float32)
        features = {
            "input_features": torch.from_numpy(np.transpose(log_mel, (0, 2, 1))),
            "beatsteps": torch.from_numpy(beatsteps.reshape(1, -1)),
            "extrapolated_beatstep": torch.from_numpy(ext.reshape(1, -1)),
        }
        tokenizer = Pop2PianoTokenizer.from_pretrained("sweetcocoa/pop2piano")
        model = (
            Pop2PianoForConditionalGeneration.from_pretrained("sweetcocoa/pop2piano")
            .to("cuda")
            .eval()
        )
        with torch.inference_mode():
            ids = model.generate(
                input_features=features["input_features"].to("cuda"),
                composer=COMPOSER_ID,
            )
        decoded = tokenizer.batch_decode(token_ids=ids.cpu(), feature_extractor_output=features)
        decoded["pretty_midi_objects"][0].write(str(p2p_mid))

    return full_wav, vocals_wav, beat_json, vocal_npz, p2p_mid


def _bar_position(t_abs: float, downbeats: np.ndarray) -> float:
    """Map absolute song timestamp (sec) to continuous `beat_this` bar index."""
    idx = int(np.searchsorted(downbeats, t_abs, side="right")) - 1
    idx = max(0, min(len(downbeats) - 2, idx))
    t0 = float(downbeats[idx])
    t1 = float(downbeats[idx + 1])
    return idx + (t_abs - t0) / max(0.1, t1 - t0)


def _chord_span_times(
    downbeats: np.ndarray,
) -> list[tuple[BarChord, float, float]]:
    """Compute exact `(BarChord, start_abs, end_abs)` intervals for the slice."""
    spans: list[tuple[BarChord, float, float]] = []
    for i, bc in enumerate(_HARMONY_TABLE):
        b0 = float(downbeats[bc.bar])
        b1 = float(downbeats[bc.bar + 1])
        dur = b1 - b0
        t_start = b0 + bc.half * dur
        if i + 1 < len(_HARMONY_TABLE) and _HARMONY_TABLE[i + 1].bar == bc.bar:
            t_end = b0 + _HARMONY_TABLE[i + 1].half * dur
        else:
            t_end = b1
        spans.append((bc, t_start, t_end))
    return spans


def _vocal_velocity_target(bar_float: float) -> float:
    """Lead vocal velocity arc kept strictly in the commanding `102-124` singing zone."""
    if bar_float < 28.0:  # Pre-Chorus: intimate yet unmistakable front-of-stage entry
        return 104.0 + 6.0 * ((bar_float - 24.0) / 4.0)
    if bar_float < 36.0:  # Chorus 2: warm soaring mf/f
        u = (bar_float - 28.0) / 8.0
        phrase = math.sin(math.pi * ((bar_float - 28.0) % 4.0) / 4.0)
        return 111.0 + 5.0 * u + 2.5 * phrase
    if bar_float < 40.0:  # Bridge: tender drop -> building crescendo into Final Chorus
        u = (bar_float - 36.0) / 4.0
        return 105.0 + 11.0 * (u**1.25)
    if bar_float < 48.0:  # Final Chorus climax: radiant concert projection peaking Bars 44-45
        u = (bar_float - 40.0) / 8.0
        arch = math.sin(math.pi * min(1.0, max(0.0, u)))
        return 115.0 + 7.5 * arch
    # Outro: luminous fading sigh
    u = min(1.0, max(0.0, (bar_float - 48.0) / 3.0))
    return 108.0 - 5.0 * u


def _accomp_velocity_center(bar_float: float) -> float:
    """Warm, lush accompaniment dynamic curve capped strictly in `40-66` (bass `<= 74`)."""
    if bar_float < 28.0:
        return 45.0 + 7.0 * ((bar_float - 24.0) / 4.0)
    if bar_float < 36.0:
        u = (bar_float - 28.0) / 8.0
        phrase = math.sin(math.pi * ((bar_float - 28.0) % 4.0) / 4.0)
        return 52.0 + 5.0 * u + 2.0 * phrase
    if bar_float < 40.0:
        u = (bar_float - 36.0) / 4.0
        return 45.0 + 11.0 * (u**1.3)
    if bar_float < 48.0:
        u = (bar_float - 40.0) / 8.0
        arch = math.sin(math.pi * min(1.0, max(0.0, u)))
        return 56.0 + 6.5 * arch
    u = min(1.0, max(0.0, (bar_float - 48.0) / 3.0))
    return 49.0 - 8.0 * u


def _smooth_voiced_runs(arr: np.ndarray, gap_max: int = 2, kernel: int = 7) -> np.ndarray:
    """Apply median smoothing independently within each contiguous voiced run."""
    out = arr.copy()
    idx = np.flatnonzero(~np.isnan(arr))
    if len(idx) == 0:
        return out
    st = 0
    for j in range(1, len(idx) + 1):
        if j == len(idx) or idx[j] - idx[j - 1] > gap_max + 1:
            seg_i = idx[st:j]
            vals = arr[seg_i]
            if len(vals) >= 3:
                w = min(kernel, len(vals) if len(vals) % 2 == 1 else len(vals) - 1)
                out[seg_i] = median_filter(vals, size=max(3, w), mode="nearest")
            st = j
    return out


def _chord_allowed_pcs(t_abs: float, chord_spans: list[tuple[BarChord, float, float]]) -> set[int]:
    """Return Eb-major diatonic pitch classes plus verified borrowed/color chord tones."""
    allowed = set(_EB_MAJOR_PCS)
    for bc, t0, t1 in chord_spans:
        if t0 <= t_abs < t1:
            if bc.symbol == "Abm9":
                allowed |= {11, 6}  # Cb (minor 3rd), Gb (minor 7th)
            elif bc.symbol == "Bbm9":
                allowed |= {1}  # Db (minor 3rd)
            elif bc.symbol in ("Gm9", "Gm11"):
                allowed |= {9}  # A (9th)
            break
    return allowed


def _snap_pitch_to_harmony(pitch_float: float, allowed_pcs: set[int]) -> int:
    rounded = int(round(pitch_float))
    if rounded % 12 in allowed_pcs:
        return rounded
    cands = [c for c in (rounded - 1, rounded + 1) if c % 12 in allowed_pcs]
    if cands:
        return min(cands, key=lambda c: abs(c - pitch_float))
    return rounded


def _extract_clean_vocal_melody(
    vocals_wav: Path,
    vocal_npz: Path,
    downbeats: np.ndarray,
    chord_spans: list[tuple[BarChord, float, float]],
    t_slice_start: float,
    t_slice_end: float,
    lead_in_sec: float,
) -> tuple[list[NoteEvent], list[NoteEvent], dict[str, object]]:
    """Extract clean, octave-verified soprano vocal melody + climax lower-octave doubles.

    Reads `demucs htdemucs_6s` `vocals.wav` + `torchfcpe` F0 (`vocal_f0.npz`).
    """

    def to_rel(t_abs: float) -> float:
        return max(0.0, (t_abs - t_slice_start) + lead_in_sec)

    y16, sr16 = librosa.load(str(vocals_wav), sr=16000, mono=True)
    vf0 = np.load(vocal_npz)
    f0, vt = vf0["f0"], vf0["times"]

    hop = 160  # exact 10.0 ms hop matching torchfcpe output
    n_fft = 2048
    stft_mag = np.abs(librosa.stft(y16, n_fft=n_fft, hop_length=hop))
    rms_s = librosa.feature.rms(y=y16, frame_length=1024, hop_length=hop)[0]
    onset_env = librosa.onset.onset_strength(y=y16, sr=sr16, hop_length=hop)

    n = min(len(f0), len(vt), len(rms_s), stft_mag.shape[1], len(onset_env))
    f0 = f0[:n].astype(np.float64)
    vt = vt[:n].astype(np.float64)
    rms_s = rms_s[:n].astype(np.float64)
    onset_env = onset_env[:n].astype(np.float64)

    def bin_mag(frame_idx: int, freq_hz: float) -> float:
        if frame_idx < 0 or frame_idx >= stft_mag.shape[1]:
            return 0.0
        if freq_hz <= 50.0 or freq_hz >= sr16 * 0.5 - 50.0:
            return 0.0
        b = freq_hz * n_fft / sr16
        b0 = max(0, int(math.floor(b)) - 1)
        b1 = min(stft_mag.shape[0], int(math.ceil(b)) + 2)
        return float(stft_mag[b0:b1, frame_idx].max())

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr16,
        hop_length=hop,
        backtrack=False,
        delta=0.14,
        wait=7,
        pre_max=3,
        post_max=3,
    )
    onset_set = {int(f) for f in onset_frames}

    # 1. RMS energy gate kills breath/reverb phantoms (keeps soft Outro phrases intact).
    rms_gate = 0.032
    voiced = (f0 > 75.0) & (rms_s >= rms_gate)
    midi_f = np.full(n, np.nan, dtype=np.float64)
    midi_f[voiced] = librosa.hz_to_midi(f0[voiced])

    # 2. STFT harmonic-ratio check catches subharmonic false drops & 2nd-harmonic flips.
    i_start = int(np.searchsorted(vt, t_slice_start))
    i_end = int(np.searchsorted(vt, t_slice_end))
    stft_oct_fixes = 0
    for i in range(max(0, i_start - 10), min(n, i_end + 10)):
        if not voiced[i]:
            continue
        hz = float(f0[i])
        m_f = bin_mag(i, hz)
        m_2f = bin_mag(i, hz * 2.0)
        m_half = bin_mag(i, hz * 0.5)
        if midi_f[i] < 61.5 and m_f < 0.55 * m_2f:
            midi_f[i] += 12.0
            stft_oct_fixes += 1
        elif midi_f[i] > 69.5 and m_half > 0.72 * m_f:
            midi_f[i] -= 12.0
            stft_oct_fixes += 1

    # 3. Phrase-consistent octave smoothing (threshold >= 10 st preserves real Bb->C->Eb pickups
    #    and Bar 38's genuine low C3 Bridge contour).
    midi_oct = midi_f.copy()
    ctx_oct_fixes = 0
    for _pass in range(2):
        ref = midi_oct.copy()
        for i in range(i_start, i_end):
            if np.isnan(ref[i]):
                continue
            w0 = max(i_start, i - 100)
            w1 = min(i_end, i + 101)
            win = ref[w0:w1]
            val = win[~np.isnan(win)]
            if val.size < 15:
                continue
            ctx = float(np.percentile(val, 65))
            diff = midi_oct[i] - ctx
            bar_idx = int(np.searchsorted(downbeats, vt[i], side="right")) - 1
            if diff <= -10.0 and bar_idx != 38:
                midi_oct[i] += 12.0
                ctx_oct_fixes += 1
            elif diff >= 10.0:
                midi_oct[i] -= 12.0
                ctx_oct_fixes += 1

    # 4. 70 ms median smoothing per contiguous voiced run removes micro-vibrato/consonants.
    midi_sm = _smooth_voiced_runs(midi_oct, gap_max=2, kernel=7)

    # 5. Fixed-anchor syllable segmentation aligned to vocal spectral-flux onsets.
    segments: list[tuple[int, int, np.ndarray]] = []
    cur_s: int | None = None
    cur_p: list[float] = []
    for i in range(i_start, i_end):
        p = midi_sm[i]
        if np.isnan(p):
            if cur_s is not None:
                segments.append((cur_s, i, np.asarray(cur_p, dtype=np.float64)))
                cur_s, cur_p = None, []
            continue
        if cur_s is None:
            cur_s, cur_p = i, [float(p)]
        else:
            anchor = float(np.median(cur_p))
            is_onset = (i in onset_set) and (i - cur_s >= 9)
            is_step = abs(float(p) - anchor) >= 0.72 and (i - cur_s >= 5)
            if is_onset or is_step:
                segments.append((cur_s, i, np.asarray(cur_p, dtype=np.float64)))
                cur_s, cur_p = i, [float(p)]
            else:
                cur_p.append(float(p))
    if cur_s is not None:
        segments.append((cur_s, i_end, np.asarray(cur_p, dtype=np.float64)))

    # 6. Keep syllables >= 80 ms, validate against Eb-major + Abm9 Cb/Gb chord tones,
    #    and merge contiguous identical pitches separated by <= 55 ms.
    raw_notes: list[list[float]] = []  # [t_start_abs, t_end_abs, pitch_tenor, mean_rms]
    for s_i, e_i, ps in segments:
        if (e_i - s_i) < 8:
            continue
        med_f = float(np.median(ps))
        t_mid = float(vt[(s_i + e_i) // 2])
        allowed = _chord_allowed_pcs(t_mid, chord_spans)
        p_round = int(round(med_f))
        if p_round % 12 not in _EB_MAJOR_PCS:
            # Keep genuine borrowed chord tones (e.g., Cb/Gb on Abm9) only when cleanly sustained
            if p_round % 12 in allowed and (e_i - s_i) >= 20 and abs(med_f - p_round) <= 0.30:
                pitch_tenor = p_round
            else:
                pitch_tenor = _snap_pitch_to_harmony(med_f, _EB_MAJOR_PCS)
        else:
            pitch_tenor = p_round

        t_s = float(vt[s_i])
        t_e = float(vt[e_i - 1] + 0.01)
        r_mean = float(np.mean(rms_s[s_i:e_i]))
        raw_notes.append([t_s, t_e, float(pitch_tenor), r_mean])

    merged: list[list[float]] = []
    for item in raw_notes:
        if merged and int(merged[-1][2]) == int(item[2]) and (item[0] - merged[-1][1]) <= 0.055:
            merged[-1][1] = item[1]
            merged[-1][3] = 0.5 * (merged[-1][3] + item[3])
        else:
            merged.append(item)

    # Normalize vocal RMS for expressive micro-dynamics inside [102, 124]
    rms_vals = np.array([m[3] for m in merged], dtype=np.float64)
    r_p15 = float(np.percentile(rms_vals, 15))
    r_p95 = float(np.percentile(rms_vals, 95))

    # 7. Transpose tenor line +12 semitones into singing soprano register (C4-C6, core Eb5-Bb5)
    #    with smooth cantabile legato overlaps between consecutive syllables.
    rng = np.random.default_rng(20261214)
    melody_notes: list[NoteEvent] = []
    climax_doubles: list[NoteEvent] = []
    n_mel = len(merged)

    for idx, (t_s, t_e, p_tenor_f, r_mean) in enumerate(merged):
        soprano_pitch = clamp_piano_pitch(int(round(p_tenor_f)) + 12)
        bar_f = _bar_position(t_s, downbeats)
        bar_phase = bar_f - math.floor(bar_f)
        rms_norm = max(0.0, min(1.0, (r_mean - r_p15) / max(1e-5, r_p95 - r_p15)))

        accent = 2.0 if (bar_phase < 0.09 or abs(bar_phase - 0.5) < 0.06) else 0.0
        target_v = (
            _vocal_velocity_target(bar_f)
            + 5.0 * (rms_norm - 0.5)
            + accent
            + float(rng.normal(0.0, 1.2))
        )
        vel = int(round(max(102.0, min(124.0, target_v))))

        st_rel = to_rel(t_s)
        en_rel = max(st_rel + 0.08, to_rel(t_e))

        # Cantabile legato overlap when moving smoothly into next syllable (gap <= 120 ms)
        if idx + 1 < n_mel:
            next_st_rel = to_rel(merged[idx + 1][0])
            gap = next_st_rel - en_rel
            if gap <= 0.12:
                en_rel = max(en_rel, next_st_rel + 0.028)

        melody_notes.append(
            NoteEvent(pitch=soprano_pitch, start=st_rel, end=en_rel, velocity=vel, hand="RH")
        )

        # Soft lower-octave climax doubling on sustained/soaring Final Chorus peaks (Bars 40-47)
        dur = en_rel - st_rel
        if 40.0 <= bar_f < 48.0 and soprano_pitch >= 74 and (dur >= 0.24 or soprano_pitch >= 80):
            low_oct = soprano_pitch - 12
            if 21 <= low_oct < soprano_pitch and (soprano_pitch - low_oct) <= 12:
                dbl_vel = int(round(max(86.0, min(96.0, vel - 24.0))))
                climax_doubles.append(
                    NoteEvent(pitch=low_oct, start=st_rel, end=en_rel, velocity=dbl_vel, hand="RH")
                )

    in_eb = sum(1 for n in melody_notes if n.pitch % 12 in _EB_MAJOR_PCS)
    v_pitches = [n.pitch for n in melody_notes]
    v_vels = [n.velocity for n in melody_notes]
    stats: dict[str, object] = {
        "melody_notes": len(melody_notes),
        "climax_doubles": len(climax_doubles),
        "stft_oct_fixes": stft_oct_fixes,
        "ctx_oct_fixes": ctx_oct_fixes,
        "melody_pitch_min": min(v_pitches),
        "melody_pitch_max": max(v_pitches),
        "melody_pitch_p10": round(float(np.percentile(v_pitches, 10)), 1),
        "melody_pitch_p50": round(float(np.percentile(v_pitches, 50)), 1),
        "melody_pitch_p90": round(float(np.percentile(v_pitches, 90)), 1),
        "melody_in_eb_major_pct": round(100.0 * in_eb / max(1, len(melody_notes)), 1),
        "melody_vel_min": min(v_vels),
        "melody_vel_max": max(v_vels),
        "melody_vel_mean": round(float(np.mean(v_vels)), 1),
    }
    return melody_notes, climax_doubles, stats


def _min_active_vocal_pitch(
    melody_notes: list[NoteEvent],
    t0: float,
    t1: float,
    pad_sec: float = 0.03,
) -> int | None:
    """Return lowest active lead vocal MIDI pitch overlapping `[t0 - pad, t1 + pad]`."""
    a = t0 - pad_sec
    b = t1 + pad_sec
    active = [n.pitch for n in melody_notes if n.end > a and n.start < b]
    return min(active) if active else None


def _apply_vocal_masking_window(
    accomp_notes: list[NoteEvent],
    melody_notes: list[NoteEvent],
    min_gap_semitones: int = 3,
) -> tuple[list[NoteEvent], dict[str, int]]:
    """Keep accompaniment strictly below active vocal melody (`>= min_gap_semitones`).

    Transposes colliding backing notes down by octaves so lush jazz extensions remain warm
    underneath the vocal line; trims tails that ring into a lower vocal entry, and drops
    only notes that cannot fit safely above `MIDI 26` or duplicate an existing backing note.
    """
    out: list[NoteEvent] = []
    transposed = 0
    dropped = 0
    trimmed = 0

    for n in sorted(accomp_notes, key=lambda x: (x.start, x.pitch)):
        v_min = _min_active_vocal_pitch(melody_notes, n.start, n.end, pad_sec=0.03)
        pitch = n.pitch
        st = n.start
        en = n.end

        if v_min is not None:
            ceiling = v_min - min_gap_semitones
            if pitch > ceiling:
                # Check if the note starts strictly before the vocal enters and only its tail clips
                entering = [m for m in melody_notes if m.start > st + 0.09 and m.start < en + 0.02]
                if entering and _min_active_vocal_pitch(melody_notes, st, st + 0.05, 0.02) is None:
                    first_entry = min(m.start for m in entering)
                    en = max(st + 0.06, first_entry - 0.025)
                    trimmed += 1
                else:
                    moved = pitch
                    while moved > ceiling:
                        moved -= 12
                    if moved < 26 or moved > ceiling:
                        dropped += 1
                        continue
                    pitch = moved
                    transposed += 1

        # Second check after potential trim: ensure zero lingering overlap at/above vocal
        v_post = _min_active_vocal_pitch(melody_notes, st, en, pad_sec=0.015)
        if v_post is not None and pitch > v_post - min_gap_semitones:
            moved = pitch
            while moved > v_post - min_gap_semitones:
                moved -= 12
            if moved < 26 or moved > v_post - min_gap_semitones:
                dropped += 1
                continue
            pitch = moved
            transposed += 1

        # Avoid duplicate unison pileups at the same onset after octave-folding
        if any(abs(prev.start - st) <= 0.035 and prev.pitch == pitch for prev in out):
            dropped += 1
            continue

        out.append(n.model_copy(update={"pitch": clamp_piano_pitch(pitch), "start": st, "end": en}))

    return out, {"transposed": transposed, "dropped": dropped, "trimmed": trimmed}


def _pedal_roll_lh_clusters(lh_notes: list[NoteEvent], max_span: int = 12) -> list[NoteEvent]:
    """Preserve lush wide R&B-jazz chords in LH while enforcing `max_span <= 12` per onset.

    Rolls bass-to-inner-voicing clusters gracefully (`+50 ms` per octave-band step), just like
    a Neo-Soul pianist catching wide 10ths/12ths on the sustain pedal instead of deleting notes.
    """
    ordered_in = sorted(lh_notes, key=lambda n: (n.start, n.pitch))
    result: list[NoteEvent] = []
    for cluster in group_onset_clusters(ordered_in, tolerance_sec=0.032):
        # Deduplicate identical pitches keeping the longer sustain
        uniq: dict[int, NoteEvent] = {}
        for n in cluster:
            prev = uniq.get(n.pitch)
            if prev is None or n.end > prev.end:
                uniq[n.pitch] = n
        c_sorted = sorted(uniq.values(), key=lambda n: n.pitch)
        if c_sorted[-1].pitch - c_sorted[0].pitch <= max_span:
            result.extend(c_sorted)
            continue

        # Partition into playable <= 12-semitone groups low->high and roll upward cleanly
        groups: list[list[NoteEvent]] = []
        for n in c_sorted:
            if not groups or n.pitch - groups[-1][0].pitch > max_span:
                groups.append([n])
            else:
                groups[-1].append(n)
        for g_idx, grp in enumerate(groups):
            # Bass stays anchored on the beat; upper color voicings bloom right behind it
            shift = g_idx * 0.055
            for n in grp:
                st = n.start + shift
                en = max(st + 0.08, n.end)
                result.append(n.model_copy(update={"start": st, "end": en, "hand": "LH"}))

    return enforce_hand_span(
        sorted(result, key=lambda n: (n.start, n.pitch)), max_span=max_span, keep_top=False
    )


def _measure_vocal_clearance(
    melody_notes: list[NoteEvent],
    accomp_notes: list[NoteEvent],
    dt: float = 0.01,
) -> tuple[float, float, int]:
    """Return (% frames with NO accomp >= vocal, % with NO accomp > vocal-3, total frames)."""
    if not melody_notes:
        return 100.0, 100.0, 0
    t_min = min(n.start for n in melody_notes)
    t_max = max(n.end for n in melody_notes)
    total = 0
    clear_eq = 0
    clear_3st = 0

    t = t_min
    while t <= t_max:
        active_v = [n.pitch for n in melody_notes if n.start <= t < n.end]
        if active_v:
            total += 1
            v_low = min(active_v)
            active_a = [a.pitch for a in accomp_notes if a.start <= t < a.end]
            if not any(ap >= v_low for ap in active_a):
                clear_eq += 1
            if not any(ap > v_low - 3 for ap in active_a):
                clear_3st += 1
        t += dt
    pct_eq = 100.0 * clear_eq / max(1, total)
    pct_3st = 100.0 * clear_3st / max(1, total)
    return pct_eq, pct_3st, total


def _build_arrangement() -> tuple[
    PianoArrangement,
    list[NoteEvent],
    list[NoteEvent],
    list[NoteEvent],
    set[tuple[int, int]],
    set[tuple[int, int]],
    dict[str, object],
]:
    """Build the vocal-forward concert R&B-jazz `PianoArrangement` of Lu Han's 《晚风》."""
    full_wav, vocals_wav, beat_json, vocal_npz, p2p_mid = _ensure_source_artifacts()
    ba = json.loads(beat_json.read_text(encoding="utf-8"))
    downbeats = np.array(ba["downbeats"], dtype=np.float64)
    tempo_bpm = round(float(ba["bpm"]), 1)

    t_slice_start = float(downbeats[SLICE_START_BAR])
    t_slice_end = float(downbeats[SLICE_END_BAR])
    lead_in_sec = 0.35

    def to_rel(t_abs: float) -> float:
        return max(0.0, (t_abs - t_slice_start) + lead_in_sec)

    chord_spans = _chord_span_times(downbeats)
    chord_events = [
        ChordEvent(
            start=to_rel(t0),
            end=to_rel(t1),
            root_pc=_PC_MAP[bc.root_name],
            quality=bc.quality,
            symbol=bc.symbol,
            bass_pc=_PC_MAP[bc.bass_name],
        )
        for bc, t0, t1 in chord_spans
    ]

    # 1. Extract clean, octave-verified soprano vocal melody from demucs vocals + torchfcpe F0
    melody_notes, climax_doubles, mel_stats = _extract_clean_vocal_melody(
        vocals_wav=vocals_wav,
        vocal_npz=vocal_npz,
        downbeats=downbeats,
        chord_spans=chord_spans,
        t_slice_start=t_slice_start,
        t_slice_end=t_slice_end,
        lead_in_sec=lead_in_sec,
    )

    # Load full-mix RMS curve for gentle accompaniment breathing
    y_mix, sr_mix = librosa.load(str(full_wav), sr=22050, mono=True)
    mix_rms = librosa.feature.rms(y=y_mix, frame_length=2048, hop_length=1024)[0]
    mix_times = librosa.frames_to_time(np.arange(len(mix_rms)), sr=sr_mix, hop_length=1024)
    slice_mask = (mix_times >= t_slice_start) & (mix_times <= t_slice_end)
    rms_p10 = float(np.percentile(mix_rms[slice_mask], 10))
    rms_p95 = float(np.percentile(mix_rms[slice_mask], 95))

    def audio_energy_norm(t_abs: float) -> float:
        idx = int(np.searchsorted(mix_times, t_abs))
        idx = max(0, min(len(mix_rms) - 1, idx))
        val = float(mix_rms[idx])
        return max(0.0, min(1.0, (val - rms_p10) / max(1e-5, rms_p95 - rms_p10)))

    # 2. Load authentic Pop2Piano composer3 notes as the lush rhythmic/harmonic bed
    pm = pretty_midi.PrettyMIDI(str(p2p_mid))
    p2p_raw: list[NoteEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if t_slice_start - 0.04 <= n.start < t_slice_end - 0.04:
                st = max(t_slice_start, float(n.start))
                en = min(t_slice_end + 0.05, max(st + 0.07, float(n.end)))
                p2p_raw.append(
                    NoteEvent(
                        pitch=clamp_piano_pitch(int(n.pitch)),
                        start=to_rel(st),
                        end=to_rel(en),
                        velocity=54,
                        hand="LH",
                    )
                )
    raw_p2p_count = len(p2p_raw)

    # Shape Pop2Piano into warm, hushed R&B-jazz accompaniment (inner/harmony 40-66, bass <= 74)
    rng = np.random.default_rng(20261125)
    lh_raw: list[NoteEvent] = []
    for cluster in group_onset_clusters(p2p_raw, tolerance_sec=0.032):
        uniq_map: dict[int, NoteEvent] = {}
        for n in cluster:
            prev = uniq_map.get(n.pitch)
            if prev is None or n.end > prev.end:
                uniq_map[n.pitch] = n
        ordered = sorted(uniq_map.values(), key=lambda n: n.pitch)
        t_rel = ordered[0].start
        t_abs = t_slice_start + (t_rel - lead_in_sec)
        bar_f = _bar_position(t_abs, downbeats)
        bar_phase = bar_f - math.floor(bar_f)
        base_vel = _accomp_velocity_center(bar_f) + 4.0 * (audio_energy_norm(t_abs) - 0.5)
        metric = 2.0 if bar_phase < 0.08 else (1.0 if abs(bar_phase - 0.5) < 0.06 else -1.0)

        for idx, n in enumerate(ordered):
            is_bass = idx == 0 and n.pitch < 52
            if is_bass:
                vel = int(
                    round(max(46.0, min(74.0, base_vel + 10.0 + metric + rng.normal(0.0, 1.5))))
                )
            else:
                # Keep upper Pop2Piano harmony plush & velvet underneath the singing melody
                layer = -2.0 if n.pitch >= 60 else 0.0
                vel = int(
                    round(max(40.0, min(66.0, base_vel + layer + metric + rng.normal(0.0, 1.8))))
                )
            lh_raw.append(n.model_copy(update={"velocity": vel, "hand": "LH"}))

    # 3. Concert R&B-jazz accompaniment enrichment layers (bass roots, sub-octaves, Neo-Soul LH,
    #    extended maj9/m9/m11/13sus4 inner color tones)
    beat_sec = 60.0 / tempo_bpm

    def has_bass_near(t_rel_check: float, target_pc: int, max_pitch: int = 53) -> bool:
        return any(
            abs(n.start - t_rel_check) <= 0.24
            and n.pitch <= max_pitch
            and n.pitch % 12 == target_pc
            for n in lh_raw
        )

    for bc, t0_abs, t1_abs in chord_spans:
        t0 = to_rel(t0_abs)
        t1 = to_rel(t1_abs)
        seg_dur = t1 - t0
        bar = bc.bar
        dyn = _accomp_velocity_center(bar + bc.half)
        bass_p = _bass_midi(bc.bass_name, octave=2)
        if bass_p >= 48:
            bass_p -= 12

        # (a) True root bass anchor on chord onset when Pop2Piano omitted low root
        if not has_bass_near(t0, _PC_MAP[bc.bass_name]):
            lh_raw.append(
                NoteEvent(
                    pitch=bass_p,
                    start=t0,
                    end=max(t0 + 0.35, t1 - 0.08),
                    velocity=int(round(max(48.0, min(74.0, dyn + 12.0)))),
                    hand="LH",
                )
            )

        # (b) Deep concert bass octave on downbeats in Chorus 2 & Final Chorus climax
        is_final_chorus = 40 <= bar <= 47
        is_chorus2_anchor = bar in (28, 30, 32, 34) and bc.half == 0.0
        if is_final_chorus or is_chorus2_anchor:
            sub_bass = bass_p - 12
            if 21 <= sub_bass < bass_p and bass_p - sub_bass <= 12:
                lh_raw.append(
                    NoteEvent(
                        pitch=sub_bass,
                        start=t0,
                        end=min(t1 - 0.08, t0 + min(seg_dur * 0.88, beat_sec * 3.2)),
                        velocity=int(
                            round(max(50.0, min(74.0, dyn + (14.0 if is_final_chorus else 10.0))))
                        ),
                        hand="LH",
                    )
                )

        # (c) Syncopated Neo-Soul LH fifth / ninth motion (warm & quiet in 42-60)
        if (28 <= bar <= 47) and seg_dur >= beat_sec * 2.5:
            fifth_p = clamp_piano_pitch(bass_p + 7)
            ninth_p = clamp_piano_pitch(bass_p + 14)
            if not any(abs(n.start - (t0 + beat_sec * 1.5)) < 0.10 for n in lh_raw):
                lh_raw.append(
                    NoteEvent(
                        pitch=fifth_p,
                        start=t0 + beat_sec * 1.5,
                        end=min(t1 - 0.06, t0 + beat_sec * 2.6),
                        velocity=int(round(max(40.0, min(58.0, dyn - 2.0)))),
                        hand="LH",
                    )
                )
            if is_final_chorus and seg_dur >= beat_sec * 3.6:
                lh_raw.append(
                    NoteEvent(
                        pitch=ninth_p - 12 if ninth_p > 59 else ninth_p,
                        start=t0 + beat_sec * 2.75,
                        end=min(t1 - 0.05, t0 + beat_sec * 3.6),
                        velocity=int(round(max(42.0, min(60.0, dyn)))),
                        hand="LH",
                    )
                )

        # (d) Lush extended inner color tones where sparse (Bridge, Outro, Pre-Chorus, Bar 42)
        if bar in (24, 25, 36, 38, 39, 42, 48, 49, 50):
            for idx, v_name in enumerate(bc.inner_voicing[:3]):
                vp = _midi(v_name)
                t_off = t0 + beat_sec * (0.5 + 0.5 * idx)
                if t_off < t1 - 0.25 and not any(
                    abs(n.start - t_off) < 0.09 and abs(n.pitch - vp) <= 1 for n in lh_raw
                ):
                    lh_raw.append(
                        NoteEvent(
                            pitch=vp,
                            start=t_off,
                            end=min(t1 - 0.06, t_off + beat_sec * 1.4),
                            velocity=int(round(max(40.0, min(56.0, dyn - 4.0 - idx * 2.0)))),
                            hand="LH",
                        )
                    )

    # 4. Enforce strict vocal masking window on all backing accompaniment (`>= 3` st below!)
    lh_masked, mask_stats = _apply_vocal_masking_window(lh_raw, melody_notes, min_gap_semitones=3)
    lh_notes = _pedal_roll_lh_clusters(lh_masked, max_span=12)

    # 5. Four sparkling 16th-note harp turnaround fills placed STRICTLY inside verified vocal rests
    #    (measured from `vocals.wav` RMS & `melody_notes`: zero overlap with any sung note!)
    fill_specs: list[tuple[int, float, float, list[str], int, int]] = [
        # (bar, beat_start, beat_end, pitches, start_vel, end_vel)
        # Pre-Chorus Cm9 rest gap (B26 beats 2.00..3.25)
        (26, 2.06, 3.12, ["G4", "Bb4", "C5", "D5", "Eb5", "G5"], 44, 62),
        # Chorus 2 Abmaj9 phrase breath (B34 beats 1.56..1.94 — crisp 4-note sparkle)
        (34, 1.58, 1.92, ["Eb4", "G4", "Bb4", "C5"], 46, 60),
        # Bridge -> Final Chorus climax rest gap (B39 beats 2.34..2.98)
        (39, 2.36, 2.94, ["Eb4", "F4", "G4", "Ab4", "Bb4", "C5", "Eb5", "F5"], 48, 72),
        # Final Chorus -> Outro dissolving cascade (B48 beats 0.12..2.20, huge 2.75 s rest!)
        (48, 0.16, 2.10, ["Bb5", "G5", "F5", "D5", "Bb4", "G4", "F4", "Eb4"], 64, 42),
    ]
    fill_rh_notes: list[NoteEvent] = []
    fill_lh_notes: list[NoteEvent] = []
    for bar_idx, beat_a, beat_b, pitches, v0, v1 in fill_specs:
        b_start = float(downbeats[bar_idx])
        b_dur = float(downbeats[bar_idx + 1]) - b_start
        t_fill_0 = b_start + (beat_a / 4.0) * b_dur
        t_fill_1 = b_start + (beat_b / 4.0) * b_dur
        rel_0 = to_rel(t_fill_0)
        rel_1 = to_rel(t_fill_1)
        # Guarantee zero overlap with any active vocal note before & after the fill window
        next_vocals = [m.start for m in melody_notes if m.start >= rel_0 - 0.02]
        if next_vocals:
            rel_1 = min(rel_1, min(next_vocals) - 0.04)
        prev_vocals = [m.end for m in melody_notes if m.end <= rel_0 + 0.05]
        if prev_vocals:
            rel_0 = max(rel_0, max(prev_vocals) + 0.02)
        if rel_1 - rel_0 < 0.18:
            continue
        step_sec = (rel_1 - rel_0) / float(max(1, len(pitches)))
        for i, p_name in enumerate(pitches):
            u = i / float(max(1, len(pitches) - 1))
            vel = int(round(max(40.0, min(72.0, v0 + (v1 - v0) * u))))
            st = rel_0 + i * step_sec
            # End cleanly before the next sung melody syllable starts
            en = min(rel_1 + 0.015, st + max(0.16, step_sec * 1.9))
            p_midi = _midi(p_name)
            ev = NoteEvent(pitch=p_midi, start=st, end=en, velocity=vel, hand="RH")
            if p_midi >= 60:
                fill_rh_notes.append(ev)
            else:
                fill_lh_notes.append(ev.model_copy(update={"hand": "LH"}))

    # 6. Dreamy high-register rolled Ebmaj9 coda chord drifting into evening silence
    coda_t0 = to_rel(t_slice_end) + 0.10
    coda_lh_notes: list[NoteEvent] = []
    for i, p_name in enumerate(["Eb2", "Bb2", "F3", "G3"]):
        st = coda_t0 + i * 0.20
        coda_lh_notes.append(
            NoteEvent(
                pitch=_midi(p_name), start=st, end=coda_t0 + 4.4, velocity=48 - i * 3, hand="LH"
            )
        )
    coda_rh_notes: list[NoteEvent] = []
    for i, p_name in enumerate(["D4", "G4", "Bb4", "D5", "F5", "G5", "Bb5"]):
        st = coda_t0 + 0.78 + i * 0.19
        coda_rh_notes.append(
            NoteEvent(
                pitch=_midi(p_name), start=st, end=coda_t0 + 4.4, velocity=52 - i * 3, hand="RH"
            )
        )

    # Assemble clean 2-track Grand Piano:
    #   RH = vocal melody + soft climax lower-octave double + vocal-rest harp fills + coda top
    #   LH = full lush R&B-jazz accompaniment (Pop2Piano + bass + color voicings + lower fills/coda)
    rh_all = sorted(
        [*melody_notes, *climax_doubles, *fill_rh_notes, *coda_rh_notes],
        key=lambda n: (n.start, n.pitch),
    )
    rh = enforce_hand_span(rh_all, max_span=12, keep_top=True)
    lh = _pedal_roll_lh_clusters([*lh_notes, *fill_lh_notes, *coda_lh_notes], max_span=12)

    # Final stem lists matching exactly what survived playability enforcement
    melody_key_set = {_note_key(n) for n in melody_notes}
    double_key_set = {_note_key(n) for n in climax_doubles}

    melody_stem_notes = [
        n for n in rh if _note_key(n) in melody_key_set or _note_key(n) in double_key_set
    ]
    accomp_stem_notes = [
        *lh,
        *[
            n
            for n in rh
            if _note_key(n) not in melody_key_set and _note_key(n) not in double_key_set
        ],
    ]
    lead_only_notes = [n for n in rh if _note_key(n) in melody_key_set]

    # 7. Harmonic-change CC64 sustain pedaling aligned to `beat_this` downbeats & chord shifts
    pedal_events: list[PedalEvent] = []
    for bc, t0_abs, t1_abs in chord_spans:
        p_start = to_rel(t0_abs) + 0.015
        p_end = to_rel(t1_abs) - 0.055
        if p_end > p_start + 0.12:
            if 40 <= bc.bar <= 47 and bc.half == 0.0 and (p_end - p_start) > 2.2:
                mid = 0.5 * (p_start + p_end)
                pedal_events.append(PedalEvent(start=p_start, end=mid - 0.045, value=116))
                pedal_events.append(PedalEvent(start=mid + 0.015, end=p_end, value=118))
            else:
                pedal_events.append(PedalEvent(start=p_start, end=p_end, value=108))
    pedal_events.append(PedalEvent(start=coda_t0 + 0.02, end=coda_t0 + 4.35, value=120))

    # Hard playability assertions
    all_notes = [*rh, *lh]
    assert all(21 <= n.pitch <= 108 for n in all_notes), "Out-of-range piano pitch detected!"
    max_rh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c)) for c in group_onset_clusters(rh)
    )
    max_lh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c)) for c in group_onset_clusters(lh)
    )
    assert max_rh_span <= 12 and max_lh_span <= 12, (
        f"Hand span invariant violated: RH={max_rh_span}, LH={max_lh_span}"
    )

    pct_clear_eq, pct_clear_3st, vocal_frames = _measure_vocal_clearance(
        lead_only_notes, accomp_stem_notes, dt=0.01
    )
    acc_vels = [n.velocity for n in accomp_stem_notes]
    lead_vels = [n.velocity for n in lead_only_notes]

    stats: dict[str, object] = {
        **mel_stats,
        "raw_p2p_notes": raw_p2p_count,
        "final_notes": len(all_notes),
        "rh_notes": len(rh),
        "lh_notes": len(lh),
        "accomp_notes": len(accomp_stem_notes),
        "fill_notes": len(fill_rh_notes) + len(fill_lh_notes),
        "pedal_events": len(pedal_events),
        "pitch_min": min(n.pitch for n in all_notes),
        "pitch_max": max(n.pitch for n in all_notes),
        "accomp_vel_min": min(acc_vels),
        "accomp_vel_max": max(acc_vels),
        "accomp_vel_mean": round(float(np.mean(acc_vels)), 1),
        "velocity_gap_mean": round(float(np.mean(lead_vels) - np.mean(acc_vels)), 1),
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
        "masking_fixes": mask_stats,
        "vocal_clearance_eq_pct": round(pct_clear_eq, 2),
        "vocal_clearance_3st_pct": round(pct_clear_3st, 2),
        "vocal_check_frames": vocal_frames,
    }

    arrangement = PianoArrangement(
        metadata=SongMetadata(
            title="Wan Feng (Evening Breeze)",
            artist="Lu Han (Vocal-Forward R&B-Jazz Piano Cover)",
            source=SOURCE_URL,
        ),
        tempo_bpm=tempo_bpm,
        time_signature="4/4",
        key_signature="Eb",
        rh_notes=rh,
        lh_notes=lh,
        chords=chord_events,
        pedal_events=pedal_events,
    )
    return (
        arrangement,
        melody_stem_notes,
        accomp_stem_notes,
        lead_only_notes,
        melody_key_set,
        double_key_set,
        stats,
    )


def _write_single_track_stem_midi(
    notes: list[NoteEvent],
    pedal_events: list[PedalEvent],
    tempo_bpm: float,
    output_path: Path,
) -> Path:
    """Write a single-channel MIDI stem so CC64 sustain pedal applies cleanly to its notes."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo_bpm))
    pm.time_signature_changes.append(
        pretty_midi.TimeSignature(numerator=4, denominator=4, time=0.0)
    )
    inst = pretty_midi.Instrument(program=0, is_drum=False, name="Grand Piano")
    for n in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=int(n.velocity),
                pitch=int(n.pitch),
                start=float(n.start),
                end=float(max(n.start + 0.03, n.end)),
            )
        )
    for p in sorted(pedal_events, key=lambda x: x.start):
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=int(p.value), time=float(p.start))
        )
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=0, time=float(max(p.start + 0.05, p.end)))
        )
    pm.instruments.append(inst)
    pm.write(str(output_path))
    return output_path


def _biquad_high_shelf_sos(
    freq_hz: float, gain_db: float, sr: int, slope: float = 0.9
) -> np.ndarray:
    """RBJ Audio EQ Cookbook high-shelf biquad returned as second-order section array."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 / 2.0) * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_hall_reverb(
    audio: np.ndarray,
    sr: int,
    wet: float,
    rt60: float,
    lpf_hz: float,
    seed: int,
    early_scale: float = 1.0,
) -> np.ndarray:
    """Convolve stereo piano stem with a tailored recital-hall impulse response."""
    rng = np.random.default_rng(seed)
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(0.4, rt60))
    ir = np.zeros((ir_len, 2), dtype=np.float32)

    early_taps = [
        (0.011 * early_scale, 0.30, 0.22),
        (0.019 * early_scale, 0.18, 0.28),
        (0.029 * early_scale, 0.22, 0.16),
        (0.043 * early_scale, 0.14, 0.19),
        (0.059 * early_scale, 0.10, 0.12),
    ]
    for delay_s, g_l, g_r in early_taps:
        idx = int(delay_s * sr)
        if idx < ir_len:
            ir[idx, 0] += g_l
            ir[idx, 1] += g_r

    lp = butter(2, lpf_hz, btype="low", fs=sr, output="sos")
    for ch in range(2):
        noise = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.028
        ramp_n = int(0.020 * sr)
        noise[:ramp_n] *= np.linspace(0.0, 1.0, ramp_n)
        ir[:, ch] += sosfilt(lp, noise).astype(np.float32)

    ir_norm = float(np.sqrt(np.mean(np.sum(ir**2, axis=0))))
    if ir_norm > 1e-6:
        ir /= ir_norm

    wet_sig = np.zeros_like(audio)
    for ch in range(2):
        wet_sig[:, ch] = fftconvolve(audio[:, ch], ir[:, ch], mode="full")[: len(audio)]
    return (1.0 - wet) * audio + wet * wet_sig


def _measure_true_peak_db(wav_or_audio: np.ndarray) -> float:
    """Estimate true peak (dBTP) using 4x polyphase oversampling."""
    if wav_or_audio.ndim == 1:
        wav_or_audio = wav_or_audio[:, None]
    os_peak = 0.0
    for ch in range(wav_or_audio.shape[1]):
        up = resample_poly(wav_or_audio[:, ch], 4, 1)
        os_peak = max(os_peak, float(np.max(np.abs(up))))
    if os_peak <= 1e-9:
        return -120.0
    return 20.0 * math.log10(os_peak)


def _active_vocal_rms(audio: np.ndarray, sr: int, lead_notes: list[NoteEvent]) -> float:
    """Compute stereo RMS strictly inside active lead vocal note intervals."""
    mask = np.zeros(len(audio), dtype=bool)
    for n in lead_notes:
        i0 = max(0, int(round(n.start * sr)))
        i1 = min(len(audio), int(round(n.end * sr)))
        if i1 > i0:
            mask[i0:i1] = True
    if not np.any(mask):
        return float(np.sqrt(np.mean(audio**2)))
    return float(np.sqrt(np.mean(audio[mask] ** 2)))


def _render_stems_and_master(
    melody_notes: list[NoteEvent],
    accomp_notes: list[NoteEvent],
    lead_only_notes: list[NoteEvent],
    pedal_events: list[PedalEvent],
    tempo_bpm: float,
    tmp_dir: Path,
    wav_out: Path,
) -> tuple[float, float, float, dict[str, float]]:
    """Render melody & accompaniment stems separately on MuseScoreGeneral SF3 for 3D depth."""
    mel_mid = tmp_dir / "melody_only.mid"
    acc_mid = tmp_dir / "accompaniment_only.mid"
    mel_wav = tmp_dir / "melody_dry.wav"
    acc_wav = tmp_dir / "accompaniment_dry.wav"

    _write_single_track_stem_midi(melody_notes, pedal_events, tempo_bpm, mel_mid)
    _write_single_track_stem_midi(accomp_notes, pedal_events, tempo_bpm, acc_mid)

    render_midi_to_wav(mel_mid, mel_wav, sample_rate=SAMPLE_RATE, backend="symusic")
    render_midi_to_wav(acc_mid, acc_wav, sample_rate=SAMPLE_RATE, backend="symusic")

    mel_data, sr = sf.read(str(mel_wav), dtype="float32", always_2d=True)
    acc_data, _ = sf.read(str(acc_wav), dtype="float32", always_2d=True)
    if mel_data.shape[1] == 1:
        mel_data = np.repeat(mel_data, 2, axis=1)
    if acc_data.shape[1] == 1:
        acc_data = np.repeat(acc_data, 2, axis=1)

    # Zero-pad both stems at the END so t=0 sample alignment is bit-exact
    tail_pad = int(sr * 2.5)
    total_len = max(len(mel_data), len(acc_data)) + tail_pad
    mel_pad = np.zeros((total_len, 2), dtype=np.float32)
    acc_pad = np.zeros((total_len, 2), dtype=np.float32)
    mel_pad[: len(mel_data)] = mel_data - np.mean(mel_data, axis=0, keepdims=True)
    acc_pad[: len(acc_data)] = acc_data - np.mean(acc_data, axis=0, keepdims=True)

    # Trim dead silence beyond coda ring
    energy = np.maximum(np.max(np.abs(mel_pad), axis=1), np.max(np.abs(acc_pad), axis=1))
    active_idx = np.flatnonzero(energy > 1e-4)
    if len(active_idx) > 0:
        keep_end = min(total_len, int(active_idx[-1]) + int(sr * 2.0))
        mel_pad = mel_pad[:keep_end]
        acc_pad = acc_pad[:keep_end]

    # Melody stem EQ: gentle HPF (120 Hz) + +2.8 dB presence high-shelf (3.0 kHz)
    mel_hp = butter(2, 120.0, btype="high", fs=sr, output="sos")
    mel_shelf = _biquad_high_shelf_sos(3000.0, 2.8, sr)
    for ch in range(2):
        sig = sosfilt(mel_hp, mel_pad[:, ch])
        mel_pad[:, ch] = sosfilt(mel_shelf, sig).astype(np.float32)

    # Accompaniment stem EQ: subtle -1.5 dB softening above 3.2 kHz so melody shines cleanly
    acc_shelf = _biquad_high_shelf_sos(3200.0, -1.5, sr)
    for ch in range(2):
        acc_pad[:, ch] = sosfilt(acc_shelf, acc_pad[:, ch]).astype(np.float32)

    # 3D concert-hall depth: melody closer & drier; accompaniment warmer & slightly deeper
    mel_wet = _apply_hall_reverb(
        mel_pad, sr, wet=0.12, rt60=1.55, lpf_hz=4400.0, seed=20261, early_scale=0.80
    )
    acc_wet = _apply_hall_reverb(
        acc_pad, sr, wet=0.28, rt60=2.35, lpf_hz=3000.0, seed=20262, early_scale=1.25
    )

    # Calibrate RMS balance during active vocal windows strictly to TARGET_VOCAL_LEAD_DB (+6.5 dB)
    mel_vox_rms_pre = _active_vocal_rms(mel_wet, sr, lead_only_notes)
    acc_vox_rms_pre = _active_vocal_rms(acc_wet, sr, lead_only_notes)
    raw_gap_db = 20.0 * math.log10(max(1e-9, mel_vox_rms_pre) / max(1e-9, acc_vox_rms_pre))
    gain_adjust_db = TARGET_VOCAL_LEAD_DB - raw_gap_db
    # Split adjustment gently across both stems (never distort melody or starve backing)
    mel_gain = 10.0 ** ((0.5 * gain_adjust_db) / 20.0)
    acc_gain = 10.0 ** ((-0.5 * gain_adjust_db) / 20.0)
    mel_bal = mel_wet * mel_gain
    acc_bal = acc_wet * acc_gain

    mel_vox_rms_post = _active_vocal_rms(mel_bal, sr, lead_only_notes)
    acc_vox_rms_post = _active_vocal_rms(acc_bal, sr, lead_only_notes)
    final_gap_db = 20.0 * math.log10(max(1e-9, mel_vox_rms_post) / max(1e-9, acc_vox_rms_post))

    blended = mel_bal + acc_bal
    fade_n = min(len(blended), int(1.3 * sr))
    if fade_n > 1:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        blended[-fade_n:] *= fade_curve[:, None]

    # Loudness normalization + soft-knee ceiling + exact 4x oversampled true-peak limit
    rms_raw = float(np.sqrt(np.mean(blended**2)))
    if rms_raw > 1e-6:
        target_rms = 10.0 ** (-17.2 / 20.0)
        gain = min(3.5, target_rms / rms_raw)
        blended = blended * gain

    knee = 0.62
    mag = np.abs(blended)
    over = mag > knee
    if np.any(over):
        blended[over] = np.sign(blended[over]) * (
            knee + (1.0 - knee) * np.tanh((mag[over] - knee) / (1.0 - knee))
        )

    ceiling_lin = 10.0 ** (MASTER_WAV_CEILING_DB / 20.0)
    tp_db = _measure_true_peak_db(blended)
    if tp_db > MASTER_WAV_CEILING_DB:
        blended *= ceiling_lin / (10.0 ** (tp_db / 20.0))

    blended = np.clip(blended, -ceiling_lin, ceiling_lin).astype(np.float32)
    sf.write(str(wav_out), blended, sr, subtype="PCM_16")
    rms_out = float(np.sqrt(np.mean(blended**2)))
    tp_final = _measure_true_peak_db(blended)

    mix_stats = {
        "raw_stem_gap_db": round(raw_gap_db, 2),
        "final_vocal_lead_db": round(final_gap_db, 2),
        "mel_gain_db": round(20.0 * math.log10(mel_gain), 2),
        "acc_gain_db": round(20.0 * math.log10(acc_gain), 2),
        "mel_active_rms_db": round(20.0 * math.log10(max(1e-9, mel_vox_rms_post)), 2),
        "acc_active_rms_db": round(20.0 * math.log10(max(1e-9, acc_vox_rms_post)), 2),
    }
    return float(len(blended) / sr), rms_out, tp_final, mix_stats


def _measure_encoded_audio_stats(path: Path) -> tuple[float, float, float]:
    """Decode an MP3/MP4 via ffmpeg to float32 PCM and return `(rms_db, sample_pk_db, tp_db)`."""
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        return (-120.0, -120.0, -120.0)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_f32le",
                "-ar",
                str(SAMPLE_RATE),
                tmp.name,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data, _ = sf.read(tmp.name, dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(data**2)))
    pk = float(np.max(np.abs(data)))
    return (
        20.0 * math.log10(max(1e-9, rms)),
        20.0 * math.log10(max(1e-9, pk)),
        _measure_true_peak_db(data),
    )


def _load_font(
    candidates: list[tuple[str, int]], size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str, index in candidates:
        p = Path(path_str)
        if p.exists():
            return ImageFont.truetype(str(p), size, index=index)
    return ImageFont.load_default()


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    tracking: float = 0.0,
    anchor: str = "la",
) -> None:
    if tracking <= 0.0 or len(text) <= 1:
        draw.text(pos, text, font=font, fill=fill, anchor=anchor)
        return
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + tracking * (len(text) - 1)
    x, y = pos
    if anchor.startswith("r"):
        x -= total_w
    elif anchor.startswith("m"):
        x -= total_w / 2.0
    cur_x = x
    v_anchor = "l" + anchor[1:] if len(anchor) > 1 else "la"
    for ch, w in zip(text, widths, strict=True):
        draw.text((cur_x, y), ch, font=font, fill=fill, anchor=v_anchor)
        cur_x += w + tracking


def _build_keyboard_layout(
    low_midi: int,
    high_midi: int,
    x_offset: int,
    width: int,
) -> dict[int, tuple[int, int, bool]]:
    white_keys = [p for p in range(low_midi, high_midi + 1) if (p % 12) not in _BLACK_PCS]
    white_w = width / float(len(white_keys))
    layout: dict[int, tuple[int, int, bool]] = {}
    w_idx = 0
    for p in range(low_midi, high_midi + 1):
        if (p % 12) not in _BLACK_PCS:
            x0 = x_offset + int(round(w_idx * white_w))
            x1 = x_offset + int(round((w_idx + 1) * white_w))
            layout[p] = (x0, x1, False)
            w_idx += 1
    for p in range(low_midi, high_midi + 1):
        if (p % 12) in _BLACK_PCS:
            left = layout.get(p - 1, (x_offset, x_offset + int(white_w), False))
            right = layout.get(p + 1, (left[1], left[1] + int(white_w), False))
            center = left[1] if p - 1 in layout else right[0]
            bw = max(5, int(round(white_w * 0.60)))
            layout[p] = (center - bw // 2, center + bw // 2, True)
    return layout


def _compute_waveform_bars(wav_path: Path, n_bars: int = 96) -> np.ndarray:
    audio, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1)
    if len(mono) < n_bars:
        return np.full(n_bars, 0.25, dtype=np.float32)
    chunk = len(mono) // n_bars
    bars = np.array(
        [float(np.sqrt(np.mean(mono[i * chunk : (i + 1) * chunk] ** 2))) for i in range(n_bars)],
        dtype=np.float32,
    )
    peak = float(np.max(bars))
    if peak > 1e-6:
        bars = (bars / peak) ** 0.72
    return np.clip(bars, 0.08, 1.0)


def _format_timecode(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def _make_radial_background(pal: Palette) -> Image.Image:
    yy, xx = np.mgrid[0:VIDEO_HEIGHT, 0:VIDEO_WIDTH].astype(np.float32)
    nx = (xx - VIDEO_WIDTH * 0.5) / (VIDEO_WIDTH * 0.62)
    ny = (yy - VIDEO_HEIGHT * 0.42) / (VIDEO_HEIGHT * 0.72)
    dist = np.clip(nx * nx + ny * ny, 0.0, 1.35) / 1.35
    bg = np.array(pal.bg, dtype=np.float32)
    edge = np.array(pal.bg_edge, dtype=np.float32)
    arr = bg[None, None, :] * (1.0 - dist[:, :, None]) + edge[None, None, :] * dist[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _prepare_static_canvas(
    arr: PianoArrangement,
    pal: Palette,
    key_layout: dict[int, tuple[int, int, bool]],
    duration_sec: float,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    canvas = _make_radial_background(pal)
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (MARGIN_X, 28),
        "晚风  ·  Evening Breeze",
        font=fonts["serif_title"],
        fill=pal.ink,
        anchor="la",
    )
    _draw_tracked_text(
        draw,
        (MARGIN_X + 1, 74),
        "LU HAN (鹿晗)  ·  VOCAL-FORWARD R&B-JAZZ PIANO COVER",
        font=fonts["sans_sub"],
        fill=pal.muted,
        tracking=1.8,
        anchor="la",
    )

    meta_top = f"Eb MAJOR  ·  {arr.time_signature}  ·  {int(round(arr.tempo_bpm))} BPM"
    meta_bot = "BALLAD / R&B-JAZZ  ·  ADVANCED"
    _draw_tracked_text(
        draw,
        (VIDEO_WIDTH - MARGIN_X, 42),
        meta_top,
        font=fonts["mono_meta"],
        fill=pal.ink,
        tracking=1.0,
        anchor="ra",
    )
    _draw_tracked_text(
        draw,
        (VIDEO_WIDTH - MARGIN_X, 68),
        meta_bot,
        font=fonts["mono_small"],
        fill=pal.muted,
        tracking=1.4,
        anchor="ra",
    )

    draw.line([(MARGIN_X, HEADER_BOTTOM), (VIDEO_WIDTH - MARGIN_X, HEADER_BOTTOM)], pal.hairline, 1)

    for midi_pitch, (x0, _x1, is_black) in key_layout.items():
        if not is_black and midi_pitch % 12 == 0:
            draw.line([(x0, STAGE_TOP), (x0, ROLL_BOTTOM - 2)], fill=pal.beat_line, width=1)
            oct_num = (midi_pitch // 12) - 1
            if 1 <= oct_num <= 7:
                draw.text(
                    (x0 + 4, STAGE_TOP + 10),
                    f"C{oct_num}",
                    font=fonts["mono_tiny"],
                    fill=pal.muted,
                    anchor="la",
                )

    # Discreet museum-minimal legend distinguishing lead vocal melody vs accompaniment
    ly = STAGE_TOP + 12
    rx_end = VIDEO_WIDTH - MARGIN_X - 4
    draw.text((rx_end, ly), "ACCOMP", font=fonts["mono_tiny"], fill=pal.muted, anchor="rm")
    acc_w = draw.textlength("ACCOMP", font=fonts["mono_tiny"])
    dot_a = rx_end - acc_w - 10
    draw.ellipse([dot_a - 3, ly - 3, dot_a + 3, ly + 3], fill=pal.acc_fill)
    vox_x = dot_a - 18
    draw.text((vox_x, ly), "VOCAL", font=fonts["mono_tiny"], fill=pal.vox_fill, anchor="rm")
    vox_w = draw.textlength("VOCAL", font=fonts["mono_tiny"])
    dot_v = vox_x - vox_w - 10
    draw.ellipse([dot_v - 3, ly - 3, dot_v + 3, ly + 3], fill=pal.vox_fill)

    draw.line([(MARGIN_X, ROLL_BOTTOM), (VIDEO_WIDTH - MARGIN_X, ROLL_BOTTOM)], pal.hairline, 1)
    draw.text(
        (VIDEO_WIDTH - MARGIN_X, 692),
        _format_timecode(duration_sec),
        font=fonts["mono_small"],
        fill=pal.muted,
        anchor="rm",
    )
    return canvas


def _build_top_fade_mask(height: int = 86) -> np.ndarray:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)
    return (t * t)[:, None, None]


def _render_frame(
    t_now: float,
    duration_sec: float,
    arr: PianoArrangement,
    pal: Palette,
    ordered_notes: list[tuple[NoteEvent, int]],  # (note, layer: 0=acc, 1=double, 2=lead_vocal)
    static_canvas: Image.Image,
    bg_fade_strip: np.ndarray,
    top_fade_alpha: np.ndarray,
    key_layout: dict[int, tuple[int, int, bool]],
    waveform_bars: np.ndarray,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    lookahead = LOOKAHEAD_SEC
    roll_h = ROLL_BOTTOM - STAGE_TOP
    t_top = t_now + lookahead

    img = static_canvas.copy()
    draw = ImageDraw.Draw(img)

    beat_sec = 60.0 / max(20.0, arr.tempo_bpm)
    first_beat = max(0, int(math.floor(t_now / beat_sec)))
    last_beat = int(math.ceil(t_top / beat_sec))
    for b_idx in range(first_beat, last_beat + 1):
        b_time = b_idx * beat_sec
        if b_time < t_now or b_time > t_top:
            continue
        y = ROLL_BOTTOM - int(round(((b_time - t_now) / lookahead) * roll_h))
        if STAGE_TOP <= y < ROLL_BOTTOM:
            col = pal.bar_line if (b_idx % 4) == 0 else pal.beat_line
            draw.line([(MARGIN_X, y), (VIDEO_WIDTH - MARGIN_X, y)], fill=col, width=1)

    # Collect visible ribbons first so vocal melody ALWAYS renders crisply on top
    visible: list[tuple[int, NoteEvent]] = []
    for note, layer in ordered_notes:
        if note.start > t_top:
            break
        if note.end < t_now - 0.02 or note.pitch not in key_layout:
            continue
        visible.append((layer, note))
    visible.sort(key=lambda pair: (pair[0], pair[1].start, pair[1].pitch))

    # Draw subtle warm halo behind active lead vocal ribbons (museum spotlight, zero neon)
    halo_rects: list[tuple[int, int, int, int]] = []
    active_pitches: dict[int, int] = {}  # pitch -> highest active layer (0/1/2)

    for layer, note in visible:
        x0, x1, is_black = key_layout[note.pitch]
        y_bot = ROLL_BOTTOM - int(round(((note.start - t_now) / lookahead) * roll_h))
        y_top = ROLL_BOTTOM - int(round(((note.end - t_now) / lookahead) * roll_h))
        y0 = max(STAGE_TOP, min(ROLL_BOTTOM - 2, y_top))
        y1 = max(STAGE_TOP, min(ROLL_BOTTOM - 2, y_bot))
        if y1 <= y0:
            y1 = min(ROLL_BOTTOM - 2, y0 + 3)

        # Slightly fuller ribbon width for lead vocal melody so it pops visually right away
        key_w = x1 - x0
        wide_thresh = 10 if layer == 2 else 14
        base_inset = 1 if layer == 2 else 2
        inset = base_inset if key_w >= wide_thresh else base_inset - 1
        rx0 = x0 + inset
        rx1 = max(rx0 + 2, x1 - inset)
        is_active = note.start <= t_now <= note.end

        if layer == 2:
            fill = pal.vox_dark if is_black else pal.vox_fill
            edge = pal.vox_edge
            outline = edge if is_active else (250, 238, 210)
            outline_w = 1
            if is_active:
                halo_rects.append(
                    (rx0 - 3, max(STAGE_TOP, y0 - 2), rx1 + 3, min(ROLL_BOTTOM - 1, y1 + 2))
                )
        elif layer == 1:
            fill = pal.dbl_dark if is_black else pal.dbl_fill
            edge = pal.dbl_edge
            outline = edge if is_active else None
            outline_w = 1 if is_active else 0
        else:
            fill = pal.acc_dark if is_black else pal.acc_fill
            edge = pal.acc_edge
            outline = edge if is_active else None
            outline_w = 1 if is_active else 0

        radius = min(4, max(1, (rx1 - rx0) // 3))
        draw.rounded_rectangle(
            [rx0, y0, rx1, y1],
            radius=radius,
            fill=fill,
            outline=outline,
            width=outline_w,
        )

        if is_active:
            prev_l = active_pitches.get(note.pitch, -1)
            if layer >= prev_l:
                active_pitches[note.pitch] = layer
            draw.rectangle([rx0, ROLL_BOTTOM - 4, rx1, ROLL_BOTTOM - 1], fill=edge)

    frame_np = np.asarray(img, dtype=np.float32)

    # Soft additive twilight halo strictly around active vocal ribbons
    if halo_rects:
        halo_col = np.array(pal.vox_halo, dtype=np.float32)
        for hx0, hy0, hx1, hy1 in halo_rects:
            x_a = max(MARGIN_X, hx0)
            x_b = min(VIDEO_WIDTH - MARGIN_X, hx1)
            if x_b > x_a and hy1 > hy0:
                roi_h = frame_np[hy0:hy1, x_a:x_b]
                frame_np[hy0:hy1, x_a:x_b] = np.clip(roi_h * 0.88 + halo_col * 0.14, 0, 255)

    # Gentle top fade so approaching notes dissolve cleanly out of the dusk twilight
    fade_h = top_fade_alpha.shape[0]
    roi = frame_np[STAGE_TOP : STAGE_TOP + fade_h, MARGIN_X : VIDEO_WIDTH - MARGIN_X]
    frame_np[STAGE_TOP : STAGE_TOP + fade_h, MARGIN_X : VIDEO_WIDTH - MARGIN_X] = (
        bg_fade_strip * (1.0 - top_fade_alpha) + roi * top_fade_alpha
    )
    img = Image.fromarray(np.clip(frame_np, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    pedal_down = any(p.start <= t_now <= p.end for p in arr.pedal_events)
    pedal_col = pal.pedal_active if pedal_down else pal.pedal_idle
    draw.rectangle([MARGIN_X, ROLL_BOTTOM - 2, VIDEO_WIDTH - MARGIN_X, ROLL_BOTTOM], fill=pedal_col)

    for p, (x0, x1, is_black) in key_layout.items():
        if is_black:
            continue
        if p in active_pitches:
            lyr = active_pitches[p]
            fill = pal.active_vox_white if lyr >= 1 else pal.active_acc_white
            cap = pal.vox_edge if lyr == 2 else (pal.dbl_edge if lyr == 1 else pal.acc_edge)
        else:
            fill = pal.white_key
            cap = None
        draw.rectangle(
            [x0, ROLL_BOTTOM + 1, x1, KB_BOTTOM],
            fill=fill,
            outline=pal.white_border,
            width=1,
        )
        if cap is not None:
            draw.rectangle([x0 + 2, ROLL_BOTTOM + 2, x1 - 2, ROLL_BOTTOM + 5], fill=cap)

    bk_bottom = ROLL_BOTTOM + int(round(KB_HEIGHT * 0.62))
    for p, (x0, x1, is_black) in key_layout.items():
        if not is_black:
            continue
        if p in active_pitches:
            lyr = active_pitches[p]
            fill = pal.active_vox_black if lyr >= 1 else pal.active_acc_black
            cap = pal.vox_edge if lyr == 2 else (pal.dbl_edge if lyr == 1 else pal.acc_edge)
        else:
            fill = pal.black_key
            cap = None
        draw.rectangle([x0, ROLL_BOTTOM + 1, x1, bk_bottom], fill=fill)
        if cap is not None:
            draw.rectangle([x0 + 1, bk_bottom - 4, x1 - 1, bk_bottom - 1], fill=cap)

    progress = max(0.0, min(1.0, t_now / max(0.1, duration_sec)))
    draw.text(
        (MARGIN_X, 692),
        _format_timecode(t_now),
        font=fonts["mono_small"],
        fill=pal.ink,
        anchor="lm",
    )

    bar_x0 = MARGIN_X + 62
    bar_x1 = VIDEO_WIDTH - MARGIN_X - 62
    span_w = bar_x1 - bar_x0
    n_bars = len(waveform_bars)
    step = span_w / float(n_bars)
    center_y = 692
    for i, amp in enumerate(waveform_bars):
        bx = int(round(bar_x0 + i * step + step * 0.5))
        half_h = max(1, int(round(amp * 11.0)))
        frac = i / float(max(1, n_bars - 1))
        col = pal.wave_active if frac <= progress else pal.wave_idle
        draw.line([(bx, center_y - half_h), (bx, center_y + half_h)], fill=col, width=2)

    return img


def _render_video_and_poster(
    arr: PianoArrangement,
    melody_key_set: set[tuple[int, int]],
    double_key_set: set[tuple[int, int]],
    wav_path: Path,
    mp4_path: Path,
    poster_path: Path,
    duration_sec: float,
) -> None:
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg (or imageio-ffmpeg) is required for video rendering.")

    pal = PALETTE_DUSK
    key_layout = _build_keyboard_layout(21, 108, MARGIN_X, CONTENT_W)

    def note_layer(n: NoteEvent) -> int:
        k = _note_key(n)
        if k in melody_key_set:
            return 2
        if k in double_key_set:
            return 1
        return 0

    ordered_notes = sorted(
        [(n, note_layer(n)) for n in (*arr.lh_notes, *arr.rh_notes)],
        key=lambda pair: (pair[0].start, pair[1], pair[0].pitch),
    )

    fonts = {
        "serif_title": _load_font(
            [
                ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2),
                ("/usr/share/fonts/opentype/urw-base35/P052-Roman.otf", 0),
                ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 0),
            ],
            32,
        ),
        "sans_sub": _load_font(
            [
                ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
                ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
            ],
            12,
        ),
        "mono_meta": _load_font(
            [
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ],
            12,
        ),
        "mono_small": _load_font(
            [
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ],
            11,
        ),
        "mono_tiny": _load_font(
            [
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ],
            10,
        ),
    }

    static_canvas = _prepare_static_canvas(arr, pal, key_layout, duration_sec, fonts)
    top_fade_alpha = _build_top_fade_mask(86)
    bg_fade_strip = np.asarray(static_canvas, dtype=np.float32)[
        STAGE_TOP : STAGE_TOP + top_fade_alpha.shape[0],
        MARGIN_X : VIDEO_WIDTH - MARGIN_X,
    ].copy()
    waveform_bars = _compute_waveform_bars(wav_path, n_bars=96)

    poster_t = max(2.0, min(duration_sec - 2.0, duration_sec * POSTER_FRACTION))
    poster_img = _render_frame(
        poster_t,
        duration_sec,
        arr,
        pal,
        ordered_notes,
        static_canvas,
        bg_fade_strip,
        top_fade_alpha,
        key_layout,
        waveform_bars,
        fonts,
    )
    poster_img.save(str(poster_path), format="PNG", optimize=True)

    total_frames = max(1, int(math.ceil(duration_sec * VIDEO_FPS)))
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-tune",
        "animation",
        "-crf",
        str(VIDEO_CRF),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(SAMPLE_RATE),
        "-movflags",
        "+faststart",
        "-shortest",
        str(mp4_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame_idx in range(total_frames):
            t_now = frame_idx / float(VIDEO_FPS)
            frame = _render_frame(
                t_now,
                duration_sec,
                arr,
                pal,
                ordered_notes,
                static_canvas,
                bg_fade_strip,
                top_fade_alpha,
                key_layout,
                waveform_bars,
                fonts,
            )
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(f"FFmpeg video render failed ({rc}): {stderr.strip()[-800:]}")


def _update_tracks_manifest(entry: dict[str, object]) -> None:
    """Update ONLY the `wanfeng-luhan` entry (index 0) preserving all other tracks intact."""
    manifest_path = MEDIA_ROOT / "tracks.json"
    existing: list[dict[str, object]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    others = [t for t in existing if t.get("id") != TRACK_ID]
    updated = [entry, *others]
    manifest_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    (
        arr,
        melody_stem_notes,
        accomp_stem_notes,
        lead_only_notes,
        melody_key_set,
        double_key_set,
        stats,
    ) = _build_arrangement()

    piece_dir = MEDIA_ROOT / TRACK_ID
    piece_dir.mkdir(parents=True, exist_ok=True)
    for old_svg in piece_dir.glob(f"{TRACK_ID}_page_*.svg"):
        old_svg.unlink()

    midi_path = piece_dir / f"{TRACK_ID}.mid"
    mp3_path = piece_dir / f"{TRACK_ID}.mp3"
    mp4_path = piece_dir / f"{TRACK_ID}.mp4"
    poster_path = piece_dir / "poster.png"

    write_midi(arr, midi_path)
    musicxml_path, svg_paths, pdf_path = render_sheet_music(
        arr,
        output_dir=piece_dir,
        stem=TRACK_ID,
        render_svg=True,
        render_pdf=True,
    )
    if pdf_path is None or not svg_paths:
        raise RuntimeError("Sheet music export incomplete for wanfeng-luhan")

    with tempfile.TemporaryDirectory(prefix="wanfeng_vocal_render_") as tmp_dir:
        tmp = Path(tmp_dir)
        master_wav = tmp / f"{TRACK_ID}_master.wav"
        duration_sec, rms_wav, tp_wav_db, mix_stats = _render_stems_and_master(
            melody_notes=melody_stem_notes,
            accomp_notes=accomp_stem_notes,
            lead_only_notes=lead_only_notes,
            pedal_events=arr.pedal_events,
            tempo_bpm=arr.tempo_bpm,
            tmp_dir=tmp,
            wav_out=master_wav,
        )
        if rms_wav < 0.005:
            raise RuntimeError(f"Master audio appears silent: rms={rms_wav}")

        encode_audio(master_wav, mp3_path, bitrate="192k")
        mp3_rms_db, mp3_pk_db, mp3_tp_db = _measure_encoded_audio_stats(mp3_path)

        if mp3_tp_db > MAX_DECODED_TP_DB:
            trim_db = (MAX_DECODED_TP_DB - 0.15) - mp3_tp_db
            wav_data, sr = sf.read(str(master_wav), dtype="float32", always_2d=True)
            wav_data *= 10.0 ** (trim_db / 20.0)
            sf.write(str(master_wav), wav_data, sr, subtype="PCM_16")
            tp_wav_db += trim_db
            encode_audio(master_wav, mp3_path, bitrate="192k")
            mp3_rms_db, mp3_pk_db, mp3_tp_db = _measure_encoded_audio_stats(mp3_path)

        _render_video_and_poster(
            arr=arr,
            melody_key_set=melody_key_set,
            double_key_set=double_key_set,
            wav_path=master_wav,
            mp4_path=mp4_path,
            poster_path=poster_path,
            duration_sec=duration_sec,
        )
        mp4_rms_db, mp4_pk_db, mp4_tp_db = _measure_encoded_audio_stats(mp4_path)

    entry: dict[str, object] = {
        "id": TRACK_ID,
        "title": "Wan Feng (晚风)",
        "subtitle": "Lu Han (鹿晗) · Vocal-Forward R&B-Jazz Piano Cover",
        "style": ArrangementStyle.BALLAD.value,
        "difficulty": Difficulty.ADVANCED.value,
        "tempo_bpm": arr.tempo_bpm,
        "key_signature": arr.key_signature,
        "time_signature": arr.time_signature,
        "duration_sec": round(duration_sec, 1),
        "audio_url": f"/media/{TRACK_ID}/{mp3_path.name}",
        "video_url": f"/media/{TRACK_ID}/{mp4_path.name}",
        "poster_url": f"/media/{TRACK_ID}/{poster_path.name}",
        "midi_url": f"/media/{TRACK_ID}/{midi_path.name}",
        "musicxml_url": f"/media/{TRACK_ID}/{musicxml_path.name}",
        "pdf_url": f"/media/{TRACK_ID}/{pdf_path.name}",
        "svg_urls": [f"/media/{TRACK_ID}/{p.name}" for p in svg_paths],
        "rh_notes": len(arr.rh_notes),
        "lh_notes": len(arr.lh_notes),
        "description": (
            "Vocal-forward concert R&B-jazz piano cover of Lu Han's 《晚风》 "
            f"(2026-11-25, {SOURCE_VIDEO_ID}). Extracts the sung lead melody from demucs "
            "htdemucs_6s vocals.wav + torchfcpe F0 into the soprano register (vel 102–124) "
            "above a hushed, lush Pop2Piano composer3 + maj9/m9/13sus4 accompaniment (vel 40–66, "
            "strict >= 3-semitone masking clearance, rest-gap harp fills), rendered as separate "
            "EQ/reverb solo-piano stems with highlighted champagne-gold vocal ribbons."
        ),
    }
    _update_tracks_manifest(entry)

    print(f"[DONE] {TRACK_ID}: dur={duration_sec:.1f}s key=Eb bpm={arr.tempo_bpm}")
    print(f"  Stats: {json.dumps(stats)}")
    print(f"  StemMix: {json.dumps(mix_stats)}")
    print(f"  WAV true_peak={tp_wav_db:.2f} dBTP")
    print(f"  MP3 rms={mp3_rms_db:.2f} dB peak={mp3_pk_db:.2f} dBFS tp={mp3_tp_db:.2f} dBTP")
    print(f"  MP4 rms={mp4_rms_db:.2f} dB peak={mp4_pk_db:.2f} dBFS tp={mp4_tp_db:.2f} dBTP")
    print(
        f"  Sizes: mp3={mp3_path.stat().st_size / (1024 * 1024):.2f} MiB, "
        f"mp4={mp4_path.stat().st_size / (1024 * 1024):.2f} MiB, "
        f"pdf={pdf_path.stat().st_size / 1024:.1f} KiB, "
        f"poster={poster_path.stat().st_size / 1024:.1f} KiB, "
        f"svgs={len(svg_paths)}"
    )


if __name__ == "__main__":
    main()
