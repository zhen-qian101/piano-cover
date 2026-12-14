#!/usr/bin/env python3
"""Generate curated piano-cover showcase media assets into `web/public/media/`.

Tracks generated (in manifest order):
1. `unravel-animenz` — Highlight of *Unravel (Tokyo Ghoul OP, Animenz Piano Version)*,
   transcribed from Animenz's public YouTube performance (`sEQf5lcnj_o`) via `yt-dlp`
   + `transkun` v2 on RTX 5090, hand-split & span-checked with `piano_cover.arrange.hands`
   (retaining 1,139 / 1,145 notes + full velocity dynamics & 108 CC64 pedal events), and
   re-synthesized with `symusic` (`MuseScoreGeneral.sf3`).
2. `nocturne-in-f` — Concert-grade 16-bar Romantic ballad in F major (~54 s, ~450+ notes):
   extended harmonies (maj9, m11, secondary dominants, slash-bass voice leading),
   sweeping multi-octave rolled LH waves, inner counter-melodies, octave climax & cadenza run.
3. `still-water` — Impressionist/minimalist 20-bar prelude in D major 3/4 (~52 s, ~360+ notes):
   Lydian #11 / maj9 / borrowed bVI harmony, shimmering arpeggiated ripples, Glass/Sakamoto
   climax, and dissolving high-register harmonic bell coda.

Each track directory under `web/public/media/<id>/` receives:
- `<id>.mid`          — 2-track Grand Piano MIDI (RH, LH, CC64 sustain pedal)
- `<id>.musicxml`     — Grand Staff MusicXML score
- `<id>_page_*.svg`   — Verovio engraved SVG sheet music pages
- `<id>.pdf`          — Merged multi-page engraved PDF score
- `<id>.mp3`          — 192 kbps stereo piano audio (symusic MuseScoreGeneral SF3 + room reverb)
- `<id>.mp4`          — 1280x720 30 fps museum-minimalism piano roll visualization (+faststart)
- `poster.png`        — Crisp 1280x720 editorial poster frame
Plus `web/public/media/tracks.json`.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, fftconvolve, sosfilt

from piano_cover.arrange.arranger import PianoArranger
from piano_cover.arrange.hands import enforce_hand_span, split_hands
from piano_cover.audio.transcribe import transcribe_solo_piano_transkun
from piano_cover.ingest.media import resolve_ffmpeg
from piano_cover.models import (
    ArrangementStyle,
    ChordEvent,
    ConversionOptions,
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
UNRAVEL_SRC_DIR = REPO_ROOT / "outputs" / "unravel_src"
UNRAVEL_URL = "https://www.youtube.com/watch?v=sEQf5lcnj_o"
UNRAVEL_SLICE_START = 2.5
UNRAVEL_SLICE_END = 92.5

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

_BLACK_PCS = {1, 3, 6, 8, 10}
_NOTE_NAMES = {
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
}
_KEY_DISPLAY = {
    "Gm": "G MINOR",
    "F": "F MAJOR",
    "Am": "A MINOR",
    "D": "D MAJOR",
}


@dataclass(frozen=True)
class Palette:
    """Museum-minimalism color scheme for a piece's video and poster."""

    bg: tuple[int, int, int]
    bg_edge: tuple[int, int, int]
    ink: tuple[int, int, int]
    muted: tuple[int, int, int]
    hairline: tuple[int, int, int]
    beat_line: tuple[int, int, int]
    bar_line: tuple[int, int, int]
    rh_fill: tuple[int, int, int]
    rh_dark: tuple[int, int, int]
    rh_edge: tuple[int, int, int]
    lh_fill: tuple[int, int, int]
    lh_dark: tuple[int, int, int]
    lh_edge: tuple[int, int, int]
    white_key: tuple[int, int, int]
    white_border: tuple[int, int, int]
    black_key: tuple[int, int, int]
    active_rh_white: tuple[int, int, int]
    active_lh_white: tuple[int, int, int]
    active_rh_black: tuple[int, int, int]
    active_lh_black: tuple[int, int, int]
    wave_idle: tuple[int, int, int]
    wave_active: tuple[int, int, int]
    pedal_idle: tuple[int, int, int]
    pedal_active: tuple[int, int, int]


PALETTE_CHARCOAL = Palette(
    bg=(20, 19, 17),
    bg_edge=(14, 13, 12),
    ink=(239, 236, 229),
    muted=(142, 136, 126),
    hairline=(52, 49, 44),
    beat_line=(29, 28, 25),
    bar_line=(40, 38, 34),
    rh_fill=(223, 215, 200),
    rh_dark=(196, 187, 171),
    rh_edge=(245, 241, 233),
    lh_fill=(116, 121, 126),
    lh_dark=(93, 98, 104),
    lh_edge=(148, 152, 156),
    white_key=(234, 230, 222),
    white_border=(62, 58, 52),
    black_key=(29, 28, 26),
    active_rh_white=(201, 187, 162),
    active_lh_white=(138, 143, 148),
    active_rh_black=(178, 164, 140),
    active_lh_black=(96, 102, 109),
    wave_idle=(58, 55, 50),
    wave_active=(220, 212, 197),
    pedal_idle=(38, 36, 32),
    pedal_active=(186, 176, 158),
)

PALETTE_ALABASTER = Palette(
    bg=(247, 245, 240),
    bg_edge=(239, 236, 229),
    ink=(24, 23, 21),
    muted=(118, 113, 105),
    hairline=(217, 213, 204),
    beat_line=(236, 233, 226),
    bar_line=(224, 220, 211),
    rh_fill=(38, 36, 33),
    rh_dark=(22, 21, 19),
    rh_edge=(76, 72, 66),
    lh_fill=(152, 144, 132),
    lh_dark=(126, 119, 108),
    lh_edge=(180, 173, 162),
    white_key=(252, 251, 248),
    white_border=(210, 206, 197),
    black_key=(34, 32, 29),
    active_rh_white=(64, 60, 54),
    active_lh_white=(176, 168, 155),
    active_rh_black=(98, 92, 82),
    active_lh_black=(138, 130, 118),
    wave_idle=(210, 206, 197),
    wave_active=(36, 34, 31),
    pedal_idle=(226, 222, 214),
    pedal_active=(88, 82, 74),
)

PALETTE_MINERAL = Palette(
    bg=(243, 243, 239),
    bg_edge=(233, 234, 229),
    ink=(26, 32, 35),
    muted=(108, 116, 118),
    hairline=(209, 212, 208),
    beat_line=(232, 233, 229),
    bar_line=(218, 221, 217),
    rh_fill=(44, 58, 66),
    rh_dark=(30, 41, 48),
    rh_edge=(82, 98, 107),
    lh_fill=(146, 157, 153),
    lh_dark=(118, 130, 126),
    lh_edge=(174, 183, 180),
    white_key=(251, 251, 249),
    white_border=(204, 208, 204),
    black_key=(33, 40, 44),
    active_rh_white=(66, 84, 94),
    active_lh_white=(166, 177, 173),
    active_rh_black=(98, 117, 127),
    active_lh_black=(129, 141, 137),
    wave_idle=(204, 208, 204),
    wave_active=(44, 58, 66),
    pedal_idle=(219, 222, 218),
    pedal_active=(96, 110, 116),
)


@dataclass(frozen=True)
class PieceSpec:
    """Metadata and visual theme for one curated showcase piece."""

    id: str
    title: str
    subtitle: str
    style: ArrangementStyle
    difficulty: Difficulty
    tempo_bpm: float
    key_signature: str
    time_signature: str
    description: str
    palette: Palette
    poster_fraction: float
    lookahead_sec: float
    reverb_wet: float
    reverb_rt60: float
    arrangement: PianoArrangement
    video_crf: int = 21
    full_keyboard: bool = False


def _midi(note_name: str) -> int:
    """Convert scientific pitch like `C4`, `Bb4`, `F#5` to MIDI number."""
    if len(note_name) >= 2 and note_name[1] in ("#", "b"):
        pc_str, oct_str = note_name[:2], note_name[2:]
    else:
        pc_str, oct_str = note_name[:1], note_name[1:]
    return 12 * (int(oct_str) + 1) + _NOTE_NAMES[pc_str]


def _make_chord(
    start_beat: float,
    end_beat: float,
    symbol: str,
    root_name: str,
    quality: str,
    beat_sec: float,
    bass_name: str | None = None,
) -> ChordEvent:
    root_pc = _NOTE_NAMES[root_name]
    bass_pc = _NOTE_NAMES[bass_name] if bass_name else root_pc
    return ChordEvent(
        start=start_beat * beat_sec,
        end=end_beat * beat_sec,
        root_pc=root_pc,
        quality=quality,
        symbol=symbol,
        bass_pc=bass_pc,
    )


def _ev(
    pitch_name: str,
    start_beat: float,
    dur_beats: float,
    velocity: int,
    beat_sec: float,
    hand: str,
    micro_offset_sec: float = 0.0,
) -> NoteEvent:
    """Create a note event with optional subtle micro-timing kept well inside notation grid."""
    start = max(0.0, start_beat * beat_sec + micro_offset_sec)
    end = max(start + 0.06, (start_beat + dur_beats) * beat_sec + micro_offset_sec)
    return NoteEvent(
        pitch=_midi(pitch_name),
        start=start,
        end=end,
        velocity=max(20, min(122, int(velocity))),
        hand="RH" if hand == "RH" else "LH",
    )


def _arp_lh(
    pitches: list[str],
    start_beat: float,
    step_beats: float,
    beat_sec: float,
    velocities: list[int],
    hold_beats: float,
    pedal_end_beat: float,
    rubato_sec: float = 0.0,
) -> list[NoteEvent]:
    """Emit a sweeping voice-led LH arpeggio figure sustained cleanly beneath pedal."""
    notes: list[NoteEvent] = []
    for idx, p_name in enumerate(pitches):
        sb = start_beat + idx * step_beats
        vel = velocities[idx % len(velocities)]
        # Bass anchor gets subtle weight; upper inner tones shimmer softly.
        end_b = min(pedal_end_beat - 0.04, sb + hold_beats)
        dur_b = max(step_beats * 0.85, end_b - sb)
        # Keep micro-timing subtle (<= 0.018s) so Verovio stays spotless on the beat grid.
        offset = rubato_sec * math.sin(math.pi * (idx / max(1, len(pitches) - 1)))
        notes.append(_ev(p_name, sb, dur_b, vel, beat_sec, "LH", micro_offset_sec=offset))
    return notes


def _rh_stack(
    pitches: list[str],
    start_beat: float,
    dur_beats: float,
    top_vel: int,
    beat_sec: float,
    inner_drop: int = 16,
    roll_sec: float = 0.0,
) -> list[NoteEvent]:
    """Emit a voiced RH melody note or chord with soprano projection and optional soft roll."""
    out: list[NoteEvent] = []
    ordered = sorted(pitches, key=_midi)
    last_idx = len(ordered) - 1
    for i, p_name in enumerate(ordered):
        is_top = i == last_idx
        vel = top_vel if is_top else max(30, top_vel - inner_drop - (last_idx - 1 - i) * 4)
        # Tiny upward harp-like roll stays well inside the 0.03s onset-cluster window.
        offset = i * roll_sec if roll_sec > 0.0 else 0.0
        out.append(_ev(p_name, start_beat, dur_beats, vel, beat_sec, "RH", micro_offset_sec=offset))
    return out


def _ensure_unravel_transkun_midi() -> Path:
    """Locate or produce the `transkun` v2 MIDI transcription of Animenz's *Unravel*."""
    UNRAVEL_SRC_DIR.mkdir(parents=True, exist_ok=True)
    midi_out = UNRAVEL_SRC_DIR / "unravel_highlight_transkun.mid"
    if midi_out.exists() and midi_out.stat().st_size > 1000:
        return midi_out

    full_wav = UNRAVEL_SRC_DIR / "unravel_full.wav"
    if not full_wav.exists():
        webm_path = UNRAVEL_SRC_DIR / "unravel.webm"
        if not webm_path.exists():
            yt_dlp = shutil.which("yt-dlp")
            if not yt_dlp:
                raise RuntimeError("yt-dlp is required to fetch Unravel source audio.")
            subprocess.run(
                [
                    yt_dlp,
                    "--no-playlist",
                    "-f",
                    "bestaudio/best",
                    "-o",
                    str(webm_path),
                    UNRAVEL_URL,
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
                str(webm_path),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                str(full_wav),
            ],
            check=True,
        )

    clip_wav = UNRAVEL_SRC_DIR / "unravel_highlight.wav"
    data, sr = sf.read(str(full_wav), dtype="float32", always_2d=True)
    i0 = max(0, int(UNRAVEL_SLICE_START * sr))
    i1 = min(len(data), int(UNRAVEL_SLICE_END * sr))
    clip = data[i0:i1].copy()
    fade_out = min(len(clip), int(1.2 * sr))
    if fade_out > 1:
        curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out, dtype=np.float32)))
        clip[-fade_out:] *= curve[:, None]
    sf.write(str(clip_wav), clip, sr, subtype="PCM_16")

    transcribe_solo_piano_transkun(clip_wav, midi_out, device="auto")
    return midi_out


def _extract_pedal_events(pm: pretty_midi.PrettyMIDI) -> list[PedalEvent]:
    """Extract clean CC64 sustain pedal intervals from a PrettyMIDI object."""
    events: list[PedalEvent] = []
    for inst in pm.instruments:
        down_t: float | None = None
        last_val = 127
        for cc in sorted(inst.control_changes, key=lambda c: c.time):
            if cc.number != 64:
                continue
            t = max(0.0, float(cc.time))
            if cc.value >= 64 and down_t is None:
                down_t = t
                last_val = int(cc.value)
            elif cc.value < 64 and down_t is not None:
                if t > down_t + 0.04:
                    events.append(PedalEvent(start=down_t, end=t, value=last_val))
                down_t = None
        if down_t is not None:
            end_t = max(down_t + 0.2, pm.get_end_time())
            events.append(PedalEvent(start=down_t, end=end_t, value=last_val))
    events.sort(key=lambda e: e.start)
    return events


def _build_unravel_animenz() -> PieceSpec:
    """Build Track 1 from `transkun` v2 transcription of Animenz's *Unravel*."""
    transkun_midi = _ensure_unravel_transkun_midi()
    pm = pretty_midi.PrettyMIDI(str(transkun_midi))

    raw_notes: list[NoteEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            start = max(0.0, float(note.start))
            end = max(start + 0.04, float(note.end))
            raw_notes.append(
                NoteEvent(
                    pitch=clamp_piano_pitch(int(note.pitch)),
                    start=start,
                    end=end,
                    velocity=max(16, min(124, int(note.velocity))),
                    hand="RH",
                )
            )

    if not raw_notes:
        raise RuntimeError(f"No notes found in transkun MIDI: {transkun_midi}")

    first_onset = min(n.start for n in raw_notes)
    shift = max(0.0, first_onset - 0.35)
    shifted_notes = [
        n.model_copy(update={"start": n.start - shift, "end": n.end - shift}) for n in raw_notes
    ]
    pedals = [
        PedalEvent(start=max(0.0, p.start - shift), end=max(0.05, p.end - shift), value=p.value)
        for p in _extract_pedal_events(pm)
        if p.end > shift + 0.05
    ]

    # Retain 99.5% of Animenz's transcription (1,139 / 1,145 notes) while keeping strict 12-semitone playability.
    rh, lh = split_hands(shifted_notes, split_pitch=60, hysteresis=4)
    rh = enforce_hand_span(rh, max_span=12, keep_top=True)
    lh = enforce_hand_span(lh, max_span=12, keep_top=False)

    arrangement = PianoArrangement(
        metadata=SongMetadata(
            title="Unravel",
            artist="TK · Arr. Animenz (transkun v2)",
            source=UNRAVEL_URL,
        ),
        tempo_bpm=136.0,
        time_signature="4/4",
        key_signature="Gm",
        rh_notes=rh,
        lh_notes=lh,
        chords=[],
        pedal_events=pedals,
    )

    return PieceSpec(
        id="unravel-animenz",
        title="Unravel",
        subtitle="Tokyo Ghoul OP · Animenz Piano Version",
        style=ArrangementStyle.VIRTUOSO,
        difficulty=Difficulty.ADVANCED,
        tempo_bpm=136.0,
        key_signature="Gm",
        time_signature="4/4",
        description=(
            "Opening-to-chorus highlight transcribed from Animenz's public performance "
            "via transkun v2 (99.5% note retention, full velocity dynamics & CC64 pedaling), "
            "hand-split with piano-cover and re-synthesized on a grand piano."
        ),
        palette=PALETTE_CHARCOAL,
        poster_fraction=0.73,
        lookahead_sec=2.8,
        reverb_wet=0.16,
        reverb_rt60=1.85,
        arrangement=arrangement,
        video_crf=22,
        full_keyboard=True,
    )


def _build_nocturne_in_f() -> PieceSpec:
    """Concert-grade 16-bar Romantic ballad in F major (4/4, 74 BPM, ~54 s)."""
    bpm = 74.0
    bs = 60.0 / bpm

    # Rich harmonic plan: A (0-3), A' (4-7), B Climax (8-11), A'' & Coda (12-15).
    chord_plan: list[tuple[float, float, str, str, str, str | None]] = [
        (0, 4, "Fmaj9", "F", "maj7", "F"),
        (4, 8, "Cadd9/E", "C", "maj", "E"),
        (8, 12, "Dm11", "D", "m7", "D"),
        (12, 14, "Cm9", "C", "m7", "C"),
        (14, 16, "F9", "F", "7", "F"),
        (16, 20, "Bbmaj9", "Bb", "maj7", "Bb"),
        (20, 22, "Am7", "A", "m7", "A"),
        (22, 24, "D7b9", "D", "7", "D"),
        (24, 28, "Gm9", "G", "m7", "G"),
        (28, 30, "C13sus4", "C", "sus4", "C"),
        (30, 32, "C7", "C", "7", "C"),
        (32, 36, "Dm9", "D", "m7", "D"),
        (36, 40, "Bbmaj7#11", "Bb", "maj7", "Bb"),
        (40, 42, "Gm9", "G", "m7", "G"),
        (42, 44, "A7/C#", "A", "7", "C#"),
        (44, 46, "Dm9", "D", "m7", "D"),
        (46, 48, "C9", "C", "7", "C"),
        (48, 52, "Fmaj9/A", "F", "maj7", "A"),
        (52, 56, "Bbmaj9", "Bb", "maj7", "Bb"),
        (56, 58, "Gm11", "G", "m7", "G"),
        (58, 60, "C9sus4", "C", "sus4", "C"),
        (60, 64, "Fmaj9", "F", "maj7", "F"),
    ]
    chords = [_make_chord(s, e, sym, r, q, bs, bass) for s, e, sym, r, q, bass in chord_plan]

    lh: list[NoteEvent] = []
    rh: list[NoteEvent] = []

    # ---- SECTION A (Bars 0-3, pp -> mp): Intimate descending-bass nocturne ----
    lh += _arp_lh(
        ["F2", "C3", "G3", "A3", "C4", "A3", "G3", "C3"],
        0,
        0.5,
        bs,
        [54, 42, 46, 50],
        1.8,
        4,
        0.008,
    )
    rh += _rh_stack(["F4", "A4"], 0.0, 1.5, 68, bs, inner_drop=18, roll_sec=0.008)
    rh += _rh_stack(["C5"], 1.5, 0.5, 62, bs)
    rh += _rh_stack(["G4", "E5"], 2.0, 1.0, 74, bs, inner_drop=18)
    rh += _rh_stack(["D5"], 3.0, 0.5, 66, bs)
    rh += _rh_stack(["C5"], 3.5, 0.5, 60, bs)

    lh += _arp_lh(
        ["E2", "C3", "D3", "G3", "C4", "G3", "E3", "C3"],
        4,
        0.5,
        bs,
        [54, 42, 48, 46],
        1.8,
        8,
        0.008,
    )
    rh += _rh_stack(["G4", "D5"], 4.0, 1.5, 72, bs, inner_drop=18)
    rh += _rh_stack(["C5"], 5.5, 0.5, 64, bs)
    rh += _rh_stack(["E4", "B4"], 6.0, 1.0, 68, bs, inner_drop=16)
    rh += _rh_stack(["C5"], 7.0, 0.5, 66, bs)
    rh += _rh_stack(["D5"], 7.5, 0.5, 68, bs)

    lh += _arp_lh(
        ["D2", "A2", "E3", "F3", "A3", "G3", "F3", "C3"], 8, 0.5, bs, [56, 44, 48, 52], 1.8, 12
    )
    rh += _rh_stack(["A4", "F5"], 8.0, 1.5, 78, bs, inner_drop=18, roll_sec=0.007)
    rh += _rh_stack(["E5"], 9.5, 0.5, 68, bs)
    rh += _rh_stack(["F4", "D5"], 10.0, 1.0, 72, bs, inner_drop=18)
    rh += _rh_stack(["C5"], 11.0, 0.5, 66, bs)
    rh += _rh_stack(["A4"], 11.5, 0.5, 62, bs)

    # Bar 3: secondary ii-V/IV (Cm9 -> F9) warming into Bbmaj9
    lh += _arp_lh(["C2", "G2", "Bb2", "D3", "Eb3", "G3"], 12, 0.333, bs, [58, 46, 50], 1.4, 14)
    lh += _arp_lh(["F2", "C3", "Eb3", "G3", "A3", "C4"], 14, 0.333, bs, [60, 48, 54], 1.4, 16)
    rh += _rh_stack(["G4", "D5"], 12.0, 1.0, 74, bs, inner_drop=16)
    rh += _rh_stack(["Bb4", "Eb5"], 13.0, 1.0, 78, bs, inner_drop=16)
    rh += _rh_stack(["A4", "F5"], 14.0, 1.0, 80, bs, inner_drop=18)
    rh += _rh_stack(["Eb5"], 15.0, 0.5, 72, bs)
    rh += _rh_stack(["D5"], 15.5, 0.5, 68, bs)

    # ---- SECTION A' (Bars 4-7, mp -> mf): Harmonized 6ths, inner voice & cadenza run ----
    lh += _arp_lh(
        ["Bb1", "F2", "C3", "D3", "F3", "A3", "C4", "A3"], 16, 0.5, bs, [62, 50, 54, 58], 1.9, 20
    )
    rh += _rh_stack(["D4", "D5"], 16.0, 1.0, 78, bs, inner_drop=18, roll_sec=0.008)
    rh += _rh_stack(["F4", "F5"], 17.0, 1.0, 82, bs, inner_drop=18)
    rh += _rh_stack(["C5", "A5"], 18.0, 1.5, 88, bs, inner_drop=20, roll_sec=0.008)
    rh += _rh_stack(["Bb4", "G5"], 19.5, 0.5, 76, bs, inner_drop=18)

    # Bar 5: Am7 -> D7b9 (chromatic F# + Eb pull!)
    lh += _arp_lh(["A2", "E3", "G3", "C4", "B3", "G3"], 20, 0.333, bs, [60, 48, 52], 1.4, 22)
    lh += _arp_lh(["D2", "A2", "F#3", "C4", "Eb4", "C4"], 22, 0.333, bs, [64, 52, 58], 1.4, 24)
    rh += _rh_stack(["C5", "G5"], 20.0, 1.0, 82, bs, inner_drop=18)
    rh += _rh_stack(["B4", "E5"], 21.0, 1.0, 76, bs, inner_drop=18)
    rh += _rh_stack(["A4", "F#5"], 22.0, 1.0, 84, bs, inner_drop=18)
    rh += _rh_stack(["C5", "Eb5"], 23.0, 0.5, 76, bs, inner_drop=16)
    rh += _rh_stack(["D5"], 23.5, 0.5, 74, bs)

    # Bar 6: Gm9 with singing inner alto voice
    lh += _arp_lh(
        ["G2", "D3", "A3", "Bb3", "D4", "A3", "F3", "D3"], 24, 0.5, bs, [62, 50, 54, 58], 1.8, 28
    )
    rh += _rh_stack(["Bb4", "D5", "G5"], 24.0, 1.5, 86, bs, inner_drop=18, roll_sec=0.008)
    rh += _rh_stack(["A4", "F5"], 25.5, 0.5, 78, bs, inner_drop=18)
    rh += _rh_stack(["Bb4", "D5"], 26.0, 1.0, 76, bs, inner_drop=16)
    rh += _rh_stack(["A4"], 27.0, 0.5, 68, bs)
    rh += _rh_stack(["G4"], 27.5, 0.5, 64, bs)

    # Bar 7: C13sus4 -> C7 swell with sparkling cascading 16th-note pickup into climax!
    lh += _arp_lh(["C2", "G2", "Bb2", "F3", "A3", "G3"], 28, 0.333, bs, [66, 54, 58], 1.5, 30)
    lh += _arp_lh(["C2", "G2", "C3", "E3", "Bb3", "G3"], 30, 0.333, bs, [72, 60, 66], 1.5, 32)
    rh += _rh_stack(["A4", "F5"], 28.0, 1.5, 84, bs, inner_drop=18)
    rh += _rh_stack(["Bb4", "E5"], 29.5, 0.5, 80, bs, inner_drop=18)
    # 16th-note climbing run leading directly into the f/ff climax octave
    run_notes = ["G4", "Bb4", "C5", "E5", "G5", "Bb5", "C6", "E6"]
    for i, p_name in enumerate(run_notes):
        rh.append(_ev(p_name, 30.0 + i * 0.25, 0.30, 68 + i * 4, bs, "RH"))

    # ---- SECTION B — CLIMAX (Bars 8-11, f -> ff): Octave melody & sweeping 16th LH waves ----
    lh += _arp_lh(
        ["D2", "A2", "D3", "E3", "F3", "A3", "D4", "E4", "F4", "D4", "A3", "F3"],
        32,
        0.333,
        bs,
        [82, 64, 68, 72, 76, 70],
        1.4,
        36,
    )
    rh += _rh_stack(["F4", "A4", "F5"], 32.0, 1.5, 102, bs, inner_drop=18, roll_sec=0.006)
    rh += _rh_stack(["E4", "E5"], 33.5, 0.5, 90, bs, inner_drop=14)
    rh += _rh_stack(["A4", "D5", "A5"], 34.0, 1.0, 106, bs, inner_drop=18)
    rh += _rh_stack(["G4", "G5"], 35.0, 0.5, 94, bs, inner_drop=14)
    rh += _rh_stack(["F4", "F5"], 35.5, 0.5, 92, bs, inner_drop=14)

    # Bar 9: Radiant Lydian Bbmaj7#11 (E-natural sparkle!)
    lh += _arp_lh(
        ["Bb1", "F2", "Bb2", "D3", "E3", "A3", "D4", "E4", "D4", "A3", "F3", "D3"],
        36,
        0.333,
        bs,
        [86, 66, 70, 76, 80, 72],
        1.4,
        40,
    )
    rh += _rh_stack(["Bb4", "D5", "Bb5"], 36.0, 1.5, 110, bs, inner_drop=18, roll_sec=0.006)
    rh += _rh_stack(["A4", "A5"], 37.5, 0.5, 98, bs, inner_drop=14)
    rh += _rh_stack(["G4", "E5", "G5"], 38.0, 1.0, 104, bs, inner_drop=18)
    rh += _rh_stack(["F4", "F5"], 39.0, 0.5, 94, bs, inner_drop=14)
    rh += _rh_stack(["D4", "D5"], 39.5, 0.5, 88, bs, inner_drop=14)

    # Bar 10: Gm9 -> A7/C# (passionate harmonic tension)
    lh += _arp_lh(["G2", "D3", "A3", "Bb3", "D4", "G4"], 40, 0.333, bs, [82, 66, 70], 1.4, 42)
    lh += _arp_lh(["C#2", "A2", "E3", "G3", "A3", "E4"], 42, 0.333, bs, [84, 68, 72], 1.4, 44)
    rh += _rh_stack(["D4", "Bb4", "D5"], 40.0, 1.0, 98, bs, inner_drop=18)
    rh += _rh_stack(["F4", "F5"], 41.0, 1.0, 100, bs, inner_drop=18)
    rh += _rh_stack(["E4", "C#5", "E5"], 42.0, 1.0, 104, bs, inner_drop=18)
    rh += _rh_stack(["G4", "G5"], 43.0, 0.5, 96, bs, inner_drop=14)
    rh += _rh_stack(["F4", "F5"], 43.5, 0.5, 92, bs, inner_drop=14)

    # Bar 11: Dm9 -> C9 with passionate descending cascade back to serenity
    lh += _arp_lh(["D2", "A2", "E3", "F3", "A3", "D4"], 44, 0.333, bs, [78, 62, 66], 1.4, 46)
    lh += _arp_lh(["C2", "G2", "Bb2", "D3", "E3", "G3"], 46, 0.333, bs, [74, 58, 62], 1.5, 48)
    rh += _rh_stack(["A4", "D5", "F5"], 44.0, 1.5, 96, bs, inner_drop=18)
    rh += _rh_stack(["E5"], 45.5, 0.5, 84, bs)
    desc_run = ["G5", "F5", "E5", "D5", "C5", "Bb4", "A4", "G4"]
    for i, p_name in enumerate(desc_run):
        rh.append(_ev(p_name, 46.0 + i * 0.25, 0.32, 82 - i * 4, bs, "RH"))

    # ---- SECTION A'' & CODA (Bars 12-15, mp -> p -> ppp): Luminous echo & dissolving bell ----
    lh += _arp_lh(
        ["A2", "F3", "G3", "C4", "E4", "C4", "G3", "F3"], 48, 0.5, bs, [54, 42, 46, 50], 1.8, 52
    )
    rh += _rh_stack(["A4", "C5", "F5"], 48.0, 1.5, 74, bs, inner_drop=18, roll_sec=0.010)
    rh += _rh_stack(["E5"], 49.5, 0.5, 64, bs)
    rh += _rh_stack(["G4", "D5"], 50.0, 1.0, 68, bs, inner_drop=16)
    rh += _rh_stack(["C5"], 51.0, 1.0, 60, bs)

    lh += _arp_lh(
        ["Bb1", "F2", "C3", "D3", "F3", "A3", "D4", "A3"], 52, 0.5, bs, [52, 40, 44, 48], 1.9, 56
    )
    rh += _rh_stack(["F4", "D5"], 52.0, 1.5, 68, bs, inner_drop=18, roll_sec=0.010)
    rh += _rh_stack(["A4", "F5"], 53.5, 0.5, 64, bs, inner_drop=16)
    rh += _rh_stack(["G4", "E5"], 54.0, 1.0, 64, bs, inner_drop=16)
    rh += _rh_stack(["C5"], 55.0, 1.0, 56, bs)

    lh += _arp_lh(["G2", "D3", "A3", "Bb3", "C4", "D4"], 56, 0.333, bs, [48, 38, 42], 1.5, 58)
    lh += _arp_lh(["C2", "G2", "Bb2", "D3", "F3", "G3"], 58, 0.333, bs, [46, 36, 40], 1.7, 60)
    rh += _rh_stack(["F4", "Bb4", "D5"], 56.0, 1.5, 62, bs, inner_drop=16, roll_sec=0.012)
    rh += _rh_stack(["C5"], 57.5, 0.5, 52, bs)
    rh += _rh_stack(["F4", "Bb4", "E5"], 58.0, 1.0, 58, bs, inner_drop=16, roll_sec=0.012)
    rh += _rh_stack(["E4", "C5"], 59.0, 1.0, 48, bs, inner_drop=14)

    # Bar 15: Wide serene ppp rolled Fmaj9 chord ascending into silence
    final_lh = ["F2", "C3", "G3", "A3", "C4"]
    for i, p_name in enumerate(final_lh):
        lh.append(_ev(p_name, 60.0 + i * 0.25, 4.0 - i * 0.25, 48 - i * 3, bs, "LH"))
    final_rh = ["E4", "G4", "A4", "C5", "F5", "A5"]
    for i, p_name in enumerate(final_rh):
        rh.append(_ev(p_name, 61.25 + i * 0.25, 2.75 - i * 0.25, 50 - i * 3, bs, "RH"))

    arranger = PianoArranger()
    arr = arranger.refine_piano(
        rh_notes=rh,
        lh_notes=lh,
        tempo_bpm=bpm,
        time_signature="4/4",
        key_signature="F",
        options=ConversionOptions(
            style=ArrangementStyle.BALLAD,
            difficulty=Difficulty.ADVANCED,
            max_hand_span=12,
        ),
        metadata=SongMetadata(
            title="Nocturne in F",
            artist="piano-cover Concert Arrangement",
            source="scripts/generate_showcase.py",
        ),
        chords=chords,
    )

    return PieceSpec(
        id="nocturne-in-f",
        title="Nocturne in F",
        subtitle="Romantic Concert Ballad",
        style=ArrangementStyle.BALLAD,
        difficulty=Difficulty.ADVANCED,
        tempo_bpm=bpm,
        key_signature="F",
        time_signature="4/4",
        description=(
            "Sixteen-bar concert nocturne in F major featuring extended maj9/m11 harmonies, "
            "secondary dominants, sweeping rolled LH waves, octave climax, and cascading cadenza runs."
        ),
        palette=PALETTE_ALABASTER,
        poster_fraction=0.58,
        lookahead_sec=3.2,
        reverb_wet=0.19,
        reverb_rt60=2.05,
        arrangement=arr,
        video_crf=21,
    )


def _build_still_water() -> PieceSpec:
    """Impressionist/minimalist 20-bar concert prelude in D major (3/4, 72 BPM, ~52 s)."""
    bpm = 72.0
    bs = 60.0 / bpm

    # Section map (3 beats/bar):
    # Intro (0-3), Ripples A (4-7), Bloom B (8-11), Shimmer Climax C (12-15), Coda (16-19).
    chord_plan: list[tuple[float, float, str, str, str, str | None]] = [
        (0, 3, "Dmaj9", "D", "maj7", "D"),
        (3, 6, "Gmaj7#11/B", "G", "maj7", "B"),
        (6, 9, "Em11", "E", "m7", "E"),
        (9, 12, "A13sus4", "A", "sus4", "A"),
        (12, 15, "Dadd9", "D", "maj", "D"),
        (15, 18, "A/C#", "A", "maj", "C#"),
        (18, 21, "Bm9", "B", "m7", "B"),
        (21, 24, "Dmaj9/A", "D", "maj7", "A"),
        (24, 27, "Gmaj9", "G", "maj7", "G"),
        (27, 29, "F#m11", "F#", "m7", "F#"),
        (29, 30, "F#7", "F#", "7", "F#"),
        (30, 33, "Bm9", "B", "m7", "B"),
        (33, 34.5, "E9/G#", "E", "7", "G#"),
        (34.5, 36, "A9sus4", "A", "sus4", "A"),
        (36, 39, "Dmaj9", "D", "maj7", "D"),
        (39, 42, "Bbmaj7#11", "Bb", "maj7", "Bb"),
        (42, 44, "Gmaj9", "G", "maj7", "G"),
        (44, 45, "A11", "A", "7", "A"),
        (45, 46.5, "F#m7", "F#", "m7", "F#"),
        (46.5, 48, "Bm9", "B", "m7", "B"),
        (48, 51, "Em11", "E", "m7", "E"),
        (51, 54, "Gmaj9/A", "G", "maj7", "A"),
        (54, 57, "Dadd9/F#", "D", "maj", "F#"),
        (57, 60, "Dmaj9", "D", "maj7", "D"),
    ]
    chords = [_make_chord(s, e, sym, r, q, bs, bass) for s, e, sym, r, q, bass in chord_plan]

    lh: list[NoteEvent] = []
    rh: list[NoteEvent] = []

    # ---- INTRO (Bars 0-3, pp): Spacious Lydian mist ----
    lh += _arp_lh(["D2", "A2", "E3", "F#3", "C#4", "F#3"], 0, 0.5, bs, [48, 38, 42], 2.0, 3, 0.010)
    rh += _rh_stack(["A4", "F#5"], 0.0, 2.0, 62, bs, inner_drop=16, roll_sec=0.012)
    rh += _rh_stack(["E5"], 2.0, 1.0, 56, bs)

    lh += _arp_lh(["B2", "F#3", "C#4", "D4", "A3", "F#3"], 3, 0.5, bs, [48, 38, 42], 2.0, 6, 0.010)
    rh += _rh_stack(["B4", "D5"], 3.0, 1.5, 62, bs, inner_drop=16)
    rh += _rh_stack(["F#5"], 4.5, 1.5, 66, bs)

    lh += _arp_lh(["E2", "B2", "F#3", "G3", "D4", "B3"], 6, 0.5, bs, [48, 36, 40], 2.0, 9, 0.010)
    rh += _rh_stack(["G4", "E5"], 6.0, 2.0, 64, bs, inner_drop=16)
    rh += _rh_stack(["D5"], 8.0, 1.0, 56, bs)

    lh += _arp_lh(["A2", "E3", "G3", "B3", "D4", "F#4"], 9, 0.5, bs, [50, 38, 44], 2.0, 12, 0.010)
    rh += _rh_stack(["B4", "D5"], 9.0, 1.5, 64, bs, inner_drop=16)
    rh += _rh_stack(["C#5"], 10.5, 1.5, 58, bs)

    # ---- SECTION A — RIPPLES (Bars 4-7, mp): Flowing ostinato + inner counter-melody ----
    lh += _arp_lh(["D2", "A2", "E3", "F#3", "A3", "E3"], 12, 0.5, bs, [54, 42, 46, 50], 1.8, 15)
    rh += _rh_stack(["A4", "F#5"], 12.0, 1.0, 72, bs, inner_drop=16)
    rh += _rh_stack(["A5"], 13.0, 1.5, 78, bs)
    rh += _rh_stack(["E5"], 14.5, 0.5, 64, bs)

    lh += _arp_lh(["C#2", "A2", "E3", "F#3", "A3", "E3"], 15, 0.5, bs, [54, 42, 46, 50], 1.8, 18)
    rh += _rh_stack(["A4", "E5"], 15.0, 1.5, 74, bs, inner_drop=16)
    rh += _rh_stack(["F#5"], 16.5, 0.5, 66, bs)
    rh += _rh_stack(["E5"], 17.0, 1.0, 64, bs)

    lh += _arp_lh(["B1", "F#2", "C#3", "D3", "F#3", "A3"], 18, 0.5, bs, [56, 44, 48, 52], 1.9, 21)
    rh += _rh_stack(["D4", "D5"], 18.0, 1.0, 72, bs, inner_drop=18)
    rh += _rh_stack(["F#4", "F#5"], 19.0, 1.0, 76, bs, inner_drop=18)
    rh += _rh_stack(["C#5", "E5"], 20.0, 1.0, 68, bs, inner_drop=16)

    lh += _arp_lh(["A2", "E3", "F#3", "A3", "C#4", "E4"], 21, 0.5, bs, [56, 44, 48, 52], 1.9, 24)
    rh += _rh_stack(["F#4", "D5"], 21.0, 1.5, 74, bs, inner_drop=18)
    rh += _rh_stack(["C#5"], 22.5, 0.5, 64, bs)
    rh += _rh_stack(["B4"], 23.0, 1.0, 60, bs)

    # ---- SECTION B — BLOOM (Bars 8-11, mf -> f): 2-octave ripples & secondary dominant ----
    lh += _arp_lh(
        ["G2", "D3", "A3", "B3", "D4", "F#4", "D4", "B3", "A3"],
        24,
        0.333,
        bs,
        [64, 50, 54, 58, 62],
        1.5,
        27,
    )
    rh += _rh_stack(["B4", "F#5"], 24.0, 1.5, 84, bs, inner_drop=18, roll_sec=0.008)
    rh += _rh_stack(["G5"], 25.5, 0.5, 74, bs)
    rh += _rh_stack(["A4", "F#5"], 26.0, 1.0, 80, bs, inner_drop=18)

    # Bar 9: F#m11 -> F#7 (chromatic A# pull!)
    lh += _arp_lh(["F#2", "C#3", "G#3", "A3", "E4", "A3"], 27, 0.333, bs, [66, 52, 56], 1.4, 29)
    lh += _arp_lh(["F#2", "C#3", "A#3", "E4"], 29, 0.25, bs, [68, 56, 62], 1.0, 30)
    rh += _rh_stack(["A4", "E5"], 27.0, 1.0, 82, bs, inner_drop=18)
    rh += _rh_stack(["G#4", "F#5"], 28.0, 1.0, 86, bs, inner_drop=18)
    rh += _rh_stack(["A#4", "E5"], 29.0, 1.0, 84, bs, inner_drop=16)

    # Bar 10: Poignant Bm9 arrival in warm octaves
    lh += _arp_lh(
        ["B1", "F#2", "B2", "C#3", "D3", "F#3", "A3", "D4", "A3"],
        30,
        0.333,
        bs,
        [72, 56, 60, 64, 68],
        1.5,
        33,
    )
    rh += _rh_stack(["F#4", "F#5"], 30.0, 1.5, 92, bs, inner_drop=16, roll_sec=0.007)
    rh += _rh_stack(["E4", "E5"], 31.5, 0.5, 80, bs, inner_drop=14)
    rh += _rh_stack(["D4", "D5"], 32.0, 1.0, 84, bs, inner_drop=14)

    # Bar 11: E9/G# -> A9sus4 shimmering lift into climax
    lh += _arp_lh(["G#2", "E3", "F#3", "B3", "D4", "E4"], 33, 0.25, bs, [70, 56, 62], 1.3, 34.5)
    lh += _arp_lh(["A2", "E3", "G3", "B3", "D4", "E4"], 34.5, 0.25, bs, [74, 60, 66], 1.4, 36)
    rh += _rh_stack(["B4", "G#5"], 33.0, 1.0, 88, bs, inner_drop=16)
    rh += _rh_stack(["F#5"], 34.0, 0.5, 78, bs)
    rh += _rh_stack(["B4", "E5", "A5"], 34.5, 1.5, 94, bs, inner_drop=18, roll_sec=0.007)

    # ---- SECTION C — SHIMMER CLIMAX (Bars 12-15, f -> ff): Glass/Sakamoto cascading water ----
    lh += _arp_lh(
        ["D2", "A2", "D3", "E3", "F#3", "A3", "C#4", "E4", "F#4", "E4", "C#4", "A3"],
        36,
        0.25,
        bs,
        [82, 62, 66, 70, 74, 78],
        1.2,
        39,
    )
    rh += _rh_stack(["A4", "F#5", "A5"], 36.0, 1.0, 106, bs, inner_drop=18, roll_sec=0.006)
    rh += _rh_stack(["F#4", "F#5"], 37.0, 1.0, 98, bs, inner_drop=16)
    rh += _rh_stack(["E4", "E5"], 38.0, 1.0, 94, bs, inner_drop=16)

    # Bar 13: Dramatic borrowed Bbmaj7#11 (pure Sakamoto / Ghibli wonder!)
    lh += _arp_lh(
        ["Bb1", "F2", "Bb2", "D3", "E3", "A3", "D4", "E4", "F4", "E4", "D4", "A3"],
        39,
        0.25,
        bs,
        [86, 66, 70, 76, 80, 72],
        1.2,
        42,
    )
    rh += _rh_stack(["Bb4", "D5", "Bb5"], 39.0, 1.5, 108, bs, inner_drop=18, roll_sec=0.006)
    rh += _rh_stack(["A4", "A5"], 40.5, 0.5, 96, bs, inner_drop=14)
    rh += _rh_stack(["G4", "E5", "G5"], 41.0, 1.0, 102, bs, inner_drop=16)

    # Bar 14: Gmaj9 -> A11 wide expansive cadence
    lh += _arp_lh(
        ["G2", "D3", "A3", "B3", "F#4", "B3", "A3", "D3"], 42, 0.25, bs, [80, 62, 68, 72], 1.2, 44
    )
    lh += _arp_lh(["A2", "E3", "G3", "D4"], 44, 0.25, bs, [78, 64, 68, 66], 1.1, 45)
    rh += _rh_stack(["B4", "F#5"], 42.0, 1.5, 96, bs, inner_drop=18)
    rh += _rh_stack(["G5"], 43.5, 0.5, 86, bs)
    rh += _rh_stack(["D5", "E5"], 44.0, 1.0, 88, bs, inner_drop=16)

    # Bar 15: F#m7 -> Bm9 with crystalline descending 16th-note harp cascade
    lh += _arp_lh(["F#2", "C#3", "A3", "E4", "A3", "C#3"], 45, 0.25, bs, [72, 56, 62], 1.2, 46.5)
    lh += _arp_lh(["B1", "F#2", "D3", "A3", "D4", "F#3"], 46.5, 0.25, bs, [68, 52, 58], 1.3, 48)
    cascade = ["A5", "F#5", "E5", "D5", "C#5", "B4", "A4", "F#4", "E4", "D4", "C#4", "B3"]
    for i, p_name in enumerate(cascade):
        rh.append(_ev(p_name, 45.0 + i * 0.25, 0.40, 82 - i * 3, bs, "RH"))

    # ---- CODA — STILLNESS (Bars 16-19, p -> ppp): Dissolving water reflections ----
    lh += _arp_lh(["E2", "B2", "F#3", "G3", "D4"], 48, 0.5, bs, [50, 38, 42], 2.2, 51, 0.012)
    rh += _rh_stack(["G4", "D5"], 48.0, 2.0, 62, bs, inner_drop=16, roll_sec=0.012)
    rh += _rh_stack(["B4"], 50.0, 1.0, 52, bs)

    lh += _arp_lh(["A2", "G3", "A3", "B3", "F#4"], 51, 0.5, bs, [48, 36, 40], 2.2, 54, 0.012)
    rh += _rh_stack(["A4", "F#5"], 51.0, 1.5, 60, bs, inner_drop=16, roll_sec=0.012)
    rh += _rh_stack(["E5"], 52.5, 1.5, 52, bs)

    lh += _arp_lh(["F#2", "D3", "E3", "A3", "D4"], 54, 0.5, bs, [46, 34, 38], 2.2, 57, 0.012)
    rh += _rh_stack(["F#4", "D5"], 54.0, 1.5, 56, bs, inner_drop=14, roll_sec=0.012)
    rh += _rh_stack(["C#5"], 55.5, 1.5, 48, bs)

    # Bar 19: High glassy pianissimo bell harmonics drifting into silence
    final_lh = ["D2", "A2", "E3", "F#3"]
    for i, p_name in enumerate(final_lh):
        lh.append(_ev(p_name, 57.0 + i * 0.25, 3.0 - i * 0.25, 44 - i * 3, bs, "LH"))
    final_rh = ["A4", "C#5", "E5", "F#5", "A5", "E6"]
    for i, p_name in enumerate(final_rh):
        rh.append(_ev(p_name, 58.0 + i * 0.25, 2.0 - i * 0.15, 46 - i * 3, bs, "RH"))

    arranger = PianoArranger()
    arr = arranger.refine_piano(
        rh_notes=rh,
        lh_notes=lh,
        tempo_bpm=bpm,
        time_signature="3/4",
        key_signature="D",
        options=ConversionOptions(
            style=ArrangementStyle.MINIMAL,
            difficulty=Difficulty.ADVANCED,
            max_hand_span=12,
        ),
        metadata=SongMetadata(
            title="Still Water",
            artist="piano-cover Concert Arrangement",
            source="scripts/generate_showcase.py",
        ),
        chords=chords,
    )

    return PieceSpec(
        id="still-water",
        title="Still Water",
        subtitle="Impressionist Minimalist Prelude",
        style=ArrangementStyle.MINIMAL,
        difficulty=Difficulty.ADVANCED,
        tempo_bpm=bpm,
        key_signature="D",
        time_signature="3/4",
        description=(
            "Twenty-bar D-major prelude in 3/4 time weaving Lydian #11 voicings, "
            "a borrowed Bbmaj7#11 shimmer climax, cascading 16th-note ripples, and bell-like harmonics."
        ),
        palette=PALETTE_MINERAL,
        poster_fraction=0.66,
        lookahead_sec=3.4,
        reverb_wet=0.23,
        reverb_rt60=2.35,
        arrangement=arr,
        video_crf=21,
    )


def _apply_recital_hall_reverb(
    wav_in: Path,
    wav_out: Path,
    wet: float = 0.16,
    rt60: float = 1.8,
    tail_sec: float = 2.0,
) -> float:
    """Apply subtle stereo concert-hall convolution reverb and gentle mastering normalization."""
    data, sr = sf.read(str(wav_in), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)

    data = data - np.mean(data, axis=0, keepdims=True)
    pad_samples = int(sr * tail_sec)
    padded = np.vstack([data, np.zeros((pad_samples, 2), dtype=np.float32)])

    energy = np.max(np.abs(padded), axis=1)
    active_idx = np.flatnonzero(energy > 1e-4)
    if len(active_idx) > 0:
        keep_end = min(len(padded), int(active_idx[-1]) + int(sr * min(1.8, tail_sec)))
        padded = padded[:keep_end]

    rng = np.random.default_rng(42)
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(0.4, rt60))
    ir = np.zeros((ir_len, 2), dtype=np.float32)

    early_taps = [
        (0.011, 0.34, 0.22),
        (0.019, 0.18, 0.31),
        (0.029, 0.24, 0.16),
        (0.041, 0.15, 0.21),
        (0.058, 0.11, 0.14),
    ]
    for delay_s, g_l, g_r in early_taps:
        idx = int(delay_s * sr)
        if idx < ir_len:
            ir[idx, 0] += g_l
            ir[idx, 1] += g_r

    lp = butter(2, 4200.0, btype="low", fs=sr, output="sos")
    for ch in range(2):
        noise = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.032
        noise[: int(0.018 * sr)] *= np.linspace(0.0, 1.0, int(0.018 * sr))
        ir[:, ch] += sosfilt(lp, noise).astype(np.float32)

    ir_norm = float(np.sqrt(np.mean(np.sum(ir**2, axis=0))))
    if ir_norm > 1e-6:
        ir /= ir_norm

    wet_sig = np.zeros_like(padded)
    for ch in range(2):
        wet_sig[:, ch] = fftconvolve(padded[:, ch], ir[:, ch], mode="full")[: len(padded)]

    blended = (1.0 - wet) * padded + wet * wet_sig

    fade_n = min(len(blended), int(0.9 * sr))
    if fade_n > 1:
        fade_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        blended[-fade_n:] *= fade_curve[:, None]

    peak = float(np.max(np.abs(blended)))
    target_peak = 10.0 ** (-1.5 / 20.0)
    if peak > 1e-6:
        blended *= target_peak / peak

    sf.write(str(wav_out), blended, sr, subtype="PCM_16")
    return float(len(blended) / sr)


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            return ImageFont.truetype(str(p), size)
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
) -> tuple[dict[int, tuple[int, int, bool]], float]:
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
    return layout, white_w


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
    spec: PieceSpec,
    key_layout: dict[int, tuple[int, int, bool]],
    duration_sec: float,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    pal = spec.palette
    canvas = _make_radial_background(pal)
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (MARGIN_X, 31),
        spec.title,
        font=fonts["serif_title"],
        fill=pal.ink,
        anchor="la",
    )
    _draw_tracked_text(
        draw,
        (MARGIN_X + 1, 74),
        spec.subtitle.upper(),
        font=fonts["sans_sub"],
        fill=pal.muted,
        tracking=2.0,
        anchor="la",
    )

    key_label = _KEY_DISPLAY.get(spec.key_signature, spec.key_signature.upper())
    meta_top = f"{key_label}  ·  {spec.time_signature}  ·  {int(round(spec.tempo_bpm))} BPM"
    meta_bot = f"{spec.style.value.upper()}  ·  {spec.difficulty.value.upper()}"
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
    spec: PieceSpec,
    ordered_notes: list[NoteEvent],
    static_canvas: Image.Image,
    bg_fade_strip: np.ndarray,
    top_fade_alpha: np.ndarray,
    key_layout: dict[int, tuple[int, int, bool]],
    waveform_bars: np.ndarray,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    pal = spec.palette
    arr = spec.arrangement
    lookahead = spec.lookahead_sec
    roll_h = ROLL_BOTTOM - STAGE_TOP
    t_top = t_now + lookahead

    img = static_canvas.copy()
    draw = ImageDraw.Draw(img)

    beat_sec = 60.0 / max(20.0, arr.tempo_bpm)
    try:
        beats_per_bar = int(arr.time_signature.split("/")[0])
    except Exception:
        beats_per_bar = 4
    first_beat = max(0, int(math.floor(t_now / beat_sec)))
    last_beat = int(math.ceil(t_top / beat_sec))
    for b_idx in range(first_beat, last_beat + 1):
        b_time = b_idx * beat_sec
        if b_time < t_now or b_time > t_top:
            continue
        y = ROLL_BOTTOM - int(round(((b_time - t_now) / lookahead) * roll_h))
        if STAGE_TOP <= y < ROLL_BOTTOM:
            col = pal.bar_line if (b_idx % beats_per_bar) == 0 else pal.beat_line
            draw.line([(MARGIN_X, y), (VIDEO_WIDTH - MARGIN_X, y)], fill=col, width=1)

    active_pitches: dict[int, str] = {}
    for note in ordered_notes:
        if note.start > t_top:
            break
        if note.end < t_now - 0.02 or note.pitch not in key_layout:
            continue
        x0, x1, is_black = key_layout[note.pitch]
        y_bot = ROLL_BOTTOM - int(round(((note.start - t_now) / lookahead) * roll_h))
        y_top = ROLL_BOTTOM - int(round(((note.end - t_now) / lookahead) * roll_h))
        y0 = max(STAGE_TOP, min(ROLL_BOTTOM - 2, y_top))
        y1 = max(STAGE_TOP, min(ROLL_BOTTOM - 2, y_bot))
        if y1 <= y0:
            y1 = min(ROLL_BOTTOM - 2, y0 + 3)

        inset = 2 if (x1 - x0) >= 14 else 1
        rx0 = x0 + inset
        rx1 = max(rx0 + 2, x1 - inset)

        if note.hand == "RH":
            fill = pal.rh_dark if is_black else pal.rh_fill
            edge = pal.rh_edge
        else:
            fill = pal.lh_dark if is_black else pal.lh_fill
            edge = pal.lh_edge

        is_active = note.start <= t_now <= note.end
        radius = min(4, max(1, (rx1 - rx0) // 3))
        draw.rounded_rectangle(
            [rx0, y0, rx1, y1],
            radius=radius,
            fill=fill,
            outline=edge if is_active else None,
            width=1 if is_active else 0,
        )

        if is_active:
            active_pitches[note.pitch] = note.hand
            draw.rectangle([rx0, ROLL_BOTTOM - 4, rx1, ROLL_BOTTOM - 1], fill=edge)

    fade_h = top_fade_alpha.shape[0]
    frame_np = np.asarray(img, dtype=np.float32)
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
            hand = active_pitches[p]
            fill = pal.active_rh_white if hand == "RH" else pal.active_lh_white
            cap = pal.rh_edge if hand == "RH" else pal.lh_edge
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
            hand = active_pitches[p]
            fill = pal.active_rh_black if hand == "RH" else pal.active_lh_black
            cap = pal.rh_edge if hand == "RH" else pal.lh_edge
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
    spec: PieceSpec,
    wav_path: Path,
    mp4_path: Path,
    poster_path: Path,
    duration_sec: float,
) -> None:
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg (or imageio-ffmpeg) is required for showcase video rendering.")

    if spec.full_keyboard:
        low_midi, high_midi = 21, 108
    else:
        all_pitches = [n.pitch for n in spec.arrangement.all_notes]
        low_midi = min(36, (min(all_pitches) // 12) * 12)
        high_midi = max(96, ((max(all_pitches) + 11) // 12) * 12)

    key_layout, _ = _build_keyboard_layout(low_midi, high_midi, MARGIN_X, CONTENT_W)
    ordered_notes = sorted(
        [*spec.arrangement.lh_notes, *spec.arrangement.rh_notes],
        key=lambda n: (n.start, 0 if n.hand == "LH" else 1, n.pitch),
    )

    fonts = {
        "serif_title": _load_font(
            [
                "/usr/share/fonts/opentype/urw-base35/P052-Roman.otf",
                "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            ],
            34,
        ),
        "sans_sub": _load_font(
            [
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ],
            12,
        ),
        "mono_meta": _load_font(
            [
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ],
            12,
        ),
        "mono_small": _load_font(
            [
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ],
            11,
        ),
        "mono_tiny": _load_font(
            [
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ],
            10,
        ),
    }

    static_canvas = _prepare_static_canvas(spec, key_layout, duration_sec, fonts)
    top_fade_alpha = _build_top_fade_mask(86)
    bg_fade_strip = np.asarray(static_canvas, dtype=np.float32)[
        STAGE_TOP : STAGE_TOP + top_fade_alpha.shape[0],
        MARGIN_X : VIDEO_WIDTH - MARGIN_X,
    ].copy()
    waveform_bars = _compute_waveform_bars(wav_path, n_bars=96)

    poster_t = max(2.0, min(duration_sec - 2.0, duration_sec * spec.poster_fraction))
    poster_img = _render_frame(
        poster_t,
        duration_sec,
        spec,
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
        str(spec.video_crf),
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
                spec,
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


def _verify_audio_not_silent(wav_path: Path) -> tuple[float, float]:
    data, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(data**2)))
    peak = float(np.max(np.abs(data)))
    if rms < 0.005 or peak < 0.05:
        raise RuntimeError(f"Rendered audio appears silent ({wav_path}): rms={rms}, peak={peak}")
    return rms, peak


def _render_piece(spec: PieceSpec, out_root: Path) -> tuple[dict[str, object], str]:
    piece_dir = out_root / spec.id
    piece_dir.mkdir(parents=True, exist_ok=True)
    stem = spec.id

    for old_svg in piece_dir.glob(f"{stem}_page_*.svg"):
        old_svg.unlink()

    midi_path = piece_dir / f"{stem}.mid"
    mp3_path = piece_dir / f"{stem}.mp3"
    mp4_path = piece_dir / f"{stem}.mp4"
    poster_path = piece_dir / "poster.png"

    write_midi(spec.arrangement, midi_path)

    musicxml_path, svg_paths, pdf_path = render_sheet_music(
        spec.arrangement,
        output_dir=piece_dir,
        stem=stem,
        render_svg=True,
        render_pdf=True,
    )
    if pdf_path is None or not svg_paths:
        raise RuntimeError(f"Sheet music export incomplete for {spec.id}")

    with tempfile.TemporaryDirectory(prefix=f"showcase_{spec.id}_") as tmp_dir:
        tmp = Path(tmp_dir)
        dry_wav = tmp / f"{stem}_dry.wav"
        master_wav = tmp / f"{stem}_master.wav"

        audio_backend = "symusic (MuseScoreGeneral SF3)"
        try:
            render_midi_to_wav(
                midi_path,
                dry_wav,
                sample_rate=SAMPLE_RATE,
                backend="symusic",
            )
        except Exception as exc:
            print(f"[WARN] symusic failed ({exc}); falling back to additive piano synth.")
            audio_backend = "additive (fallback)"
            render_midi_to_wav(
                midi_path,
                dry_wav,
                sample_rate=SAMPLE_RATE,
                backend="additive",
            )

        duration_sec = _apply_recital_hall_reverb(
            dry_wav,
            master_wav,
            wet=spec.reverb_wet,
            rt60=spec.reverb_rt60,
            tail_sec=2.0,
        )
        rms, peak = _verify_audio_not_silent(master_wav)
        encode_audio(master_wav, mp3_path, bitrate="192k")
        _render_video_and_poster(spec, master_wav, mp4_path, poster_path, duration_sec)

    mp3_mb = mp3_path.stat().st_size / (1024 * 1024)
    mp4_mb = mp4_path.stat().st_size / (1024 * 1024)
    pdf_kb = pdf_path.stat().st_size / 1024
    poster_kb = poster_path.stat().st_size / 1024
    print(
        f"[OK] {spec.id}: dur={duration_sec:.1f}s backend={audio_backend} "
        f"rms={rms:.3f} peak={peak:.3f} "
        f"mp3={mp3_mb:.2f}MB mp4={mp4_mb:.2f}MB "
        f"pdf={pdf_kb:.1f}KB poster={poster_kb:.1f}KB "
        f"svgs={len(svg_paths)} rh={len(spec.arrangement.rh_notes)} "
        f"lh={len(spec.arrangement.lh_notes)}"
    )

    track_entry: dict[str, object] = {
        "id": spec.id,
        "title": spec.title,
        "subtitle": spec.subtitle,
        "style": spec.style.value,
        "difficulty": spec.difficulty.value,
        "tempo_bpm": spec.tempo_bpm,
        "key_signature": spec.key_signature,
        "time_signature": spec.time_signature,
        "duration_sec": round(duration_sec, 1),
        "audio_url": f"/media/{spec.id}/{mp3_path.name}",
        "video_url": f"/media/{spec.id}/{mp4_path.name}",
        "poster_url": f"/media/{spec.id}/{poster_path.name}",
        "midi_url": f"/media/{spec.id}/{midi_path.name}",
        "musicxml_url": f"/media/{spec.id}/{musicxml_path.name}",
        "pdf_url": f"/media/{spec.id}/{pdf_path.name}",
        "svg_urls": [f"/media/{spec.id}/{p.name}" for p in svg_paths],
        "rh_notes": len(spec.arrangement.rh_notes),
        "lh_notes": len(spec.arrangement.lh_notes),
        "description": spec.description,
    }
    return track_entry, audio_backend


def main() -> None:
    MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
    specs = [
        _build_unravel_animenz(),
        _build_nocturne_in_f(),
        _build_still_water(),
    ]

    tracks: list[dict[str, object]] = []
    backends: set[str] = set()
    for spec in specs:
        entry, backend = _render_piece(spec, MEDIA_ROOT)
        tracks.append(entry)
        backends.add(backend)

    manifest_path = MEDIA_ROOT / "tracks.json"
    manifest_path.write_text(json.dumps(tracks, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {manifest_path} ({len(tracks)} tracks, backends={sorted(backends)})")


if __name__ == "__main__":
    main()
