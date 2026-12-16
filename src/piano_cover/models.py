"""Core domain models and enums shared across piano-cover modules."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

PIANO_MIN_MIDI = 21  # A0
PIANO_MAX_MIDI = 108  # C8
Hand = Literal["RH", "LH"]
VoiceRole = Literal["vocal_lead", "rh_harmony", "rh_fill", "lh_bass", "lh_accomp"]


class InputType(StrEnum):
    """Supported song source categories."""

    SHEET_SYMBOLIC = "sheet_symbolic"
    SHEET_IMAGE = "sheet_image"
    AUDIO = "audio"
    VIDEO = "video"
    URL = "url"
    SPOTIFY = "spotify"


class AudioEngine(StrEnum):
    """Audio-to-piano conversion engine."""

    HYBRID = "hybrid"
    POP2PIANO = "pop2piano"
    TRANSKUN = "transkun"


class ArrangementStyle(StrEnum):
    """Idiomatic piano arrangement style."""

    BALLAD = "ballad"
    POP = "pop"
    CLASSICAL = "classical"
    MINIMAL = "minimal"
    VIRTUOSO = "virtuoso"


class Difficulty(StrEnum):
    """Target pianist difficulty level."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


def clamp_piano_pitch(pitch: int) -> int:
    """Clamp/octave-fold a MIDI pitch into the standard 88-key piano range [21, 108]."""
    p = int(pitch)
    while p < PIANO_MIN_MIDI:
        p += 12
    while p > PIANO_MAX_MIDI:
        p -= 12
    return max(PIANO_MIN_MIDI, min(PIANO_MAX_MIDI, p))


class SongMetadata(BaseModel):
    """Human-readable metadata for a song or score."""

    title: str = "Untitled Piano Cover"
    artist: str = "Unknown"
    source: str | None = None
    spotify_uri: str | None = None
    duration_sec: float | None = None


class NoteEvent(BaseModel):
    """Single piano note event in seconds."""

    pitch: int = Field(..., ge=PIANO_MIN_MIDI, le=PIANO_MAX_MIDI)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    velocity: int = Field(default=80, ge=1, le=127)
    hand: Hand = "RH"
    voice: VoiceRole | None = None

    @field_validator("pitch", mode="before")
    @classmethod
    def _clamp_pitch(cls, value: int) -> int:
        return clamp_piano_pitch(int(value))

    @field_validator("velocity", mode="before")
    @classmethod
    def _clamp_velocity(cls, value: int) -> int:
        return max(1, min(127, int(value)))

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class ChordEvent(BaseModel):
    """Harmonic chord segment aligned in seconds."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    root_pc: int = Field(..., ge=0, le=11)
    quality: str = "maj"
    symbol: str = "C"
    bass_pc: int | None = Field(default=None, ge=0, le=11)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class PedalEvent(BaseModel):
    """Sustain pedal (MIDI CC64) press/release segment."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    value: int = Field(default=127, ge=0, le=127)


class VocalPhrase(BaseModel):
    """Detected vocal phrase span aligned to bar boundaries."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    bar_start: int = Field(default=0, ge=0)
    bar_end: int = Field(default=0, ge=0)
    peak_pitch: int = Field(default=60, ge=PIANO_MIN_MIDI, le=PIANO_MAX_MIDI)
    peak_time: float | None = Field(default=None, ge=0.0)
    breath_gap_sec: float = Field(default=0.0, ge=0.0)
    lyrics: str = ""


class VocalLeadSheet(BaseModel):
    """Locked clean vocal melody paired with beat grid, chords, and phrases."""

    metadata: SongMetadata = Field(default_factory=SongMetadata)
    tempo_bpm: float = Field(default=120.0, gt=20.0, le=300.0)
    time_signature: str = "4/4"
    key_signature: str = "C"
    beat_times: list[float] = Field(default_factory=list)
    vocal_notes: list[NoteEvent] = Field(default_factory=list)
    chords: list[ChordEvent] = Field(default_factory=list)
    phrases: list[VocalPhrase] = Field(default_factory=list)


class SectionPlan(BaseModel):
    """Arrangement texture and expressive arc directive for a range of bars."""

    name: str
    start_bar: int = Field(..., ge=0)
    end_bar: int = Field(..., ge=0)
    texture: str
    dynamic: str = "mp"
    density: float = Field(default=1.0, ge=0.0, le=2.0)
    rubato_pct: float = Field(default=0.03, ge=0.0, le=0.12)
    pedal_depth: int = Field(default=96, ge=0, le=127)
    rh_harmony: bool = True
    emotion: str = "tender"
    una_corda: bool = False
    suppress_rest_fills: bool = False


class ExpressiveMarker(BaseModel):
    """Beat-indexed breath pause, agogic hesitation, ritardando, or dynamic curve."""

    bar: int = Field(..., ge=0)
    beat: float = Field(default=0.0, ge=0.0)
    kind: Literal["caesura", "agogic_hold", "ritardando", "crescendo", "diminuendo"] = "caesura"
    amount_ms: float = Field(default=140.0, ge=0.0, le=600.0)
    dur_beats: float = Field(default=1.0, gt=0.0)


class BlueprintNote(BaseModel):
    """Beat-indexed bespoke note (intro, rest-fill, counter-melody, or outro)."""

    bar: int = Field(..., ge=0)
    beat: float = Field(..., ge=0.0)
    dur_beats: float = Field(..., gt=0.0)
    pitch: int = Field(..., ge=PIANO_MIN_MIDI, le=PIANO_MAX_MIDI)
    velocity: int = Field(default=64, ge=1, le=127)
    hand: Hand = "RH"
    voice: VoiceRole = "rh_fill"

    @field_validator("pitch", mode="before")
    @classmethod
    def _clamp_bp_pitch(cls, value: int) -> int:
        return clamp_piano_pitch(int(value))

    @field_validator("velocity", mode="before")
    @classmethod
    def _clamp_bp_vel(cls, value: int) -> int:
        return max(1, min(127, int(value)))


class ChordReharm(BaseModel):
    """Beat-indexed harmonic substitution or slash-bass chord directive."""

    bar: int = Field(..., ge=0)
    beat: float = Field(default=0.0, ge=0.0)
    symbol: str
    root_pc: int = Field(..., ge=0, le=11)
    quality: str = "maj"
    bass_pc: int | None = Field(default=None, ge=0, le=11)


class ArrangementBlueprint(BaseModel):
    """Structured symbolic arrangement plan (authored by Gemini 4 Neon or auto-builder)."""

    sections: list[SectionPlan] = Field(default_factory=list)
    reharmonizations: list[ChordReharm] = Field(default_factory=list)
    bespoke_notes: list[BlueprintNote] = Field(default_factory=list)
    expressive_markers: list[ExpressiveMarker] = Field(default_factory=list)
    style_notes: str = ""


class PianoArrangement(BaseModel):
    """Canonical two-hand piano arrangement ready for MIDI/audio/sheet/video export."""

    metadata: SongMetadata = Field(default_factory=SongMetadata)
    tempo_bpm: float = Field(default=120.0, gt=20.0, le=300.0)
    time_signature: str = "4/4"
    key_signature: str = "C"
    rh_notes: list[NoteEvent] = Field(default_factory=list)
    lh_notes: list[NoteEvent] = Field(default_factory=list)
    chords: list[ChordEvent] = Field(default_factory=list)
    pedal_events: list[PedalEvent] = Field(default_factory=list)
    soft_pedal_events: list[PedalEvent] = Field(default_factory=list)

    @property
    def all_notes(self) -> list[NoteEvent]:
        return sorted([*self.rh_notes, *self.lh_notes], key=lambda n: (n.start, n.pitch))

    @property
    def total_duration(self) -> float:
        end_times = [n.end for n in (*self.rh_notes, *self.lh_notes)]
        if self.pedal_events:
            end_times.extend(p.end for p in self.pedal_events)
        return max(end_times, default=0.0)


class ConversionOptions(BaseModel):
    """User-configurable options controlling conversion, arranging, and export."""

    engine: AudioEngine = AudioEngine.HYBRID
    style: ArrangementStyle = ArrangementStyle.BALLAD
    difficulty: Difficulty = Difficulty.INTERMEDIATE
    transpose: int = Field(default=0, ge=-24, le=24)
    max_hand_span: int = Field(default=12, ge=7, le=16)
    split_pitch: int = Field(default=60, ge=48, le=72)
    composer: str = "composer1"
    soundfont_path: Path | None = None
    audio_backend: str = "auto"
    stem_backend: str = "auto"
    omr_backend: str = "auto"
    device: str = "auto"
    render_audio: bool = True
    render_mp3: bool = False
    render_sheet: bool = True
    render_svg: bool = True
    render_pdf: bool = True
    render_video: bool = False
    sample_rate: int = 44100


class ConversionResult(BaseModel):
    """Paths and summary info for a completed piano cover conversion."""

    input_source: str
    input_type: InputType
    output_dir: Path
    title: str
    engine_used: str
    tempo_bpm: float
    key_signature: str
    time_signature: str
    rh_note_count: int
    lh_note_count: int
    midi_path: Path
    wav_path: Path | None = None
    mp3_path: Path | None = None
    musicxml_path: Path | None = None
    svg_paths: list[Path] = Field(default_factory=list)
    pdf_path: Path | None = None
    video_path: Path | None = None
    warnings: list[str] = Field(default_factory=list)
