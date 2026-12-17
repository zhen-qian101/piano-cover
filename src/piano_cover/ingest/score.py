"""Symbolic score loading and classification via music21."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from piano_cover.models import ChordEvent, NoteEvent, SongMetadata, clamp_piano_pitch

ScoreKind = Literal["lead_sheet", "piano", "multi_part"]

_NOTE_NAME_TO_PC = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
}


@dataclass
class ParsedScore:
    """Normalized representation extracted from a symbolic music file."""

    kind: ScoreKind
    metadata: SongMetadata
    tempo_bpm: float = 120.0
    time_signature: str = "4/4"
    key_signature: str = "C"
    melody_notes: list[NoteEvent] = field(default_factory=list)
    chords: list[ChordEvent] = field(default_factory=list)
    all_notes: list[NoteEvent] = field(default_factory=list)
    rh_notes: list[NoteEvent] = field(default_factory=list)
    lh_notes: list[NoteEvent] = field(default_factory=list)


def _quarter_to_seconds(quarter_offset: float, tempo_bpm: float) -> float:
    return float(quarter_offset) * (60.0 / max(20.0, tempo_bpm))


def _normalize_chord_quality(chord_symbol) -> str:
    """Map a music21 ChordSymbol into a compact chord quality tag."""
    fig = (chord_symbol.figure or "").lower()
    kind = (getattr(chord_symbol, "chordKind", "") or "").lower()

    if "maj7" in fig or "major-seventh" in kind:
        return "maj7"
    if "m7b5" in fig or "half-diminished" in kind:
        return "dim"
    if "dim" in fig or "diminished" in kind:
        return "dim"
    if "aug" in fig or "augmented" in kind or "+" in fig:
        return "aug"
    if "sus2" in fig or "suspended-second" in kind:
        return "sus2"
    if "sus4" in fig or "sus" in fig or "suspended-fourth" in kind:
        return "sus4"
    if ("min" in kind or "m7" in fig or fig.endswith("m") or "m/" in fig) and "maj" not in fig:
        return "m7" if "7" in fig else "min"
    if "7" in fig or "dominant-seventh" in kind:
        return "7"
    if chord_symbol.isMinorTriad():
        return "min"
    return "maj"


def _extract_pitch_class(pitch_obj) -> int:
    if pitch_obj is None:
        return 0
    return int(pitch_obj.pitchClass) % 12


def _extract_velocity(elem, default: int = 80) -> int:
    vol = getattr(elem, "volume", None)
    if vol is not None and vol.velocity is not None:
        return max(1, min(127, int(vol.velocity)))
    return default


def _is_percussion_part(part) -> bool:
    from music21 import instrument

    inst = part.getInstrument(returnDefault=False)
    if inst is not None and isinstance(inst, instrument.Percussion):
        return True
    name = (getattr(part, "partName", None) or "").lower()
    return any(tok in name for tok in ("drum", "percussion", "kit", "timpani"))


def _is_piano_part(part) -> bool:
    from music21 import instrument

    inst = part.getInstrument(returnDefault=False)
    if inst is not None and isinstance(inst, (instrument.Piano, instrument.KeyboardInstrument)):
        return True
    name = (getattr(part, "partName", None) or "").lower()
    return any(tok in name for tok in ("piano", "klavier", "keyboard", "right hand", "left hand"))


def classify_score(score) -> ScoreKind:
    """Classify a music21 Score as `lead_sheet`, `piano`, or `multi_part`."""
    from music21 import harmony

    parts = [p for p in score.parts if not _is_percussion_part(p)]
    has_chords = len(list(score.recurse().getElementsByClass(harmony.ChordSymbol))) > 0

    if len(parts) <= 1 and has_chords:
        return "lead_sheet"

    if len(parts) == 2 and all(_is_piano_part(p) for p in parts):
        return "piano"

    if len(parts) == 1:
        part = parts[0]
        if _is_piano_part(part):
            # Single grand-staff or polyphonic piano part without chord symbols.
            return "piano"
        return "lead_sheet"

    return "multi_part"


def _extract_notes_from_part(part, tempo_bpm: float, hand: Literal["RH", "LH"]) -> list[NoteEvent]:
    from music21 import chord as m21_chord
    from music21 import harmony
    from music21 import note as m21_note

    try:
        flat_stream = part.stripTies(inPlace=False).flatten()
    except Exception:
        flat_stream = part.flatten()

    events: list[NoteEvent] = []
    for elem in flat_stream.notes:
        q_start = float(elem.offset)
        q_dur = max(0.0625, float(elem.duration.quarterLength))
        start = _quarter_to_seconds(q_start, tempo_bpm)
        end = _quarter_to_seconds(q_start + q_dur, tempo_bpm)
        if end <= start:
            end = start + 0.05
        vel = _extract_velocity(elem)
        if isinstance(elem, m21_note.Note):
            events.append(
                NoteEvent(
                    pitch=clamp_piano_pitch(elem.pitch.midi),
                    start=start,
                    end=end,
                    velocity=vel,
                    hand=hand,
                )
            )
        elif isinstance(elem, m21_chord.Chord):
            # Skip ChordSymbol objects because they inherit from Chord in music21.
            if isinstance(elem, harmony.ChordSymbol):
                continue
            for p in elem.pitches:
                events.append(
                    NoteEvent(
                        pitch=clamp_piano_pitch(p.midi),
                        start=start,
                        end=end,
                        velocity=vel,
                        hand=hand,
                    )
                )
    return sorted(events, key=lambda n: (n.start, n.pitch))


def _extract_chords(score, tempo_bpm: float, fallback_end: float) -> list[ChordEvent]:
    from music21 import harmony

    raw_symbols = sorted(
        score.flatten().getElementsByClass(harmony.ChordSymbol),
        key=lambda c: float(c.offset),
    )
    if not raw_symbols:
        return []

    chords: list[ChordEvent] = []
    for idx, sym in enumerate(raw_symbols):
        start = _quarter_to_seconds(float(sym.offset), tempo_bpm)
        if idx + 1 < len(raw_symbols):
            next_start = _quarter_to_seconds(float(raw_symbols[idx + 1].offset), tempo_bpm)
            end = max(start + 0.25, next_start)
        else:
            default_end = start + _quarter_to_seconds(4.0, tempo_bpm)
            end = max(default_end, fallback_end)
        root_pc = _extract_pitch_class(sym.root())
        bass_obj = sym.bass()
        bass_pc = _extract_pitch_class(bass_obj) if bass_obj is not None else root_pc
        chords.append(
            ChordEvent(
                start=start,
                end=end,
                root_pc=root_pc,
                quality=_normalize_chord_quality(sym),
                symbol=str(sym.figure),
                bass_pc=bass_pc,
            )
        )
    return chords


def _format_m21_key(k) -> str:
    tonic_name = str(k.tonic.name).replace("-", "b")
    return f"{tonic_name}{'m' if k.mode == 'minor' else ''}"


def _extract_key_signature(score) -> str:
    from music21 import key as m21_key

    ks_list = list(score.flatten().getElementsByClass(m21_key.Key))
    if ks_list:
        return _format_m21_key(ks_list[0])

    ks_sigs = list(score.flatten().getElementsByClass(m21_key.KeySignature))
    if ks_sigs:
        try:
            return _format_m21_key(ks_sigs[0].asKey())
        except Exception:
            pass

    try:
        return _format_m21_key(score.analyze("key"))
    except Exception:
        return "C"


def load_symbolic_score(path: Path) -> ParsedScore:
    """Parse a symbolic music file (`.musicxml`, `.mxl`, `.mid`, `.abc`, `.krn`)."""
    from music21 import converter, meter, tempo

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Score file not found: {path}")

    score = converter.parse(str(path))
    kind = classify_score(score)

    # Metadata
    md = score.metadata
    title = (md.title if md and md.title else None) or path.stem.replace("_", " ").title()
    artist = (md.composer if md and md.composer else None) or "Unknown"

    # Tempo
    tempo_bpm = 120.0
    marks = list(score.flatten().getElementsByClass(tempo.MetronomeMark))
    if marks:
        val = marks[0].getQuarterBPM()
        if val and 20.0 <= float(val) <= 300.0:
            tempo_bpm = float(val)

    # Time signature
    time_sig = "4/4"
    ts_list = list(score.flatten().getElementsByClass(meter.TimeSignature))
    if ts_list:
        time_sig = ts_list[0].ratioString

    # Key signature
    key_sig = _extract_key_signature(score)

    # Extract notes from pitched parts
    parts = [p for p in score.parts if not _is_percussion_part(p)]
    if not parts:
        # Handle single-stream MIDI/ABC files without explicit Part wrappers.
        all_notes = _extract_notes_from_part(score, tempo_bpm, hand="RH")
        melody_notes = list(all_notes)
        rh_notes = [n for n in all_notes if n.pitch >= 60]
        lh_notes = [n.model_copy(update={"hand": "LH"}) for n in all_notes if n.pitch < 60]
    elif kind == "piano" and len(parts) == 2:
        p0_notes = _extract_notes_from_part(parts[0], tempo_bpm, hand="RH")
        p1_notes = _extract_notes_from_part(parts[1], tempo_bpm, hand="LH")
        # Auto-orient if a piano export placed the bass staff before the treble staff.
        if p0_notes and p1_notes:
            mean_p0 = sum(n.pitch for n in p0_notes) / float(len(p0_notes))
            mean_p1 = sum(n.pitch for n in p1_notes) / float(len(p1_notes))
            if mean_p0 + 5.0 < mean_p1:
                rh_notes = [n.model_copy(update={"hand": "RH"}) for n in p1_notes]
                lh_notes = [n.model_copy(update={"hand": "LH"}) for n in p0_notes]
            else:
                rh_notes, lh_notes = p0_notes, p1_notes
        else:
            rh_notes, lh_notes = p0_notes, p1_notes
        all_notes = sorted([*rh_notes, *lh_notes], key=lambda n: (n.start, n.pitch))
        melody_notes = list(rh_notes)
    else:
        all_notes = []
        for idx, part in enumerate(parts):
            hand: Literal["RH", "LH"] = "RH" if idx == 0 else "LH"
            all_notes.extend(_extract_notes_from_part(part, tempo_bpm, hand=hand))
        all_notes.sort(key=lambda n: (n.start, n.pitch))
        melody_notes = _extract_notes_from_part(parts[0], tempo_bpm, hand="RH")
        rh_notes = [n for n in all_notes if n.pitch >= 60]
        lh_notes = [n.model_copy(update={"hand": "LH"}) for n in all_notes if n.pitch < 60]

    fallback_end = max((n.end for n in all_notes), default=4.0)
    chords = _extract_chords(score, tempo_bpm, fallback_end)

    metadata = SongMetadata(
        title=title,
        artist=artist,
        source=str(path),
        duration_sec=fallback_end,
    )
    return ParsedScore(
        kind=kind,
        metadata=metadata,
        tempo_bpm=tempo_bpm,
        time_signature=time_sig,
        key_signature=key_sig,
        melody_notes=melody_notes,
        chords=chords,
        all_notes=all_notes,
        rh_notes=rh_notes,
        lh_notes=lh_notes,
    )
