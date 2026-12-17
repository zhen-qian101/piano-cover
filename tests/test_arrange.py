"""Tests for hand splitting, hand-span enforcement, styles, and PianoArranger."""

from __future__ import annotations

import pytest

from piano_cover.arrange import (
    PianoArranger,
    chord_to_midi_pitches,
    enforce_hand_span,
    realize_accompaniment,
    split_hands,
    transpose_notes,
)
from piano_cover.models import (
    ArrangementStyle,
    ChordEvent,
    ConversionOptions,
    Difficulty,
    NoteEvent,
)


def test_chord_to_midi_pitches_qualities_and_slash_bass() -> None:
    c_maj = ChordEvent(start=0.0, end=2.0, root_pc=0, quality="maj", symbol="C")
    assert chord_to_midi_pitches(c_maj, octave=3) == [48, 52, 55]

    a_min7 = ChordEvent(start=0.0, end=2.0, root_pc=9, quality="m7", symbol="Am7")
    assert chord_to_midi_pitches(a_min7, octave=3) == [57, 60, 64, 67]

    c_over_e = ChordEvent(start=0.0, end=2.0, root_pc=0, quality="maj", symbol="C/E", bass_pc=4)
    pitches = chord_to_midi_pitches(c_over_e, octave=3)
    assert pitches[0] % 12 == 4
    assert pitches[0] < pitches[1]


def test_enforce_hand_span_preserves_outer_voice() -> None:
    # Wide chord C3 (48), G3 (55), E4 (64), G5 (79) -> span 31 semitones.
    wide = [
        NoteEvent(pitch=48, start=0.0, end=1.0, hand="RH"),
        NoteEvent(pitch=55, start=0.0, end=1.0, hand="RH"),
        NoteEvent(pitch=64, start=0.0, end=1.0, hand="RH"),
        NoteEvent(pitch=79, start=0.0, end=1.0, hand="RH"),
    ]
    rh_clamped = enforce_hand_span(wide, max_span=12, keep_top=True)
    assert max(n.pitch for n in rh_clamped) == 79
    assert max(n.pitch for n in rh_clamped) - min(n.pitch for n in rh_clamped) <= 12

    lh_clamped = enforce_hand_span(wide, max_span=12, keep_top=False)
    assert min(n.pitch for n in lh_clamped) == 48
    assert max(n.pitch for n in lh_clamped) - min(n.pitch for n in lh_clamped) <= 12


def test_split_hands_and_transpose() -> None:
    notes = [
        NoteEvent(pitch=36, start=0.0, end=1.0),
        NoteEvent(pitch=55, start=0.0, end=1.0),
        NoteEvent(pitch=64, start=0.0, end=1.0),
        NoteEvent(pitch=72, start=0.0, end=1.0),
    ]
    rh, lh = split_hands(notes, split_pitch=60)
    assert rh and lh
    assert max(n.pitch for n in rh) == 72
    assert min(n.pitch for n in lh) == 36
    assert all(n.hand == "RH" for n in rh)
    assert all(n.hand == "LH" for n in lh)

    up2 = transpose_notes(rh, 2)
    assert [n.pitch for n in up2] == [n.pitch + 2 for n in rh]


@pytest.mark.parametrize("style", list(ArrangementStyle))
@pytest.mark.parametrize("difficulty", list(Difficulty))
def test_realize_accompaniment_all_styles_and_difficulties(
    style: ArrangementStyle, difficulty: Difficulty
) -> None:
    chords = [
        ChordEvent(start=0.0, end=2.0, root_pc=0, quality="maj", symbol="C"),
        ChordEvent(start=2.0, end=4.0, root_pc=7, quality="7", symbol="G7"),
    ]
    lh = realize_accompaniment(
        chords, tempo_bpm=100.0, time_signature="4/4", style=style, difficulty=difficulty
    )
    assert len(lh) >= 2
    assert all(n.hand == "LH" for n in lh)
    assert all(21 <= n.pitch <= 108 for n in lh)


def test_arranger_infers_chords_when_missing() -> None:
    melody = [
        NoteEvent(pitch=60, start=0.0, end=0.5),
        NoteEvent(pitch=64, start=0.5, end=1.0),
        NoteEvent(pitch=67, start=1.0, end=2.0),
        NoteEvent(pitch=62, start=2.0, end=2.5),
        NoteEvent(pitch=67, start=2.5, end=3.0),
        NoteEvent(pitch=71, start=3.0, end=4.0),
    ]
    arr = PianoArranger().arrange_lead_sheet(
        melody=melody,
        chords=[],
        tempo_bpm=120.0,
        key_signature="C",
        options=ConversionOptions(
            style=ArrangementStyle.BALLAD, difficulty=Difficulty.INTERMEDIATE
        ),
    )
    assert len(arr.chords) >= 1
    assert len(arr.rh_notes) >= len(melody)
    assert len(arr.lh_notes) >= 2
    assert len(arr.pedal_events) >= 1


def test_arranger_reduces_four_part_score() -> None:
    notes = [
        NoteEvent(pitch=36, start=0.0, end=1.0, velocity=80),
        NoteEvent(pitch=48, start=0.0, end=1.0, velocity=70),
        NoteEvent(pitch=55, start=0.0, end=1.0, velocity=65),
        NoteEvent(pitch=60, start=0.0, end=1.0, velocity=72),
        NoteEvent(pitch=64, start=0.0, end=1.0, velocity=75),
        NoteEvent(pitch=79, start=0.0, end=1.0, velocity=90),
    ]
    arr = PianoArranger().reduce_multi_part(
        notes,
        options=ConversionOptions(difficulty=Difficulty.BEGINNER, max_hand_span=12),
    )
    assert len(arr.all_notes) <= 2
    assert max(n.pitch for n in arr.all_notes) == 79
    assert min(n.pitch for n in arr.all_notes) == 36


def test_enforce_hand_span_converges_on_anchor_shift() -> None:
    from piano_cover.arrange.hands import group_onset_clusters

    # Dropping the earliest note (48@0.000) shifts the cluster anchor to 0.020, merging 76@0.045.
    # Iterative convergence must ensure every resulting cluster still satisfies span <= 12.
    notes = [
        NoteEvent(pitch=48, start=0.000, end=0.5, velocity=80, hand="RH"),
        NoteEvent(pitch=62, start=0.020, end=0.5, velocity=90, hand="RH"),
        NoteEvent(pitch=60, start=0.025, end=0.5, velocity=85, hand="RH"),
        NoteEvent(pitch=76, start=0.045, end=0.5, velocity=95, hand="RH"),
    ]
    spanned = enforce_hand_span(notes, max_span=12, keep_top=True)
    for cl in group_onset_clusters(spanned):
        assert max(n.pitch for n in cl) - min(n.pitch for n in cl) <= 12
    assert any(n.pitch == 76 for n in spanned)


def test_score_flat_key_normalization_and_inverted_piano_staves(tmp_path) -> None:
    from music21 import clef, instrument, key, meter, note, stream, tempo

    from piano_cover.ingest.score import load_symbolic_score

    score = stream.Score()
    # Deliberately place bass staff before treble staff to test auto-orientation.
    bass = stream.Part(id="LH")
    bass.partName = "Left Hand"
    bass.append(instrument.Piano())
    bass.append(clef.BassClef())
    bass.append(key.Key("E-", "minor"))
    bass.append(meter.TimeSignature("4/4"))
    bass.append(tempo.MetronomeMark(number=92))
    for p in ("E-2", "B-2", "E-3", "B-2"):
        bass.append(note.Note(p, quarterLength=1.0))

    treble = stream.Part(id="RH")
    treble.partName = "Right Hand"
    treble.append(instrument.Piano())
    treble.append(clef.TrebleClef())
    treble.append(key.Key("E-", "minor"))
    treble.append(meter.TimeSignature("4/4"))
    for p in ("G-4", "B-4", "E-5", "D-5"):
        treble.append(note.Note(p, quarterLength=1.0))

    score.append(bass)
    score.append(treble)
    xml_path = tmp_path / "inverted_ebm.musicxml"
    score.write("musicxml", fp=str(xml_path))

    parsed = load_symbolic_score(xml_path)
    assert parsed.kind == "piano"
    assert parsed.key_signature == "Ebm"
    assert parsed.rh_notes and parsed.lh_notes
    assert min(n.pitch for n in parsed.rh_notes) > max(n.pitch for n in parsed.lh_notes)
