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
