"""Symbolic piano arrangement, hand splitting, voicing, and reduction."""

from piano_cover.arrange.arranger import PianoArranger
from piano_cover.arrange.hands import enforce_hand_span, split_hands, transpose_notes
from piano_cover.arrange.styles import (
    STYLE_DESCRIPTIONS,
    chord_to_midi_pitches,
    realize_accompaniment,
)

__all__ = [
    "STYLE_DESCRIPTIONS",
    "PianoArranger",
    "chord_to_midi_pitches",
    "enforce_hand_span",
    "realize_accompaniment",
    "split_hands",
    "transpose_notes",
]
