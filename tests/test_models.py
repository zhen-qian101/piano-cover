"""Tests for domain models, clamping invariants, and settings."""

from __future__ import annotations

from piano_cover.config import Settings
from piano_cover.models import (
    PIANO_MAX_MIDI,
    PIANO_MIN_MIDI,
    ChordEvent,
    NoteEvent,
    PianoArrangement,
    clamp_piano_pitch,
)


def test_clamp_piano_pitch_folds_to_88_keys() -> None:
    assert clamp_piano_pitch(9) == PIANO_MIN_MIDI
    assert clamp_piano_pitch(120) == PIANO_MAX_MIDI
    assert clamp_piano_pitch(60) == 60
    assert PIANO_MIN_MIDI <= clamp_piano_pitch(-5) <= PIANO_MAX_MIDI
    assert PIANO_MIN_MIDI <= clamp_piano_pitch(200) <= PIANO_MAX_MIDI


def test_note_event_validators() -> None:
    n = NoteEvent(pitch=132, start=0.0, end=0.5, velocity=999, hand="RH")
    assert PIANO_MIN_MIDI <= n.pitch <= PIANO_MAX_MIDI
    assert n.velocity == 127
    assert n.duration == 0.5


def test_piano_arrangement_helpers() -> None:
    rh = [NoteEvent(pitch=64, start=0.5, end=1.0, hand="RH")]
    lh = [NoteEvent(pitch=48, start=0.0, end=1.2, hand="LH")]
    ch = [ChordEvent(start=0.0, end=1.2, root_pc=0, quality="maj", symbol="C")]
    arr = PianoArrangement(rh_notes=rh, lh_notes=lh, chords=ch)
    assert arr.all_notes[0].hand == "LH"
    assert arr.all_notes[1].hand == "RH"
    assert arr.total_duration == 1.2


def test_settings_defaults() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.resolved_device() in {"cpu", "cuda"}
    assert cfg.spotify_redirect_uri == "http://127.0.0.1:8888/callback"
