"""Audio analysis, separation, transcription, and neural cover generation engines."""

from piano_cover.audio.beats import detect_beats
from piano_cover.audio.chords import estimate_chords
from piano_cover.audio.hybrid import audio_to_piano_arrangement
from piano_cover.audio.pop2piano import COMPOSER_STYLES, EssentiaFreePop2PianoExtractor
from piano_cover.audio.stems import separate_stems

__all__ = [
    "COMPOSER_STYLES",
    "EssentiaFreePop2PianoExtractor",
    "audio_to_piano_arrangement",
    "detect_beats",
    "estimate_chords",
    "separate_stems",
]
