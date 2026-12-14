"""Offline DSP tests for beats, chords, melody, hybrid pipeline, and Pop2Piano extractor."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pytest

from piano_cover.audio import (
    EssentiaFreePop2PianoExtractor,
    audio_to_piano_arrangement,
    detect_beats,
    estimate_chords,
)
from piano_cover.audio.pop2piano import resolve_composer
from piano_cover.models import ConversionOptions


def test_essentia_free_pop2piano_extractor_shapes_and_monotonicity(
    synthetic_song_wav: Path,
) -> None:
    wav, sr = librosa.load(str(synthetic_song_wav), sr=22050, mono=True)
    extractor = EssentiaFreePop2PianoExtractor()
    out = extractor(wav, sampling_rate=sr, return_tensors="np")

    feats = out["input_features"]
    beatsteps = out["beatsteps"]
    ext = out["extrapolated_beatstep"]

    assert feats.ndim == 3
    assert feats.shape[0] >= 1
    assert feats.shape[2] == 512
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    assert beatsteps.shape[0] == 1 and beatsteps.shape[1] >= 2
    assert np.all(np.diff(beatsteps[0]) > 0.0)
    assert ext.shape[0] == 1 and ext.shape[1] > beatsteps.shape[1]
    assert np.all(np.diff(ext[0]) > 0.0)


def test_resolve_composer_presets() -> None:
    assert resolve_composer("default") == "composer1"
    assert resolve_composer("emotional") == "composer13"
    assert resolve_composer("composer21") == "composer21"
    with pytest.raises(ValueError, match="Unknown Pop2Piano composer"):
        resolve_composer("composer99")


def test_beats_and_chords_on_synthetic_wav(synthetic_song_wav: Path) -> None:
    y, sr = librosa.load(str(synthetic_song_wav), sr=22050, mono=True)
    tempo_bpm, beats, downbeats = detect_beats(y, sr=sr)
    assert 40.0 <= tempo_bpm <= 240.0
    assert beats.size >= 2
    assert np.all(np.diff(beats) > 0.0)
    assert downbeats.size >= 1

    chords = estimate_chords(y, sr=sr, beat_times=beats)
    assert len(chords) >= 1
    assert chords[0].start == 0.0
    assert all(c.end > c.start for c in chords)


def test_hybrid_audio_pipeline_end_to_end(synthetic_song_wav: Path, tmp_path: Path) -> None:
    opts = ConversionOptions(stem_backend="hpss", audio_backend="additive")
    arr = audio_to_piano_arrangement(synthetic_song_wav, options=opts, work_dir=tmp_path)
    assert len(arr.rh_notes) >= 1
    assert len(arr.lh_notes) >= 1
    assert len(arr.chords) >= 1
    assert all(21 <= n.pitch <= 108 for n in arr.all_notes)
