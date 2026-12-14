"""End-to-end pipeline tests covering symbolic scores, reduction, audio, and error paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from piano_cover.ingest import detect_input_type, load_symbolic_score
from piano_cover.models import ConversionOptions, Difficulty, InputType
from piano_cover.pipeline import convert_song


def test_detect_input_type() -> None:
    assert detect_input_type("song.musicxml") == InputType.SHEET_SYMBOLIC
    assert detect_input_type("score.pdf") == InputType.SHEET_IMAGE
    assert detect_input_type("track.mp3") == InputType.AUDIO
    assert detect_input_type("clip.mp4") == InputType.VIDEO
    assert detect_input_type("https://example.com/song") == InputType.URL
    assert detect_input_type("spotify:track:1234") == InputType.SPOTIFY
    with pytest.raises(ValueError, match="Unsupported input format"):
        detect_input_type("notes.txt")


def test_convert_lead_sheet_musicxml(lead_sheet_musicxml: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_lead"
    opts = ConversionOptions(audio_backend="additive")
    result = convert_song(lead_sheet_musicxml, out_dir, options=opts)

    assert result.input_type == InputType.SHEET_SYMBOLIC
    assert result.rh_note_count >= 4
    assert result.lh_note_count >= 4
    assert result.midi_path.exists()
    assert result.wav_path is not None and result.wav_path.exists()
    assert result.musicxml_path is not None and result.musicxml_path.exists()
    assert len(result.svg_paths) >= 1 and all(p.exists() for p in result.svg_paths)
    assert result.pdf_path is not None and result.pdf_path.exists()


def test_convert_satb_reduction(satb_musicxml: Path, tmp_path: Path) -> None:
    parsed = load_symbolic_score(satb_musicxml)
    assert parsed.kind == "multi_part"

    out_dir = tmp_path / "out_satb"
    opts = ConversionOptions(difficulty=Difficulty.INTERMEDIATE, audio_backend="additive")
    result = convert_song(satb_musicxml, out_dir, options=opts)
    assert "multi_part_reduction" in result.engine_used
    assert result.midi_path.exists()
    assert result.pdf_path is not None and result.pdf_path.exists()


def test_convert_synthetic_audio(synthetic_song_wav: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out_audio"
    opts = ConversionOptions(audio_backend="additive", stem_backend="hpss")
    result = convert_song(synthetic_song_wav, out_dir, options=opts)
    assert result.input_type == InputType.AUDIO
    assert result.engine_used.startswith("hybrid")
    assert result.midi_path.exists()
    assert result.wav_path is not None and result.wav_path.exists()
    assert result.pdf_path is not None and result.pdf_path.exists()


def test_spotify_uri_explains_pipewire_flow(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="listen --spotify"):
        convert_song("spotify:track:4uLU6hMCjMI75M1A2tKUQC", tmp_path)
