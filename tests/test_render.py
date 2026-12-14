"""Tests for MIDI, audio synthesis, MusicXML, Verovio SVG, and PDF rendering."""

from __future__ import annotations

from pathlib import Path

import pretty_midi
import soundfile as sf
from pypdf import PdfReader

from piano_cover.models import ChordEvent, NoteEvent, PedalEvent, PianoArrangement, SongMetadata
from piano_cover.render import render_midi_to_wav, render_sheet_music, write_midi


def _sample_arrangement() -> PianoArrangement:
    return PianoArrangement(
        metadata=SongMetadata(title="Render Test Piece", artist="Unit Test"),
        tempo_bpm=120.0,
        time_signature="4/4",
        key_signature="C",
        rh_notes=[
            NoteEvent(pitch=64, start=0.0, end=0.5, velocity=90, hand="RH"),
            NoteEvent(pitch=67, start=0.5, end=1.0, velocity=88, hand="RH"),
            NoteEvent(pitch=72, start=1.0, end=2.0, velocity=94, hand="RH"),
        ],
        lh_notes=[
            NoteEvent(pitch=48, start=0.0, end=1.0, velocity=68, hand="LH"),
            NoteEvent(pitch=55, start=1.0, end=2.0, velocity=64, hand="LH"),
        ],
        chords=[
            ChordEvent(start=0.0, end=2.0, root_pc=0, quality="maj", symbol="C"),
        ],
        pedal_events=[
            PedalEvent(start=0.0, end=1.95, value=127),
        ],
    )


def test_write_midi_and_additive_wav(tmp_path: Path) -> None:
    arr = _sample_arrangement()
    mid_path = write_midi(arr, tmp_path / "sample.mid")
    assert mid_path.exists()

    pm = pretty_midi.PrettyMIDI(str(mid_path))
    assert len(pm.instruments) == 2
    assert pm.instruments[0].name == "Right Hand"
    assert pm.instruments[1].name == "Left Hand"
    assert any(cc.number == 64 for cc in pm.instruments[1].control_changes)

    wav_path = render_midi_to_wav(mid_path, tmp_path / "sample.wav", backend="additive")
    assert wav_path.exists()
    data, sr = sf.read(str(wav_path))
    assert sr == 44100
    assert data.ndim == 2 and data.shape[1] == 2
    assert data.shape[0] > sr  # longer than 1 second
    assert float(abs(data).max()) > 0.01


def test_render_sheet_music_xml_svg_and_pdf(tmp_path: Path) -> None:
    arr = _sample_arrangement()
    xml_path, svg_paths, pdf_path = render_sheet_music(
        arr, output_dir=tmp_path, stem="render_test", render_svg=True, render_pdf=True
    )
    assert xml_path.exists()
    xml_text = xml_path.read_text(encoding="utf-8")
    assert "<score-partwise" in xml_text

    assert len(svg_paths) >= 1
    for svg_file in svg_paths:
        assert svg_file.exists()
        assert "<svg" in svg_file.read_text(encoding="utf-8")

    assert pdf_path is not None and pdf_path.exists()
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF")
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 1
