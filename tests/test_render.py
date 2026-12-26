"""Tests for MIDI, audio synthesis, MusicXML, Verovio SVG, and PDF rendering."""

from __future__ import annotations

from pathlib import Path

import pretty_midi
import pytest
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


def test_exp_decay_envelope_matches_scalar_reference() -> None:
    import numpy as np

    from piano_cover.render.audio import _exp_decay_envelope

    rng = np.random.default_rng(7)
    x = rng.exponential(scale=0.3, size=10000).astype(np.float64)
    x[1000] = 5.0
    x[4095] = 4.2
    x[4096] = 0.1
    alpha = float(np.exp(-1.0 / (48000 * 0.085)))

    got = _exp_decay_envelope(x, alpha)
    ref = np.empty_like(x)
    cur = 0.0
    for i, val in enumerate(x):
        dec = cur * alpha
        cur = float(val) if val > dec else dec
        ref[i] = cur
    assert float(np.max(np.abs(got - ref))) < 1e-12

    # Edge cases: empty, single sample, alpha <= 0, alpha >= 1.
    assert len(_exp_decay_envelope(np.array([], dtype=np.float64), alpha)) == 0
    assert np.allclose(_exp_decay_envelope(x[:10], 0.0), x[:10])
    assert np.allclose(_exp_decay_envelope(x[:10], 1.0), np.maximum.accumulate(x[:10]))


def test_lookahead_limit_enforces_inter_sample_true_peak_ceiling() -> None:
    import numpy as np

    from piano_cover.render.audio import _lookahead_limit, _measure_true_peak

    sr = 48000
    t = np.arange(sr // 4, dtype=np.float64)
    # Quarter-rate cosine shifted by pi/4: sample peak ~0.700 (below 0.85*ceil), true peak ~1.08!
    sig = (np.cos(0.5 * np.pi * t + 0.25 * np.pi) * 0.99).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    ceiling_db = -1.5
    ceiling = float(10.0 ** (ceiling_db / 20.0))

    assert float(np.max(np.abs(stereo))) < ceiling * 0.85
    assert _measure_true_peak(stereo) > ceiling

    limited = _lookahead_limit(stereo, sr=sr, ceiling_db=ceiling_db)
    assert _measure_true_peak(limited) <= ceiling + 1e-4


def test_prepare_hall_ir_strips_direct_spike_and_adds_predelay() -> None:
    import numpy as np

    from piano_cover.render.audio import _prepare_hall_ir

    sr = 48000
    rng = np.random.default_rng(11)
    n = int(0.8 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Construct raw IR with dominant 0.5 ms direct spike + exponential hall tail.
    tail = (rng.standard_normal((n, 2)).astype(np.float32) * 0.015) * np.exp(-5.0 * t)[:, None]
    tail[24, :] = 2.5  # > 90% of energy in first 3 ms

    conditioned = _prepare_hall_ir(tail, sr=sr, predelay_ms=16.0)
    pre_samples = int(round(0.016 * sr))
    assert float(np.max(np.abs(conditioned[: pre_samples - 1]))) == 0.0
    norm = float(np.sqrt(np.sum(conditioned**2) / 2.0))
    assert norm == pytest.approx(1.0, abs=1e-3)


def test_midi_trims_same_pitch_overlaps_and_normalizes_pedals(tmp_path: Path) -> None:
    arr = PianoArrangement(
        tempo_bpm=100.0,
        rh_notes=[
            NoteEvent(pitch=64, start=0.0, end=0.8, velocity=70, hand="RH"),
            NoteEvent(pitch=64, start=0.0, end=0.5, velocity=95, hand="RH"),  # duplicate strike
            NoteEvent(pitch=64, start=0.4, end=1.0, velocity=88, hand="RH"),  # overlaps first
        ],
        lh_notes=[NoteEvent(pitch=48, start=0.0, end=1.0, velocity=64, hand="LH")],
        pedal_events=[
            PedalEvent(start=0.0, end=0.8, value=110),
            PedalEvent(start=0.5, end=1.2, value=120),  # overlapping pedal
        ],
    )
    mid_path = write_midi(arr, tmp_path / "clean_overlaps.mid")
    pm = pretty_midi.PrettyMIDI(str(mid_path))

    rh_notes = sorted(pm.instruments[0].notes, key=lambda n: n.start)
    assert len(rh_notes) == 2
    assert rh_notes[0].velocity == 95
    assert rh_notes[0].end <= rh_notes[1].start

    for inst in pm.instruments:
        cc_times = [cc.time for cc in inst.control_changes]
        assert cc_times == sorted(cc_times)
        cc64 = [cc for cc in inst.control_changes if cc.number == 64]
        assert cc64[-1].value == 0


def test_sheet_handles_malformed_signatures_and_matches_measure_counts() -> None:
    from music21 import stream as m21_stream

    from piano_cover.render.sheet import arrangement_to_music21_score

    arr = PianoArrangement(
        tempo_bpm=100.0,
        time_signature="bad/meter",
        key_signature="Bb major",
        rh_notes=[
            NoteEvent(pitch=74, start=0.0, end=1.0, velocity=92, hand="RH", voice="vocal_lead"),
            NoteEvent(pitch=62, start=0.0, end=0.5, velocity=56, hand="RH", voice="rh_harmony"),
            NoteEvent(pitch=77, start=4.8, end=5.4, velocity=95, hand="RH", voice="vocal_lead"),
        ],
        lh_notes=[
            NoteEvent(pitch=46, start=0.0, end=1.0, velocity=60, hand="LH", voice="lh_bass"),
        ],
    )
    score = arrangement_to_music21_score(arr)
    parts = list(score.parts)
    assert len(parts) == 2
    rh_meas = list(parts[0].getElementsByClass(m21_stream.Measure))
    lh_meas = list(parts[1].getElementsByClass(m21_stream.Measure))
    assert len(rh_meas) == len(lh_meas) >= 2


def test_sheet_two_voice_unquantized_rh_tail_exports_musicxml_and_pdf(tmp_path: Path) -> None:
    from music21 import stream as m21_stream

    from piano_cover.render.sheet import arrangement_to_music21_score

    cases = [
        ("bpm_76_9_4_4", 76.9, "4/4", 99.8983, 100.2246),
        ("bpm_65_2_4_4", 65.2, "4/4", 98.1234, 102.8457),
        ("long_lh_tail", 76.9, "4/4", 1.0, 60.2246),
        ("meter_3_4", 76.9, "3/4", 10.37, 14.91),
        ("meter_6_8", 65.2, "6/8", 8.13, 12.67),
    ]
    for name, bpm, ts, lh_end, rh_end in cases:
        arr = PianoArrangement(
            tempo_bpm=bpm,
            time_signature=ts,
            key_signature="D",
            rh_notes=[
                NoteEvent(
                    pitch=74, start=0.35, end=1.2, velocity=94, hand="RH", voice="vocal_lead"
                ),
                NoteEvent(
                    pitch=66, start=0.35, end=1.0, velocity=62, hand="RH", voice="rh_harmony"
                ),
                NoteEvent(
                    pitch=76,
                    start=rh_end - 0.85,
                    end=rh_end,
                    velocity=96,
                    hand="RH",
                    voice="vocal_lead",
                ),
            ],
            lh_notes=[
                NoteEvent(pitch=50, start=0.35, end=min(lh_end, 1.0), velocity=60, hand="LH"),
                NoteEvent(
                    pitch=38,
                    start=max(0.35, lh_end - 0.6),
                    end=lh_end,
                    velocity=62,
                    hand="LH",
                ),
            ],
        )
        score = arrangement_to_music21_score(arr)
        parts = list(score.parts)
        assert len(parts) == 2
        rh_meas = list(parts[0].getElementsByClass(m21_stream.Measure))
        lh_meas = list(parts[1].getElementsByClass(m21_stream.Measure))
        assert len(rh_meas) == len(lh_meas) >= 1
        assert all(el.duration.type != "inexpressible" for el in score.recurse().notesAndRests)

        xml_path, svg_paths, pdf_path = render_sheet_music(
            arr, output_dir=tmp_path / name, stem=name, render_svg=True, render_pdf=True
        )
        assert xml_path.exists() and "<score-partwise" in xml_path.read_text(encoding="utf-8")
        assert len(svg_paths) >= 1 and all(
            "<svg" in p.read_text(encoding="utf-8") for p in svg_paths
        )
        assert (
            pdf_path is not None and pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF")
        )


def test_gpu_video_bitrate_budget_fits_r2_cap() -> None:
    from piano_cover.render.gpu_video import _compute_video_bitrate_budget

    cap = 23 * 1024 * 1024
    for dur in (90.0, 150.0, 240.0, 360.0):
        a_kbps, target_v, max_v, crf, cq = _compute_video_bitrate_budget(dur, cap)
        assert 350 <= target_v <= max_v <= 1550
        assert 21 <= crf <= 25 and 23 <= cq <= 27
        est_bytes = ((a_kbps + max_v) * 1000.0 / 8.0) * dur
        # Short durations clamp at reasonable floor; typical <= 240s stays comfortably < 25 MiB.
        if dur <= 240.0:
            assert est_bytes < 25 * 1024 * 1024
