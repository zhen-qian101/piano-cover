"""Offline unit tests for the locked-vocal piano composer, expression, lyrics, and rendering."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from piano_cover.arrange.composer import (
    compose_vocal_piano_arrangement,
    detect_vocal_phrases,
    enforce_vocal_standout_invariants,
)
from piano_cover.arrange.express import apply_kth_expression
from piano_cover.arrange.gemini_composer import (
    apply_vocal_cleanup_patch,
    build_arrangement_blueprint_prompt,
    build_vocal_cleanup_prompt,
    parse_arrangement_blueprint,
    parse_vocal_cleanup_patch,
)
from piano_cover.arrange.textures import (
    TEXTURE_NAMES,
    render_texture_segment,
    select_phrase_textures,
)
from piano_cover.audio.lyrics import extract_timed_lyrics, split_cjk_word_by_energy
from piano_cover.audio.transcribe import (
    extract_vocal_f0_consensus,
    transcribe_vocal_lead_sheet,
)
from piano_cover.models import (
    ArrangementBlueprint,
    ArrangementStyle,
    BlueprintNote,
    ChordEvent,
    ChordReharm,
    Difficulty,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    SectionPlan,
    SongMetadata,
    VocalLeadSheet,
)
from piano_cover.render.audio import _render_with_pysfizz, render_midi_to_wav
from piano_cover.render.midi import write_midi
from piano_cover.render.sheet import arrangement_to_music21_score


def _sample_chords() -> list[ChordEvent]:
    return [
        ChordEvent(start=0.0, end=2.0, root_pc=3, quality="maj9", symbol="Ebmaj9"),
        ChordEvent(start=2.0, end=4.0, root_pc=0, quality="m9", symbol="Cm9"),
        ChordEvent(start=4.0, end=6.0, root_pc=8, quality="maj9", symbol="Abmaj9"),
        ChordEvent(start=6.0, end=8.0, root_pc=10, quality="7sus4", symbol="Bb7sus4"),
    ]


def _sample_vocal_notes(base_pitch: int = 58) -> list[NoteEvent]:
    return [
        NoteEvent(
            pitch=base_pitch + offset,
            start=0.5 + idx * 0.5,
            end=0.92 + idx * 0.5,
            velocity=96,
            hand="RH",
            voice="vocal_lead",
        )
        for idx, offset in enumerate([0, 2, 4, 7, 5, 4, 2, 0])
    ]


def test_all_12_textures_emit_valid_piano_notes() -> None:
    chord = ChordEvent(start=0.0, end=3.2, root_pc=3, quality="maj9", symbol="Ebmaj9")
    prev_center: float | None = None
    assert len(TEXTURE_NAMES) == 12

    for tex in TEXTURE_NAMES:
        notes, prev_center = render_texture_segment(
            texture=tex,
            chord=chord,
            start=0.0,
            end=3.2,
            beat_sec=0.8,
            base_vel=52,
            density_scale=1.0,
            prev_center_pitch=prev_center,
            upper_ceiling=60,
        )
        if tex == "tacet_breath":
            assert notes == []
        else:
            assert len(notes) >= 1
            for n in notes:
                assert 21 <= n.pitch <= 108
                assert n.end > n.start
                assert 1 <= n.velocity <= 127


def test_select_phrase_textures_covers_all_bars() -> None:
    v_notes = _sample_vocal_notes(base_pitch=67)
    phrases = detect_vocal_phrases(v_notes, tempo_bpm=75.0, time_signature="4/4")
    plans = select_phrase_textures(phrases, total_bars=16, style=ArrangementStyle.BALLAD)
    assert plans
    assert plans[0].start_bar == 0
    assert plans[-1].end_bar == 15
    covered = [b for p in plans for b in range(p.start_bar, p.end_bar + 1)]
    assert covered == list(range(16))


def test_enforce_vocal_standout_invariants_hard_gates() -> None:
    vocal = [
        NoteEvent(pitch=67, start=1.0, end=1.8, velocity=100, hand="RH", voice="vocal_lead"),
        NoteEvent(pitch=67, start=1.85, end=2.5, velocity=98, hand="RH", voice="vocal_lead"),
    ]
    # Include colliding RH harmony, overly wide span, loud accomp, and fill overlapping next vocal.
    rh_acc = [
        NoteEvent(pitch=66, start=1.0, end=1.7, velocity=115, hand="RH", voice="rh_harmony"),
        NoteEvent(pitch=50, start=1.0, end=1.6, velocity=95, hand="RH", voice="rh_harmony"),
        NoteEvent(pitch=64, start=0.2, end=1.2, velocity=70, hand="RH", voice="rh_fill"),
    ]
    lh_notes = [
        NoteEvent(pitch=36, start=1.0, end=1.9, velocity=90, hand="LH", voice="lh_bass"),
        NoteEvent(pitch=55, start=1.0, end=1.9, velocity=90, hand="LH", voice="lh_accomp"),
        NoteEvent(pitch=67, start=1.0, end=1.9, velocity=95, hand="LH", voice="lh_accomp"),
    ]

    rh_out, lh_out, stats = enforce_vocal_standout_invariants(
        vocal, rh_acc, lh_notes, min_gap_semitones=3, max_span=12, vel_margin=22
    )
    emitted_v = [n for n in rh_out if n.voice == "vocal_lead"]
    assert len(emitted_v) == 2
    assert [(n.pitch, n.start) for n in emitted_v] == [(n.pitch, n.start) for n in vocal]
    assert stats["vocal_clearance_3st_pct"] == 100.0
    assert int(stats["max_rh_span"]) <= 12  # type: ignore[arg-type]
    assert int(stats["max_lh_span"]) <= 12  # type: ignore[arg-type]

    # Fill starting before vocal entrance must be clipped >= 0.14 s before vocal start (1.0).
    fills = [n for n in rh_out if n.voice == "rh_fill"]
    for f in fills:
        assert f.end <= 1.0 - 0.14 + 1e-6

    # Zero same-pitch overlaps per hand.
    for hand_notes in (rh_out, lh_out):
        ordered = sorted(hand_notes, key=lambda n: (n.start, n.pitch))
        last_end: dict[int, float] = {}
        for n in ordered:
            if n.pitch in last_end:
                assert last_end[n.pitch] <= n.start + 1e-6
            last_end[n.pitch] = max(last_end.get(n.pitch, 0.0), n.end)


def test_compose_auto_octave_lift_and_blueprint_injection() -> None:
    # Low male vocal (median < 64) should auto-lift +12 st.
    low_sheet = VocalLeadSheet(
        metadata=SongMetadata(title="Low", artist="Test"),
        tempo_bpm=75.0,
        key_signature="Eb",
        vocal_notes=_sample_vocal_notes(base_pitch=55),
        chords=_sample_chords(),
    )
    bp = ArrangementBlueprint(
        sections=[
            SectionPlan(
                name="verse",
                start_bar=0,
                end_bar=3,
                texture="rnb_jazz_shell_9th",
                dynamic="mp",
                density=0.9,
                rubato_pct=0.02,
                pedal_depth=96,
                rh_harmony=True,
            )
        ],
        reharmonizations=[
            ChordReharm(bar=0, beat=0.0, symbol="Ebmaj9", root_pc=3, quality="maj9", bass_pc=3),
            ChordReharm(bar=1, beat=0.0, symbol="Eb/G", root_pc=3, quality="maj", bass_pc=7),
        ],
        bespoke_notes=[
            BlueprintNote(bar=0, beat=0.0, dur_beats=0.5, pitch=55, velocity=50, hand="RH"),
        ],
    )
    arr_low, stats_low = compose_vocal_piano_arrangement(
        low_sheet, style=ArrangementStyle.BALLAD, difficulty=Difficulty.ADVANCED, blueprint=bp
    )
    assert stats_low["octave_shift_st"] == 12
    assert stats_low["bespoke_notes_added"] == 1
    assert any(c.symbol == "Eb/G" for c in arr_low.chords)
    assert min(n.pitch for n in arr_low.rh_notes if n.voice == "vocal_lead") >= 67

    # High soprano vocal (median >= 64) stays at 0 st shift.
    high_sheet = low_sheet.model_copy(update={"vocal_notes": _sample_vocal_notes(base_pitch=67)})
    _arr_high, stats_high = compose_vocal_piano_arrangement(high_sheet)
    assert stats_high["octave_shift_st"] == 0


def test_apply_kth_expression_metrics_and_pedal() -> None:
    vocal = [
        NoteEvent(
            pitch=67 + (i % 5) * 2,
            start=i * 0.5,
            end=i * 0.5 + 0.45,
            velocity=92,
            hand="RH",
            voice="vocal_lead",
        )
        for i in range(12)
    ]
    lh = []
    for i in range(0, 12, 2):
        st = i * 0.5
        for p in (39, 46, 51):
            lh.append(NoteEvent(pitch=p, start=st, end=st + 0.9, velocity=52, hand="LH"))

    chords = [
        ChordEvent(start=0.0, end=2.0, root_pc=3, quality="maj9", symbol="Ebmaj9"),
        ChordEvent(start=2.0, end=4.0, root_pc=8, quality="maj9", symbol="Abmaj9"),
        ChordEvent(start=4.0, end=6.0, root_pc=10, quality="7", symbol="Bb7"),
    ]
    arr = PianoArrangement(
        tempo_bpm=60.0,
        time_signature="4/4",
        key_signature="Eb",
        rh_notes=vocal,
        lh_notes=lh,
        chords=chords,
    )
    bp = ArrangementBlueprint(
        sections=[
            SectionPlan(
                name="verse", start_bar=0, end_bar=0, texture="rnb_jazz_shell_9th", dynamic="p"
            ),
            SectionPlan(
                name="chorus",
                start_bar=1,
                end_bar=2,
                texture="chorus_octave_bass_wave",
                dynamic="ff",
                pedal_depth=114,
            ),
        ]
    )
    expr_arr, stats = apply_kth_expression(arr, blueprint=bp)
    assert float(stats["median_melody_lead_ms"]) < 0.0  # type: ignore[arg-type]
    assert float(stats["vocal_vel_std"]) >= 5.0  # type: ignore[arg-type]
    assert len(expr_arr.pedal_events) == 3

    # Verify upward LH roll on first 3-note chord cluster.
    first_chord = sorted([n for n in expr_arr.lh_notes if n.start < 0.2], key=lambda n: n.pitch)
    assert len(first_chord) == 3
    assert first_chord[0].start < first_chord[1].start < first_chord[2].start

    # Phrase-final note trimmed (breath pause < original 0.45 s).
    v_out = sorted([n for n in expr_arr.rh_notes if n.voice == "vocal_lead"], key=lambda n: n.start)
    assert v_out[-1].duration < 0.45

    # Zero same-pitch overlaps post-expression.
    for hand_notes in (expr_arr.rh_notes, expr_arr.lh_notes):
        ordered = sorted(hand_notes, key=lambda n: (n.start, n.pitch))
        last_end: dict[int, float] = {}
        for n in ordered:
            if n.pitch in last_end:
                assert last_end[n.pitch] <= n.start + 1e-6
            last_end[n.pitch] = max(last_end.get(n.pitch, 0.0), n.end)


def test_gemini_composer_patch_and_blueprint_parsing() -> None:
    fenced_patch = """```json
    {
      "edits": [
        {"action": "delete", "index": 0, "reason": "noise"},
        {"action": "shift_pitch", "index": 1, "pitch_delta": 24, "reason": "clamped"},
        {"action": "adjust_timing", "index": 2, "start_delta_sec": -1.5, "end_delta_sec": 0.1},
        {"action": "split", "index": 3, "split_offset_sec": 0.2},
        {"action": "delete", "index": 99}
      ],
      "notes": "audit ok"
    }
    ```"""
    patch = parse_vocal_cleanup_patch(fenced_patch)
    base = [
        NoteEvent(pitch=60, start=0.0, end=0.2, velocity=80, hand="RH", voice="vocal_lead"),
        NoteEvent(pitch=60, start=0.5, end=0.9, velocity=80, hand="RH", voice="vocal_lead"),
        NoteEvent(pitch=64, start=1.2, end=1.6, velocity=80, hand="RH", voice="vocal_lead"),
        NoteEvent(pitch=67, start=2.0, end=2.6, velocity=80, hand="RH", voice="vocal_lead"),
    ]
    cleaned, stats = apply_vocal_cleanup_patch(base, patch)
    assert stats["deleted"] == 1
    assert stats["shifted"] == 1
    assert stats["retimed"] == 1
    assert stats["split"] == 1
    assert stats["ignored"] == 1
    assert len(cleaned) == 4  # 4 - 1 deleted + 1 split
    assert cleaned[0].pitch == 72  # pitch_delta clamped to +12
    assert cleaned[1].start == pytest.approx(0.85, abs=1e-3)  # start_delta clamped to -0.35

    fenced_bp = json.dumps(
        {
            "sections": [
                {
                    "name": "verse",
                    "start_bar": 0,
                    "end_bar": 3,
                    "texture": "nonexistent_texture",
                    "density": 5.0,
                    "rubato_pct": 0.5,
                }
            ],
            "reharmonizations": [
                {"bar": 0, "beat": 0.0, "symbol": "Cweird", "root_pc": 15, "quality": "bogus"}
            ],
            "bespoke_notes": [
                {"bar": 0, "beat": 1.0, "dur_beats": 0.5, "pitch": 62, "velocity": 120}
            ],
        }
    )
    bp = parse_arrangement_blueprint(f"```json\n{fenced_bp}\n```")
    assert bp.sections[0].texture == "ballad_1_5_8_10_arp"
    assert bp.sections[0].density == 1.8
    assert bp.sections[0].rubato_pct == 0.08
    assert bp.reharmonizations[0].root_pc == 3
    assert bp.reharmonizations[0].quality == "maj"
    assert bp.bespoke_notes[0].velocity == 92

    p1 = build_vocal_cleanup_prompt(cleaned, [{"word": "晚", "start": 0.5}], "Eb", 68.2)
    assert "VocalCleanupPatch" in p1 and "晚" in p1
    ls = VocalLeadSheet(
        metadata=SongMetadata(title="Wan Feng", artist="Lu Han"),
        tempo_bpm=68.2,
        key_signature="Eb",
        chords=_sample_chords(),
    )
    p2 = build_arrangement_blueprint_prompt(ls, style_hint="ballad")
    assert "ArrangementBlueprint" in p2 and "rnb_jazz_shell_9th" in p2


def test_lyrics_cjk_split_and_graceful_missing_whisper(monkeypatch, tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    # First half louder than second half so energy-weighted split gives longer first window.
    y = np.where(t < 0.5, 0.8 * np.sin(2 * np.pi * 440 * t), 0.1 * np.sin(2 * np.pi * 440 * t))
    parts = split_cjk_word_by_energy("晚风", 0.0, 1.0, y, sr, probability=0.92)
    assert [p["word"] for p in parts] == ["晚", "风"]
    assert float(parts[0]["end"]) > 0.5  # type: ignore[arg-type]
    assert float(parts[1]["end"]) == pytest.approx(1.0, abs=1e-3)  # type: ignore[arg-type]

    single = split_cjk_word_by_energy("hello", 0.1, 0.5, y, sr)
    assert single == [{"word": "hello", "start": 0.1, "end": 0.5, "probability": 1.0}]

    wav = tmp_path / "dry.wav"
    sf.write(str(wav), y, sr)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert extract_timed_lyrics(wav, device="cpu") == []


def test_transcribe_vocal_f0_fallback_and_lyric_split(monkeypatch, tmp_path: Path) -> None:
    sr = 16000
    dur = 1.6
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    y = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
    wav = tmp_path / "sine440.wav"
    sf.write(str(wav), y, sr)

    monkeypatch.setitem(sys.modules, "swift_f0", None)
    monkeypatch.setitem(sys.modules, "torchfcpe", None)

    times, f0, conf = extract_vocal_f0_consensus(wav, hop_sec=0.01)
    assert len(times) == len(f0) == len(conf)
    voiced_f0 = f0[(f0 > 50.0) & (conf >= 0.45)]
    assert len(voiced_f0) > 50
    assert abs(float(np.median(voiced_f0)) - 440.0) < 10.0

    notes, stats = transcribe_vocal_lead_sheet(
        wav,
        tempo_bpm=120.0,
        key_signature="A",
        lyrics_words=[
            {"word": "晚", "start": 0.1, "end": 0.8},
            {"word": "风", "start": 0.8, "end": 1.5},
        ],
    )
    assert len(notes) >= 2
    assert all(n.pitch == 69 for n in notes)
    assert stats["same_pitch_overlaps"] == 0
    assert stats["lyric_splits_used"] == 2


def test_midi_writes_cc64_on_both_tracks(tmp_path: Path) -> None:
    arr = PianoArrangement(
        tempo_bpm=80.0,
        rh_notes=[
            NoteEvent(pitch=72, start=0.0, end=1.0, velocity=95, hand="RH", voice="vocal_lead")
        ],
        lh_notes=[NoteEvent(pitch=48, start=0.0, end=1.0, velocity=55, hand="LH", voice="lh_bass")],
        pedal_events=[PedalEvent(start=0.05, end=0.95, value=100)],
    )
    mid_path = tmp_path / "both_cc64.mid"
    write_midi(arr, mid_path)
    pm = pretty_midi.PrettyMIDI(str(mid_path))
    assert len(pm.instruments) == 2
    for inst in pm.instruments:
        cc64 = [cc for cc in inst.control_changes if cc.number == 64]
        assert len(cc64) >= 2
        assert any(cc.value == 100 for cc in cc64)
        assert any(cc.value == 0 for cc in cc64)


def test_sheet_exports_two_voice_treble_staff(tmp_path: Path) -> None:
    arr = PianoArrangement(
        tempo_bpm=80.0,
        key_signature="Eb",
        rh_notes=[
            NoteEvent(pitch=70, start=0.0, end=1.5, velocity=100, hand="RH", voice="vocal_lead"),
            NoteEvent(pitch=63, start=0.0, end=1.5, velocity=58, hand="RH", voice="rh_harmony"),
        ],
        lh_notes=[NoteEvent(pitch=48, start=0.0, end=1.5, velocity=55, hand="LH", voice="lh_bass")],
    )
    score = arrangement_to_music21_score(arr)
    xml_path = tmp_path / "two_voice.musicxml"
    score.write("musicxml", fp=str(xml_path))
    text = xml_path.read_text(encoding="utf-8")
    assert "<voice>1</voice>" in text
    assert "<voice>2</voice>" in text


def test_render_pysfizz_mocked_and_additive_fallback(monkeypatch, tmp_path: Path) -> None:
    arr = PianoArrangement(
        tempo_bpm=90.0,
        rh_notes=[NoteEvent(pitch=72, start=0.0, end=0.5, velocity=95, hand="RH")],
        lh_notes=[NoteEvent(pitch=48, start=0.0, end=0.5, velocity=60, hand="LH")],
        pedal_events=[PedalEvent(start=0.02, end=0.45, value=80)],
    )
    mid_path = tmp_path / "synth.mid"
    write_midi(arr, mid_path)

    fake_sfz = tmp_path / "dummy.sfz"
    fake_sfz.write_text("<group>\n", encoding="utf-8")

    class FakeSynth:
        def __init__(self, sample_rate: int = 44100, block_size: int = 1024) -> None:
            self.sr = sample_rate
            self.loaded: str | None = None

        def load_sfz_file(self, path: str) -> None:
            self.loaded = path

        def render_note(self, pitch: int, vel: int, on_dur: float, render_dur: float) -> np.ndarray:
            n = max(64, int(round(render_dur * self.sr)))
            t = np.arange(n, dtype=np.float32) / float(self.sr)
            freq = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            wave = 0.25 * (vel / 127.0) * np.sin(2.0 * np.pi * freq * t) * np.exp(-3.0 * t)
            return np.stack([wave, wave], axis=0)  # (2, N) float32 matching pysfizz 0.1.3

    fake_mod = types.ModuleType("pysfizz")
    fake_mod.Synth = FakeSynth  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pysfizz", fake_mod)

    wav_sfz = tmp_path / "out_sfz.wav"
    _render_with_pysfizz(mid_path, wav_sfz, fake_sfz, sample_rate=22050)
    data, sr = sf.read(str(wav_sfz), dtype="float32", always_2d=True)
    assert sr == 22050 and data.shape[1] == 2 and float(np.max(np.abs(data))) > 0.01

    wav_add = tmp_path / "out_add.wav"
    render_midi_to_wav(mid_path, wav_add, sample_rate=22050, backend="additive")
    data2, sr2 = sf.read(str(wav_add), dtype="float32", always_2d=True)
    assert sr2 == 22050 and data2.shape[1] == 2 and float(np.max(np.abs(data2))) > 0.01
