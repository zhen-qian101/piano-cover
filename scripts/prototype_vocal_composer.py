#!/usr/bin/env python3
"""Prototype & A/B benchmark: Phase 1+2 (and Phase 3) vs baseline `wanfeng-luhan`."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from piano_cover.arrange.composer import (  # noqa: E402
    compose_vocal_piano_arrangement,
    detect_vocal_phrases,
)
from piano_cover.arrange.express import apply_kth_expression  # noqa: E402
from piano_cover.arrange.hands import group_onset_clusters  # noqa: E402
from piano_cover.audio.beats import detect_beats  # noqa: E402
from piano_cover.audio.chords import estimate_chords  # noqa: E402
from piano_cover.audio.stems import separate_lead_vocal_cascade  # noqa: E402
from piano_cover.audio.transcribe import (  # noqa: E402
    _count_octave_glitches,
    transcribe_vocal_lead_sheet,
)
from piano_cover.ingest.media import resolve_ffmpeg  # noqa: E402
from piano_cover.models import (  # noqa: E402
    ArrangementBlueprint,
    ArrangementStyle,
    Difficulty,
    NoteEvent,
    SongMetadata,
    VocalLeadSheet,
)
from piano_cover.render.audio import encode_audio, find_default_sfz, render_midi_to_wav  # noqa: E402
from piano_cover.render.midi import write_midi  # noqa: E402
from piano_cover.render.sheet import render_sheet_music  # noqa: E402


def _measure_stereo_wash(wav_path: Path, t0: float, t1: float) -> dict[str, float]:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(data), int(round(t1 * sr)))
    seg = data[i0:i1]
    if len(seg) < 1024:
        return {"side_mid_db": 0.0, "lr_corr": 1.0, "rms_db": -120.0}
    if seg.shape[1] == 1:
        return {
            "side_mid_db": -120.0,
            "lr_corr": 1.0,
            "rms_db": round(20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(seg**2))))), 2),
        }
    left, right = seg[:, 0], seg[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    m_rms = float(np.sqrt(np.mean(mid**2)))
    s_rms = float(np.sqrt(np.mean(side**2)))
    sm_db = 20.0 * math.log10(max(1e-9, s_rms) / max(1e-9, m_rms))
    corr = (
        float(np.corrcoef(left, right)[0, 1])
        if np.std(left) > 1e-7 and np.std(right) > 1e-7
        else 1.0
    )
    rms = float(np.sqrt(np.mean(seg**2)))
    return {
        "side_mid_db": round(sm_db, 2),
        "lr_corr": round(corr, 3),
        "rms_db": round(20.0 * math.log10(max(1e-9, rms)), 2),
    }


def _measure_same_pitch_overlaps(notes: list[NoteEvent]) -> int:
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    last_end: dict[int, float] = {}
    overlaps = 0
    for n in ordered:
        prev = last_end.get(n.pitch)
        if prev is not None and prev > n.start + 0.002:
            overlaps += 1
        last_end[n.pitch] = max(last_end.get(n.pitch, 0.0), n.end)
    return overlaps


def _measure_midi_metrics(
    midi_path: Path,
    tempo_bpm: float,
    vocal_notes: list[NoteEvent] | None = None,
) -> dict[str, Any]:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    rh: list[NoteEvent] = []
    lh: list[NoteEvent] = []
    for idx, inst in enumerate(pm.instruments):
        if inst.is_drum:
            continue
        is_lh = "left" in inst.name.lower() or idx >= 1
        target = lh if is_lh else rh
        hand = "LH" if is_lh else "RH"
        for n in inst.notes:
            target.append(
                NoteEvent(
                    pitch=int(n.pitch),
                    start=float(n.start),
                    end=max(float(n.start) + 0.03, float(n.end)),
                    velocity=int(n.velocity),
                    hand=hand,
                )
            )
    rh.sort(key=lambda n: (n.start, n.pitch))
    lh.sort(key=lambda n: (n.start, n.pitch))

    # For baseline MIDI lacking voice tags, treat highest note in each RH onset cluster as vocal.
    v_seq = (
        list(vocal_notes)
        if vocal_notes
        else [max(c, key=lambda n: n.pitch) for c in group_onset_clusters(rh, 0.032)]
    )
    v_vels = [n.velocity for n in v_seq] or [0]
    acc_seq = list(lh)
    if not vocal_notes:
        vk = {(int(round(n.start * 1000)), n.pitch) for n in v_seq}
        acc_seq.extend([n for n in rh if (int(round(n.start * 1000)), n.pitch) not in vk])

    clear_3st = 0
    total_f = 0
    if v_seq:
        t = min(n.start for n in v_seq)
        t_max = max(n.end for n in v_seq)
        while t <= t_max:
            av = [n.pitch for n in v_seq if n.start <= t < n.end]
            if av:
                total_f += 1
                v_low = min(av)
                if not any(a.pitch > v_low - 3 for a in acc_seq if a.start <= t < a.end):
                    clear_3st += 1
            t += 0.01

    leads_ms: list[float] = []
    for vn in v_seq:
        near_lh = [ln.start for ln in lh if abs(ln.start - vn.start) <= 0.09]
        if near_lh:
            leads_ms.append((vn.start - min(near_lh, key=lambda x: abs(x - vn.start))) * 1000.0)

    bar_sec = (60.0 / max(20.0, tempo_bpm)) * 4.0
    n_bars = max(2, int(math.ceil(max((n.end for n in (*rh, *lh)), default=bar_sec) / bar_sec)))
    ioi_spread_ms: list[float] = []
    for b in range(n_bars):
        b0 = b * bar_sec
        near = [n.start for n in (*rh, *lh) if abs(n.start - b0) <= 0.14]
        if near:
            ioi_spread_ms.append(min(near, key=lambda t: abs(t - b0)) - b0)
    bar_durs_ms = [
        (bar_sec + (ioi_spread_ms[i + 1] - ioi_spread_ms[i])) * 1000.0
        for i in range(len(ioi_spread_ms) - 1)
    ]

    max_rh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(rh)),
        default=0,
    )
    max_lh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(lh)),
        default=0,
    )
    return {
        "rh_notes": len(rh),
        "lh_notes": len(lh),
        "total_notes": len(rh) + len(lh),
        "same_pitch_overlaps_rh": _measure_same_pitch_overlaps(rh),
        "same_pitch_overlaps_lh": _measure_same_pitch_overlaps(lh),
        "same_pitch_overlaps": _measure_same_pitch_overlaps(rh) + _measure_same_pitch_overlaps(lh),
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
        "vocal_clearance_3st_pct": round(100.0 * clear_3st / max(1, total_f), 2),
        "vocal_vel_std": round(float(np.std(v_vels)), 2),
        "vocal_vel_min": int(min(v_vels)),
        "vocal_vel_max": int(max(v_vels)),
        "median_melody_lead_ms": round(float(np.median(leads_ms)), 1) if leads_ms else 0.0,
        "bar_dur_std_ms": round(float(np.std(bar_durs_ms)), 1) if len(bar_durs_ms) > 1 else 0.0,
    }


def _decode_audio_to_float(path: Path, sr: int = 44100) -> np.ndarray:
    ffmpeg_bin = resolve_ffmpeg()
    if path.suffix.lower() == ".wav":
        data, _ = sf.read(str(path), dtype="float32", always_2d=True)
        return data
    assert ffmpeg_bin, "ffmpeg required to decode MP3"
    tmp_wav = path.with_suffix(".tmp_decode.wav")
    try:
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(path), "-ar", str(sr), "-ac", "2", str(tmp_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data, _ = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return data
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()


def _measure_audio_metrics(audio_path: Path, sr: int = 44100) -> dict[str, float]:
    data = _decode_audio_to_float(audio_path, sr=sr)
    rms = float(np.sqrt(np.mean(data**2)))
    pk = float(np.max(np.abs(data)))
    os_pk = max(
        float(np.max(np.abs(resample_poly(data[:, ch], 4, 1)))) for ch in range(data.shape[1])
    )
    rms_db = 20.0 * math.log10(max(1e-9, rms))
    pk_db = 20.0 * math.log10(max(1e-9, pk))
    tp_db = 20.0 * math.log10(max(1e-9, os_pk))
    # Mid-band (300–3400 Hz) ratio indicating vocal singing-register presence.
    mono = np.mean(data, axis=1)
    bp = butter(2, [300.0, 3400.0], btype="band", fs=sr, output="sos")
    mid_band = sosfilt(bp, mono)
    mid_rms = float(np.sqrt(np.mean(mid_band**2)))
    mid_ratio_db = 20.0 * math.log10(max(1e-9, mid_rms) / max(1e-9, rms))
    return {
        "rms_db": round(rms_db, 2),
        "peak_db": round(pk_db, 2),
        "true_peak_db": round(tp_db, 2),
        "crest_db": round(pk_db - rms_db, 2),
        "vocal_mid_ratio_db": round(mid_ratio_db, 2),
    }


def _export_clip_mp3(
    src_audio: Path, dst_mp3: Path, start_sec: float, dur_sec: float = 20.0
) -> None:
    ffmpeg_bin = resolve_ffmpeg()
    assert ffmpeg_bin, "ffmpeg required to export comparison clip"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_sec:.2f}",
            "-t",
            f"{dur_sec:.2f}",
            "-i",
            str(src_audio),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(dst_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _slice_wav(src: Path, dst: Path, t0: float, t1: float) -> tuple[Path, int]:
    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(data), int(round(t1 * sr)))
    sf.write(str(dst), data[i0:i1], sr, subtype="PCM_16")
    return dst, sr


def main() -> int:
    parser = argparse.ArgumentParser(description="Prototype Phase 1+2 / Phase 3 on a real song.")
    parser.add_argument(
        "--audio", type=Path, default=REPO_ROOT / "outputs/wanfeng_src/wanfeng_full.wav"
    )
    parser.add_argument(
        "--baseline-dir", type=Path, default=REPO_ROOT / "web/public/media/wanfeng-luhan"
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/wanfeng_proto_v2")
    parser.add_argument(
        "--stems-dir", type=Path, default=REPO_ROOT / "outputs/wanfeng_proto_v2/stems"
    )
    parser.add_argument("--mode", choices=("phase2", "phase3"), default="phase2")
    parser.add_argument("--slice-start", type=float, default=84.66)
    parser.add_argument("--slice-end", type=float, default=179.26)
    parser.add_argument("--clip-rel-start", type=float, default=14.02)
    parser.add_argument("--clip-dur", type=float, default=20.0)
    parser.add_argument("--title", default="Wan Feng (晚风)")
    parser.add_argument("--artist", default="Lu Han (鹿晗)")
    parser.add_argument("--blueprint", type=Path, default=None)
    parser.add_argument("--lyrics", action="store_true")
    parser.add_argument("--cleanup-patch", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stems_dir = args.stems_dir.resolve()
    stems_dir.mkdir(parents=True, exist_ok=True)

    # Slice source audio to match baseline showcase window apples-to-apples.
    slice_wav = out_dir / "source_slice.wav"
    _slice_wav(args.audio, slice_wav, args.slice_start, args.slice_end)

    # Phase 1: 3-stage RoFormer separation (reuse clean cached WAVs if already present).
    c_inst = stems_dir / "stage1_instrumental.wav"
    c_dry = stems_dir / "stage3_dry_lead.wav"
    if c_dry.is_file() and c_inst.is_file():
        print(f"[INFO] Reusing cached RoFormer stems from {stems_dir}")
        dry_vocal_path = c_dry
        inst_path = c_inst
    else:
        print("[INFO] Running 3-stage RoFormer cascade (BS-RoFormer -> Karaoke -> De-reverb)…")
        stems = separate_lead_vocal_cascade(
            slice_wav, stems_dir, use_karaoke=True, use_dereverb=True
        )
        dry_vocal_path = stems.dry_lead_vocals or stems.lead_vocals or stems.vocals
        inst_path = stems.accompaniment or slice_wav
        assert dry_vocal_path is not None and dry_vocal_path.exists()
        print(f"[INFO] Dry lead vocal: {dry_vocal_path}")
        print(f"[INFO] Instrumental:   {inst_path}")

    # Export clean excerpt of dry lead vocal for listening verification.
    _export_clip_mp3(
        dry_vocal_path, out_dir / "dry_lead_chorus2.mp3", args.clip_rel_start, args.clip_dur
    )

    # Beat grid & chords from pristine Stage-1 instrumental.
    beat_analysis_cache = REPO_ROOT / "outputs/wanfeng_src/beat_analysis.json"
    if beat_analysis_cache.is_file() and abs(args.slice_start - 84.66) < 0.2:
        ba = json.loads(beat_analysis_cache.read_text(encoding="utf-8"))
        bpm = float(ba["bpm"])
        beats_abs = np.asarray(ba["beats"], dtype=np.float64)
        beats_rel = (
            beats_abs[(beats_abs >= args.slice_start - 0.1) & (beats_abs <= args.slice_end + 0.1)]
            - args.slice_start
        )
        downbeats_abs = np.asarray(ba["downbeats"], dtype=np.float64)
        downbeats_rel = (
            downbeats_abs[
                (downbeats_abs >= args.slice_start - 0.1) & (downbeats_abs <= args.slice_end + 0.1)
            ]
            - args.slice_start
        )
    else:
        bpm, beats_rel, downbeats_rel = detect_beats(inst_path)

    # Load pristine Stage-1 instrumental once for chord estimation & key detection.
    y_inst, sr_i = librosa.load(str(inst_path), sr=22050, mono=True)
    chords = estimate_chords(y_inst, sr_i, beats_rel)
    chroma = np.mean(librosa.feature.chroma_cqt(y=y_inst, sr=sr_i), axis=1)
    ks_maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    ks_min = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    maj_names = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    min_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
    best_c, best_k = -2.0, "Eb"
    for pc in range(12):
        cm = float(np.corrcoef(chroma, np.roll(ks_maj, pc))[0, 1])
        cn = float(np.corrcoef(chroma, np.roll(ks_min, pc))[0, 1])
        if cm > best_c:
            best_c, best_k = cm, maj_names[pc]
        if cn > best_c:
            best_c, best_k = cn, f"{min_names[pc]}m"

    lyrics_words: list[dict[str, object]] | None = None
    if args.lyrics or args.mode == "phase3":
        from piano_cover.audio.lyrics import extract_timed_lyrics

        print("[INFO] Extracting timed lyrics via faster-whisper…")
        lyrics_words = extract_timed_lyrics(dry_vocal_path, language="zh", device="auto")
        (out_dir / "lyrics_words.json").write_text(
            json.dumps(lyrics_words, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[INFO] Extracted {len(lyrics_words)} timed syllable anchors.")

    vocal_notes, v_stats = transcribe_vocal_lead_sheet(
        dry_vocal_path,
        beat_times=beats_rel,
        tempo_bpm=bpm,
        key_signature=best_k,
        lyrics_words=lyrics_words,
    )
    print(f"[INFO] Vocal transcription: {json.dumps(v_stats)}")

    # Optional Gemini cleanup patch (Phase 3).
    cleanup_stats: dict[str, object] = {}
    if args.cleanup_patch and args.cleanup_patch.is_file():
        from piano_cover.arrange.gemini_composer import (
            apply_vocal_cleanup_patch,
            parse_vocal_cleanup_patch,
        )

        patch = parse_vocal_cleanup_patch(args.cleanup_patch)
        vocal_notes, cleanup_stats = apply_vocal_cleanup_patch(vocal_notes, patch)
        print(f"[INFO] Applied vocal cleanup patch: {json.dumps(cleanup_stats)}")

    # Save candidate vocal JSON for inspection / Gemini editing loop.
    (out_dir / "vocal_notes_candidate.json").write_text(
        json.dumps([n.model_dump() for n in vocal_notes], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "chords_detected.json").write_text(
        json.dumps([c.model_dump() for c in chords], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    phrases = detect_vocal_phrases(vocal_notes, bpm, "4/4")
    lead_sheet = VocalLeadSheet(
        metadata=SongMetadata(
            title=args.title,
            artist=f"{args.artist} · {args.mode.upper()} Prototype",
            source=str(args.audio),
        ),
        tempo_bpm=round(bpm, 2),
        time_signature="4/4",
        key_signature=best_k,
        beat_times=beats_rel.tolist() if hasattr(beats_rel, "tolist") else list(beats_rel),
        vocal_notes=vocal_notes,
        chords=chords,
        phrases=phrases,
    )

    blueprint: ArrangementBlueprint | None = None
    if args.blueprint and args.blueprint.is_file():
        from piano_cover.arrange.gemini_composer import parse_arrangement_blueprint

        blueprint = parse_arrangement_blueprint(args.blueprint)
        print(
            f"[INFO] Loaded Gemini blueprint: {len(blueprint.sections)} sections, {len(blueprint.bespoke_notes)} bespoke notes."
        )

    # Phase 2: Compose rich melody-aware arrangement + KTH expression.
    arr, comp_stats = compose_vocal_piano_arrangement(
        lead_sheet,
        style=ArrangementStyle.BALLAD,
        difficulty=Difficulty.ADVANCED,
        blueprint=blueprint,
    )
    expr_arr, expr_stats = apply_kth_expression(arr, phrases=phrases, blueprint=blueprint)
    print(f"[INFO] Composer stats: {json.dumps(comp_stats)}")
    print(f"[INFO] Expression stats: {json.dumps(expr_stats)}")

    stem_name = f"wanfeng_{args.mode}"
    mid_path = out_dir / f"{stem_name}.mid"
    wav_path = out_dir / f"{stem_name}.wav"
    mp3_path = out_dir / f"{stem_name}.mp3"

    write_midi(expr_arr, mid_path)
    sfz_path = find_default_sfz()
    audio_backend = "pysfizz" if sfz_path else "symusic"
    print(f"[INFO] Rendering MIDI -> WAV with backend={audio_backend} sfz={sfz_path}")
    render_midi_to_wav(mid_path, wav_path, soundfont_path=sfz_path, backend=audio_backend)
    encode_audio(wav_path, mp3_path, bitrate="192k")

    xml_path, svg_paths, pdf_path = render_sheet_music(expr_arr, out_dir, stem_name)
    print(
        f"[INFO] Engraved score: {xml_path.name}, {len(svg_paths)} SVGs, pdf={pdf_path.name if pdf_path else None}"
    )

    # Export 20 s Chorus 2 A/B MP3 clips.
    base_mp3 = args.baseline_dir / "wanfeng-luhan.mp3"
    base_mid = args.baseline_dir / "wanfeng-luhan.mid"
    if base_mp3.exists():
        _export_clip_mp3(
            base_mp3, out_dir / "baseline_chorus2.mp3", args.clip_rel_start, args.clip_dur
        )
    _export_clip_mp3(
        mp3_path, out_dir / f"proto_{args.mode}_chorus2.mp3", args.clip_rel_start, args.clip_dur
    )

    # Measure wet baseline vocal stem vs new bone-dry lead vocal stem.
    old_vox = REPO_ROOT / "outputs/wanfeng_src/stems/htdemucs_6s/wanfeng_full/vocals.wav"
    old_vox_wash = (
        _measure_stereo_wash(
            old_vox,
            args.slice_start + args.clip_rel_start,
            args.slice_start + args.clip_rel_start + args.clip_dur,
        )
        if old_vox.exists()
        else {}
    )
    new_vox_wash = _measure_stereo_wash(
        dry_vocal_path, args.clip_rel_start, args.clip_rel_start + args.clip_dur
    )

    # Raw octave jump comparison on the Chorus 2 clip.
    old_vox_oct = None
    if old_vox.exists():
        old_vox_slice = out_dir / "_old_vox_c2.wav"
        _slice_wav(
            old_vox,
            old_vox_slice,
            args.slice_start + args.clip_rel_start,
            args.slice_start + args.clip_rel_start + args.clip_dur,
        )
        from piano_cover.audio.transcribe import extract_vocal_f0_consensus

        _, old_f0, old_conf = extract_vocal_f0_consensus(old_vox_slice, hop_sec=0.01)
        old_vox_oct = _count_octave_glitches(old_f0, (old_f0 > 50.0) & (old_conf >= 0.45))
        old_vox_slice.unlink(missing_ok=True)

    expr_vocal = [n for n in expr_arr.rh_notes if n.voice == "vocal_lead"]
    metrics: dict[str, Any] = {
        "mode": args.mode,
        "key_signature": best_k,
        "tempo_bpm": round(bpm, 2),
        "audio_backend": f"{audio_backend} ({sfz_path.name if sfz_path else 'default'})",
        "vocal_stem_comparison_chorus2": {
            "baseline_htdemucs_6s": {**old_vox_wash, "raw_octave_jumps_c2": old_vox_oct},
            "roformer_dry_lead": {
                **new_vox_wash,
                "raw_octave_jumps_full": v_stats["octave_glitches_raw"],
            },
        },
        "baseline": {
            "midi": _measure_midi_metrics(base_mid, bpm) if base_mid.exists() else {},
            "audio": _measure_audio_metrics(base_mp3) if base_mp3.exists() else {},
        },
        "prototype": {
            "vocal_stats": v_stats,
            "cleanup_stats": cleanup_stats,
            "composer_stats": comp_stats,
            "expression_stats": expr_stats,
            "midi": _measure_midi_metrics(mid_path, bpm, vocal_notes=expr_vocal),
            "audio": _measure_audio_metrics(mp3_path),
            "svg_count": len(svg_paths),
        },
    }
    (out_dir / "ab_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[DONE] Saved A/B metrics to {out_dir / 'ab_metrics.json'}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
