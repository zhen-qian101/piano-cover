"""Melody extraction (`torchfcpe` / `librosa.pyin`) and solo-piano AMT (`transkun` v2)."""

from __future__ import annotations

import gc
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import median_filter

from piano_cover.models import NoteEvent, clamp_piano_pitch


def _f0_to_notes(
    f0_hz: np.ndarray,
    frame_times: np.ndarray,
    voiced_mask: np.ndarray,
    min_duration_sec: float = 0.08,
    max_pitch_jump_semitones: float = 0.75,
) -> list[NoteEvent]:
    """Segment frame-wise F0 contour into clean quantized melody `NoteEvent`s."""
    notes: list[NoteEvent] = []
    if len(f0_hz) == 0 or len(frame_times) == 0:
        return notes

    hop_sec = float(np.median(np.diff(frame_times))) if len(frame_times) > 1 else 0.023
    valid = voiced_mask & np.isfinite(f0_hz) & (f0_hz > 50.0)
    midi = np.full_like(f0_hz, np.nan, dtype=np.float64)
    midi[valid] = librosa.hz_to_midi(f0_hz[valid])

    seg_start: int | None = None
    seg_pitches: list[float] = []

    def _flush(end_idx: int) -> None:
        nonlocal seg_start, seg_pitches
        if seg_start is None or not seg_pitches:
            seg_start = None
            seg_pitches = []
            return
        start_t = float(frame_times[seg_start])
        end_t = float(frame_times[min(end_idx, len(frame_times) - 1)]) + hop_sec
        if end_t - start_t >= min_duration_sec:
            pitch = clamp_piano_pitch(int(round(float(np.median(seg_pitches)))))
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    start=start_t,
                    end=end_t,
                    velocity=84,
                    hand="RH",
                )
            )
        seg_start = None
        seg_pitches = []

    for i, m in enumerate(midi):
        if np.isnan(m):
            _flush(i - 1)
            continue
        if seg_start is None:
            seg_start = i
            seg_pitches = [float(m)]
        else:
            ref = float(np.median(seg_pitches))
            if abs(float(m) - ref) <= max_pitch_jump_semitones:
                seg_pitches.append(float(m))
            else:
                _flush(i - 1)
                seg_start = i
                seg_pitches = [float(m)]

    _flush(len(midi) - 1)
    return notes


def transcribe_melody_from_audio(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray | None = None,
    hop_length: int = 512,
) -> list[NoteEvent]:
    """Extract monophonic lead melody using `torchfcpe` (if installed) or `librosa.pyin`."""
    if len(y) < hop_length * 4:
        return []

    # Try neural torchfcpe when available.
    model = None
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        sr_fcpe = 16000
        y_16k = librosa.resample(y, orig_sr=sr, target_sr=sr_fcpe) if sr != sr_fcpe else y
        wav = torch.from_numpy(y_16k.astype(np.float32)).unsqueeze(0).unsqueeze(-1).to(device)
        model = spawn_bundled_infer_model(device=device)
        with torch.inference_mode():
            f0 = model.infer(
                wav, sr=sr_fcpe, decoder_mode="local_argmax", f0_min=110.0, f0_max=1100.0
            )
        f0_np = f0.squeeze().detach().cpu().numpy().astype(np.float64)
        frame_times = np.linspace(0.0, len(y_16k) / sr_fcpe, len(f0_np))
        voiced = f0_np > 50.0
        notes = _f0_to_notes(f0_np, frame_times, voiced)
        if notes:
            return _soft_quantize(notes, beat_times)
    except Exception:
        pass
    finally:
        if model is not None:
            del model
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    # Lightweight default fallback: librosa.pyin.
    f0_hz, voiced_flag, voiced_prob = librosa.pyin(
        y.astype(np.float32),
        fmin=float(librosa.note_to_hz("C3")),
        fmax=float(librosa.note_to_hz("C6")),
        sr=sr,
        hop_length=hop_length,
    )
    frame_times = librosa.times_like(f0_hz, sr=sr, hop_length=hop_length)
    voiced_mask = np.asarray(voiced_flag, dtype=bool) & (
        np.nan_to_num(voiced_prob, nan=0.0) >= 0.35
    )
    notes = _f0_to_notes(np.asarray(f0_hz, dtype=np.float64), frame_times, voiced_mask)
    return _soft_quantize(notes, beat_times)


def _soft_quantize(notes: list[NoteEvent], beat_times: np.ndarray | None) -> list[NoteEvent]:
    """Snap note onsets gently toward a 16th-note grid derived from `beat_times`."""
    if not notes or beat_times is None or len(beat_times) < 2:
        return notes
    diffs = np.diff(beat_times)
    median_beat = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.5
    grid = max(0.06, median_beat / 4.0)
    out: list[NoteEvent] = []
    for n in notes:
        q_start = round(n.start / grid) * grid
        q_end = max(q_start + grid, round(n.end / grid) * grid)
        out.append(n.model_copy(update={"start": max(0.0, q_start), "end": q_end}))
    return out


def _safe_same_pitch_gaps(notes: list[NoteEvent], min_gap_sec: float = 0.025) -> list[NoteEvent]:
    """Ensure repeated pitches never overlap, preserving crisp re-articulation gaps."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    last_idx_by_pitch: dict[int, int] = {}
    out: list[NoteEvent] = []
    for n in ordered:
        prev_idx = last_idx_by_pitch.get(n.pitch)
        cur = n
        if prev_idx is not None:
            prev = out[prev_idx]
            if prev.end > cur.start - min_gap_sec:
                trimmed_end = max(prev.start + 0.03, cur.start - min_gap_sec)
                if trimmed_end > prev.start + 0.02:
                    out[prev_idx] = prev.model_copy(update={"end": trimmed_end})
                if cur.start < out[prev_idx].end + 0.005:
                    new_st = out[prev_idx].end + min_gap_sec
                    cur = cur.model_copy(
                        update={"start": new_st, "end": max(new_st + 0.04, cur.end)}
                    )
        last_idx_by_pitch[cur.pitch] = len(out)
        out.append(cur)
    return sorted(out, key=lambda n: (n.start, n.pitch))


def _count_octave_glitches(f0_hz: np.ndarray, voiced: np.ndarray) -> int:
    glitches = 0
    prev_m: float | None = None
    for f, v in zip(f0_hz, voiced, strict=False):
        if v and np.isfinite(f) and f > 40.0:
            cur_m = float(librosa.hz_to_midi(f))
            if prev_m is not None and abs(cur_m - prev_m) >= 10.0:
                glitches += 1
            prev_m = cur_m
        else:
            prev_m = None
    return glitches


def extract_vocal_f0_consensus(
    audio_path: Path,
    hop_sec: float = 0.01,
    audio_16k: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract octave-stable vocal F0 via SwiftF0 (+ optional torchfcpe consensus; pyin fallback)."""
    sr = 16000
    if audio_16k is not None:
        y = np.asarray(audio_16k, dtype=np.float32)
    else:
        audio_path = Path(audio_path)
        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
    dur_sec = max(hop_sec, len(y) / float(sr))
    times = np.arange(0.0, dur_sec, hop_sec, dtype=np.float64)
    n_frames = len(times)
    if len(y) < 1024 or n_frames == 0:
        return times, np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=np.float64)

    swift_f0_hz: np.ndarray | None = None
    swift_conf: np.ndarray | None = None
    try:
        from swift_f0 import SwiftF0

        detector = SwiftF0()
        res = detector.detect(y.astype(np.float32), sample_rate=sr, fmin=75.0, fmax=1100.0)
        s_t = np.asarray(res.timestamps, dtype=np.float64)
        s_f = np.asarray(res.pitch_hz, dtype=np.float64)
        s_c = np.asarray(res.confidence, dtype=np.float64)
        if len(s_t) >= 2:
            swift_conf = np.interp(times, s_t, s_c, left=0.0, right=0.0)
            s_voiced = np.where((s_c >= 0.45) & np.isfinite(s_f) & (s_f > 50.0), s_f, 0.0)
            # Nearest-neighbor pitch interpolation prevents averaging 0 Hz into valid frames.
            idx = np.clip(np.searchsorted(s_t, times, side="left"), 0, len(s_t) - 1)
            prev_idx = np.clip(idx - 1, 0, len(s_t) - 1)
            choose_prev = np.abs(times - s_t[prev_idx]) <= np.abs(s_t[idx] - times)
            nn_idx = np.where(choose_prev, prev_idx, idx)
            swift_f0_hz = s_voiced[nn_idx]
    except Exception:
        swift_f0_hz = None
        swift_conf = None

    fcpe_f0_hz: np.ndarray | None = None
    fcpe_model = None
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        wav = torch.from_numpy(y.astype(np.float32)).unsqueeze(0).unsqueeze(-1).to(device)
        fcpe_model = spawn_bundled_infer_model(device=device)
        with torch.inference_mode():
            f0_t = fcpe_model.infer(
                wav,
                sr=sr,
                decoder_mode="local_argmax",
                threshold=0.015,
                f0_min=75.0,
                f0_max=1100.0,
            )
        f_raw = f0_t.squeeze().detach().cpu().numpy().astype(np.float64)
        f_t = np.linspace(0.0, dur_sec, len(f_raw))
        idx = np.clip(np.searchsorted(f_t, times, side="left"), 0, len(f_raw) - 1)
        prev_idx = np.clip(idx - 1, 0, len(f_raw) - 1)
        nn_idx = np.where(np.abs(times - f_t[prev_idx]) <= np.abs(f_t[idx] - times), prev_idx, idx)
        fcpe_f0_hz = np.where(
            np.isfinite(f_raw[nn_idx]) & (f_raw[nn_idx] > 50.0), f_raw[nn_idx], 0.0
        )
    except Exception:
        fcpe_f0_hz = None
    finally:
        if fcpe_model is not None:
            del fcpe_model
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    if swift_f0_hz is None and fcpe_f0_hz is None:
        hop_len = max(128, int(round(sr * hop_sec)))
        f0_pyin, v_flag, v_prob = librosa.pyin(
            y.astype(np.float32),
            fmin=float(librosa.note_to_hz("D2")),
            fmax=float(librosa.note_to_hz("C6")),
            sr=sr,
            hop_length=hop_len,
        )
        p_t = librosa.times_like(f0_pyin, sr=sr, hop_length=hop_len)
        p_c = np.nan_to_num(v_prob, nan=0.0)
        p_f = np.where(np.asarray(v_flag, dtype=bool) & np.isfinite(f0_pyin), f0_pyin, 0.0)
        idx = np.clip(np.searchsorted(p_t, times, side="left"), 0, max(0, len(p_t) - 1))
        f_out = p_f[idx] if len(p_f) else np.zeros(n_frames, dtype=np.float64)
        c_out = p_c[idx] if len(p_c) else np.zeros(n_frames, dtype=np.float64)
        return times, f_out, c_out

    if swift_f0_hz is not None and fcpe_f0_hz is None:
        assert swift_conf is not None
        return times, swift_f0_hz, swift_conf

    if swift_f0_hz is None and fcpe_f0_hz is not None:
        c_out = np.where(fcpe_f0_hz > 50.0, 0.72, 0.0)
        return times, fcpe_f0_hz, c_out

    assert swift_f0_hz is not None and swift_conf is not None and fcpe_f0_hz is not None
    # Consensus merge: SwiftF0 primary (0.65) + torchfcpe secondary (0.35).
    out_f0 = np.zeros(n_frames, dtype=np.float64)
    out_conf = np.zeros(n_frames, dtype=np.float64)
    swift_midi = np.where(
        swift_f0_hz > 50.0, librosa.hz_to_midi(np.maximum(swift_f0_hz, 1.0)), np.nan
    )
    fcpe_midi = np.where(fcpe_f0_hz > 50.0, librosa.hz_to_midi(np.maximum(fcpe_f0_hz, 1.0)), np.nan)

    valid_ctx = np.where(np.isfinite(swift_midi), swift_midi, fcpe_midi)
    ctx_half = max(10, int(round(0.5 / hop_sec)))

    for i in range(n_frames):
        sm = swift_midi[i]
        fm = fcpe_midi[i]
        sc = float(swift_conf[i])
        if np.isfinite(sm) and np.isfinite(fm):
            diff = abs(sm - fm)
            if diff <= 1.5:
                m_avg = 0.65 * sm + 0.35 * fm
                out_f0[i] = float(librosa.midi_to_hz(m_avg))
                out_conf[i] = min(1.0, max(sc, 0.78))
            elif 10.0 <= diff <= 14.0:
                win = valid_ctx[max(0, i - ctx_half) : min(n_frames, i + ctx_half + 1)]
                win = win[np.isfinite(win)]
                med = float(np.median(win)) if len(win) else sm
                if abs(fm - med) + 2.5 < abs(sm - med):
                    out_f0[i] = float(fcpe_f0_hz[i])
                    out_conf[i] = 0.68
                else:
                    out_f0[i] = float(swift_f0_hz[i])
                    out_conf[i] = max(0.65, sc)
            else:
                out_f0[i] = float(swift_f0_hz[i])
                out_conf[i] = max(0.55, sc)
        elif np.isfinite(sm) and sc >= 0.75:
            out_f0[i] = float(swift_f0_hz[i])
            out_conf[i] = sc
        elif np.isfinite(sm) and sc >= 0.50:
            out_f0[i] = float(swift_f0_hz[i])
            out_conf[i] = sc * 0.9
        elif np.isfinite(fm):
            # Rescue breathy/falsetto frames missed by SwiftF0 when torchfcpe agrees with local pitch.
            win = valid_ctx[max(0, i - ctx_half) : min(n_frames, i + ctx_half + 1)]
            win = win[np.isfinite(win)]
            if (len(win) >= 5 and abs(fm - float(np.median(win))) <= 7.0) or sc >= 0.25:
                out_f0[i] = float(fcpe_f0_hz[i])
                out_conf[i] = 0.55

    return times, out_f0, out_conf


def _snap_to_beat_grid(
    notes: list[NoteEvent],
    beat_times: np.ndarray | None,
    tempo_bpm: float,
    blend: float = 0.45,
) -> list[NoteEvent]:
    """Softly pull note onsets toward local 16th-note subdivisions of actual `beat_times`."""
    if not notes:
        return []
    if beat_times is None or len(beat_times) < 2:
        grid = max(0.06, (60.0 / max(25.0, tempo_bpm)) / 4.0)
        out = []
        for n in notes:
            target = round(n.start / grid) * grid
            st = max(0.0, n.start + blend * (target - n.start))
            out.append(
                n.model_copy(update={"start": st, "end": max(st + 0.05, n.end + (st - n.start))})
            )
        return out

    bt = np.sort(np.asarray(beat_times, dtype=np.float64))
    out: list[NoteEvent] = []
    for n in notes:
        idx = int(np.searchsorted(bt, n.start, side="right")) - 1
        if idx < 0:
            b0 = float(bt[0])
            b_dur = float(bt[1] - bt[0])
        elif idx >= len(bt) - 1:
            b0 = float(bt[-1])
            b_dur = float(np.median(np.diff(bt)))
        else:
            b0 = float(bt[idx])
            b_dur = float(bt[idx + 1] - bt[idx])
        sub = max(0.05, b_dur / 4.0)
        k = round((n.start - b0) / sub)
        target = max(0.0, b0 + k * sub)
        st = max(0.0, n.start + blend * (target - n.start))
        delta = st - n.start
        out.append(n.model_copy(update={"start": st, "end": max(st + 0.05, n.end + delta)}))
    return out


def transcribe_vocal_lead_sheet(
    dry_vocal_path: Path,
    beat_times: np.ndarray | None = None,
    tempo_bpm: float = 120.0,
    key_signature: str = "C",
    lyrics_words: list[dict[str, object]] | None = None,
    hop_sec: float = 0.01,
) -> tuple[list[NoteEvent], dict[str, object]]:
    """Transcribe a bone-dry lead vocal WAV into clean `voice='vocal_lead'` `NoteEvent`s."""
    dry_vocal_path = Path(dry_vocal_path)
    y, sr = librosa.load(str(dry_vocal_path), sr=16000, mono=True)
    times, f0_hz, conf = extract_vocal_f0_consensus(dry_vocal_path, hop_sec=hop_sec, audio_16k=y)
    f0_hz = f0_hz.copy()
    n_frames = len(times)
    if n_frames == 0 or len(y) == 0:
        return [], {
            "note_count": 0,
            "voiced_pct": 0.0,
            "octave_glitches_raw": 0,
            "pitch_range": [],
            "breath_rest_count": 0,
            "same_pitch_overlaps": 0,
            "key_signature": key_signature,
        }

    hop_len = max(64, int(round(sr * hop_sec)))
    frame_len = max(hop_len * 2, 1024)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len, center=True)[0]
    rms_t = librosa.times_like(rms, sr=sr, hop_length=hop_len)
    rms_interp = np.interp(times, rms_t, rms, left=0.0, right=0.0)

    positive_rms = rms_interp[rms_interp > 1e-5]
    p90 = float(np.percentile(positive_rms, 90)) if len(positive_rms) else 0.0
    # Gentle dry-vocal floor: -34 dB below p90 preserves soft pickups while rests drop silent.
    rms_floor = max(0.002, p90 * (10.0 ** (-34.0 / 20.0)))

    raw_voiced = (f0_hz > 50.0) & (conf >= 0.45)
    octave_glitches_raw = _count_octave_glitches(f0_hz, raw_voiced)
    voiced = raw_voiced & (rms_interp >= rms_floor)

    # Bridge tiny <=30 ms unvoiced dips inside a continuous vowel by interpolating f0_hz
    # (prevents hz_to_midi(0.0) -> -inf corrupting note segments).
    min_gap_frames = max(2, int(round(0.045 / hop_sec)))
    gap_start: int | None = None
    for i in range(n_frames):
        if not voiced[i]:
            if gap_start is None:
                gap_start = i
        elif gap_start is not None:
            if (
                (i - gap_start) < min_gap_frames
                and gap_start > 0
                and voiced[gap_start - 1]
                and f0_hz[gap_start - 1] > 40.0
                and f0_hz[i] > 40.0
                and abs(librosa.hz_to_midi(f0_hz[i]) - librosa.hz_to_midi(f0_hz[gap_start - 1]))
                <= 1.2
            ):
                n_bridge = i - gap_start
                f0_hz[gap_start:i] = np.linspace(
                    f0_hz[gap_start - 1], f0_hz[i], n_bridge + 2, dtype=np.float64
                )[1:-1]
                voiced[gap_start:i] = True
            gap_start = None

    voiced = voiced & np.isfinite(f0_hz) & (f0_hz > 40.0)
    midi_curve = np.full(n_frames, np.nan, dtype=np.float64)
    midi_curve[voiced] = librosa.hz_to_midi(f0_hz[voiced])

    # Smooth single-frame F0 spikes inside contiguous voiced runs without blurring real steps.
    v_idx = np.flatnonzero(voiced)
    if v_idx.size >= 5:
        run_s = 0
        for j in range(1, v_idx.size + 1):
            if j == v_idx.size or v_idx[j] - v_idx[j - 1] > 1:
                run = v_idx[run_s:j]
                if run.size >= 5:
                    midi_curve[run] = median_filter(midi_curve[run], size=5, mode="nearest")
                run_s = j

    # Collect forced split boundaries: spectral-flux onsets + optional lyric syllable onsets.
    split_indices: set[int] = set()
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_len)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_len,
            delta=0.18,
            wait=max(4, int(0.07 / hop_sec)),
        )
        for of in onset_frames:
            ot = float(of * hop_len / float(sr))
            fi = int(round(ot / hop_sec))
            if 0 < fi < n_frames:
                split_indices.add(fi)
    except Exception:
        pass

    lyric_splits: set[int] = set()
    if lyrics_words:
        for w in lyrics_words:
            st_raw = w.get("start")
            if isinstance(st_raw, (int, float)):
                fi = int(round(float(st_raw) / hop_sec))
                if 0 < fi < n_frames:
                    lyric_splits.add(fi)
                    split_indices.add(fi)

    # Segment voiced plateaus using >=0.75 st sustained >=50 ms step threshold.
    sustain_frames = max(3, int(round(0.05 / hop_sec)))
    min_note_sec = 0.085
    raw_notes: list[NoteEvent] = []
    seg_start: int | None = None
    seg_pitches: list[float] = []
    seg_rms: list[float] = []

    def _flush(end_idx: int) -> None:
        nonlocal seg_start, seg_pitches, seg_rms
        if seg_start is None or not seg_pitches:
            seg_start = None
            seg_pitches = []
            seg_rms = []
            return
        t0 = float(times[seg_start])
        t1 = float(times[min(end_idx, n_frames - 1)]) + hop_sec
        if t1 - t0 >= min_note_sec:
            # Median pitch preserves chromatic/borrowed notes without forced scale snapping.
            pitch = clamp_piano_pitch(int(round(float(np.median(seg_pitches)))))
            r_val = float(np.mean(seg_rms)) if seg_rms else 0.0
            r_norm = float(np.clip(r_val / max(1e-5, p90), 0.1, 1.3))
            vel = int(round(np.clip(74.0 + 28.0 * min(1.0, r_norm), 62, 114)))
            raw_notes.append(
                NoteEvent(
                    pitch=pitch,
                    start=t0,
                    end=t1,
                    velocity=vel,
                    hand="RH",
                    voice="vocal_lead",
                )
            )
        seg_start = None
        seg_pitches = []
        seg_rms = []

    for i in range(n_frames):
        m = midi_curve[i]
        if np.isnan(m):
            _flush(i - 1)
            continue
        if seg_start is None:
            seg_start = i
            seg_pitches = [float(m)]
            seg_rms = [float(rms_interp[i])]
            continue

        cur_len = i - seg_start
        if i in lyric_splits and cur_len >= max(4, int(round(0.06 / hop_sec))):
            _flush(i - 1)
            seg_start = i
            seg_pitches = [float(m)]
            seg_rms = [float(rms_interp[i])]
            continue
        if i in split_indices and cur_len >= max(8, int(round(0.11 / hop_sec))):
            # Trigger repeated-pitch flux split only if vocal energy rises or pitch shifts gently.
            prev_r = float(np.mean(seg_rms[-4:])) if seg_rms else 0.0
            if (
                rms_interp[i] > prev_r * 1.18
                or abs(float(m) - float(np.median(seg_pitches))) >= 0.45
            ):
                _flush(i - 1)
                seg_start = i
                seg_pitches = [float(m)]
                seg_rms = [float(rms_interp[i])]
                continue

        ref = float(np.median(seg_pitches))
        if abs(float(m) - ref) >= 0.75:
            look = midi_curve[i : min(n_frames, i + sustain_frames)]
            valid_look = look[np.isfinite(look)]
            if (
                len(valid_look) >= max(2, sustain_frames - 1)
                and abs(float(np.median(valid_look)) - ref) >= 0.75
            ):
                _flush(i - 1)
                seg_start = i
                seg_pitches = [float(m)]
                seg_rms = [float(rms_interp[i])]
                continue
        seg_pitches.append(float(m))
        seg_rms.append(float(rms_interp[i]))

    _flush(n_frames - 1)

    # Merge tiny adjacent same-pitch glitches (<=50 ms gap) unless separated by lyric boundary.
    merged: list[NoteEvent] = []
    for n in raw_notes:
        if merged:
            prev = merged[-1]
            gap = n.start - prev.end
            has_lyric_split = any(
                int(round(prev.end / hop_sec)) <= ls <= int(round(n.start / hop_sec))
                for ls in lyric_splits
            )
            if not has_lyric_split and prev.pitch == n.pitch and 0.0 <= gap <= 0.05:
                merged[-1] = prev.model_copy(
                    update={"end": n.end, "velocity": max(prev.velocity, n.velocity)}
                )
                continue
        merged.append(n)

    # Repair isolated single-note octave spikes where both neighbors agree within 5 semitones.
    for idx in range(1, len(merged) - 1):
        prev_n, cur_n, nxt_n = merged[idx - 1], merged[idx], merged[idx + 1]
        if (
            cur_n.start - prev_n.end <= 0.35
            and nxt_n.start - cur_n.end <= 0.35
            and abs(prev_n.pitch - nxt_n.pitch) <= 5
        ):
            nbr_mid = 0.5 * (prev_n.pitch + nxt_n.pitch)
            diff = cur_n.pitch - nbr_mid
            if diff >= 10.0:
                merged[idx] = cur_n.model_copy(
                    update={"pitch": clamp_piano_pitch(cur_n.pitch - 12)}
                )
            elif diff <= -10.0:
                merged[idx] = cur_n.model_copy(
                    update={"pitch": clamp_piano_pitch(cur_n.pitch + 12)}
                )

    snapped = _snap_to_beat_grid(merged, beat_times, tempo_bpm, blend=0.4)
    cleaned = _safe_same_pitch_gaps(snapped, min_gap_sec=0.025)

    # Count overlaps and breath rests (>=0.45 s gap).
    overlaps = 0
    breath_rests = 0
    for idx in range(1, len(cleaned)):
        prev = cleaned[idx - 1]
        cur = cleaned[idx]
        if prev.pitch == cur.pitch and prev.end > cur.start:
            overlaps += 1
        if cur.start - prev.end >= 0.45:
            breath_rests += 1

    pitches = [n.pitch for n in cleaned]
    stats: dict[str, object] = {
        "note_count": len(cleaned),
        "voiced_pct": round(100.0 * float(np.mean(voiced)), 2),
        "raw_voiced_pct": round(100.0 * float(np.mean(raw_voiced)), 2),
        "rms_floor": round(rms_floor, 5),
        "octave_glitches_raw": octave_glitches_raw,
        "pitch_range": [min(pitches), max(pitches)] if pitches else [],
        "breath_rest_count": breath_rests,
        "same_pitch_overlaps": overlaps,
        "lyric_splits_used": len(lyric_splits),
        "key_signature": key_signature,
    }
    return cleaned, stats


def _resolve_transkun_bin() -> str | None:
    found = shutil.which("transkun")
    if found:
        return found
    candidate = Path(sys.executable).parent / "transkun"
    if candidate.is_file():
        return str(candidate)
    return None


def transcribe_solo_piano_transkun(
    audio_path: Path,
    output_midi: Path,
    device: str = "auto",
) -> Path:
    """Transcribe a solo piano recording to MIDI using `transkun` v2."""
    transkun_cli = _resolve_transkun_bin()
    if not transkun_cli:
        raise RuntimeError(
            'Engine `transkun` requires the [ml] extra. Install with: pip install -e ".[ml]"'
        )

    output_midi = Path(output_midi)
    output_midi.parent.mkdir(parents=True, exist_ok=True)
    cmd = [transkun_cli, str(audio_path), str(output_midi)]
    if device == "cuda":
        cmd.extend(["--device", "cuda"])
    elif device == "cpu":
        cmd.extend(["--device", "cpu"])
    else:
        try:
            import torch

            if torch.cuda.is_available():
                cmd.extend(["--device", "cuda"])
        except ImportError:
            pass

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"transkun failed ({proc.returncode}): {proc.stderr.strip()[-600:]}")
    if not output_midi.exists():
        raise RuntimeError(f"transkun completed without writing {output_midi}")
    return output_midi
