"""Melody extraction (`torchfcpe` / `librosa.pyin`) and solo-piano AMT (`transkun` v2)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np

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
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        sr_fcpe = 16000
        y_16k = librosa.resample(y, orig_sr=sr, target_sr=sr_fcpe) if sr != sr_fcpe else y
        wav = torch.from_numpy(y_16k.astype(np.float32)).unsqueeze(0).unsqueeze(-1).to(device)
        model = spawn_bundled_infer_model(device=device)
        f0 = model.infer(wav, sr=sr_fcpe, decoder_mode="local_argmax", f0_min=110.0, f0_max=1100.0)
        f0_np = f0.squeeze().detach().cpu().numpy().astype(np.float64)
        frame_times = np.linspace(0.0, len(y_16k) / sr_fcpe, len(f0_np))
        voiced = f0_np > 50.0
        notes = _f0_to_notes(f0_np, frame_times, voiced)
        if notes:
            return _soft_quantize(notes, beat_times)
    except Exception:
        pass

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

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"transkun failed ({proc.returncode}): {proc.stderr.strip()[-600:]}")
    if not output_midi.exists():
        raise RuntimeError(f"transkun completed without writing {output_midi}")
    return output_midi
