"""Beat and downbeat tracking using `beat_this` (when installed) or `librosa`."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np


def detect_beats(
    audio_path_or_array: Path | str | np.ndarray,
    sr: int = 22050,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Detect `(tempo_bpm, beat_times_sec, downbeat_times_sec)`.

    Prefers CPJKU's neural `beat_this` tracker when installed, falling back to
    `librosa.beat.beat_track` with safe handling for short or quiet signals.
    """
    # Try neural `beat_this` when given a file path (or array supported by Audio2Beats).
    try:
        from beat_this.inference import Audio2Beats, File2Beats

        if isinstance(audio_path_or_array, (str, Path)):
            tracker = File2Beats(checkpoint_path="final0", dbn=False)
            beats, downbeats = tracker(str(audio_path_or_array))
        else:
            tracker = Audio2Beats(checkpoint_path="final0", dbn=False)
            beats, downbeats = tracker(np.asarray(audio_path_or_array, dtype=np.float32), sr)
        beats = np.asarray(beats, dtype=np.float64)
        downbeats = np.asarray(downbeats, dtype=np.float64)
        if beats.size >= 2:
            diffs = np.diff(beats)
            median_ibi = float(np.median(diffs[diffs > 0]))
            tempo_bpm = float(np.clip(60.0 / max(median_ibi, 1e-3), 40.0, 240.0))
            return tempo_bpm, beats, downbeats
    except Exception:
        pass

    # Default lightweight CPU fallback via librosa.
    if isinstance(audio_path_or_array, (str, Path)):
        y, sr = librosa.load(str(audio_path_or_array), sr=sr, mono=True)
    else:
        y = np.asarray(audio_path_or_array, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=0)

    duration = len(y) / max(1, sr)
    tempo_bpm = 120.0
    beat_times = np.array([], dtype=np.float64)

    if len(y) >= sr // 2 and float(np.max(np.abs(y))) > 1e-5:
        try:
            tempo_est, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            tempo_arr = np.atleast_1d(tempo_est)
            if tempo_arr.size and np.isfinite(tempo_arr[0]) and float(tempo_arr[0]) > 20.0:
                tempo_bpm = float(np.clip(float(tempo_arr[0]), 40.0, 240.0))
            beat_times = librosa.frames_to_time(beat_frames, sr=sr).astype(np.float64)
        except Exception:
            beat_times = np.array([], dtype=np.float64)

    # Guarantee at least two monotonically increasing beats for downstream consumers.
    if beat_times.size < 2:
        step = 60.0 / tempo_bpm
        end_t = max(duration, step * 2.0)
        beat_times = np.arange(0.0, end_t + step * 0.5, step, dtype=np.float64)
        if beat_times.size < 2:
            beat_times = np.array([0.0, step], dtype=np.float64)

    downbeat_times = beat_times[::4]
    return tempo_bpm, beat_times, downbeat_times
