"""Beat-synchronous CQT chroma + Viterbi HMM chord estimator."""

from __future__ import annotations

import librosa
import numpy as np

from piano_cover.models import ChordEvent

_PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _build_chord_templates() -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Build 36 normalized templates: 12 major, 12 minor, 12 dominant-7th."""
    specs = [
        ("maj", (0, 4, 7), (1.0, 0.85, 0.9)),
        ("min", (0, 3, 7), (1.0, 0.85, 0.9)),
        ("7", (0, 4, 7, 10), (1.0, 0.8, 0.85, 0.65)),
    ]
    rows: list[np.ndarray] = []
    labels: list[tuple[int, str]] = []
    for quality, intervals, weights in specs:
        for root in range(12):
            vec = np.zeros(12, dtype=np.float64)
            for iv, w in zip(intervals, weights, strict=True):
                vec[(root + iv) % 12] = w
            vec /= np.linalg.norm(vec)
            rows.append(vec)
            labels.append((root, quality))
    return np.stack(rows, axis=0), labels


def _viterbi_decode(emissions: np.ndarray, self_transition_bonus: float = 0.25) -> np.ndarray:
    """Decode state sequence with uniform transition matrix + self-transition stickiness."""
    n_states, n_steps = emissions.shape
    dp = np.zeros((n_states, n_steps), dtype=np.float64)
    back = np.zeros((n_states, n_steps), dtype=np.int64)
    dp[:, 0] = emissions[:, 0]

    for t in range(1, n_steps):
        prev = dp[:, t - 1]
        best_other_idx = int(np.argmax(prev))
        best_other_val = float(prev[best_other_idx])
        for s in range(n_states):
            stay_val = float(prev[s]) + self_transition_bonus
            if stay_val >= best_other_val:
                dp[s, t] = stay_val + emissions[s, t]
                back[s, t] = s
            else:
                dp[s, t] = best_other_val + emissions[s, t]
                back[s, t] = best_other_idx

    path = np.zeros(n_steps, dtype=np.int64)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(n_steps - 2, -1, -1):
        path[t] = back[path[t + 1], t + 1]
    return path


def _chord_symbol(root_pc: int, quality: str) -> str:
    suffix = {"maj": "", "min": "m", "7": "7"}.get(quality, "")
    return f"{_PC_NAMES[root_pc]}{suffix}"


def estimate_chords(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    hop_length: int = 512,
) -> list[ChordEvent]:
    """Estimate chord progression aligned to `beat_times` via CQT chroma + Viterbi."""
    duration = len(y) / max(1, sr)
    if len(y) < hop_length * 4 or duration < 0.25:
        return []

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop_length)
    beat_frames = np.unique(np.clip(beat_frames, 0, chroma.shape[1] - 1))
    if beat_frames.size == 0:
        beat_frames = np.array([0], dtype=np.int64)
    elif beat_frames[0] > 0:
        # Cover intro audio before the first detected beat so chords always begin at 0.0s.
        beat_frames = np.insert(beat_frames, 0, 0)

    # Aggregate chroma per beat interval.
    seg_starts = beat_frames
    seg_ends = np.append(beat_frames[1:], chroma.shape[1])
    seg_times_start = librosa.frames_to_time(seg_starts, sr=sr, hop_length=hop_length)
    seg_times_end = np.append(seg_times_start[1:], duration)

    beat_chroma = np.zeros((12, len(seg_starts)), dtype=np.float64)
    for idx, (f0, f1) in enumerate(zip(seg_starts, seg_ends, strict=True)):
        if f1 <= f0:
            vec = chroma[:, min(f0, chroma.shape[1] - 1)]
        else:
            vec = np.median(chroma[:, f0:f1], axis=1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            beat_chroma[:, idx] = vec / norm

    templates, labels = _build_chord_templates()
    emissions = templates @ beat_chroma
    path = _viterbi_decode(emissions, self_transition_bonus=0.25)

    # Merge contiguous identical chord segments.
    chords: list[ChordEvent] = []
    for idx, state in enumerate(path):
        root_pc, quality = labels[int(state)]
        start = float(seg_times_start[idx])
        end = float(max(start + 0.1, seg_times_end[idx]))
        if chords and chords[-1].root_pc == root_pc and chords[-1].quality == quality:
            chords[-1] = chords[-1].model_copy(update={"end": end})
        else:
            chords.append(
                ChordEvent(
                    start=start,
                    end=end,
                    root_pc=root_pc,
                    quality=quality,
                    symbol=_chord_symbol(root_pc, quality),
                    bass_pc=root_pc,
                )
            )
    return chords
