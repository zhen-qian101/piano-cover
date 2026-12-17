"""Optional lyric/syllable-locked timestamp alignment via `faster-whisper`."""

from __future__ import annotations

import ctypes
import gc
import os
import re
import sys
from pathlib import Path

import numpy as np

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_EDGE_PUNCT = " \t\r\n，。！？、；：,.!?;:·…\"'“”‘’()（）[]【】《》「」『』~"


def split_cjk_word_by_energy(
    word: str,
    start: float,
    end: float,
    y: np.ndarray,
    sr: int,
    probability: float = 1.0,
) -> list[dict[str, object]]:
    """Split multi-character CJK tokens into energy-weighted per-character syllable windows."""
    cleaned = word.strip()
    st = max(0.0, float(start))
    en = max(st + 0.04, float(end))
    prob = float(max(0.0, min(1.0, probability)))
    if not cleaned:
        return []

    stripped_cjk = cleaned.strip(_CJK_EDGE_PUNCT)
    cjk_chars = [ch for ch in stripped_cjk if _CJK_RE.match(ch)]
    if len(cjk_chars) < 2 or len(stripped_cjk) != len(cjk_chars):
        return [
            {
                "word": cleaned,
                "start": round(st, 4),
                "end": round(en, 4),
                "probability": round(prob, 3),
            }
        ]

    n = len(cjk_chars)
    dur = en - st
    uniform_step = dur / float(n)
    min_step = min(0.06, uniform_step * 0.75)

    # Measure RMS energy across n uniform slices; blend 50/50 with uniform duration.
    i0 = max(0, int(round(st * sr)))
    i1 = min(len(y), max(i0 + n, int(round(en * sr))))
    weights = np.ones(n, dtype=np.float64)
    if i1 > i0 and sr > 0:
        seg = y[i0:i1]
        edges = np.linspace(0, len(seg), n + 1, dtype=int)
        rms_vals = np.array(
            [
                float(np.sqrt(np.mean(seg[edges[k] : max(edges[k] + 1, edges[k + 1])] ** 2)))
                for k in range(n)
            ],
            dtype=np.float64,
        )
        rms_sum = float(np.sum(rms_vals))
        if rms_sum > 1e-6:
            energy_w = rms_vals / rms_sum
            weights = 0.5 * (1.0 / n) + 0.5 * energy_w
        else:
            weights = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        weights = np.full(n, 1.0 / n, dtype=np.float64)

    raw_durs = np.maximum(min_step, weights * dur)
    raw_durs *= dur / max(1e-9, float(np.sum(raw_durs)))

    out: list[dict[str, object]] = []
    cur = st
    for idx, ch in enumerate(cjk_chars):
        nxt = en if idx == n - 1 else min(en, cur + float(raw_durs[idx]))
        out.append(
            {
                "word": ch,
                "start": round(cur, 4),
                "end": round(max(cur + 0.02, nxt), 4),
                "probability": round(prob, 3),
            }
        )
        cur = nxt
    return out


def _has_cuda_cublas12() -> bool:
    """Fast preflight for CTranslate2's CUDA 12 runtime so CUDA 13 hosts skip doomed GPU loads."""
    try:
        ctypes.CDLL("libcublas.so.12")
        return True
    except OSError:
        return False


def _run_whisper(
    audio_16k: np.ndarray,
    language: str | None,
    device: str,
    model_size: str | None,
) -> list[tuple[str, float, float, float]]:
    from faster_whisper import WhisperModel

    def _try_transcribe(
        dev: str, size: str, compute_type: str
    ) -> list[tuple[str, float, float, float]]:
        kwargs: dict[str, object] = {"device": dev, "compute_type": compute_type}
        if dev == "cpu":
            kwargs["cpu_threads"] = min(8, max(4, os.cpu_count() or 4))
        model = WhisperModel(size, **kwargs)
        try:
            # Pass float32 16 kHz ndarray directly to bypass PyAV 19 `metadata_errors` incompatibility.
            segments, _info = model.transcribe(
                audio_16k,
                language=language,
                word_timestamps=True,
                vad_filter=True,
            )
            tokens: list[tuple[str, float, float, float]] = []
            for seg in segments:
                words = getattr(seg, "words", None) or []
                if words:
                    for w in words:
                        txt = str(getattr(w, "word", "") or "").strip()
                        if not txt:
                            continue
                        ws = float(getattr(w, "start", seg.start))
                        we = float(getattr(w, "end", seg.end))
                        wp = float(getattr(w, "probability", 1.0))
                        tokens.append((txt, ws, we, wp))
                else:
                    txt = str(getattr(seg, "text", "") or "").strip()
                    if txt:
                        tokens.append((txt, float(seg.start), float(seg.end), 0.8))
            return tokens
        finally:
            del model
            gc.collect()
            if dev == "cuda":
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    use_cuda = False
    if device == "cuda":
        use_cuda = _has_cuda_cublas12()
    elif device == "auto":
        try:
            import torch

            use_cuda = bool(torch.cuda.is_available()) and _has_cuda_cublas12()
        except Exception:
            use_cuda = False

    if use_cuda:
        cuda_model = model_size or "large-v3-turbo"
        try:
            return _try_transcribe("cuda", cuda_model, "float16")
        except Exception:
            # ctranslate2 on newer CUDA toolkits may lack matching cuDNN/cuBLAS in conda.
            pass

    cpu_model = model_size or "small"
    return _try_transcribe("cpu", cpu_model, "int8")


def extract_timed_lyrics(
    dry_vocal_path: Path,
    language: str | None = None,
    device: str = "auto",
    model_size: str | None = None,
) -> list[dict[str, object]]:
    """Extract word/syllable-timed lyric anchors from a bone-dry lead vocal WAV.

    Returns `[]` gracefully if `faster-whisper` is unavailable or transcription fails.
    """
    dry_vocal_path = Path(dry_vocal_path)
    if not dry_vocal_path.is_file():
        return []

    try:
        import librosa

        y, sr = librosa.load(str(dry_vocal_path), sr=16000, mono=True)
        y_f32 = np.asarray(y, dtype=np.float32)
    except Exception:
        return []

    try:
        tokens = _run_whisper(y_f32, language=language, device=device, model_size=model_size)
    except Exception:
        return []

    if not tokens:
        return []

    anchors: list[dict[str, object]] = []
    for txt, ws, we, wp in tokens:
        anchors.extend(split_cjk_word_by_energy(txt, ws, we, y_f32, sr, probability=wp))
    anchors.sort(key=lambda item: float(item["start"]))  # type: ignore[arg-type]
    return anchors
