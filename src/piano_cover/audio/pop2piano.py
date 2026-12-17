"""Essentia-free `Pop2Piano` feature extractor and Hugging Face inference wrapper.

Upstream `transformers.models.pop2piano.Pop2PianoFeatureExtractor` hard-requires `essentia`
solely for `RhythmExtractor2013` beat detection, which has no modern Linux Python 3.12 wheels.
This module reimplements the exact spectrogram/beatstep math using `numpy`, `scipy`, `librosa`,
and optional `beat_this` so `sweetcocoa/pop2piano` runs natively on Python 3.12.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.interpolate import interp1d

from piano_cover.audio.beats import detect_beats

COMPOSER_STYLES: dict[str, str] = {
    "default": "composer1",
    "balanced": "composer1",
    "lyric": "composer2",
    "bright": "composer4",
    "gentle": "composer7",
    "classical": "composer10",
    "emotional": "composer13",
    "dramatic": "composer15",
    "energetic": "composer18",
    "jazzy": "composer20",
    "minimal": "composer21",
}
VALID_COMPOSERS: tuple[str, ...] = tuple(f"composer{i}" for i in range(1, 22))


def resolve_composer(composer: str) -> str:
    """Resolve friendly preset alias or explicit `composer1`..`composer21` token."""
    key = composer.strip().lower()
    if key in COMPOSER_STYLES:
        return COMPOSER_STYLES[key]
    if key in VALID_COMPOSERS:
        return key
    raise ValueError(
        f"Unknown Pop2Piano composer '{composer}'. "
        f"Use composer1..composer21 or an alias: {sorted(COMPOSER_STYLES)}."
    )


def _hz_to_mel_htk(freq: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def _mel_to_hz_htk(mels: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mels) / 2595.0) - 1.0)


def _htk_mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
) -> np.ndarray:
    """Compute unnormalized HTK mel filterbank matching HF `audio_utils.mel_filter_bank`."""
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins)
    mel_min = float(_hz_to_mel_htk(min_frequency))
    mel_max = float(_hz_to_mel_htk(max_frequency))
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hz_htk(mel_freqs)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / np.maximum(filter_diff[:-1], 1e-12)
    up_slopes = slopes[:, 2:] / np.maximum(filter_diff[1:], 1e-12)
    return np.maximum(0.0, np.minimum(down_slopes, up_slopes)).astype(np.float32)


class EssentiaFreePop2PianoExtractor:
    """Drop-in replacement for HF `Pop2PianoFeatureExtractor` without `essentia`."""

    def __init__(
        self,
        sampling_rate: int = 22050,
        window_size: int = 4096,
        hop_length: int = 1024,
        min_frequency: float = 10.0,
        feature_size: int = 512,
        num_bars: int = 2,
    ) -> None:
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.hop_length = hop_length
        self.min_frequency = min_frequency
        self.feature_size = feature_size
        self.num_bars = num_bars
        self.mel_filters = _htk_mel_filter_bank(
            num_frequency_bins=(window_size // 2) + 1,
            num_mel_filters=feature_size,
            min_frequency=min_frequency,
            max_frequency=float(sampling_rate // 2),
            sampling_rate=sampling_rate,
        )

    @staticmethod
    def interpolate_beat_times(
        beat_times: np.ndarray,
        steps_per_beat: int,
        n_extend: int,
    ) -> np.ndarray:
        """Linearly interpolate and extrapolate beat timestamps."""
        fn = interp1d(
            np.arange(beat_times.size),
            beat_times,
            bounds_error=False,
            fill_value="extrapolate",
        )
        grid = np.linspace(
            0,
            beat_times.size + n_extend - 1,
            beat_times.size * steps_per_beat + n_extend,
        )
        return np.asarray(fn(grid), dtype=np.float64)

    def _preprocess_mel(
        self, audio: np.ndarray, beatstep: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if audio.ndim != 1:
            raise ValueError(f"Expected mono waveform shape (n,), got {audio.shape}")
        if beatstep[0] > 0.0:
            beatstep = beatstep - beatstep[0]

        num_steps = self.num_bars * 4
        num_target_steps = len(beatstep)
        ext_beatstep = self.interpolate_beat_times(
            beat_times=beatstep,
            steps_per_beat=1,
            n_extend=(self.num_bars + 1) * 4 + 1,
        )

        sample_indices: list[tuple[int, int]] = []
        max_len = 0
        for i in range(0, num_target_steps, num_steps):
            end_idx = min(i + num_steps, num_target_steps)
            s0 = max(0, int(ext_beatstep[i] * self.sampling_rate))
            s1 = max(s0, int(ext_beatstep[end_idx] * self.sampling_rate))
            sample_indices.append((s0, s1))
            max_len = max(max_len, s1 - s0)

        max_len = max(max_len, self.window_size)
        padded: list[np.ndarray] = []
        for s0, s1 in sample_indices:
            chunk = audio[s0:s1]
            if chunk.shape[0] < max_len:
                chunk = np.pad(chunk, (0, max_len - chunk.shape[0]), mode="constant")
            padded.append(chunk[:max_len])
        return np.asarray(padded, dtype=np.float32), ext_beatstep

    def _mel_spectrogram_batch(self, segments: np.ndarray) -> np.ndarray:
        window = np.hanning(self.window_size + 1)[:-1].astype(np.float32)
        specs: list[np.ndarray] = []
        for seq in segments:
            stft = librosa.stft(
                seq,
                n_fft=self.window_size,
                hop_length=self.hop_length,
                win_length=self.window_size,
                window=window,
                center=False,
            )
            power = np.abs(stft) ** 2.0
            mel = self.mel_filters.T @ power
            specs.append(mel.astype(np.float32))
        return np.asarray(specs, dtype=np.float32)

    def __call__(
        self,
        audio: np.ndarray,
        sampling_rate: int,
        steps_per_beat: int = 2,
        return_tensors: str | None = "np",
    ) -> dict[str, Any]:
        """Extract `(input_features, beatsteps, extrapolated_beatstep)` without essentia."""
        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=0)

        # Beat tracking uses `beat_this` when installed, else `librosa.beat.beat_track`.
        _, beat_times, _ = detect_beats(wav, sr=sampling_rate)
        beatsteps = self.interpolate_beat_times(
            beat_times=beat_times, steps_per_beat=steps_per_beat, n_extend=1
        )

        if sampling_rate != self.sampling_rate:
            wav = librosa.resample(wav, orig_sr=sampling_rate, target_sr=self.sampling_rate)

        start_sample = max(0, int(beatsteps[0] * self.sampling_rate))
        end_sample = min(
            len(wav), max(start_sample + self.window_size, int(beatsteps[-1] * self.sampling_rate))
        )
        cropped = wav[start_sample:end_sample]
        if cropped.shape[0] < self.window_size:
            cropped = np.pad(cropped, (0, self.window_size - cropped.shape[0]), mode="constant")

        padded_segments, ext_beatstep = self._preprocess_mel(cropped, beatsteps - beatsteps[0])
        mel_specs = self._mel_spectrogram_batch(padded_segments)
        log_mel = np.log(np.clip(mel_specs, a_min=1e-6, a_max=None)).astype(np.float32)
        # Shape: (num_segments, time_frames, feature_size=512)
        input_features = np.transpose(log_mel, (0, 2, 1))

        beatsteps_2d = beatsteps.reshape(1, -1).astype(np.float64)
        ext_2d = ext_beatstep.reshape(1, -1).astype(np.float64)

        if return_tensors == "pt":
            import torch

            return {
                "input_features": torch.from_numpy(input_features),
                "beatsteps": torch.from_numpy(beatsteps_2d),
                "extrapolated_beatstep": torch.from_numpy(ext_2d),
            }
        return {
            "input_features": input_features,
            "beatsteps": beatsteps_2d,
            "extrapolated_beatstep": ext_2d,
        }


def generate_pop2piano_midi(
    audio_path: Path,
    output_midi: Path,
    composer: str = "composer1",
    device: str = "auto",
    model_id: str = "sweetcocoa/pop2piano",
) -> Path:
    """Run Hugging Face `sweetcocoa/pop2piano` using `EssentiaFreePop2PianoExtractor`."""
    try:
        import torch
        from transformers import Pop2PianoForConditionalGeneration, Pop2PianoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            'Engine `pop2piano` requires the [ml] extra. Install with: pip install -e ".[ml]"'
        ) from exc

    resolved_composer = resolve_composer(composer)
    target_device = (
        "cuda"
        if (device == "auto" and torch.cuda.is_available())
        else ("cpu" if device == "auto" else device)
    )

    wav, sr = librosa.load(str(audio_path), sr=44100, mono=True)
    extractor = EssentiaFreePop2PianoExtractor()
    features = extractor(wav, sampling_rate=sr, return_tensors="pt")

    tokenizer = Pop2PianoTokenizer.from_pretrained(model_id)
    model = Pop2PianoForConditionalGeneration.from_pretrained(model_id).to(target_device)
    model.eval()
    try:
        with torch.inference_mode():
            token_ids = model.generate(
                input_features=features["input_features"].to(target_device),
                composer=resolved_composer,
            )
    finally:
        del model
        gc.collect()
        if target_device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    decoded = tokenizer.batch_decode(
        token_ids=token_ids.cpu(),
        feature_extractor_output=features,
    )
    pretty_midi_obj = decoded["pretty_midi_objects"][0]
    output_midi = Path(output_midi)
    output_midi.parent.mkdir(parents=True, exist_ok=True)
    pretty_midi_obj.write(str(output_midi))
    return output_midi
