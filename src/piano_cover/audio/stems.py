"""Source separation backends: `audio-separator` (BS-RoFormer), `demucs`, and `hpss`."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import librosa
import soundfile as sf


@dataclass
class SeparatedStems:
    """Paths to separated stems produced from a song mix."""

    backend: str
    vocals: Path | None = None
    accompaniment: Path | None = None
    piano: Path | None = None
    full_harmonic: Path | None = None


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _separate_hpss(audio_path: Path, output_dir: Path) -> SeparatedStems:
    y, sr = librosa.load(str(audio_path), sr=44100, mono=True)
    y_harm, _ = librosa.effects.hpss(y)
    harm_path = output_dir / f"{audio_path.stem}_harmonic.wav"
    sf.write(str(harm_path), y_harm, sr)
    return SeparatedStems(
        backend="hpss",
        vocals=harm_path,
        accompaniment=harm_path,
        full_harmonic=harm_path,
    )


def _separate_audio_separator(audio_path: Path, output_dir: Path) -> SeparatedStems:
    from audio_separator.separator import Separator

    sep = Separator(output_dir=str(output_dir), output_format="wav")
    sep.load_model(model_filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    files = [output_dir / Path(f).name for f in sep.separate(str(audio_path))]
    vocals = next((p for p in files if "vocal" in p.name.lower()), None)
    instr = next(
        (p for p in files if "instrument" in p.name.lower() or "no_vocal" in p.name.lower()), None
    )
    return SeparatedStems(
        backend="audio-separator",
        vocals=vocals,
        accompaniment=instr,
        full_harmonic=instr or vocals,
    )


def _separate_demucs(audio_path: Path, output_dir: Path) -> SeparatedStems:
    demucs_bin = shutil.which("demucs")
    if not demucs_bin:
        raise RuntimeError('Demucs CLI not found. Install with: pip install -e ".[stems]"')
    cmd = [demucs_bin, "-n", "htdemucs_6s", "-o", str(output_dir), str(audio_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"demucs failed ({proc.returncode}): {proc.stderr.strip()[-600:]}")
    stem_dir = output_dir / "htdemucs_6s" / audio_path.stem
    vocals = stem_dir / "vocals.wav"
    piano = stem_dir / "piano.wav"
    other = stem_dir / "other.wav"
    return SeparatedStems(
        backend="demucs",
        vocals=vocals if vocals.exists() else None,
        accompaniment=other if other.exists() else None,
        piano=piano if piano.exists() else None,
        full_harmonic=other if other.exists() else (piano if piano.exists() else None),
    )


def separate_stems(audio_path: Path, output_dir: Path, backend: str = "auto") -> SeparatedStems:
    """Separate audio into harmonic/vocal/accompaniment stems using best available backend."""
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chosen = backend.lower()
    if chosen == "auto":
        if _has_module("audio_separator"):
            chosen = "audio-separator"
        elif _has_module("demucs") and shutil.which("demucs"):
            chosen = "demucs"
        else:
            chosen = "hpss"

    if chosen == "audio-separator":
        return _separate_audio_separator(audio_path, output_dir)
    if chosen == "demucs":
        return _separate_demucs(audio_path, output_dir)
    if chosen == "hpss":
        return _separate_hpss(audio_path, output_dir)
    raise ValueError(
        f"Unknown stem backend '{backend}'. Choose: auto, audio-separator, demucs, hpss."
    )
