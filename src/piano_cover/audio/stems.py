"""Source separation backends: `audio-separator` (BS-RoFormer), `demucs`, and `hpss`."""

from __future__ import annotations

import gc
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from piano_cover.ingest.media import resolve_ffmpeg

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEP_MODEL_DIR = REPO_ROOT / "models" / "audio_separator"

VOCAL_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_ROFORMER_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_ROFORMER_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"


@dataclass
class SeparatedStems:
    """Paths to separated stems produced from a song mix."""

    backend: str
    vocals: Path | None = None
    accompaniment: Path | None = None
    piano: Path | None = None
    full_harmonic: Path | None = None
    lead_vocals: Path | None = None
    dry_lead_vocals: Path | None = None
    backing_vocals: Path | None = None
    reverb_residual: Path | None = None


def _resolve_bin(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(sys.executable).parent / name
    if candidate.is_file():
        return str(candidate)
    return None


@contextmanager
def _ensure_ffmpeg_on_path():
    """Expose `imageio-ffmpeg` binary as `ffmpeg` on PATH if system ffmpeg is absent."""
    if shutil.which("ffmpeg"):
        yield
        return
    ff_bin = resolve_ffmpeg()
    if not ff_bin:
        yield
        return
    prev_path = os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="pc_ffmpeg_") as tmp:
        shim = Path(tmp) / "ffmpeg"
        shim.symlink_to(Path(ff_bin).resolve())
        os.environ["PATH"] = f"{tmp}{os.pathsep}{prev_path}"
        try:
            yield
        finally:
            os.environ["PATH"] = prev_path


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


def _extract_new_stem_tag(path: Path, input_stem: str) -> str:
    """Return lowercase suffix after `input_stem` so inherited tags never collide."""
    name = path.stem
    if name.lower().startswith(input_stem.lower()):
        return name[len(input_stem) :].lower()
    return name.lower()


def _release_separator(sep: object | None) -> None:
    """Explicitly drop RoFormer model weights and free GPU VRAM between stages."""
    if sep is not None and hasattr(sep, "model_instance"):
        with suppress(Exception):
            sep.model_instance = None
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _wav_rms(path: Path) -> float:
    try:
        data, _sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(data**2)))
    except Exception:
        return 0.0


def _separate_audio_separator(
    audio_path: Path,
    output_dir: Path,
    model_file_dir: Path | None = None,
) -> SeparatedStems:
    from audio_separator.separator import Separator

    model_dir = Path(model_file_dir) if model_file_dir else DEFAULT_SEP_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    sep = None
    try:
        with _ensure_ffmpeg_on_path():
            sep = Separator(
                output_dir=str(output_dir),
                output_format="wav",
                model_file_dir=str(model_dir),
                use_autocast=True,
            )
            sep.load_model(model_filename=VOCAL_ROFORMER_MODEL)
            files = [output_dir / Path(f).name for f in sep.separate(str(audio_path))]
    finally:
        _release_separator(sep)
    vocals = next(
        (p for p in files if "(vocals)" in _extract_new_stem_tag(p, audio_path.stem)),
        None,
    )
    instr = next(
        (
            p
            for p in files
            if p != vocals
            and any(
                k in _extract_new_stem_tag(p, audio_path.stem)
                for k in ("(instrumental)", "(no_vocals)", "no_vocal")
            )
        ),
        None,
    )
    return SeparatedStems(
        backend="audio-separator",
        vocals=vocals,
        accompaniment=instr,
        full_harmonic=instr or vocals,
        lead_vocals=vocals,
    )


def separate_vocals_stage1(
    audio_path: Path,
    output_dir: Path,
    model_file_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Run Stage 1 BS-RoFormer vocal/instrumental separation and free VRAM immediately."""
    from audio_separator.separator import Separator

    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_file_dir) if model_file_dir else DEFAULT_SEP_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    stage1_dir = output_dir / "stage1_vocals"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    sep1 = None
    try:
        with _ensure_ffmpeg_on_path():
            sep1 = Separator(
                output_dir=str(stage1_dir),
                output_format="wav",
                model_file_dir=str(model_dir),
                use_autocast=True,
            )
            sep1.load_model(model_filename=VOCAL_ROFORMER_MODEL)
            s1_files = [stage1_dir / Path(f).name for f in sep1.separate(str(audio_path))]
    finally:
        _release_separator(sep1)

    raw_voc = next(
        (p for p in s1_files if "(vocals)" in _extract_new_stem_tag(p, audio_path.stem)),
        None,
    )
    raw_inst = next(
        (
            p
            for p in s1_files
            if p != raw_voc
            and any(
                k in _extract_new_stem_tag(p, audio_path.stem)
                for k in ("(instrumental)", "(no_vocals)", "no_vocal")
            )
        ),
        None,
    )
    if raw_voc is None or not raw_voc.exists():
        raise RuntimeError(f"Stage 1 BS-RoFormer did not emit a vocals stem: {s1_files}")

    # Move to clean short names so subsequent stages never inherit duplicate `(Vocals)` tags.
    vocals = output_dir / "stage1_vocals.wav"
    shutil.move(str(raw_voc), str(vocals))
    instr: Path | None = None
    if raw_inst is not None and raw_inst.exists():
        instr = output_dir / "stage1_instrumental.wav"
        shutil.move(str(raw_inst), str(instr))
    return vocals, instr


def refine_lead_vocal_stem(
    vocals_wav: Path,
    output_dir: Path,
    use_karaoke: bool = True,
    use_dereverb: bool = True,
    model_file_dir: Path | None = None,
) -> tuple[Path, Path, Path | None, Path | None]:
    """Run Stage 2 Karaoke + Stage 3 De-Reverb on a vocal stem (with energy-collapse guards).

    Returns `(lead_vocals, dry_lead_vocals, backing_vocals, reverb_residual)`.
    """
    from audio_separator.separator import Separator

    vocals = Path(vocals_wav)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_file_dir) if model_file_dir else DEFAULT_SEP_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    vocals_rms = _wav_rms(vocals)
    lead_vocals: Path = vocals
    backing_vocals: Path | None = None
    dry_lead_vocals: Path = vocals
    reverb_residual: Path | None = None

    if use_karaoke:
        sep2 = None
        try:
            stage2_dir = output_dir / "stage2_karaoke"
            stage2_dir.mkdir(parents=True, exist_ok=True)
            with _ensure_ffmpeg_on_path():
                sep2 = Separator(
                    output_dir=str(stage2_dir),
                    output_format="wav",
                    model_file_dir=str(model_dir),
                    use_autocast=True,
                )
                sep2.load_model(model_filename=KARAOKE_ROFORMER_MODEL)
                s2_files = [stage2_dir / Path(f).name for f in sep2.separate(str(vocals))]
            raw_lead = next(
                (p for p in s2_files if "(vocals)" in _extract_new_stem_tag(p, vocals.stem)),
                None,
            )
            raw_back = next(
                (
                    p
                    for p in s2_files
                    if p != raw_lead
                    and any(
                        k in _extract_new_stem_tag(p, vocals.stem)
                        for k in ("(instrumental)", "(backing)", "no_vocal", "karaoke")
                    )
                ),
                None,
            )
            if raw_lead is not None and raw_lead.exists():
                lead_rms = _wav_rms(raw_lead)
                if vocals_rms > 1e-4 and lead_rms < 0.15 * vocals_rms:
                    print(
                        f"[WARN] Stage 2 Karaoke collapsed vocal RMS ({lead_rms:.5f} vs "
                        f"{vocals_rms:.5f}); keeping Stage 1 vocals."
                    )
                else:
                    lead_vocals = output_dir / "stage2_lead_vocals.wav"
                    shutil.move(str(raw_lead), str(lead_vocals))
                    dry_lead_vocals = lead_vocals
                    if raw_back is not None and raw_back.exists():
                        backing_vocals = output_dir / "stage2_backing_vocals.wav"
                        shutil.move(str(raw_back), str(backing_vocals))
            else:
                print(
                    f"[WARN] Karaoke RoFormer output ambiguous ({s2_files}); keeping Stage 1 vocals."
                )
        except Exception as exc:
            print(f"[WARN] Stage 2 Karaoke RoFormer failed ({exc}); keeping Stage 1 vocals.")
        finally:
            _release_separator(sep2)

    if use_dereverb:
        sep3 = None
        try:
            lead_rms = _wav_rms(lead_vocals)
            stage3_dir = output_dir / "stage3_dereverb"
            stage3_dir.mkdir(parents=True, exist_ok=True)
            with _ensure_ffmpeg_on_path():
                sep3 = Separator(
                    output_dir=str(stage3_dir),
                    output_format="wav",
                    model_file_dir=str(model_dir),
                    use_autocast=True,
                )
                sep3.load_model(model_filename=DEREVERB_ROFORMER_MODEL)
                s3_files = [stage3_dir / Path(f).name for f in sep3.separate(str(lead_vocals))]
            raw_dry = next(
                (
                    p
                    for p in s3_files
                    if any(
                        k in _extract_new_stem_tag(p, lead_vocals.stem)
                        for k in ("(noreverb)", "(no reverb)", "(no_reverb)", "(dry)")
                    )
                ),
                None,
            )
            raw_rev = next(
                (
                    p
                    for p in s3_files
                    if p != raw_dry and "(reverb)" in _extract_new_stem_tag(p, lead_vocals.stem)
                ),
                None,
            )
            if raw_dry is not None and raw_dry.exists():
                dry_rms = _wav_rms(raw_dry)
                if lead_rms > 1e-4 and dry_rms < 0.12 * lead_rms:
                    print(
                        f"[WARN] Stage 3 De-reverb collapsed vocal RMS ({dry_rms:.5f} vs "
                        f"{lead_rms:.5f}); keeping Stage 2 lead vocals."
                    )
                else:
                    dry_lead_vocals = output_dir / "stage3_dry_lead.wav"
                    shutil.move(str(raw_dry), str(dry_lead_vocals))
                    if raw_rev is not None and raw_rev.exists():
                        reverb_residual = output_dir / "stage3_reverb.wav"
                        shutil.move(str(raw_rev), str(reverb_residual))
            else:
                print(
                    f"[WARN] De-reverb RoFormer output ambiguous ({s3_files}); keeping lead vocals."
                )
        except Exception as exc:
            print(f"[WARN] Stage 3 De-reverb RoFormer failed ({exc}); keeping lead vocals.")
        finally:
            _release_separator(sep3)

    return lead_vocals, dry_lead_vocals, backing_vocals, reverb_residual


def separate_lead_vocal_cascade(
    audio_path: Path,
    output_dir: Path,
    use_karaoke: bool = True,
    use_dereverb: bool = True,
    model_file_dir: Path | None = None,
) -> SeparatedStems:
    """Run 3-stage RoFormer cascade: BS-RoFormer -> Karaoke (lead) -> De-Reverb (bone-dry)."""
    vocals, instr = separate_vocals_stage1(
        audio_path=audio_path, output_dir=output_dir, model_file_dir=model_file_dir
    )
    lead_vocals, dry_lead_vocals, backing_vocals, reverb_residual = refine_lead_vocal_stem(
        vocals_wav=vocals,
        output_dir=output_dir,
        use_karaoke=use_karaoke,
        use_dereverb=use_dereverb,
        model_file_dir=model_file_dir,
    )
    return SeparatedStems(
        backend="roformer-cascade",
        vocals=vocals,
        accompaniment=instr,
        full_harmonic=instr or vocals,
        lead_vocals=lead_vocals,
        dry_lead_vocals=dry_lead_vocals,
        backing_vocals=backing_vocals,
        reverb_residual=reverb_residual,
    )


def _separate_demucs(audio_path: Path, output_dir: Path) -> SeparatedStems:
    demucs_bin = _resolve_bin("demucs")
    if not demucs_bin:
        raise RuntimeError('Demucs CLI not found. Install with: pip install -e ".[stems]"')
    cmd = [demucs_bin, "-n", "htdemucs_6s", "-o", str(output_dir), str(audio_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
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
        elif _has_module("demucs") and _resolve_bin("demucs"):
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
