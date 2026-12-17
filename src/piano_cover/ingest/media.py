"""Media format detection, ffmpeg extraction, and optional URL download via yt-dlp."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import soundfile as sf

from piano_cover.models import InputType

SYMBOLIC_EXTENSIONS = {".musicxml", ".mxl", ".xml", ".mid", ".midi", ".abc", ".krn", ".mei"}
IMAGE_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".aiff"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}


def resolve_ffmpeg() -> str | None:
    """Return path to system `ffmpeg` or fallback binary from `imageio-ffmpeg`."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def detect_input_type(source: str | Path) -> InputType:
    """Classify a file path, URL, or Spotify URI into an `InputType`."""
    raw = str(source).strip()
    if raw.startswith("spotify:") or "open.spotify.com/" in raw:
        return InputType.SPOTIFY

    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"}:
        return InputType.URL

    ext = Path(raw).suffix.lower()
    if ext in SYMBOLIC_EXTENSIONS:
        return InputType.SHEET_SYMBOLIC
    if ext in IMAGE_EXTENSIONS:
        return InputType.SHEET_IMAGE
    if ext in AUDIO_EXTENSIONS:
        return InputType.AUDIO
    if ext in VIDEO_EXTENSIONS:
        return InputType.VIDEO

    raise ValueError(
        f"Unsupported input format '{ext or raw}'. Supported: "
        f"sheet {sorted(SYMBOLIC_EXTENSIONS | IMAGE_EXTENSIONS)}, "
        f"audio {sorted(AUDIO_EXTENSIONS)}, video {sorted(VIDEO_EXTENSIONS)}, "
        "HTTP(S) URLs, or Spotify URIs."
    )


def extract_audio(
    input_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
    mono: bool = False,
) -> Path:
    """Convert any audio/video file to PCM WAV using soundfile fast-path or ffmpeg."""
    input_path = Path(input_path)
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input media file not found: {input_path}")

    # Fast path for already-matching WAV files (avoids requiring ffmpeg for tests/WAV inputs).
    if input_path.suffix.lower() == ".wav":
        try:
            info = sf.info(str(input_path))
            channels_ok = (info.channels == 1) if mono else (info.channels >= 1)
            if info.samplerate == sample_rate and channels_ok:
                if input_path.resolve() != output_wav.resolve():
                    shutil.copyfile(input_path, output_wav)
                return output_wav
            # Resample/mixdown with soundfile + librosa when ffmpeg is unavailable.
            data, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
            if mono and data.shape[1] > 1:
                data = data.mean(axis=1, keepdims=True)
            if sr != sample_rate:
                import librosa

                channels = [
                    librosa.resample(data[:, ch], orig_sr=sr, target_sr=sample_rate)
                    for ch in range(data.shape[1])
                ]
                import numpy as np

                data = np.stack(channels, axis=1)
            sf.write(str(output_wav), data if not mono else data[:, 0], sample_rate)
            return output_wav
        except Exception:
            pass

    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError(
            "No ffmpeg binary found. Install system ffmpeg or ensure `imageio-ffmpeg` is installed."
        )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
    ]
    if mono:
        cmd.extend(["-ac", "1"])
    cmd.append(str(output_wav))

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-600:]}")
    return output_wav


def download_url_audio(url: str, output_dir: Path) -> tuple[Path, str]:
    """Download audio from a user-supplied URL using `yt-dlp`.

    Returns `(audio_path, title)`.
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            'URL downloading requires yt-dlp. Install with: pip install -e ".[url]"'
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg()

    ydl_opts: dict[str, object] = {
        "format": "bestaudio/best",
        "outtmpl": str(output_dir / "%(title).80s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if ffmpeg_bin:
        ydl_opts["ffmpeg_location"] = ffmpeg_bin

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded = Path(ydl.prepare_filename(info))
        title = str(info.get("title") or downloaded.stem)

    if not downloaded.exists():
        # Fall back to newest file in output_dir matching stem.
        candidates = sorted(
            output_dir.glob(f"{downloaded.stem}.*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise RuntimeError(f"yt-dlp completed but output file was not found in {output_dir}")
        downloaded = candidates[0]

    return downloaded, title
