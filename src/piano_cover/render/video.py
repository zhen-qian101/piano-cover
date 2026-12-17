"""Optional Synthesia-style falling-notes piano roll MP4 renderer (Pillow + ffmpeg)."""

from __future__ import annotations

import contextlib
import math
import subprocess
from pathlib import Path

from piano_cover.ingest.media import resolve_ffmpeg
from piano_cover.models import PIANO_MAX_MIDI, PIANO_MIN_MIDI, PianoArrangement

_BLACK_PCS = {1, 3, 6, 8, 10}


def _build_keyboard_layout(width: int) -> tuple[dict[int, tuple[int, int, bool]], float]:
    white_keys = [
        p for p in range(PIANO_MIN_MIDI, PIANO_MAX_MIDI + 1) if (p % 12) not in _BLACK_PCS
    ]
    white_w = width / float(len(white_keys))
    layout: dict[int, tuple[int, int, bool]] = {}
    w_idx = 0
    for p in range(PIANO_MIN_MIDI, PIANO_MAX_MIDI + 1):
        if (p % 12) not in _BLACK_PCS:
            x0 = int(round(w_idx * white_w))
            x1 = int(round((w_idx + 1) * white_w))
            layout[p] = (x0, x1, False)
            w_idx += 1
    for p in range(PIANO_MIN_MIDI, PIANO_MAX_MIDI + 1):
        if (p % 12) in _BLACK_PCS:
            left = layout.get(p - 1, (0, int(white_w), False))
            center = left[1]
            bw = int(round(white_w * 0.62))
            layout[p] = (center - bw // 2, center + bw // 2, True)
    return layout, white_w


def render_pianoroll_video(
    arrangement: PianoArrangement,
    wav_path: Path,
    mp4_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    lookahead_sec: float = 3.0,
) -> Path:
    """Render a falling-notes piano roll MP4 video muxed with `wav_path`."""
    from PIL import Image, ImageDraw

    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("Video rendering requires ffmpeg (or imageio-ffmpeg).")

    wav_path = Path(wav_path)
    mp4_path = Path(mp4_path)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    duration = max(1.0, arrangement.total_duration + 0.5)
    total_frames = max(2, int(math.ceil(duration * fps)))
    kb_height = int(height * 0.2)
    roll_height = height - kb_height
    key_layout, _ = _build_keyboard_layout(width)
    all_notes = arrangement.all_notes

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        "-shortest",
        str(mp4_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    render_failed = False
    try:
        for frame_idx in range(total_frames):
            t_now = frame_idx / float(fps)
            t_top = t_now + lookahead_sec
            img = Image.new("RGB", (width, height), (14, 17, 26))
            draw = ImageDraw.Draw(img)

            active_pitches: dict[int, str] = {}
            for note in all_notes:
                if note.end < t_now or note.start > t_top:
                    continue
                x0, x1, is_black = key_layout[note.pitch]
                y_bottom = roll_height - int(((note.start - t_now) / lookahead_sec) * roll_height)
                y_top = roll_height - int(((note.end - t_now) / lookahead_sec) * roll_height)
                y0 = max(0, min(roll_height, y_top))
                y1 = max(0, min(roll_height, y_bottom))
                if y1 <= y0:
                    y1 = y0 + 2
                if note.hand == "RH":
                    color = (56, 189, 248) if not is_black else (14, 165, 233)
                else:
                    color = (167, 139, 250) if not is_black else (124, 58, 237)
                draw.rounded_rectangle([x0 + 1, y0, x1 - 1, y1], radius=3, fill=color)
                if note.start <= t_now <= note.end:
                    active_pitches[note.pitch] = note.hand

            # Draw white keys then black keys.
            for p, (x0, x1, is_black) in key_layout.items():
                if is_black:
                    continue
                if p in active_pitches:
                    fill = (56, 189, 248) if active_pitches[p] == "RH" else (167, 139, 250)
                else:
                    fill = (242, 244, 248)
                draw.rectangle(
                    [x0, roll_height, x1 - 1, height - 1], fill=fill, outline=(40, 44, 52)
                )

            bk_bottom = roll_height + int(kb_height * 0.62)
            for p, (x0, x1, is_black) in key_layout.items():
                if not is_black:
                    continue
                if p in active_pitches:
                    fill = (14, 165, 233) if active_pitches[p] == "RH" else (124, 58, 237)
                else:
                    fill = (24, 26, 32)
                draw.rectangle([x0, roll_height, x1, bk_bottom], fill=fill)

            proc.stdin.write(img.tobytes())
    except Exception:
        render_failed = True
        raise
    finally:
        with contextlib.suppress(Exception):
            proc.stdin.close()
        if render_failed:
            with contextlib.suppress(Exception):
                proc.terminate()
        stderr = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(f"Video encoding failed ({rc}): {stderr.strip()[-600:]}")
    return mp4_path
