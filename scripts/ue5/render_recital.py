#!/usr/bin/env python3
"""Render UE 5.7 PianoRecitalMap preview stills or full 26s recital video via Movie Render Queue.

Runs inside Unreal Engine 5.7 (via `-ExecutePythonScript=...`) using `MoviePipelinePIEExecutor`
with clean `quit_editor()` callback, OR run from normal Python with `--mux-only` to encode PNG
frames + MP3 audio via `imageio-ffmpeg`.

Usage (inside UE 5.7):
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json DISPLAY=:10 \\
      /mnt/sandisk/UnrealEngine/UE_5.7/Engine/Binaries/Linux/UnrealEditor \\
      /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -RenderOffScreen -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput \\
      -ExecutePythonScript=/home/zhen/Documents/piano-cover/scripts/ue5/render_recital.py

Set env `UE_RENDER_MODE=preview` (default: frames 75, 240, 480 across hero, hands, face)
or `UE_RENDER_MODE=full` (all 801 frames of LS_NickeyPiano).
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

STAGE_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5")
PREVIEW_DIR = STAGE_DIR / "preview"
FRAMES_DIR = STAGE_DIR / "frames_v2"
DEFAULT_AUDIO = Path(
    "/home/zhen/Documents/piano-cover/outputs/requests/cover-190e12/cover-190e12.mp3"
)
DEFAULT_OUT = STAGE_DIR / "cover-190e12_ue5_v2_cinema.mp4"

# Keep UE globals alive across GC during PIE Movie Render Queue execution!
_NEW_QUEUE = None
_EXECUTOR = None
_SUBSYSTEM = None


def _mux_video(frames_dir: Path, audio_path: Path, out_mp4: Path, fps: int = 30) -> None:
    import imageio_ffmpeg  # type: ignore[import-not-found]

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    pattern = str(frames_dir / "frame.%04d.png")
    frames = sorted(frames_dir.glob("frame.*.png"))
    if not frames:
        raise RuntimeError(f"No PNG frames found in {frames_dir}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        pattern,
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    print(f"[Mux] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[Mux] Wrote {out_mp4} ({out_mp4.stat().st_size} bytes, {len(frames)} frames)")


def _on_queue_finished(_executor: object, success: bool) -> None:
    import unreal  # type: ignore[import-not-found]

    unreal.log(f"[MRQ] Render queue finished: success={success}")
    unreal.SystemLibrary.quit_editor()


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    global _NEW_QUEUE, _EXECUTOR, _SUBSYSTEM

    mode = os.environ.get("UE_RENDER_MODE", "preview").strip().lower()
    res_str = os.environ.get("UE_RENDER_RES", "1280x720")
    rw, rh = (int(x) for x in res_str.split("x", 1))
    map_path = "/Game/Maps/PianoRecitalMap"

    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    les.load_level(map_path)

    _SUBSYSTEM = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    _NEW_QUEUE = unreal.MoviePipelineQueue()

    if mode == "preview":
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        jobs_spec = [
            ("LS_PreviewHero", "hero", [75, 480]),
            ("LS_PreviewHands", "hands", [75, 240]),
            ("LS_PreviewFace", "face", [75, 400]),
            ("LS_PreviewSide", "side", [480, 540]),
        ]
        for seq_name, tag, frame_list in jobs_spec:
            for fr in frame_list:
                job = _NEW_QUEUE.allocate_new_job(unreal.MoviePipelineExecutorJob)
                job.job_name = f"{tag}_{fr:04d}"
                job.map = unreal.SoftObjectPath(map_path)
                job.sequence = unreal.SoftObjectPath(f"/Game/Sequencer/{seq_name}.{seq_name}")
                cfg = job.get_configuration()
                out_s = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
                out_s.output_directory = unreal.DirectoryPath(str(PREVIEW_DIR))
                out_s.output_resolution = unreal.IntPoint(rw, rh)
                out_s.file_name_format = f"{tag}_f{fr:04d}"
                out_s.use_custom_playback_range = True
                out_s.custom_start_frame = fr
                out_s.custom_end_frame = fr + 1
                out_s.zero_pad_frame_numbers = 4
                out_s.override_existing_output = True

                aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
                aa.spatial_sample_count = 1
                aa.temporal_sample_count = 1
                aa.override_anti_aliasing = False
                aa.engine_warm_up_count = 8

                rp = cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
                rp.disable_multisample_effects = True
                cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)
    elif mode == "full":
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        for old in FRAMES_DIR.glob("frame.*.png"):
            old.unlink()
        job = _NEW_QUEUE.allocate_new_job(unreal.MoviePipelineExecutorJob)
        job.job_name = "nickey_piano_full"
        job.map = unreal.SoftObjectPath(map_path)
        job.sequence = unreal.SoftObjectPath("/Game/Sequencer/LS_NickeyPiano.LS_NickeyPiano")
        cfg = job.get_configuration()
        out_s = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
        out_s.output_directory = unreal.DirectoryPath(str(FRAMES_DIR))
        out_s.output_resolution = unreal.IntPoint(rw, rh)
        out_s.file_name_format = "frame.{frame_number}"
        out_s.use_custom_playback_range = True
        out_s.custom_start_frame = 0
        out_s.custom_end_frame = 801
        out_s.zero_pad_frame_numbers = 4
        out_s.override_existing_output = True

        aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
        sp_aa = int(os.environ.get("UE_SPATIAL_AA", "4"))
        aa.spatial_sample_count = sp_aa
        aa.temporal_sample_count = 1
        aa.override_anti_aliasing = sp_aa > 1
        if sp_aa > 1:
            aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_NONE
        aa.engine_warm_up_count = 16

        rp = cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
        rp.disable_multisample_effects = True
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)
    else:
        raise ValueError(f"Unknown UE_RENDER_MODE={mode!r}")

    _EXECUTOR = unreal.MoviePipelinePIEExecutor(_SUBSYSTEM)
    _EXECUTOR.on_executor_finished_delegate.add_callable(_on_queue_finished)
    unreal.log(
        f"[MRQ] Starting queue mode={mode}, jobs={len(_NEW_QUEUE.get_jobs())}, res={rw}x{rh}"
    )
    _EXECUTOR.execute(_NEW_QUEUE)


if __name__ == "__main__":
    try:
        import unreal  # type: ignore[import-not-found]  # noqa: F401

        _main_unreal()
    except ImportError:
        parser = argparse.ArgumentParser(
            description="Mux rendered UE5 PNG sequence with MP3 audio."
        )
        parser.add_argument("--mux-only", action="store_true")
        parser.add_argument("--frames", type=Path, default=FRAMES_DIR)
        parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
        parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
        parser.add_argument("--fps", type=int, default=30)
        args = parser.parse_args()
        if args.mux_only:
            _mux_video(args.frames, args.audio, args.out, fps=args.fps)
        else:
            parser.error("Run inside UnrealEditor for rendering, or pass --mux-only from Python.")
