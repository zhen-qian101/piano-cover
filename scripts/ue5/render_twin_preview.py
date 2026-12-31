#!/usr/bin/env python3
"""Render preview stills or full 801-frame video for PianoRecitalTwinMap via Movie Render Queue.

Environment variables:
  UE_RENDER_MODE   `preview` (default: 5 stills) or `full` (frames 0..800 of LS_TwinPreviewHero)
  UE_RENDER_PASS   `deferred` (default: Lumen) or `pathtracer` (requires Linux Vulkan SM6)
  UE_RENDER_RES    e.g. `1280x720` (default) or `1920x1080`
  UE_SPATIAL_AA    spatial sample count (default `4` for deferred, `32` for pathtracer)
  UE_PREVIEW_DIR   output directory for preview stills
  UE_PREVIEW_JOBS  optional comma-separated job names (e.g. `twin_hero_0075`) or `all`
  UE_PT_HAIR_MODE  Path Tracer hair mode: `cards` (default, leak-free) or `strands`
  UE_FRAMES_DIR    output directory for full frame sequence
  UE_SEQ_NAME      LevelSequence name for `full` mode (default `LS_TwinPreviewHero`)
  UE_START_FRAME   optional start frame for `full` (default `0`)
  UE_END_FRAME     optional exclusive end frame for `full` (defaults to sequence playback end)

Run `--mux-only` from conda Python to mux PNG sequence + MP3 audio via `imageio-ffmpeg`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
import traceback
from pathlib import Path

STAGE_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5")
DEFAULT_PREVIEW_DIR = STAGE_DIR / "twin_preview"
DEFAULT_FRAMES_DIR = STAGE_DIR / "frames_twin_v8"
DEFAULT_AUDIO = Path(
    "/home/zhen/Documents/piano-cover/outputs/requests/cover-190e12/cover-190e12.mp3"
)
DEFAULT_OUT = STAGE_DIR / "cover-190e12_ue5_studio_twin_v8.mp4"

_NEW_QUEUE = None
_EXECUTOR = None
_SUBSYSTEM = None
_T_START = 0.0
_JOB_COUNT = 0


def _mux_video(
    frames_dir: Path,
    audio_path: Path,
    out_mp4: Path,
    fps: int = 30,
    duration: float | None = None,
    fade_out: float = 0.0,
) -> None:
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
    ]
    if duration is not None and duration > 0.0:
        cmd.extend(["-t", f"{duration:.3f}"])
    if duration is not None and duration > 0.0 and fade_out > 0.0:
        fade_st = max(0.0, duration - fade_out)
        cmd.extend(["-af", f"afade=t=out:st={fade_st:.3f}:d={fade_out:.3f}"])
    cmd.extend(
        [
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
    )
    print(f"[TwinMux] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[TwinMux] Wrote {out_mp4} ({out_mp4.stat().st_size} bytes, {len(frames)} frames)")


def _on_queue_finished(_executor: object, success: bool) -> None:
    import unreal  # type: ignore[import-not-found]

    elapsed = time.monotonic() - _T_START
    per_job = elapsed / max(1, _JOB_COUNT)
    unreal.log(
        f"[TwinMRQ] Render queue finished: success={success}, "
        f"elapsed={elapsed:.2f}s, jobs={_JOB_COUNT}, sec_per_unit={per_job:.2f}s"
    )
    unreal.SystemLibrary.quit_editor()


def _configure_pass(cfg: object, pass_mode: str, sp_aa: int) -> None:
    import unreal  # type: ignore[import-not-found]

    aa = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    aa.spatial_sample_count = sp_aa
    aa.temporal_sample_count = 1
    aa.override_anti_aliasing = sp_aa > 1 or pass_mode == "pathtracer"
    if aa.override_anti_aliasing:
        aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_NONE
    aa.engine_warm_up_count = 4 if pass_mode == "pathtracer" else 16

    if pass_mode == "pathtracer":
        pt_cls = getattr(unreal, "MoviePipelineDeferredPass_PathTracer", None)
        if pt_cls is None:
            raise RuntimeError("MoviePipelineDeferredPass_PathTracer not available in UE 5.7")
        pt = cfg.find_or_add_setting_by_class(pt_cls)
        pt.disable_multisample_effects = True
        cvar = cfg.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
        cvar.add_or_update_console_variable("r.PathTracing.Denoiser", 1.0)
        cvar.add_or_update_console_variable("r.PathTracing.MaxBounces", 8.0)
        cvar.add_or_update_console_variable("r.PathTracing.EnableReferenceAtmosphere", 0.0)
        cvar.add_or_update_console_variable("r.Vulkan.NumFramesToWaitForResourceDelete", 1.0)
        pt_hair_mode = os.environ.get("UE_PT_HAIR_MODE", "cards").strip().lower()
        if pt_hair_mode == "cards":
            cvar.add_or_update_console_variable("r.HairStrands.Strands", 0.0)
            cvar.add_or_update_console_variable("r.HairStrands.Cards", 1.0)
        elif pt_hair_mode == "strands":
            cvar.add_or_update_console_variable("r.HairStrands.Strands", 1.0)
            cvar.add_or_update_console_variable("r.HairStrands.RaytracingProceduralSplits", 1.0)
            cvar.add_or_update_console_variable("r.HairStrands.RaytracingRadiusScale", 2.5)
            cvar.add_or_update_console_variable(
                "r.HairStrands.Strands.Raytracing.ForceRebuildBVH", 0.0
            )
            cvar.add_or_update_console_variable(
                "r.HairStrands.PathTracing.InvalidationThreshold", -1.0
            )
        else:
            raise ValueError(f"Unknown UE_PT_HAIR_MODE={pt_hair_mode!r}")
    else:
        rp = cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
        rp.disable_multisample_effects = True

    cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    global _NEW_QUEUE, _EXECUTOR, _SUBSYSTEM, _T_START, _JOB_COUNT

    mode = os.environ.get("UE_RENDER_MODE", "preview").strip().lower()
    pass_mode = os.environ.get("UE_RENDER_PASS", "deferred").strip().lower()
    res_str = os.environ.get("UE_RENDER_RES", "1280x720")
    rw, rh = (int(x) for x in res_str.split("x", 1))
    default_aa = "32" if pass_mode == "pathtracer" else "4"
    sp_aa = int(os.environ.get("UE_SPATIAL_AA", default_aa))
    map_path = "/Game/Maps/PianoRecitalTwinMap"

    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    les.load_level(map_path)

    _SUBSYSTEM = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    _NEW_QUEUE = unreal.MoviePipelineQueue()

    if mode == "preview":
        out_dir = Path(os.environ.get("UE_PREVIEW_DIR", str(DEFAULT_PREVIEW_DIR)))
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs_spec = [
            ("LS_TwinPreviewHero", "twin_hero", [75, 480]),
            ("LS_TwinPreviewFace34", "twin_face34", [75]),
            ("LS_TwinPreviewFaceFront", "twin_facefront", [75]),
            ("LS_TwinPreviewHands", "twin_hands", [75]),
        ]
        jobs_filter_raw = os.environ.get("UE_PREVIEW_JOBS", "all").strip().lower()
        jobs_filter = (
            None
            if not jobs_filter_raw or jobs_filter_raw == "all"
            else {j.strip() for j in jobs_filter_raw.split(",") if j.strip()}
        )
        for seq_name, tag, frame_list in jobs_spec:
            for fr in frame_list:
                jname = f"{tag}_{fr:04d}"
                if jobs_filter is not None and jname.lower() not in jobs_filter:
                    continue
                job = _NEW_QUEUE.allocate_new_job(unreal.MoviePipelineExecutorJob)
                job.job_name = jname
                job.map = unreal.SoftObjectPath(map_path)
                job.sequence = unreal.SoftObjectPath(f"/Game/Sequencer/{seq_name}.{seq_name}")
                cfg = job.get_configuration()
                out_s = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
                out_s.output_directory = unreal.DirectoryPath(str(out_dir))
                out_s.output_resolution = unreal.IntPoint(rw, rh)
                out_s.file_name_format = f"{tag}_f{fr:04d}"
                out_s.use_custom_playback_range = True
                out_s.custom_start_frame = fr
                out_s.custom_end_frame = fr + 1
                out_s.zero_pad_frame_numbers = 4
                out_s.override_existing_output = True
                _configure_pass(cfg, pass_mode, sp_aa)
        _JOB_COUNT = len(_NEW_QUEUE.get_jobs())
    elif mode == "full":
        out_dir = Path(os.environ.get("UE_FRAMES_DIR", str(DEFAULT_FRAMES_DIR)))
        out_dir.mkdir(parents=True, exist_ok=True)
        seq_name = os.environ.get("UE_SEQ_NAME", "LS_TwinPreviewHero").strip()
        seq_path = f"/Game/Sequencer/{seq_name}.{seq_name}"
        f_start = int(os.environ.get("UE_START_FRAME", "0"))
        if "UE_END_FRAME" in os.environ and os.environ["UE_END_FRAME"].strip():
            f_end = int(os.environ["UE_END_FRAME"])
        else:
            seq_obj = unreal.load_asset(seq_path)
            f_end = int(seq_obj.get_playback_end()) if seq_obj else 801
        if f_start == 0:
            for old in out_dir.glob("frame.*.png"):
                old.unlink()
        job = _NEW_QUEUE.allocate_new_job(unreal.MoviePipelineExecutorJob)
        job.job_name = f"studio_twin_{seq_name}"
        job.map = unreal.SoftObjectPath(map_path)
        job.sequence = unreal.SoftObjectPath(seq_path)
        cfg = job.get_configuration()
        out_s = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
        out_s.output_directory = unreal.DirectoryPath(str(out_dir))
        out_s.output_resolution = unreal.IntPoint(rw, rh)
        out_s.file_name_format = "frame.{frame_number}"
        out_s.use_custom_playback_range = True
        out_s.custom_start_frame = f_start
        out_s.custom_end_frame = f_end
        out_s.zero_pad_frame_numbers = 4
        out_s.override_existing_output = True
        _configure_pass(cfg, pass_mode, sp_aa)
        _JOB_COUNT = max(1, f_end - f_start)
    else:
        raise ValueError(f"Unknown UE_RENDER_MODE={mode!r}")

    _T_START = time.monotonic()
    _EXECUTOR = unreal.MoviePipelinePIEExecutor(_SUBSYSTEM)
    _EXECUTOR.on_executor_finished_delegate.add_callable(_on_queue_finished)
    unreal.log(
        f"[TwinMRQ] Starting queue mode={mode}, pass={pass_mode}, "
        f"jobs={len(_NEW_QUEUE.get_jobs())}, units={_JOB_COUNT}, res={rw}x{rh}, aa={sp_aa}"
    )
    _EXECUTOR.execute(_NEW_QUEUE)


if __name__ == "__main__":
    try:
        import unreal  # type: ignore[import-not-found]

        try:
            _main_unreal()
        except Exception:
            unreal.log_error("[TwinMRQ] FAILED:\n" + traceback.format_exc())
            unreal.SystemLibrary.quit_editor()
            raise
    except ImportError:
        parser = argparse.ArgumentParser(
            description="Mux rendered Studio Twin UE5 PNG sequence with MP3 audio."
        )
        parser.add_argument("--mux-only", action="store_true")
        parser.add_argument("--frames", type=Path, default=DEFAULT_FRAMES_DIR)
        parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
        parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
        parser.add_argument("--fps", type=int, default=30)
        parser.add_argument("--duration", type=float, default=None)
        parser.add_argument("--fade-out", type=float, default=0.0)
        args = parser.parse_args()
        if args.mux_only:
            _mux_video(
                args.frames,
                args.audio,
                args.out,
                fps=args.fps,
                duration=args.duration,
                fade_out=args.fade_out,
            )
        else:
            parser.error("Run inside UnrealEditor for rendering, or pass --mux-only from Python.")
