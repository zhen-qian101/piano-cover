#!/usr/bin/env python3
"""Render high-quality 1280x720 UE_SPATIAL_AA=4 evaluation stills for PianoRecitalTwinMap.

Outputs into `outputs/stage3_ue5/twin_preview/`:
  - twin_hero_f0075.png
  - twin_hero_f0480.png
  - twin_face34_f0075.png
  - twin_facefront_f0075.png
  - twin_hands_f0075.png

Run via UnrealEditor (NOT -Cmd) with -ExecCmds:
    UE_SPATIAL_AA=4 UE_RENDER_RES=1280x720 \\
      VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json DISPLAY=:10 \\
      /mnt/sandisk/UnrealEngine/UE_5.7/Engine/Binaries/Linux/UnrealEditor \\
      /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -RenderOffScreen -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput \\
      -ExecCmds="py /home/zhen/Documents/piano-cover/scripts/ue5/render_twin_preview.py"
"""

from __future__ import annotations

import os
from pathlib import Path

PREVIEW_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5/twin_preview")

_NEW_QUEUE = None
_EXECUTOR = None
_SUBSYSTEM = None


def _on_queue_finished(_executor: object, success: bool) -> None:
    import unreal  # type: ignore[import-not-found]

    unreal.log(f"[TwinMRQ] Render queue finished: success={success}")
    unreal.SystemLibrary.quit_editor()


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    global _NEW_QUEUE, _EXECUTOR, _SUBSYSTEM

    res_str = os.environ.get("UE_RENDER_RES", "1280x720")
    rw, rh = (int(x) for x in res_str.split("x", 1))
    sp_aa = int(os.environ.get("UE_SPATIAL_AA", "4"))
    map_path = "/Game/Maps/PianoRecitalTwinMap"

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    les.load_level(map_path)

    _SUBSYSTEM = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    _NEW_QUEUE = unreal.MoviePipelineQueue()

    jobs_spec = [
        ("LS_TwinPreviewHero", "twin_hero", [75, 480]),
        ("LS_TwinPreviewFace34", "twin_face34", [75]),
        ("LS_TwinPreviewFaceFront", "twin_facefront", [75]),
        ("LS_TwinPreviewHands", "twin_hands", [75]),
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
            aa.spatial_sample_count = sp_aa
            aa.temporal_sample_count = 1
            aa.override_anti_aliasing = sp_aa > 1
            if sp_aa > 1:
                aa.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_NONE
            aa.engine_warm_up_count = 16

            rp = cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
            rp.disable_multisample_effects = True
            cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)

    _EXECUTOR = unreal.MoviePipelinePIEExecutor(_SUBSYSTEM)
    _EXECUTOR.on_executor_finished_delegate.add_callable(_on_queue_finished)
    unreal.log(
        f"[TwinMRQ] Starting queue jobs={len(_NEW_QUEUE.get_jobs())}, res={rw}x{rh}, aa={sp_aa}"
    )
    _EXECUTOR.execute(_NEW_QUEUE)


if __name__ == "__main__":
    _main_unreal()
