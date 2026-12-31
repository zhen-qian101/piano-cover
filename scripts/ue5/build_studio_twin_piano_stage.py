#!/usr/bin/env python3
"""Assemble /Game/Maps/PianoRecitalTwinMap in UE 5.7 (photoreal Studio Twin experiment).

Replaces the raccoon with the conformed MetaHuman Studio Twin (full body, real-cloth
tailored sweater/trousers/loafers, 3 HairStrands grooms, thin round silver wireframe glasses,
and RigLogic Face) playing the exact same cozy study room & dusty-teal crayon piano.

Strictly READ-ONLY against `/mnt/sandisk/UnrealEngine/AvatarStage/` and NEVER modifies
`/Game/Maps/PianoRecitalMap` or any existing renders.

Run:
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json DISPLAY=:10 \\
      /mnt/sandisk/UnrealEngine/UE_5.7/Engine/Binaries/Linux/UnrealEditor-Cmd \\
      /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput \\
      -ExecutePythonScript=/home/zhen/Documents/piano-cover/scripts/ue5/build_studio_twin_piano_stage.py
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/zhen/Documents/piano-cover")
TWIN_DIR = REPO_ROOT / "outputs/stage3_ue5/studio_twin"
OUTFIT_FBX = TWIN_DIR / "SKM_StudioTwin_Outfit.fbx"
GLASSES_FBX = TWIN_DIR / "SM_StudioTwin_Glasses_Cinema.fbx"
MOTION_PATH = TWIN_DIR / "ue5_twin_motion_solved.json"
SKEL_PATH = TWIN_DIR / "studio_twin_body_skeleton.json"
TEX_META_PATH = TWIN_DIR / "twin_tex_meta.json"
REPORT_PATH = TWIN_DIR / "twin_stage_report.json"

TWIN_ROOT = "/Game/PianoStage/StudioTwin"
TEX_DIR = f"{TWIN_ROOT}/Textures"
MAT_DIR = f"{TWIN_ROOT}/Materials"
GROOM_DIR = f"{TWIN_ROOT}/Grooms"
ANIM_DIR = f"{TWIN_ROOT}/Animations"
SEQ_DIR = "/Game/Sequencer"
MAP_PATH = "/Game/Maps/PianoRecitalTwinMap"

STUDY_MAT_DIR = "/Game/PianoStage/Materials"
PIANO_MESH_PATH = "/Game/PianoStage/Piano/SKM_CrayonPiano"
PIANO_ANIM_PATH = "/Game/PianoStage/Animations/AS_CrayonPiano"
PIANO_SKEL_PATH = REPO_ROOT / "outputs/stage3_ue5/piano_skeleton.json"


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary
    mel = unreal.MaterialEditingLibrary
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    for d in (TWIN_ROOT, MAT_DIR, GROOM_DIR, ANIM_DIR, SEQ_DIR, "/Game/Maps"):
        if not eal.does_directory_exist(d):
            eal.make_directory(d)

    def _bake_anim(
        asset_name: str,
        target_mesh: Any,
        ref_bones: dict[str, Any],
        rot_tracks: dict[str, list[list[float]]],
        fps_in: int,
        n_frames_in: int,
        pelvis_loc_in: list[list[float]] | None = None,
        retarget_asset: Any = None,
        preserve_roots: tuple[str, ...] = (),
    ) -> Any:
        full_path = f"{ANIM_DIR}/{asset_name}"
        if eal.does_asset_exist(full_path):
            eal.delete_asset(full_path)
        factory = unreal.AnimSequenceFactory()
        factory.target_skeleton = target_mesh.get_editor_property("skeleton")
        anim = at.create_asset(asset_name, ANIM_DIR, unreal.AnimSequence, factory)
        ctrl = anim.controller
        ctrl.open_bracket(unreal.Text(f"Bake {asset_name}"), False)
        if hasattr(ctrl, "initialize_model"):
            ctrl.initialize_model()
        ctrl.set_frame_rate(unreal.FrameRate(fps_in, 1), False)
        ctrl.set_number_of_frames(unreal.FrameNumber(n_frames_in), False)
        ones = [unreal.Vector(1.0, 1.0, 1.0)] * n_frames_in
        for bname, q_list in rot_tracks.items():
            if bname not in ref_bones:
                continue
            ref = ref_bones[bname]
            rt_v = unreal.Vector(*ref["local_translation"])
            rs_v = unreal.Vector(*ref["local_scale"])
            pos_keys = (
                [unreal.Vector(*p) for p in pelvis_loc_in]
                if pelvis_loc_in is not None and bname == "pelvis"
                else [rt_v] * n_frames_in
            )
            rot_keys = [unreal.Quat(q[0], q[1], q[2], q[3]) for q in q_list]
            sca_keys = (
                [rs_v] * n_frames_in
                if any(abs(c - 1.0) > 1e-4 for c in ref["local_scale"])
                else ones
            )
            if hasattr(ctrl, "add_bone_curve"):
                ctrl.add_bone_curve(unreal.Name(bname), False)
            ctrl.set_bone_track_keys(unreal.Name(bname), pos_keys, rot_keys, sca_keys, False)
        # Preserve root scale=100 on Blender-exported armatures (e.g. PianoArmature)
        for root_name in preserve_roots:
            if root_name in ref_bones and root_name not in rot_tracks:
                ref = ref_bones[root_name]
                if hasattr(ctrl, "add_bone_curve"):
                    ctrl.add_bone_curve(unreal.Name(root_name), False)
                ctrl.set_bone_track_keys(
                    unreal.Name(root_name),
                    [unreal.Vector(*ref["local_translation"])] * n_frames_in,
                    [unreal.Quat(*ref["local_rotation_xyzw"])] * n_frames_in,
                    [unreal.Vector(*ref["local_scale"])] * n_frames_in,
                    False,
                )
        if hasattr(ctrl, "notify_populated"):
            ctrl.notify_populated()
        ctrl.close_bracket(False)
        if retarget_asset is not None:
            anim.set_editor_property("retarget_source_asset", retarget_asset)
            if hasattr(anim, "update_retarget_source_asset_data"):
                anim.update_retarget_source_asset_data()
        eal.save_asset(full_path)
        unreal.log(
            f"[TwinStage] Baked {asset_name}: {len(rot_tracks)} tracks, {n_frames_in} frames "
            f"@ {fps_in} fps"
        )
        return anim

    def _make_clip_seq(
        seq_name: str,
        cam_act: Any,
        piano_act_in: Any,
        piano_anim_in: Any,
        body_act_in: Any,
        body_anim_in: Any,
        outfit_act_in: Any,
        fps_in: int,
        n_frames_in: int,
    ) -> Any:
        spath = f"{SEQ_DIR}/{seq_name}"
        if eal.does_asset_exist(spath):
            eal.delete_asset(spath)
        seq = at.create_asset(
            seq_name, SEQ_DIR, unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
        )
        seq.set_display_rate(unreal.FrameRate(fps_in, 1))
        seq.set_playback_start(0)
        seq.set_playback_end(n_frames_in)
        for act, anim in (
            (piano_act_in, piano_anim_in),
            (body_act_in, body_anim_in),
            (outfit_act_in, body_anim_in),
        ):
            b = seq.add_possessable(act)
            trk = b.add_track(unreal.MovieSceneSkeletalAnimationTrack)
            sec = trk.add_section()
            sec.set_range(0, n_frames_in)
            params = unreal.MovieSceneSkeletalAnimationParams()
            params.animation = anim
            sec.set_editor_property("params", params)
        cb = seq.add_possessable(cam_act)
        cut_trk = seq.add_track(unreal.MovieSceneCameraCutTrack)
        cut_sec = cut_trk.add_section()
        cut_sec.set_range(0, n_frames_in)
        bid = unreal.MovieSceneObjectBindingID()
        bid.set_editor_property("guid", cb.get_id())
        cut_sec.set_editor_property("camera_binding_id", bid)
        eal.save_asset(spath)
        unreal.log(f"[TwinStage] Saved sequence {spath}")
        return seq

    motion_path = Path(os.environ.get("TWIN_MOTION_PATH", str(MOTION_PATH)))
    add_clip_tag = os.environ.get("TWIN_ADD_CLIP", "").strip()
    if add_clip_tag:
        unreal.log(f"[TwinStage] Additive clip mode: tag={add_clip_tag!r}, motion={motion_path}")
        les.load_level(MAP_PATH)
        actors_by_label = {a.get_actor_label(): a for a in eas.get_all_level_actors()}
        required_labels = (
            "CrayonPiano",
            "StudioTwin_Body",
            "StudioTwin_Outfit",
            "Cam_TwinHero",
            "Cam_TwinHands",
        )
        missing = [lbl for lbl in required_labels if lbl not in actors_by_label]
        if missing:
            raise RuntimeError(f"Missing actors in {MAP_PATH}: {missing}")
        body_mesh = eal.load_asset(f"{TWIN_ROOT}/SKM_StudioTwin_Body")
        piano_mesh = eal.load_asset(PIANO_MESH_PATH)
        motion = json.loads(motion_path.read_text(encoding="utf-8"))
        if "piano" not in motion or "rot_tracks" not in motion["piano"]:
            raise RuntimeError(f"Motion JSON missing piano.rot_tracks: {motion_path}")
        ref_bones = json.loads(SKEL_PATH.read_text(encoding="utf-8"))["bones"]
        pn_ref_bones = json.loads(PIANO_SKEL_PATH.read_text(encoding="utf-8"))["bones"]
        fps = int(motion["fps"])
        n_frames = int(motion["frameCount"])
        as_body = _bake_anim(
            f"AS_StudioTwinBody_{add_clip_tag}",
            body_mesh,
            ref_bones,
            motion["body"]["rot_tracks"],
            fps,
            n_frames,
            pelvis_loc_in=motion["body"]["pelvis_loc"],
            retarget_asset=body_mesh,
        )
        as_piano = _bake_anim(
            f"AS_CrayonPiano_{add_clip_tag}",
            piano_mesh,
            pn_ref_bones,
            motion["piano"]["rot_tracks"],
            fps,
            n_frames,
            preserve_roots=("PianoArmature",),
        )
        _make_clip_seq(
            f"LS_Twin{add_clip_tag}",
            actors_by_label["Cam_TwinHero"],
            actors_by_label["CrayonPiano"],
            as_piano,
            actors_by_label["StudioTwin_Body"],
            as_body,
            actors_by_label["StudioTwin_Outfit"],
            fps,
            n_frames,
        )
        _make_clip_seq(
            f"LS_Twin{add_clip_tag}Hands",
            actors_by_label["Cam_TwinHands"],
            actors_by_label["CrayonPiano"],
            as_piano,
            actors_by_label["StudioTwin_Body"],
            as_body,
            actors_by_label["StudioTwin_Outfit"],
            fps,
            n_frames,
        )
        unreal.log(f"[TwinStage] ADD_CLIP COMPLETE: tag={add_clip_tag!r}, frames={n_frames}")
        return

    def create_or_replace_mic(asset_name: str, parent_mat: Any) -> Any:
        full = f"{MAT_DIR}/{asset_name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mic = at.create_asset(
            asset_name,
            MAT_DIR,
            unreal.MaterialInstanceConstant,
            unreal.MaterialInstanceConstantFactoryNew(),
        )
        mel.set_material_instance_parent(mic, parent_mat)
        return mic

    def make_pbr_mat(
        name: str,
        rgb: tuple[float, float, float],
        roughness: float,
        metallic: float = 0.0,
        specular: float = 0.5,
        translucent_opacity: float | None = None,
        two_sided: bool = False,
        normal_tex_path: str | None = None,
        normal_tiling: float = 10.0,
        normal_flatness: float = 0.45,
    ) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        if two_sided:
            mat.set_editor_property("two_sided", True)

        col = mel.create_material_expression(
            mat, unreal.MaterialExpressionConstant3Vector, -320, -120
        )
        col.constant = unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0)
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)

        rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 60)
        rgh.r = roughness
        mel.connect_material_property(rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)

        spc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 140)
        spc.r = specular
        mel.connect_material_property(spc, "", unreal.MaterialProperty.MP_SPECULAR)

        if metallic > 0.0:
            met = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 220)
            met.r = metallic
            mel.connect_material_property(met, "", unreal.MaterialProperty.MP_METALLIC)

        if normal_tex_path is not None:
            n_tex = unreal.load_asset(normal_tex_path)
            if n_tex is not None:
                uv_node = mel.create_material_expression(
                    mat, unreal.MaterialExpressionTextureCoordinate, -780, 320
                )
                uv_node.u_tiling = normal_tiling
                uv_node.v_tiling = normal_tiling
                samp = mel.create_material_expression(
                    mat, unreal.MaterialExpressionTextureSample, -560, 320
                )
                samp.set_editor_property("texture", n_tex)
                samp.set_editor_property(
                    "sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL
                )
                mel.connect_material_expressions(uv_node, "", samp, "UVs")
                fn_func = unreal.load_asset(
                    "/Engine/Functions/Engine_MaterialFunctions01/Texturing/FlattenNormal"
                )
                if fn_func is not None:
                    flat = mel.create_material_expression(
                        mat, unreal.MaterialExpressionMaterialFunctionCall, -260, 320
                    )
                    flat.set_material_function(fn_func)
                    flat_c = mel.create_material_expression(
                        mat, unreal.MaterialExpressionConstant, -460, 480
                    )
                    flat_c.r = normal_flatness
                    mel.connect_material_expressions(samp, "RGB", flat, "Normal")
                    mel.connect_material_expressions(flat_c, "", flat, "Flatness")
                    mel.connect_material_property(flat, "", unreal.MaterialProperty.MP_NORMAL)
                else:
                    mel.connect_material_property(samp, "RGB", unreal.MaterialProperty.MP_NORMAL)

        if translucent_opacity is not None:
            mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
            mat.set_editor_property(
                "translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE
            )
            op = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 360)
            op.r = translucent_opacity
            mel.connect_material_property(op, "", unreal.MaterialProperty.MP_OPACITY)

        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def make_textured_pbr_mat(
        name: str,
        bc_path: str,
        n_path: str,
        r_path: str,
        r_range: tuple[float, float] | None,
        specular: float = 0.25,
        two_sided: bool = True,
        u_tiling: float = 1.0,
        v_tiling: float = 1.0,
        normal_flatness: float = 0.15,
        cloth_fuzz: tuple[float, float, float] | None = None,
        cloth_amount: float = 0.55,
    ) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        if two_sided:
            mat.set_editor_property("two_sided", True)
        if cloth_fuzz is not None:
            mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_CLOTH)
            fuzz_c = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant3Vector, -320, 620
            )
            fuzz_c.constant = unreal.LinearColor(cloth_fuzz[0], cloth_fuzz[1], cloth_fuzz[2], 1.0)
            fuzz_prop = getattr(unreal.MaterialProperty, "MP_SUBSURFACE_COLOR", None)
            if fuzz_prop is not None:
                mel.connect_material_property(fuzz_c, "", fuzz_prop)
            cloth_c = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant, -320, 720
            )
            cloth_c.r = cloth_amount
            cloth_prop = getattr(unreal.MaterialProperty, "MP_CUSTOM_DATA_0", None)
            if cloth_prop is not None:
                mel.connect_material_property(cloth_c, "", cloth_prop)

        uv_node = mel.create_material_expression(
            mat, unreal.MaterialExpressionTextureCoordinate, -860, 0
        )
        uv_node.u_tiling = u_tiling
        uv_node.v_tiling = v_tiling

        bc_tex = unreal.load_asset(bc_path)
        if bc_tex is not None:
            s_bc = mel.create_material_expression(
                mat, unreal.MaterialExpressionTextureSample, -560, -240
            )
            s_bc.set_editor_property("texture", bc_tex)
            s_bc.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
            mel.connect_material_expressions(uv_node, "", s_bc, "UVs")
            mel.connect_material_property(s_bc, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)

        r_tex = unreal.load_asset(r_path)
        if r_tex is not None:
            s_r = mel.create_material_expression(
                mat, unreal.MaterialExpressionTextureSample, -560, 40
            )
            s_r.set_editor_property("texture", r_tex)
            s_r.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
            mel.connect_material_expressions(uv_node, "", s_r, "UVs")
            if r_range is None:
                mel.connect_material_property(s_r, "R", unreal.MaterialProperty.MP_ROUGHNESS)
            else:
                lerp = mel.create_material_expression(
                    mat, unreal.MaterialExpressionLinearInterpolate, -240, 40
                )
                c_lo = mel.create_material_expression(
                    mat, unreal.MaterialExpressionConstant, -420, 140
                )
                c_lo.r = r_range[0]
                c_hi = mel.create_material_expression(
                    mat, unreal.MaterialExpressionConstant, -420, 220
                )
                c_hi.r = r_range[1]
                mel.connect_material_expressions(c_lo, "", lerp, "A")
                mel.connect_material_expressions(c_hi, "", lerp, "B")
                mel.connect_material_expressions(s_r, "R", lerp, "Alpha")
                mel.connect_material_property(lerp, "", unreal.MaterialProperty.MP_ROUGHNESS)
        elif r_range is not None:
            rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 40)
            rgh.r = 0.5 * (r_range[0] + r_range[1])
            mel.connect_material_property(rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)

        spc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 160)
        spc.r = specular
        mel.connect_material_property(spc, "", unreal.MaterialProperty.MP_SPECULAR)

        n_tex = unreal.load_asset(n_path)
        if n_tex is not None:
            s_n = mel.create_material_expression(
                mat, unreal.MaterialExpressionTextureSample, -560, 320
            )
            s_n.set_editor_property("texture", n_tex)
            s_n.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
            mel.connect_material_expressions(uv_node, "", s_n, "UVs")
            fn_func = unreal.load_asset(
                "/Engine/Functions/Engine_MaterialFunctions01/Texturing/FlattenNormal"
            )
            if fn_func is not None:
                flat = mel.create_material_expression(
                    mat, unreal.MaterialExpressionMaterialFunctionCall, -260, 320
                )
                flat.set_material_function(fn_func)
                flat_c = mel.create_material_expression(
                    mat, unreal.MaterialExpressionConstant, -460, 480
                )
                flat_c.r = normal_flatness
                mel.connect_material_expressions(s_n, "RGB", flat, "Normal")
                mel.connect_material_expressions(flat_c, "", flat, "Flatness")
                mel.connect_material_property(flat, "", unreal.MaterialProperty.MP_NORMAL)
            else:
                mel.connect_material_property(s_n, "RGB", unreal.MaterialProperty.MP_NORMAL)

        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def disable_underwear_params(mic: Any, parent_mat: Any, label: str) -> None:
        scl_p = {str(n) for n in mel.get_scalar_parameter_names(parent_mat)}
        if "Show Top Underwear" in scl_p:
            mel.set_material_instance_scalar_parameter_value(mic, "Show Top Underwear", 0.0)
        if hasattr(mel, "get_static_switch_parameter_names"):
            sw_p = {str(n) for n in mel.get_static_switch_parameter_names(parent_mat)}
            for sw_name in sw_p:
                if "underwear" in sw_name.lower():
                    try:
                        mel.set_material_instance_static_switch_parameter_value(mic, sw_name, False)
                    except Exception as exc:
                        unreal.log_warning(f"[TwinStage] {label} switch {sw_name}: {exc}")

    # ------------------------------------------------------------------
    # 1. Load Core Assets & Import Skinned Outfit onto Exact Body Skeleton
    # ------------------------------------------------------------------
    preset_override = os.environ.get("TWIN_FACE_PRESET", "").strip()
    if preset_override:
        face_asset_path = f"{TWIN_ROOT}/Presets/SKM_Preset_{preset_override}_Face"
    else:
        face_asset_path = f"{TWIN_ROOT}/SKM_StudioTwin_Face"
    face_mesh = eal.load_asset(face_asset_path)
    body_mesh = eal.load_asset(f"{TWIN_ROOT}/SKM_StudioTwin_Body")
    piano_mesh = eal.load_asset(PIANO_MESH_PATH)
    piano_anim = eal.load_asset(PIANO_ANIM_PATH)
    if not face_mesh or not body_mesh or not piano_mesh or not piano_anim:
        raise RuntimeError(
            f"Missing base assets: face={face_mesh} ({face_asset_path}), body={body_mesh}, "
            f"piano={piano_mesh}, piano_anim={piano_anim}"
        )
    unreal.log(
        f"[TwinStage] Using face_mesh={face_asset_path} (preset_override={preset_override!r})"
    )

    body_skeleton = body_mesh.get_editor_property("skeleton")
    outfit_dst = f"{TWIN_ROOT}/SKM_StudioTwin_Outfit"
    if eal.does_asset_exist(outfit_dst):
        eal.delete_asset(outfit_dst)
    otask = unreal.AssetImportTask()
    otask.filename = str(OUTFIT_FBX)
    otask.destination_path = TWIN_ROOT
    otask.destination_name = "SKM_StudioTwin_Outfit"
    otask.automated = True
    otask.save = True
    otask.replace_existing = True
    oopts = unreal.FbxImportUI()
    oopts.import_mesh = True
    oopts.import_as_skeletal = True
    oopts.import_animations = False
    oopts.import_materials = False
    oopts.import_textures = False
    oopts.skeleton = body_skeleton
    oopts.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
    oopts.skeletal_mesh_import_data.set_editor_property("use_t0_as_ref_pose", False)
    oopts.skeletal_mesh_import_data.set_editor_property("convert_scene", True)
    oopts.skeletal_mesh_import_data.set_editor_property("force_front_x_axis", False)
    otask.options = oopts
    at.import_asset_tasks([otask])
    outfit_mesh = eal.load_asset(outfit_dst)
    if outfit_mesh is None and otask.imported_object_paths:
        for p in otask.imported_object_paths:
            cand = eal.load_asset(p)
            if isinstance(cand, unreal.SkeletalMesh):
                outfit_mesh = cand
                break
    if outfit_mesh is None:
        raise RuntimeError(f"Failed importing {OUTFIT_FBX} ({otask.imported_object_paths})")
    outfit_skel = outfit_mesh.get_editor_property("skeleton")
    skel_match = outfit_skel.get_path_name() == body_skeleton.get_path_name()
    unreal.log(
        f"[TwinStage] Outfit imported: {outfit_mesh.get_path_name()}, "
        f"skeleton={outfit_skel.get_path_name()}, matches_body={skel_match}"
    )

    # ------------------------------------------------------------------
    # 2. Photoreal Cinema Skin, Eyes, Hair, Glasses & Real-Cloth Materials
    # ------------------------------------------------------------------
    _tex_meta = json.loads(TEX_META_PATH.read_text(encoding="utf-8"))
    face_bc = unreal.load_asset(f"{TEX_DIR}/T_TwinFace_BC_Cinema")
    face_nm = unreal.load_asset(f"{TEX_DIR}/T_StudioTwin_Face_Normal")
    micro_nm = unreal.load_asset("/MetaHumanCharacter/Lookdev_UHM/Skin/Textures/T_SkinMicroNormal")
    bent_nm = unreal.load_asset(
        "/MetaHumanCharacter/Lookdev_UHM/Common/Textures/T_MH_BentNormal_AO"
    )

    base_head_mat = unreal.load_asset("/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0")
    head_tex_p = {str(n) for n in mel.get_texture_parameter_names(base_head_mat)}
    head_scl_p = {str(n) for n in mel.get_scalar_parameter_names(base_head_mat)}
    head_mic = create_or_replace_mic("MI_StudioTwin_Head_Cinema", base_head_mat)
    for pname, tex_obj in (
        ("Basecolor", face_bc),
        ("Normal", face_nm),
        ("Micro Skin Details Normal", micro_nm),
        ("Bent Normal", bent_nm),
    ):
        if tex_obj and pname in head_tex_p:
            mel.set_material_instance_texture_parameter_value(head_mic, pname, tex_obj)
    for sname, sval in (
        ("Use Cavity", 0.0),
        ("Use Animated Maps", 0.0),
        ("Roughness UI Multiply", 1.0),
        ("Use Texture Override", 0.0),
        ("Micro Skin Normal Strength", 0.55),
        ("Micro Skin Tiling", 2.8),
        ("Material AO Power", 0.85),
        ("Show Top Underwear", 0.0),
    ):
        if sname in head_scl_p:
            mel.set_material_instance_scalar_parameter_value(head_mic, sname, sval)
    if hasattr(mel, "set_material_instance_static_switch_parameter_value"):
        for sw_name in (
            "Use Normal Map",
            "Use Micro Skin Details",
            "Use Bent Normal",
            "Use Material AO",
            "Use Scatter Compensation",
        ):
            with contextlib.suppress(Exception):
                mel.set_material_instance_static_switch_parameter_value(head_mic, sw_name, True)
    disable_underwear_params(head_mic, base_head_mat, "MI_StudioTwin_Head_Cinema")
    mel.update_material_instance(head_mic)
    eal.save_asset(head_mic.get_path_name())

    # Direct custom Subsurface Profile material renders T_TwinBody_{BC,N,R}_Cinema faithfully
    # (zero hidden MI_Skin_Body_MHC LUT/region whitening on hands & rosy fingernails!)
    body_mat_full = f"{MAT_DIR}/M_StudioTwin_Body_Cinema"
    if eal.does_asset_exist(body_mat_full):
        eal.delete_asset(body_mat_full)
    body_mat = at.create_asset(
        "M_StudioTwin_Body_Cinema", MAT_DIR, unreal.Material, unreal.MaterialFactoryNew()
    )
    body_mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
    body_mat.set_editor_property(
        "shading_model", unreal.MaterialShadingModel.MSM_SUBSURFACE_PROFILE
    )
    ssp_skin = unreal.load_asset("/MetaHumanCharacter/Lookdev_UHM/Skin/Materials/SSP_skin_unified")
    if ssp_skin is not None:
        body_mat.set_editor_property("subsurface_profile", ssp_skin)
        unreal.log(f"[TwinStage] BodyMat bound SSP={ssp_skin.get_name()}")

    cavity_path = "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0012_Body_Ca"
    if not unreal.load_asset(cavity_path):
        cavity_path = "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0005_Body_Ca"

    # Basecolor (direct sRGB T_TwinBody_BC_Cinema)
    s_bbc = mel.create_material_expression(
        body_mat, unreal.MaterialExpressionTextureSample, -620, -280
    )
    s_bbc.set_editor_property("texture", unreal.load_asset(f"{TEX_DIR}/T_TwinBody_BC_Cinema"))
    s_bbc.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    mel.connect_material_property(s_bbc, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)

    # Specular (silky matte youthful skin, glossy R=0.20 nails still sparkle cleanly)
    c_bsp = mel.create_material_expression(body_mat, unreal.MaterialExpressionConstant, -320, -80)
    c_bsp.r = 0.35
    mel.connect_material_property(c_bsp, "", unreal.MaterialProperty.MP_SPECULAR)

    # Roughness (direct 4K T_TwinBody_R_Cinema: 0.58 matte skin, 0.20 glossy nails)
    s_brg = mel.create_material_expression(
        body_mat, unreal.MaterialExpressionTextureSample, -620, 40
    )
    s_brg.set_editor_property("texture", unreal.load_asset(f"{TEX_DIR}/T_TwinBody_R_Cinema"))
    s_brg.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
    mel.connect_material_property(s_brg, "R", unreal.MaterialProperty.MP_ROUGHNESS)

    # Normal (direct 4K Ten24-sourced T_TwinBody_N_Cinema, lightly flattened — NO T_SkinMicroNormal!)
    s_bnm = mel.create_material_expression(
        body_mat, unreal.MaterialExpressionTextureSample, -780, 260
    )
    s_bnm.set_editor_property("texture", unreal.load_asset(f"{TEX_DIR}/T_TwinBody_N_Cinema"))
    s_bnm.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
    fn_func = unreal.load_asset(
        "/Engine/Functions/Engine_MaterialFunctions01/Texturing/FlattenNormal"
    )
    normal_connected = False
    if fn_func is not None:
        flat_b = mel.create_material_expression(
            body_mat, unreal.MaterialExpressionMaterialFunctionCall, -340, 260
        )
        flat_b.set_material_function(fn_func)
        c_fl = mel.create_material_expression(
            body_mat, unreal.MaterialExpressionConstant, -560, 420
        )
        c_fl.r = 0.08
        mel.connect_material_expressions(s_bnm, "RGB", flat_b, "Normal")
        mel.connect_material_expressions(c_fl, "", flat_b, "Flatness")
        mel.connect_material_property(flat_b, "", unreal.MaterialProperty.MP_NORMAL)
        normal_connected = True
    if not normal_connected:
        mel.connect_material_property(s_bnm, "RGB", unreal.MaterialProperty.MP_NORMAL)

    # Ambient Occlusion from cavity map (0.55..1.0)
    ca_tex = unreal.load_asset(cavity_path)
    if ca_tex is not None:
        s_ca = mel.create_material_expression(
            body_mat, unreal.MaterialExpressionTextureSample, -620, 740
        )
        s_ca.set_editor_property("texture", ca_tex)
        s_ca.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
        ao_lerp = mel.create_material_expression(
            body_mat, unreal.MaterialExpressionLinearInterpolate, -260, 740
        )
        c_a0 = mel.create_material_expression(
            body_mat, unreal.MaterialExpressionConstant, -460, 820
        )
        c_a0.r = 0.55
        c_a1 = mel.create_material_expression(
            body_mat, unreal.MaterialExpressionConstant, -460, 900
        )
        c_a1.r = 1.0
        mel.connect_material_expressions(c_a0, "", ao_lerp, "A")
        mel.connect_material_expressions(c_a1, "", ao_lerp, "B")
        mel.connect_material_expressions(s_ca, "R", ao_lerp, "Alpha")
        mel.connect_material_property(ao_lerp, "", unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)

    # Subsurface Profile scatter weight + body hide mask
    c_op = mel.create_material_expression(body_mat, unreal.MaterialExpressionConstant, -320, 960)
    c_op.r = 0.72
    mel.connect_material_property(c_op, "", unreal.MaterialProperty.MP_OPACITY)
    s_hm = mel.create_material_expression(
        body_mat, unreal.MaterialExpressionTextureSample, -620, 1020
    )
    s_hm.set_editor_property("texture", unreal.load_asset(f"{TEX_DIR}/T_TwinBodyHideMask"))
    s_hm.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
    mel.connect_material_property(s_hm, "R", unreal.MaterialProperty.MP_OPACITY_MASK)

    mel.recompile_material(body_mat)
    eal.save_asset(body_mat_full)
    unreal.log(f"[TwinStage] Compiled direct M_StudioTwin_Body_Cinema (blend_n={normal_connected})")

    def tune_eye_mic(name: str, parent_path: str) -> Any:
        pm = unreal.load_asset(parent_path)
        mic = create_or_replace_mic(name, pm)
        s_p = {str(n) for n in mel.get_scalar_parameter_names(pm)}
        v_p = {str(n) for n in mel.get_vector_parameter_names(pm)}
        for k, val in (
            ("Iris Primary Color Value", 0.08),
            ("Iris Secondary Color Value", 0.05),
            ("Iris Global Saturation", 0.45),
            ("Pupil Dilation", 0.85),
            ("Iris Color Blend Coverage", 0.45),
            ("Sclera Irritation Veins Opacity", 0.08),
        ):
            if k in s_p:
                mel.set_material_instance_scalar_parameter_value(mic, k, val)
        if "Iris Color Multiply" in v_p:
            mel.set_material_instance_vector_parameter_value(
                mic, "Iris Color Multiply", unreal.LinearColor(0.045, 0.022, 0.012, 1.0)
            )
        mel.update_material_instance(mic)
        eal.save_asset(mic.get_path_name())
        return mic

    eye_l_mic = tune_eye_mic(
        "MI_StudioTwin_Eye_Left", "/MetaHumanCharacter/Materials/MI_Eye_Left_MHC"
    )
    eye_r_mic = tune_eye_mic(
        "MI_StudioTwin_Eye_Right", "/MetaHumanCharacter/Materials/MI_Eye_Right_MHC"
    )

    base_hair_mat = unreal.load_asset("/MetaHumanCharacter/Materials/MI_Hair")
    hair_scl_p = {str(n) for n in mel.get_scalar_parameter_names(base_hair_mat)}
    hair_mic = create_or_replace_mic("MI_StudioTwin_Hair", base_hair_mat)
    for k, v in (
        ("hairMelanin", 0.98),
        ("hairRedness", 0.03),
        ("HairRoughness", 0.34),
        ("Roughness", 0.34),
    ):
        if k in hair_scl_p:
            mel.set_material_instance_scalar_parameter_value(hair_mic, k, v)
    mel.update_material_instance(hair_mic)
    eal.save_asset(hair_mic.get_path_name())

    m_hoodie = make_textured_pbr_mat(
        "M_TwinHoodie",
        f"{TEX_DIR}/T_HoodieFleece_BC",
        f"{TEX_DIR}/T_HoodieFleece_N",
        f"{TEX_DIR}/T_HoodieFleece_R",
        r_range=(0.88, 0.96),
        specular=0.10,
        two_sided=True,
        u_tiling=5.0,
        v_tiling=5.0,
        normal_flatness=0.05,
        cloth_fuzz=(0.56, 0.54, 0.52),
        cloth_amount=0.55,
    )
    m_hoodie_rib = make_textured_pbr_mat(
        "M_TwinHoodieRib",
        f"{TEX_DIR}/T_HoodieRib_BC",
        f"{TEX_DIR}/T_HoodieRib_N",
        f"{TEX_DIR}/T_HoodieRib_R",
        r_range=(0.88, 0.96),
        specular=0.10,
        two_sided=True,
        u_tiling=7.0,
        v_tiling=7.0,
        normal_flatness=0.02,
        cloth_fuzz=(0.52, 0.50, 0.48),
        cloth_amount=0.50,
    )
    m_hoodie_hw = make_pbr_mat(
        "M_TwinHoodieHardware", (0.45, 0.47, 0.50), roughness=0.32, metallic=0.88, specular=0.6
    )
    m_pants = make_textured_pbr_mat(
        "M_TwinPants",
        f"{TEX_DIR}/T_PantsTwill_BC",
        f"{TEX_DIR}/T_PantsTwill_N",
        f"{TEX_DIR}/T_PantsTwill_R",
        r_range=(0.86, 0.95),
        specular=0.08,
        two_sided=True,
        u_tiling=6.0,
        v_tiling=6.0,
        normal_flatness=0.12,
        cloth_fuzz=(0.14, 0.14, 0.15),
        cloth_amount=0.45,
    )
    m_socks = make_textured_pbr_mat(
        "M_TwinSocks",
        f"{TEX_DIR}/T_SocksRib_BC",
        f"{TEX_DIR}/T_SocksRib_N",
        f"{TEX_DIR}/T_SocksRib_R",
        r_range=(0.88, 0.96),
        specular=0.10,
        two_sided=True,
        u_tiling=4.0,
        v_tiling=4.0,
        normal_flatness=0.08,
        cloth_fuzz=(0.90, 0.89, 0.87),
        cloth_amount=0.55,
    )
    m_snk_l = make_textured_pbr_mat(
        "M_TwinSneakerLeft",
        f"{TEX_DIR}/T_SneakerLeft_BC",
        f"{TEX_DIR}/T_SneakerLeft_N",
        f"{TEX_DIR}/T_SneakerLeft_R",
        r_range=None,
        specular=0.42,
        two_sided=True,
        u_tiling=1.0,
        v_tiling=1.0,
        normal_flatness=0.05,
    )
    m_snk_r = make_textured_pbr_mat(
        "M_TwinSneakerRight",
        f"{TEX_DIR}/T_SneakerRight_BC",
        f"{TEX_DIR}/T_SneakerRight_N",
        f"{TEX_DIR}/T_SneakerRight_R",
        r_range=None,
        specular=0.42,
        two_sided=True,
        u_tiling=1.0,
        v_tiling=1.0,
        normal_flatness=0.05,
    )
    m_glasses_frame = make_pbr_mat(
        "M_StudioTwin_GlassesFrame", (0.50, 0.52, 0.55), roughness=0.24, metallic=0.92
    )
    m_glasses_pad = make_pbr_mat(
        "M_StudioTwin_GlassesNosePad",
        (0.88, 0.86, 0.84),
        roughness=0.35,
        specular=0.25,
        translucent_opacity=0.32,
    )
    m_glasses_lens = make_pbr_mat(
        "M_StudioTwin_GlassesLens",
        (0.90, 0.96, 0.98),
        roughness=0.02,
        specular=0.35,
        translucent_opacity=0.04,
    )

    # Wire PostProcess AnimBPs & material slots
    face_pp_cls = unreal.load_class(
        None, "/MetaHumanCharacter/Face/ABP_Face_PostProcess.ABP_Face_PostProcess_C"
    )
    body_pp_cls = unreal.load_class(
        None, "/MetaHumanCharacter/Body/ABP_Body_PostProcess.ABP_Body_PostProcess_C"
    )
    if face_pp_cls:
        face_mesh.set_editor_property("post_process_anim_blueprint", face_pp_cls)
    body_mesh.set_editor_property("post_process_anim_blueprint", None)
    del body_pp_cls

    face_slot_map = {
        "head_shader_shader": head_mic,
        "head_LOD1_shader_shader": head_mic,
        "head_LOD2_shader_shader": head_mic,
        "head_LOD3_shader_shader": head_mic,
        "head_LOD4_shader_shader": head_mic,
        "head_LOD57_shader_shader": head_mic,
        "eyeLeft_shader_shader": eye_l_mic,
        "eyeRight_shader_shader": eye_r_mic,
        "eyeEdge_shader_shader": unreal.load_asset(
            "/MetaHumanCharacter/Lookdev_UHM/Eye/Materials/MI_eye_lacrimal_fluid_unified"
        ),
        "eyeshell_shader_shader": unreal.load_asset(
            "/MetaHumanCharacter/Lookdev_UHM/Eye/Materials/MI_eye_occlusion_unified"
        ),
        "saliva_shader_shader": unreal.load_asset("/MetaHumanCharacter/Materials/M_Hide"),
        "teeth_shader_shader": unreal.load_asset("/MetaHumanCharacter/Materials/MI_Teeth_MHC_UI"),
        "eyelashes_shader_shader": unreal.load_asset(
            "/MetaHumanCharacter/Materials/MI_Eyelashes_LowerLODs"
        ),
        "eyelashes_HiLOD_shader_shader": unreal.load_asset(
            "/MetaHumanCharacter/Materials/MI_Eyelashes_HigherLODs"
        ),
    }
    if preset_override:
        p_tex_root = f"{TWIN_ROOT}/Presets/Textures_{preset_override}"
        p_bc = unreal.load_asset(f"{p_tex_root}/T_{preset_override}_Basecolor")
        p_nm = unreal.load_asset(f"{p_tex_root}/T_{preset_override}_Normal")
        p_head_mic = create_or_replace_mic(f"MI_Preset_{preset_override}_Head", base_head_mat)
        for pname, tex_obj in (
            ("Basecolor", p_bc),
            ("Normal", p_nm),
            ("Micro Skin Details Normal", micro_nm),
            ("Bent Normal", bent_nm),
        ):
            if tex_obj and pname in head_tex_p:
                mel.set_material_instance_texture_parameter_value(p_head_mic, pname, tex_obj)
        for sname, sval in (
            ("Use Cavity", 0.0),
            ("Use Animated Maps", 0.0),
            ("Roughness UI Multiply", 1.0),
            ("Use Texture Override", 0.0),
            ("Micro Skin Normal Strength", 0.65),
            ("Micro Skin Tiling", 2.8),
            ("Material AO Power", 0.85),
            ("Show Top Underwear", 0.0),
        ):
            if sname in head_scl_p:
                mel.set_material_instance_scalar_parameter_value(p_head_mic, sname, sval)
        if hasattr(mel, "set_material_instance_static_switch_parameter_value"):
            for sw_name in (
                "Use Normal Map",
                "Use Micro Skin Details",
                "Use Bent Normal",
                "Use Material AO",
                "Use Scatter Compensation",
            ):
                with contextlib.suppress(Exception):
                    mel.set_material_instance_static_switch_parameter_value(
                        p_head_mic, sw_name, True
                    )
        disable_underwear_params(p_head_mic, base_head_mat, f"MI_Preset_{preset_override}_Head")
        mel.update_material_instance(p_head_mic)
        eal.save_asset(p_head_mic.get_path_name())
        p_slot_map = dict(face_slot_map)
        for hk in (
            "head_shader_shader",
            "head_LOD1_shader_shader",
            "head_LOD2_shader_shader",
            "head_LOD3_shader_shader",
            "head_LOD4_shader_shader",
            "head_LOD57_shader_shader",
        ):
            p_slot_map[hk] = p_head_mic
        f_mats = list(face_mesh.get_editor_property("materials"))
        for sm in f_mats:
            sn = str(sm.get_editor_property("material_slot_name"))
            if sn in p_slot_map and p_slot_map[sn] is not None:
                sm.set_editor_property("material_interface", p_slot_map[sn])
        face_mesh.set_editor_property("materials", f_mats)
        eal.save_asset(face_mesh.get_path_name())
        unreal.log(
            f"[TwinStage] Wired persistent preset head {preset_override} "
            f"(bc={p_bc}, nm={p_nm}) onto {face_mesh.get_path_name()}"
        )
    else:
        f_mats = list(face_mesh.get_editor_property("materials"))
        for sm in f_mats:
            sn = str(sm.get_editor_property("material_slot_name"))
            if sn in face_slot_map and face_slot_map[sn] is not None:
                sm.set_editor_property("material_interface", face_slot_map[sn])
        face_mesh.set_editor_property("materials", f_mats)
        eal.save_asset(face_mesh.get_path_name())

    b_mats = list(body_mesh.get_editor_property("materials"))
    for sm in b_mats:
        if str(sm.get_editor_property("material_slot_name")) == "body_shader_shader":
            sm.set_editor_property("material_interface", body_mat)
    body_mesh.set_editor_property("materials", b_mats)
    eal.save_asset(body_mesh.get_path_name())

    outfit_slot_map = {
        "M_TwinHoodie": m_hoodie,
        "M_TwinHoodieRib": m_hoodie_rib,
        "M_TwinHoodieHardware": m_hoodie_hw,
        "M_TwinPants": m_pants,
        "M_TwinSocks": m_socks,
        "M_TwinSneakerLeft": m_snk_l,
        "M_TwinSneakerRight": m_snk_r,
    }
    o_mats = list(outfit_mesh.get_editor_property("materials"))
    for sm in o_mats:
        sn = str(sm.get_editor_property("material_slot_name"))
        if sn in outfit_slot_map:
            sm.set_editor_property("material_interface", outfit_slot_map[sn])
            unreal.log(f"[TwinStage] Outfit slot {sn} -> {outfit_slot_map[sn].get_name()}")
        else:
            unreal.log_warning(f"[TwinStage] Outfit unmapped slot: {sn}")
    outfit_mesh.set_editor_property("materials", o_mats)
    eal.save_asset(outfit_mesh.get_path_name())

    # ------------------------------------------------------------------
    # 3. Bake `AS_StudioTwinBody` (801 frames @ 30 fps)
    # ------------------------------------------------------------------
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    ref_bones = json.loads(SKEL_PATH.read_text(encoding="utf-8"))["bones"]
    fps = int(motion["fps"])
    n_frames = int(motion["frameCount"])
    rot_tracks = motion["body"]["rot_tracks"]
    pelvis_loc = motion["body"]["pelvis_loc"]

    anim_full = f"{ANIM_DIR}/AS_StudioTwinBody"
    if eal.does_asset_exist(anim_full):
        eal.delete_asset(anim_full)
    factory = unreal.AnimSequenceFactory()
    factory.target_skeleton = body_skeleton
    as_twin = at.create_asset("AS_StudioTwinBody", ANIM_DIR, unreal.AnimSequence, factory)
    ctrl = as_twin.controller
    ctrl.open_bracket(unreal.Text("Bake AS_StudioTwinBody"), False)
    if hasattr(ctrl, "initialize_model"):
        ctrl.initialize_model()
    ctrl.set_frame_rate(unreal.FrameRate(fps, 1), False)
    ctrl.set_number_of_frames(unreal.FrameNumber(n_frames), False)
    ones = [unreal.Vector(1.0, 1.0, 1.0)] * n_frames
    for bname, q_list in rot_tracks.items():
        if bname not in ref_bones:
            continue
        ref = ref_bones[bname]
        rt_v = unreal.Vector(*ref["local_translation"])
        rs_v = unreal.Vector(*ref["local_scale"])
        pos_keys = (
            [unreal.Vector(*p) for p in pelvis_loc] if bname == "pelvis" else [rt_v] * n_frames
        )
        rot_keys = [unreal.Quat(q[0], q[1], q[2], q[3]) for q in q_list]
        sca_keys = (
            [rs_v] * n_frames if any(abs(c - 1.0) > 1e-4 for c in ref["local_scale"]) else ones
        )
        if hasattr(ctrl, "add_bone_curve"):
            ctrl.add_bone_curve(unreal.Name(bname), False)
        ctrl.set_bone_track_keys(unreal.Name(bname), pos_keys, rot_keys, sca_keys, False)
    if hasattr(ctrl, "notify_populated"):
        ctrl.notify_populated()
    ctrl.close_bracket(False)
    as_twin.set_editor_property("retarget_source_asset", body_mesh)
    if hasattr(as_twin, "update_retarget_source_asset_data"):
        as_twin.update_retarget_source_asset_data()
    eal.save_asset(anim_full)
    unreal.log(
        f"[TwinStage] Baked AS_StudioTwinBody: {len(rot_tracks)} tracks, {n_frames} frames, "
        f"retarget_source_asset={body_mesh.get_name()}"
    )

    # ------------------------------------------------------------------
    # 4. Build `/Game/Maps/PianoRecitalTwinMap` reusing study room & piano
    # ------------------------------------------------------------------
    if eal.does_asset_exist(MAP_PATH):
        les.load_level(MAP_PATH)
    else:
        les.new_level(MAP_PATH)
    for actor in list(eas.get_all_level_actors()):
        if actor.get_class().get_name() not in ("WorldSettings", "Brush"):
            eas.destroy_actor(actor)

    cube_mesh = eal.load_asset("/Engine/BasicShapes/Cube")
    plane_mesh = eal.load_asset("/Engine/BasicShapes/Plane")
    cyl_mesh = eal.load_asset("/Engine/BasicShapes/Cylinder")
    cone_mesh = eal.load_asset("/Engine/BasicShapes/Cone")

    m_salon_center = eal.load_asset(f"{STUDY_MAT_DIR}/M_SalonCenter")
    m_salon_side = eal.load_asset(f"{STUDY_MAT_DIR}/M_SalonSide")
    m_floor_rug = eal.load_asset(f"{STUDY_MAT_DIR}/M_FloorRug")
    m_floor_outer = eal.load_asset(f"{STUDY_MAT_DIR}/M_FloorOuter")
    m_ceiling = eal.load_asset(f"{STUDY_MAT_DIR}/M_SalonCeiling")
    m_lamp_brass = eal.load_asset(f"{STUDY_MAT_DIR}/M_LampBrass")
    m_lamp_shade = eal.load_asset(f"{STUDY_MAT_DIR}/M_LampShade")

    subfloor = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0.0, 0.0, -77.1))
    subfloor.set_actor_label("SalonSubfloor")
    subfloor.static_mesh_component.set_static_mesh(cube_mesh)
    subfloor.set_actor_scale3d(unreal.Vector(16.0, 16.0, 0.1))
    subfloor.static_mesh_component.set_material(0, m_floor_outer)

    rug = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0.0, 12.0, -71.62))
    rug.set_actor_label("SalonFloorRug")
    rug.static_mesh_component.set_static_mesh(plane_mesh)
    rug.set_actor_scale3d(unreal.Vector(5.4, 5.4, 1.0))
    rug.static_mesh_component.set_material(0, m_floor_rug)

    for wlabel, wloc, wrot, wscale, wmat in (
        (
            "SalonCenterWall",
            (0.0, 310.0, 66.0),
            unreal.Rotator(pitch=0.0, yaw=0.0, roll=90.0),
            (7.6, 2.75, 1.0),
            m_salon_center,
        ),
        (
            "SalonBackWall",
            (0.0, -290.0, 66.0),
            unreal.Rotator(pitch=0.0, yaw=180.0, roll=90.0),
            (7.6, 2.75, 1.0),
            m_salon_center,
        ),
        (
            "SalonSideL",
            (350.0, 10.0, 66.0),
            unreal.Rotator(pitch=0.0, yaw=-90.0, roll=90.0),
            (6.6, 2.75, 1.0),
            m_salon_side,
        ),
        (
            "SalonSideR",
            (-350.0, 10.0, 66.0),
            unreal.Rotator(pitch=0.0, yaw=90.0, roll=90.0),
            (6.6, 2.75, 1.0),
            m_salon_side,
        ),
        (
            "SalonCeiling",
            (0.0, 10.0, 203.0),
            unreal.Rotator(pitch=0.0, yaw=0.0, roll=0.0),
            (8.0, 8.0, 1.0),
            m_ceiling,
        ),
    ):
        wall = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(*wloc))
        wall.set_actor_label(wlabel)
        wall.static_mesh_component.set_static_mesh(plane_mesh)
        wall.set_actor_rotation(wrot, False)
        wall.set_actor_scale3d(unreal.Vector(*wscale))
        wall.static_mesh_component.set_material(0, wmat)

    for li, (lx, ly) in enumerate(((-145.0, 145.0), (160.0, 155.0))):
        base = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(lx, ly, -69.5))
        base.set_actor_label(f"LampBase_{li}")
        base.static_mesh_component.set_static_mesh(cyl_mesh)
        base.set_actor_scale3d(unreal.Vector(0.38, 0.38, 0.04))
        base.static_mesh_component.set_material(0, m_lamp_brass)
        pole = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(lx, ly, 2.0))
        pole.set_actor_label(f"LampPole_{li}")
        pole.static_mesh_component.set_static_mesh(cyl_mesh)
        pole.set_actor_scale3d(unreal.Vector(0.04, 0.04, 1.44))
        pole.static_mesh_component.set_material(0, m_lamp_brass)
        shade = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(lx, ly, 78.0))
        shade.set_actor_label(f"LampShade_{li}")
        shade.static_mesh_component.set_static_mesh(cone_mesh)
        shade.set_actor_scale3d(unreal.Vector(0.46, 0.46, 0.32))
        shade.static_mesh_component.set_material(0, m_lamp_shade)

    # Dusty-teal wax-crayon grand piano (`Yaw=180`)
    # Override ONLY the component-level `M_CrayonOutline` slot on PianoRecitalTwinMap
    # so Path Tracer rays bypass the inverted-hull black shell without mutating SKM_CrayonPiano
    # or PianoRecitalMap (raccoon stage).
    use_hide_outline = os.environ.get("TWIN_HIDE_PIANO_OUTLINE", "0").strip() == "1"
    if use_hide_outline:
        m_outline_override = unreal.load_asset("/MetaHumanCharacter/Materials/M_Hide")
        unreal.log("[TwinStage] TWIN_HIDE_PIANO_OUTLINE=1 -> using M_Hide for M_CrayonOutline")
    else:
        outline_full = f"{MAT_DIR}/M_TwinCrayonOutline_PT"
        if eal.does_asset_exist(outline_full):
            eal.delete_asset(outline_full)
        m_outline_override = at.create_asset(
            "M_TwinCrayonOutline_PT", MAT_DIR, unreal.Material, unreal.MaterialFactoryNew()
        )
        m_outline_override.set_editor_property(
            "shading_model", unreal.MaterialShadingModel.MSM_UNLIT
        )
        m_outline_override.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
        m_outline_override.set_editor_property("two_sided", False)
        m_outline_override.set_editor_property("used_with_skeletal_mesh", True)
        ol_col = mel.create_material_expression(
            m_outline_override, unreal.MaterialExpressionConstant3Vector, -360, -80
        )
        ol_col.constant = unreal.LinearColor(0.048, 0.042, 0.046, 1.0)
        mel.connect_material_property(ol_col, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        ol_sw = mel.create_material_expression(
            m_outline_override, unreal.MaterialExpressionPathTracingQualitySwitch, -220, 120
        )
        ol_one = mel.create_material_expression(
            m_outline_override, unreal.MaterialExpressionConstant, -420, 80
        )
        ol_one.r = 1.0
        ol_zero = mel.create_material_expression(
            m_outline_override, unreal.MaterialExpressionConstant, -420, 160
        )
        ol_zero.r = 0.0
        mel.connect_material_expressions(ol_one, "", ol_sw, "Normal")
        mel.connect_material_expressions(ol_zero, "", ol_sw, "PathTraced")
        mel.connect_material_property(ol_sw, "", unreal.MaterialProperty.MP_OPACITY_MASK)
        mel.recompile_material(m_outline_override)
        eal.save_asset(outline_full)
        unreal.log(f"[TwinStage] Compiled {outline_full} (RT opacity mask = 0.0)")

    piano_act = eas.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0.0, 0.0, 0.0))
    piano_act.set_actor_label("CrayonPiano")
    piano_act.set_actor_rotation(unreal.Rotator(pitch=0.0, yaw=180.0, roll=0.0), False)
    piano_comp = piano_act.skeletal_mesh_component
    piano_comp.set_skeletal_mesh_asset(piano_mesh)
    piano_comp.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
    piano_comp.override_animation_data(piano_anim, True, False, 0.0, 1.0)
    piano_comp.set_forced_lod(1)
    p_snames = [str(s) for s in piano_comp.get_material_slot_names()]
    ol_overridden = []
    for p_idx, p_sn in enumerate(p_snames):
        if p_sn == "M_CrayonOutline" and m_outline_override is not None:
            piano_comp.set_material(p_idx, m_outline_override)
            ol_overridden.append(p_idx)
    unreal.log(
        f"[TwinStage] CrayonPiano component M_CrayonOutline override slots={ol_overridden} "
        f"-> {m_outline_override.get_path_name() if m_outline_override else None}"
    )

    # Studio Twin Body (driven by AS_StudioTwinBody!)
    body_act = eas.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0.0, 0.0, 0.0))
    body_act.set_actor_label("StudioTwin_Body")
    body_smc = body_act.skeletal_mesh_component
    body_smc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    body_smc.set_skeletal_mesh_asset(body_mesh)
    body_smc.set_forced_lod(1)
    body_smc.set_editor_property("disable_post_process_blueprint", True)
    body_smc.set_editor_property(
        "visibility_based_anim_tick_option",
        unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES,
    )
    body_smc.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
    body_smc.override_animation_data(as_twin, True, False, 0.0, 1.0)

    # Studio Twin Face (NO leader pose component -> keeps ABP_Face_PostProcess / RigLogic live!)
    face_act = eas.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0.0, 0.0, 0.0))
    face_act.set_actor_label("StudioTwin_Face")
    face_smc = face_act.skeletal_mesh_component
    face_smc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    face_smc.set_skeletal_mesh_asset(face_mesh)
    face_smc.set_forced_lod(1)
    face_smc.set_editor_property("disable_post_process_blueprint", False)
    face_smc.set_editor_property(
        "visibility_based_anim_tick_option",
        unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES,
    )
    face_smc.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
    face_smc.set_editor_property("anim_class", None)
    face_act.attach_to_component(
        body_smc,
        unreal.Name("None"),
        unreal.AttachmentRule.SNAP_TO_TARGET,
        unreal.AttachmentRule.SNAP_TO_TARGET,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )
    face_act.set_actor_relative_location(unreal.Vector(0, 0, 0), False, False)
    face_act.set_actor_relative_rotation(unreal.Rotator(roll=0, pitch=0, yaw=0), False, False)

    # Studio Twin Real-Cloth Outfit (follows Body skeleton cleanly)
    outfit_act = eas.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0.0, 0.0, 0.0))
    outfit_act.set_actor_label("StudioTwin_Outfit")
    outfit_smc = outfit_act.skeletal_mesh_component
    outfit_smc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    outfit_smc.set_skeletal_mesh_asset(outfit_mesh)
    outfit_smc.set_forced_lod(1)
    outfit_smc.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
    outfit_smc.override_animation_data(as_twin, True, False, 0.0, 1.0)
    outfit_act.attach_to_component(
        body_smc,
        unreal.Name("None"),
        unreal.AttachmentRule.SNAP_TO_TARGET,
        unreal.AttachmentRule.SNAP_TO_TARGET,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )
    if hasattr(outfit_smc, "set_leader_pose_component"):
        outfit_smc.set_leader_pose_component(body_smc)

    # 3 UE MetaHuman HairStrands Grooms bound to conformed SKM_StudioTwin_Face
    groom_report: dict[str, Any] = {}
    for label, g_path, b_path in (
        (
            "Hair",
            "/MetaHumanCharacter/Optional/Grooms/GroomAssets/Hair/Hair_S_Messy/Hair_S_Messy",
            "/MetaHumanCharacter/Optional/Grooms/Bindings/Hair/Hair_S_Messy_Binding",
        ),
        (
            "Eyebrows",
            "/MetaHumanCharacter/Optional/Grooms/GroomAssets/Eyebrows/Eyebrows_M_Natural/Eyebrows_M_Natural",
            "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/Eyebrows_M_Natural_Binding",
        ),
        (
            "Eyelashes",
            "/MetaHumanCharacter/Optional/Grooms/GroomAssets/Eyelashes/Eyelashes_S_Fine/Eyelashes_S_Fine",
            "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyelashes/Eyelashes_S_Fine_Binding",
        ),
    ):
        g_asset = unreal.load_asset(g_path)
        b_asset = unreal.load_asset(b_path)
        src_skel = b_asset.get_editor_property("source_skeletal_mesh") if b_asset else None
        bpkg = f"{GROOM_DIR}/B_TwinPiano_{label}"
        if eal.does_asset_exist(bpkg):
            eal.delete_asset(bpkg)
        built_b = unreal.GroomLibrary.create_new_groom_binding_asset_with_path(
            bpkg, g_asset, face_mesh, 100, src_skel, 0
        )
        gact = eas.spawn_actor_from_class(unreal.GroomActor, unreal.Vector(0, 0, 0))
        gact.set_actor_label(f"Twin_{label}")
        gc = gact.groom_component
        gc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        gc.set_groom_asset(g_asset)
        gc.set_binding_asset(built_b)
        with contextlib.suppress(Exception):
            gc.set_editor_property("use_cards", False)
        if gc.get_num_materials() > 0:
            gc.set_material(0, hair_mic)
        gact.attach_to_component(
            face_smc,
            unreal.Name("None"),
            unreal.AttachmentRule.SNAP_TO_TARGET,
            unreal.AttachmentRule.SNAP_TO_TARGET,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        groom_report[label] = built_b.get_path_name() if built_b else None
        unreal.log(f"[TwinStage] Attached Groom {label} -> {groom_report[label]}")

    # Import & attach bespoke landmark-fitted round silver spectacles to face_smc socket "head"
    glasses_dst = f"{TWIN_ROOT}/SM_StudioTwin_Glasses_Cinema"
    if eal.does_asset_exist(glasses_dst):
        eal.delete_asset(glasses_dst)
    gtask = unreal.AssetImportTask()
    gtask.filename = str(GLASSES_FBX)
    gtask.destination_path = TWIN_ROOT
    gtask.destination_name = "SM_StudioTwin_Glasses_Cinema"
    gtask.automated = True
    gtask.save = True
    gtask.replace_existing = True
    gopts = unreal.FbxImportUI()
    gopts.import_mesh = True
    gopts.import_as_skeletal = False
    gopts.import_animations = False
    gopts.import_materials = False
    gopts.import_textures = False
    gopts.static_mesh_import_data.set_editor_property("convert_scene", True)
    gopts.static_mesh_import_data.set_editor_property("force_front_x_axis", False)
    gopts.static_mesh_import_data.set_editor_property("combine_meshes", True)
    gtask.options = gopts
    at.import_asset_tasks([gtask])
    g_mesh = eal.load_asset(glasses_dst)
    if g_mesh is None:
        raise RuntimeError(f"Failed importing bespoke glasses FBX: {GLASSES_FBX}")

    ga = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
    ga.set_actor_label("Twin_GlassesCinema")
    smc = ga.static_mesh_component
    smc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    smc.set_static_mesh(g_mesh)
    g_slot_map = {
        "M_GlassesFrame": m_glasses_frame,
        "M_GlassesNosePad": m_glasses_pad,
        "M_GlassesLens": m_glasses_lens,
    }
    snames = [str(s) for s in smc.get_material_slot_names()]
    for i in range(smc.get_num_materials()):
        sn = snames[i] if i < len(snames) else ""
        if sn in g_slot_map:
            smc.set_material(i, g_slot_map[sn])
            unreal.log(f"[TwinStage] Glasses slot {sn} -> {g_slot_map[sn].get_name()}")
    ga.attach_to_component(
        face_smc,
        unreal.Name("head"),
        unreal.AttachmentRule.KEEP_WORLD,
        unreal.AttachmentRule.KEEP_WORLD,
        unreal.AttachmentRule.KEEP_RELATIVE,
        False,
    )
    g_org, g_ext = ga.get_actor_bounds(False)
    glasses_attached = [g_mesh.get_name()]
    unreal.log(
        f"[TwinStage] Attached bespoke glasses org=({g_org.x:.2f},{g_org.y:.2f},{g_org.z:.2f}) "
        f"ext=({g_ext.x:.2f},{g_ext.y:.2f},{g_ext.z:.2f})"
    )

    # ------------------------------------------------------------------
    # 5. Photoreal Cinema Lighting (corneal catchlights + cozy 1:3 ratio)
    # ------------------------------------------------------------------
    fog = eas.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0.0, 0.0, 20.0))
    fog.set_actor_label("StudyFog")
    fcomp = fog.component
    fcomp.set_editor_property("fog_density", 0.0005)
    fcomp.set_editor_property(
        "fog_inscattering_luminance", unreal.LinearColor(1.0, 0.91, 0.78, 1.0)
    )

    sky = eas.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0.0, 0.0, 260.0))
    sky.set_actor_label("StudioSkyLight")
    sky_lc = sky.light_component
    sky_lc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    sky_lc.set_editor_property("real_time_capture", False)
    cubemap = unreal.load_asset(f"{TEX_DIR}/HDRI_StudySoft")
    if cubemap is None or cubemap.get_class().get_name() != "TextureCube":
        unreal.log_warning(
            f"[TwinStage] HDRI_StudySoft unusable ({cubemap}), falling back to portrait cubemap"
        )
        cubemap = unreal.load_asset(
            "/MetaHumanCharacter/LightingEnvironments/Dependencies/T_PortraitSkyLightCubeMap"
        )
    if cubemap and cubemap.get_class().get_name() == "TextureCube":
        sky_lc.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
        sky_lc.set_editor_property("cubemap", cubemap)
        unreal.log(f"[TwinStage] SkyLight bound cubemap={cubemap.get_path_name()}")
    sky_lc.set_editor_property("intensity", 0.42)

    def add_rect(
        label: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        intensity: float,
        rgb: tuple[int, int, int],
        w: float,
        h: float,
        cast_shadows: bool = True,
    ) -> Any:
        act = eas.spawn_actor_from_class(unreal.RectLight, unreal.Vector(*loc))
        act.set_actor_label(label)
        act.set_actor_rotation(
            unreal.MathLibrary.find_look_at_rotation(unreal.Vector(*loc), unreal.Vector(*target)),
            False,
        )
        lc = act.light_component
        lc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        lc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
        lc.set_editor_property("intensity", intensity)
        lc.set_editor_property("light_color", unreal.Color(rgb[0], rgb[1], rgb[2], 255))
        lc.set_editor_property("source_width", w)
        lc.set_editor_property("source_height", h)
        lc.set_editor_property("attenuation_radius", 950.0)
        lc.set_editor_property("cast_shadows", cast_shadows)
        return act

    add_rect(
        "KeyLight", (-110.0, 52.0, 138.0), (0.0, -34.0, 32.0), 3.10, (255, 240, 218), 140.0, 120.0
    )
    add_rect(
        "FillLight", (130.0, 20.0, 92.0), (0.0, -34.0, 32.0), 1.05, (226, 236, 252), 160.0, 130.0
    )
    add_rect(
        "RimLight", (38.0, -148.0, 112.0), (0.0, -48.0, 48.0), 2.80, (255, 230, 192), 90.0, 100.0
    )

    # Compute exact frame-75 head world position so cameras auto-center on normally-fit 176 cm twin
    def fk_head_f75() -> tuple[float, float, float]:
        f_idx = min(75, n_frames - 1)
        pl = pelvis_loc[f_idx]

        def qmul(a: list[float], b: list[float]) -> list[float]:
            ax, ay, az, aw = a
            bx, by, bz, bw = b
            return [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ]

        def qrot(q: list[float], v: list[float]) -> list[float]:
            qx, qy, qz, qw = q
            tx = 2.0 * (qy * v[2] - qz * v[1])
            ty = 2.0 * (qz * v[0] - qx * v[2])
            tz = 2.0 * (qx * v[1] - qy * v[0])
            return [
                v[0] + qw * tx + (qy * tz - qz * ty),
                v[1] + qw * ty + (qz * tx - qx * tz),
                v[2] + qw * tz + (qx * ty - qy * tx),
            ]

        wp: dict[str, list[float]] = {}
        wq: dict[str, list[float]] = {}

        def ev(bn: str) -> None:
            if bn in wp:
                return
            inf = ref_bones[bn]
            par = inf["parent"]
            lt = pl if bn == "pelvis" else inf["local_translation"]
            lr = rot_tracks[bn][f_idx] if bn in rot_tracks else inf["local_rotation_xyzw"]
            if not par or par not in ref_bones:
                wp[bn] = list(lt)
                wq[bn] = list(lr)
            else:
                ev(par)
                rv = qrot(wq[par], lt)
                wp[bn] = [wp[par][i] + rv[i] for i in range(3)]
                wq[bn] = qmul(wq[par], lr)

        ev("head")
        return wp["head"][0], wp["head"][1], wp["head"][2]

    hx, hy, hz = fk_head_f75()
    unreal.log(f"[TwinStage] Dynamic f75 head pos=({hx:.2f}, {hy:.2f}, {hz:.2f})")

    add_rect(
        "FaceEyeLight",
        (hx + 22.0, hy + 92.0, hz + 14.0),
        (hx, hy + 8.0, hz + 5.0),
        0.72,
        (255, 246, 236),
        65.0,
        55.0,
    )
    add_rect(
        "HandsLight",
        (-82.0, -40.0, 26.0),
        (0.0, -4.0, 2.0),
        0.34,
        (255, 242, 226),
        85.0,
        50.0,
    )
    add_rect(
        "FloorSneakerFill",
        (-120.0, -25.0, -40.0),
        (5.0, -20.0, -64.0),
        0.58,
        (255, 250, 244),
        110.0,
        60.0,
        cast_shadows=False,
    )

    ppv = eas.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 30.0))
    ppv.set_actor_label("StudioPostProcess")
    ppv.set_editor_property("unbound", True)
    ppv.settings.set_editor_property("override_auto_exposure_apply_physical_camera_exposure", True)
    ppv.settings.set_editor_property("auto_exposure_apply_physical_camera_exposure", False)
    ppv.settings.set_editor_property("override_auto_exposure_method", True)
    ppv.settings.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
    ppv.settings.set_editor_property("override_auto_exposure_bias", True)
    ppv.settings.set_editor_property("auto_exposure_bias", 0.18)
    ppv.settings.set_editor_property("override_bloom_intensity", True)
    ppv.settings.set_editor_property("bloom_intensity", 0.12)
    ppv.settings.set_editor_property("override_bloom_threshold", True)
    ppv.settings.set_editor_property("bloom_threshold", 1.50)
    ppv.settings.set_editor_property("override_vignette_intensity", True)
    ppv.settings.set_editor_property("vignette_intensity", 0.16)

    # ------------------------------------------------------------------
    # 6. 4 Evaluation Cameras & Preview Sequences
    # ------------------------------------------------------------------
    def add_cam(
        label: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        focal_mm: float,
        fstop: float,
    ) -> Any:
        c = eas.spawn_actor_from_class(unreal.CineCameraActor, unreal.Vector(*loc))
        c.set_actor_label(label)
        c.set_actor_rotation(
            unreal.MathLibrary.find_look_at_rotation(unreal.Vector(*loc), unreal.Vector(*target)),
            False,
        )
        cc = c.get_cine_camera_component()
        cc.set_editor_property("current_focal_length", focal_mm)
        cc.set_editor_property("current_aperture", fstop)
        dist = math.sqrt(sum((loc[i] - target[i]) ** 2 for i in range(3)))
        fs = cc.get_editor_property("focus_settings")
        fs.set_editor_property("focus_method", unreal.CameraFocusMethod.MANUAL)
        fs.set_editor_property("manual_focus_distance", dist)
        cc.set_editor_property("focus_settings", fs)
        return c

    # Elevated treble-side 3/4 fingering-showcase camera & wider hands closeup
    cam_hero = add_cam("Cam_TwinHero", (-134.0, -48.0, 92.0), (4.0, -14.0, 22.0), 18.5, 7.1)
    cam_f34 = add_cam(
        "Cam_TwinFace34",
        (hx - 64.0, hy + 49.0, hz + 6.0),
        (hx, hy + 8.0, hz + 3.0),
        32.0,
        2.8,
    )
    cam_ffront = add_cam(
        "Cam_TwinFaceFront",
        (hx, hy + 51.0, hz + 5.0),
        (hx, hy + 8.0, hz + 3.0),
        20.0,
        2.8,
    )
    cam_hands = add_cam("Cam_TwinHands", (-74.0, -44.0, 58.0), (4.0, -3.0, 2.0), 20.0, 5.6)

    les.save_current_level()
    unreal.log(f"[TwinStage] Saved {MAP_PATH}")

    def make_seq(seq_name: str, cam_act: Any) -> Any:
        spath = f"{SEQ_DIR}/{seq_name}"
        if eal.does_asset_exist(spath):
            eal.delete_asset(spath)
        seq = at.create_asset(
            seq_name, SEQ_DIR, unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
        )
        seq.set_display_rate(unreal.FrameRate(fps, 1))
        seq.set_playback_start(0)
        seq.set_playback_end(n_frames)
        for act, anim in (
            (piano_act, piano_anim),
            (body_act, as_twin),
            (outfit_act, as_twin),
        ):
            b = seq.add_possessable(act)
            trk = b.add_track(unreal.MovieSceneSkeletalAnimationTrack)
            sec = trk.add_section()
            sec.set_range(0, n_frames)
            params = unreal.MovieSceneSkeletalAnimationParams()
            params.animation = anim
            sec.set_editor_property("params", params)
        cb = seq.add_possessable(cam_act)
        cut_trk = seq.add_track(unreal.MovieSceneCameraCutTrack)
        cut_sec = cut_trk.add_section()
        cut_sec.set_range(0, n_frames)
        bid = unreal.MovieSceneObjectBindingID()
        bid.set_editor_property("guid", cb.get_id())
        cut_sec.set_editor_property("camera_binding_id", bid)
        eal.save_asset(spath)
        unreal.log(f"[TwinStage] Saved sequence {spath}")
        return seq

    make_seq("LS_TwinPreviewHero", cam_hero)
    make_seq("LS_TwinPreviewFace34", cam_f34)
    make_seq("LS_TwinPreviewFaceFront", cam_ffront)
    make_seq("LS_TwinPreviewHands", cam_hands)

    report = {
        "map": MAP_PATH,
        "outfitSkeletonMatchesBody": skel_match,
        "grooms": groom_report,
        "glasses": glasses_attached,
        "frames": n_frames,
        "fps": fps,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    unreal.log(f"[TwinStage] COMPLETE -> {REPORT_PATH}")


if __name__ == "__main__":
    try:
        _main_unreal()
    except Exception:
        import unreal  # type: ignore[import-not-found]

        unreal.log_error("[TwinStage] FAILED:\n" + traceback.format_exc())
        raise
