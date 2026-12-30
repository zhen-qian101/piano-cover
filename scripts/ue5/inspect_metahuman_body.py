#!/usr/bin/env python3
"""Inspect MetaHuman SKM_Body skeleton, bone rest transforms, and MI_Skin_Body_MHC parameters.

Run inside Unreal Engine 5.7:
    UnrealEditor-Cmd /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -RenderOffScreen -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput \\
      -ExecutePythonScript=/home/zhen/Documents/piano-cover/scripts/ue5/inspect_metahuman_body.py

Saves:
  - outputs/stage3_ue5/skm_body_skeleton.json
  - outputs/stage3_ue5/skm_body_material_info.json
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

OUT_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5")
SRC_BODY_PATH = "/MetaHumanCharacter/Body/IdentityTemplate/SKM_Body"
DST_BODY_DIR = "/Game/PianoStage/MetaHuman"
DST_BODY_PATH = f"{DST_BODY_DIR}/SKM_PianistHands"
POST_PROCESS_ABP = "/MetaHumanCharacter/Body/ABP_Body_PostProcess.ABP_Body_PostProcess_C"
BODY_MAT_PATH = "/MetaHumanCharacter/Materials/MI_Skin_Body_MHC"
HIDE_MASK_PATH = "/MetaHumanCharacter/Textures/T_BodyHideMask"

TARGET_BONES = (
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "spine_04",
    "spine_05",
    "neck_01",
    "clavicle_l",
    "upperarm_l",
    "lowerarm_l",
    "lowerarm_twist_01_l",
    "lowerarm_twist_02_l",
    "hand_l",
    "thumb_01_l",
    "thumb_02_l",
    "thumb_03_l",
    "index_metacarpal_l",
    "index_01_l",
    "index_02_l",
    "index_03_l",
    "middle_metacarpal_l",
    "middle_01_l",
    "middle_02_l",
    "middle_03_l",
    "ring_metacarpal_l",
    "ring_01_l",
    "ring_02_l",
    "ring_03_l",
    "pinky_metacarpal_l",
    "pinky_01_l",
    "pinky_02_l",
    "pinky_03_l",
    "clavicle_r",
    "upperarm_r",
    "lowerarm_r",
    "lowerarm_twist_01_r",
    "lowerarm_twist_02_r",
    "hand_r",
    "thumb_01_r",
    "thumb_02_r",
    "thumb_03_r",
    "index_metacarpal_r",
    "index_01_r",
    "index_02_r",
    "index_03_r",
    "middle_metacarpal_r",
    "middle_01_r",
    "middle_02_r",
    "middle_03_r",
    "ring_metacarpal_r",
    "ring_01_r",
    "ring_02_r",
    "ring_03_r",
    "pinky_metacarpal_r",
    "pinky_01_r",
    "pinky_02_r",
    "pinky_03_r",
)


def _quat_to_list(q: Any) -> list[float]:
    return [round(float(q.x), 7), round(float(q.y), 7), round(float(q.z), 7), round(float(q.w), 7)]


def _vec_to_list(v: Any) -> list[float]:
    return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]


def _dist(a: list[float], b: list[float]) -> float:
    return round(math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3))), 5)


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not unreal.EditorAssetLibrary.does_directory_exist(DST_BODY_DIR):
        unreal.EditorAssetLibrary.make_directory(DST_BODY_DIR)

    if unreal.EditorAssetLibrary.does_asset_exist(DST_BODY_PATH):
        body_mesh = unreal.EditorAssetLibrary.load_asset(DST_BODY_PATH)
        unreal.log(f"[InspectMH] Loaded existing {DST_BODY_PATH}")
    else:
        body_mesh = unreal.EditorAssetLibrary.duplicate_asset(SRC_BODY_PATH, DST_BODY_PATH)
        unreal.log(f"[InspectMH] Duplicated {SRC_BODY_PATH} -> {DST_BODY_PATH}")

    if body_mesh is None:
        raise RuntimeError(f"Failed loading/duplicating {SRC_BODY_PATH}")

    pp_cls = unreal.load_class(None, POST_PROCESS_ABP)
    if pp_cls is not None:
        try:
            body_mesh.set_editor_property("post_process_anim_blueprint", pp_cls)
            unreal.log(f"[InspectMH] Attached post_process_anim_blueprint: {pp_cls.get_name()}")
        except Exception as exc:
            unreal.log_warning(f"[InspectMH] Failed attaching post_process_anim_blueprint: {exc}")
    unreal.EditorAssetLibrary.save_asset(DST_BODY_PATH)

    # Spawn temporary SkeletalMeshActor in transient world to query exact ref pose transforms
    # reliably via SkeletalMeshComponent & BoneNames / RefPose APIs.
    sk = body_mesh.get_editor_property("skeleton")
    ref_info: dict[str, Any] = {
        "mesh_path": DST_BODY_PATH,
        "skeleton_path": sk.get_path_name() if sk else None,
        "bones": {},
        "hierarchy": {},
        "lengths_cm": {},
        "all_bone_names": [],
        "pose_api_used": None,
        "bounds": {},
    }

    try:
        bb = body_mesh.get_bounds()
        ref_info["bounds"] = {
            "origin": _vec_to_list(bb.origin),
            "box_extent": _vec_to_list(bb.box_extent),
        }
    except Exception as exc:
        unreal.log_warning(f"[InspectMH] bounds error: {exc}")

    # Prefer SkeletonModifier / ControlRigLibrary / SkeletalMeshEditorSubsystem APIs
    bone_map: dict[str, dict[str, Any]] = {}
    used_api = "none"

    try:
        mod = unreal.SkeletonModifier()
        mod.set_skeletal_mesh(body_mesh)
        all_names = [str(n) for n in mod.get_all_bone_names()]
        ref_info["all_bone_names"] = all_names
        for bname in all_names:
            parent = str(mod.get_parent_name(bname))
            ref_info["hierarchy"][bname] = parent
            if bname in TARGET_BONES:
                local_t = mod.get_bone_transform(bname, False)
                comp_t = mod.get_bone_transform(bname, True)
                bone_map[bname] = {
                    "parent": parent,
                    "local_translation": _vec_to_list(local_t.translation),
                    "local_rotation_xyzw": _quat_to_list(local_t.rotation),
                    "local_scale": _vec_to_list(local_t.scale3d),
                    "comp_translation": _vec_to_list(comp_t.translation),
                    "comp_rotation_xyzw": _quat_to_list(comp_t.rotation),
                }
        used_api = "SkeletonModifier"
    except Exception as exc:
        unreal.log_warning(f"[InspectMH] SkeletonModifier failed: {exc}")

    if not bone_map:
        try:
            ref_pose = (
                unreal.AnimPoseExtensions.get_ref_pose(body_mesh)
                if hasattr(unreal.AnimPoseExtensions, "get_ref_pose")
                else None
            )
            if ref_pose is None and sk is not None:
                ref_pose = unreal.AnimPoseExtensions.get_reference_pose(sk)
            if ref_pose is not None:
                all_names = [str(n) for n in unreal.AnimPoseExtensions.get_bone_names(ref_pose)]
                ref_info["all_bone_names"] = all_names
                for bname in TARGET_BONES:
                    if bname not in all_names:
                        continue
                    local_t = unreal.AnimPoseExtensions.get_bone_pose(
                        ref_pose, bname, unreal.AnimPoseSpaces.LOCAL
                    )
                    comp_t = unreal.AnimPoseExtensions.get_bone_pose(
                        ref_pose, bname, unreal.AnimPoseSpaces.WORLD
                    )
                    bone_map[bname] = {
                        "parent": "",
                        "local_translation": _vec_to_list(local_t.translation),
                        "local_rotation_xyzw": _quat_to_list(local_t.rotation),
                        "local_scale": _vec_to_list(local_t.scale3d),
                        "comp_translation": _vec_to_list(comp_t.translation),
                        "comp_rotation_xyzw": _quat_to_list(comp_t.rotation),
                    }
                used_api = "AnimPoseExtensions"
        except Exception as exc:
            unreal.log_warning(f"[InspectMH] AnimPoseExtensions failed: {exc}")

    ref_info["pose_api_used"] = used_api
    ref_info["bones"] = bone_map

    # Also compute exact segment lengths (cm) for quick sanity checking
    def _seg_len(a: str, b: str) -> None:
        if a in bone_map and b in bone_map:
            ref_info["lengths_cm"][f"{a}__{b}"] = _dist(
                bone_map[a]["comp_translation"], bone_map[b]["comp_translation"]
            )

    for s in ("l", "r"):
        _seg_len(f"clavicle_{s}", f"upperarm_{s}")
        _seg_len(f"upperarm_{s}", f"lowerarm_{s}")
        _seg_len(f"lowerarm_{s}", f"hand_{s}")
        _seg_len(f"hand_{s}", f"middle_01_{s}")
        _seg_len(f"hand_{s}", f"thumb_01_{s}")
        for prefix in ("thumb", "index", "middle", "ring", "pinky"):
            if prefix != "thumb":
                _seg_len(f"hand_{s}", f"{prefix}_metacarpal_{s}")
                _seg_len(f"{prefix}_metacarpal_{s}", f"{prefix}_01_{s}")
            _seg_len(f"{prefix}_01_{s}", f"{prefix}_02_{s}")
            _seg_len(f"{prefix}_02_{s}", f"{prefix}_03_{s}")

    # Check material slots on SKM_PianistHands
    mats_info = []
    for idx, sm in enumerate(body_mesh.get_editor_property("materials")):
        mi = sm.get_editor_property("material_interface")
        mats_info.append(
            {
                "slot_index": idx,
                "slot_name": str(sm.get_editor_property("material_slot_name")),
                "material_path": mi.get_path_name() if mi else None,
            }
        )
    ref_info["material_slots"] = mats_info

    # Inspect MI_Skin_Body_MHC parameters and T_BodyHideMask metadata
    mel = unreal.MaterialEditingLibrary
    body_mat = unreal.load_asset(BODY_MAT_PATH)
    mat_report: dict[str, Any] = {
        "material_path": BODY_MAT_PATH,
        "exists": body_mat is not None,
        "texture_params": [],
        "scalar_params": [],
        "static_switch_params": [],
        "vector_params": [],
        "texture_defaults": {},
        "scalar_defaults": {},
        "static_switch_defaults": {},
        "hide_mask_asset": {},
    }
    if body_mat is not None:
        tex_names = [str(n) for n in mel.get_texture_parameter_names(body_mat)]
        scl_names = [str(n) for n in mel.get_scalar_parameter_names(body_mat)]
        vec_names = [str(n) for n in mel.get_vector_parameter_names(body_mat)]
        sw_names = []
        if hasattr(mel, "get_static_switch_parameter_names"):
            sw_names = [str(n) for n in mel.get_static_switch_parameter_names(body_mat)]
        mat_report["texture_params"] = tex_names
        mat_report["scalar_params"] = scl_names
        mat_report["vector_params"] = vec_names
        mat_report["static_switch_params"] = sw_names
        for n in tex_names:
            try:
                tv = mel.get_material_instance_texture_parameter_value(body_mat, n)
                mat_report["texture_defaults"][n] = tv.get_path_name() if tv else None
            except Exception:
                pass
        for n in scl_names:
            if any(
                k in n.lower()
                for k in ("hide", "mask", "nail", "rough", "scatter", "fuzz", "opacity")
            ):
                with contextlib.suppress(Exception):
                    mat_report["scalar_defaults"][n] = round(
                        float(mel.get_material_instance_scalar_parameter_value(body_mat, n)), 5
                    )
        for n in sw_names:
            with contextlib.suppress(Exception):
                mat_report["static_switch_defaults"][n] = bool(
                    mel.get_material_instance_static_switch_parameter_value(body_mat, n)
                )

    # Export T_BodyHideMask sample stats if available
    hide_tex = unreal.load_asset(HIDE_MASK_PATH)
    if hide_tex is not None:
        info: dict[str, Any] = {"path": HIDE_MASK_PATH}
        for attr in ("srgb", "compression_settings"):
            with contextlib.suppress(Exception):
                info[attr] = str(hide_tex.get_editor_property(attr))
        for fn in ("blueprint_get_size_x", "blueprint_get_size_y"):
            if hasattr(hide_tex, fn):
                with contextlib.suppress(Exception):
                    info[fn] = int(getattr(hide_tex, fn)())
        mat_report["hide_mask_asset"] = info

    # Also inspect existing MetaHuman body texture assets available in plugin Optional dir
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    opt_body_tex = []
    for a in reg.get_assets_by_path("/MetaHumanCharacter/Optional/BodyTextures", recursive=True):
        p = str(a.package_name)
        if not p.endswith("_VT"):
            opt_body_tex.append(p)
    mat_report["optional_body_textures_non_vt"] = sorted(opt_body_tex)[:40]

    skel_path = OUT_DIR / "skm_body_skeleton.json"
    mat_path = OUT_DIR / "skm_body_material_info.json"
    skel_path.write_text(json.dumps(ref_info, indent=2), encoding="utf-8")
    mat_path.write_text(json.dumps(mat_report, indent=2), encoding="utf-8")
    unreal.log(
        f"[InspectMH] Wrote {skel_path} (api={used_api}, bones={len(bone_map)}/{len(TARGET_BONES)}, "
        f"all={len(ref_info['all_bone_names'])}) and {mat_path}"
    )


if __name__ == "__main__":
    _main_unreal()
