#!/usr/bin/env python3
"""Import CrayonPiano.fbx, RaccoonBody.fbx, Groom .abc files, and textures into PianoStage.

Dumps exact UE-imported RefSkeleton bone transforms and Groom bounding boxes:
  - outputs/stage3_ue5/piano_skeleton.json
  - outputs/stage3_ue5/raccoon_skeleton.json
  - outputs/stage3_ue5/groom_bounds.json

Run:
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json DISPLAY=:10 \\
      /mnt/sandisk/UnrealEngine/UE_5.7/Engine/Binaries/Linux/UnrealEditor-Cmd \\
      /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -RenderOffScreen -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput \\
      -ExecutePythonScript=/home/zhen/Documents/piano-cover/scripts/ue5/import_piano_assets.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

OUT_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5")
ASSETS_DIR = OUT_DIR / "assets"
TEX_DIR = ASSETS_DIR / "textures"


def _vec(v: Any) -> list[float]:
    return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]


def _quat(q: Any) -> list[float]:
    return [round(float(q.x), 7), round(float(q.y), 7), round(float(q.z), 7), round(float(q.w), 7)]


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary

    for d in (
        "/Game/PianoStage/Piano",
        "/Game/PianoStage/Raccoon",
        "/Game/PianoStage/Raccoon/Grooms",
        "/Game/PianoStage/Textures",
    ):
        if not eal.does_directory_exist(d):
            eal.make_directory(d)

    def import_skeletal_fbx(src_file: Path, dest_dir: str, asset_name: str) -> Any:
        dst_path = f"{dest_dir}/{asset_name}"
        task = unreal.AssetImportTask()
        task.filename = str(src_file)
        task.destination_path = dest_dir
        task.destination_name = asset_name
        task.automated = True
        task.save = True
        task.replace_existing = True
        opts = unreal.FbxImportUI()
        opts.import_mesh = True
        opts.import_as_skeletal = True
        opts.import_animations = False
        opts.import_materials = False
        opts.import_textures = False
        opts.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
        opts.skeletal_mesh_import_data.set_editor_property("use_t0_as_ref_pose", False)
        opts.skeletal_mesh_import_data.set_editor_property("convert_scene", True)
        opts.skeletal_mesh_import_data.set_editor_property("force_front_x_axis", False)
        opts.skeletal_mesh_import_data.set_editor_property("import_morph_targets", False)
        task.options = opts
        at.import_asset_tasks([task])
        asset = eal.load_asset(dst_path)
        if asset is None and task.imported_object_paths:
            for p in task.imported_object_paths:
                cand = eal.load_asset(p)
                if isinstance(cand, unreal.SkeletalMesh):
                    asset = cand
                    break
        if asset is None:
            raise RuntimeError(
                f"Failed importing SkeletalMesh {src_file} -> {dst_path} ({task.imported_object_paths})"
            )
        unreal.log(f"[ImportAssets] SkeletalMesh imported: {asset.get_path_name()}")
        return asset

    def import_tex(src_file: Path, dest_dir: str, asset_name: str, is_srgb: bool, comp: Any) -> Any:
        dst_path = f"{dest_dir}/{asset_name}"
        if eal.does_asset_exist(dst_path):
            eal.delete_asset(dst_path)
        task = unreal.AssetImportTask()
        task.filename = str(src_file)
        task.destination_path = dest_dir
        task.destination_name = asset_name
        task.automated = True
        task.save = True
        task.replace_existing = True
        at.import_asset_tasks([task])
        tex = eal.load_asset(dst_path)
        if tex is None and task.imported_object_paths:
            tex = eal.load_asset(task.imported_object_paths[0])
        if tex is None:
            raise RuntimeError(f"Failed importing texture {src_file}")
        tex.set_editor_property("srgb", is_srgb)
        tex.set_editor_property("compression_settings", comp)
        if hasattr(tex, "modify"):
            tex.modify()
        eal.save_asset(tex.get_path_name())
        return tex

    def dump_skeleton(mesh: Any, out_path: Path, label: str) -> dict[str, Any]:
        mod = unreal.SkeletonModifier()
        mod.set_skeletal_mesh(mesh)
        all_names = [str(n) for n in mod.get_all_bone_names()]
        bones: dict[str, Any] = {}
        for bn in all_names:
            par = str(mod.get_parent_name(bn))
            lt = mod.get_bone_transform(bn, False)
            ct = mod.get_bone_transform(bn, True)
            bones[bn] = {
                "parent": par,
                "local_translation": _vec(lt.translation),
                "local_rotation_xyzw": _quat(lt.rotation),
                "local_scale": _vec(lt.scale3d),
                "comp_translation": _vec(ct.translation),
                "comp_rotation_xyzw": _quat(ct.rotation),
            }
        slots = []
        for idx, sm in enumerate(mesh.get_editor_property("materials")):
            slots.append(
                {
                    "slot_index": idx,
                    "slot_name": str(sm.get_editor_property("material_slot_name")),
                }
            )
        bb = mesh.get_bounds()
        sk = mesh.get_editor_property("skeleton")
        data = {
            "label": label,
            "mesh_path": mesh.get_path_name(),
            "skeleton_path": sk.get_path_name() if sk else None,
            "bone_count": len(all_names),
            "all_bone_names": all_names,
            "bones": bones,
            "material_slots": slots,
            "bounds": {
                "origin": _vec(bb.origin),
                "box_extent": _vec(bb.box_extent),
            },
        }
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        unreal.log(f"[ImportAssets] Dumped {label} skeleton ({len(all_names)} bones) -> {out_path}")
        return data

    scope_env = os.environ.get("UE_IMPORT_SCOPE", "all").strip().lower()
    scopes = (
        {"fbx", "textures", "grooms"}
        if scope_env == "all"
        else {s.strip() for s in scope_env.split(",") if s.strip()}
    )
    unreal.log(f"[ImportAssets] UE_IMPORT_SCOPE={scope_env!r} -> {sorted(scopes)}")

    # 1. SkeletalMeshes
    p_sk: dict[str, Any] | None = None
    r_sk: dict[str, Any] | None = None
    if "fbx" in scopes:
        piano_mesh = import_skeletal_fbx(
            ASSETS_DIR / "CrayonPiano.fbx", "/Game/PianoStage/Piano", "SKM_CrayonPiano"
        )
        raccoon_mesh = import_skeletal_fbx(
            ASSETS_DIR / "RaccoonBody.fbx", "/Game/PianoStage/Raccoon", "SKM_Raccoon"
        )
        p_sk = dump_skeleton(piano_mesh, OUT_DIR / "piano_skeleton.json", "SKM_CrayonPiano")
        r_sk = dump_skeleton(raccoon_mesh, OUT_DIR / "raccoon_skeleton.json", "SKM_Raccoon")
    else:
        unreal.log("[ImportAssets] Skipping FBX import (not in UE_IMPORT_SCOPE)")

    # 2. Textures
    if "textures" in scopes:
        hide_tex = import_tex(
            ASSETS_DIR / "T_HandsOnlyHideMask.png",
            "/Game/PianoStage/Textures",
            "T_HandsOnlyHideMask",
            is_srgb=False,
            comp=unreal.TextureCompressionSettings.TC_MASKS,
        )
        unreal.log(f"[ImportAssets] Hide mask imported: {hide_tex.get_path_name()}")
        for png in sorted(TEX_DIR.glob("*.png")):
            is_normal = png.stem.endswith("_N")
            t = import_tex(
                png,
                "/Game/PianoStage/Textures",
                png.stem,
                is_srgb=not is_normal,
                comp=(
                    unreal.TextureCompressionSettings.TC_NORMALMAP
                    if is_normal
                    else unreal.TextureCompressionSettings.TC_DEFAULT
                ),
            )
            unreal.log(
                f"[ImportAssets] Texture imported ({'normal' if is_normal else 'color'}): {t.get_path_name()}"
            )
    else:
        unreal.log("[ImportAssets] Skipping texture import (not in UE_IMPORT_SCOPE)")

    # 3. Groom Alembic HairStrands
    if "grooms" in scopes:
        groom_bounds: dict[str, Any] = {}
        for abc in sorted(ASSETS_DIR.glob("RaccoonFur_*.abc")):
            gname = f"GR_{abc.stem}"
            dst_path = f"/Game/PianoStage/Raccoon/Grooms/{gname}"
            if eal.does_asset_exist(dst_path):
                eal.delete_asset(dst_path)
            task = unreal.AssetImportTask()
            task.filename = str(abc)
            task.destination_path = "/Game/PianoStage/Raccoon/Grooms"
            task.destination_name = gname
            task.automated = True
            task.save = True
            task.replace_existing = True
            # Configure GroomImportOptions with explicit zero-rotation conversion matching Blender Z-up -> UE Z-up
            if hasattr(unreal, "GroomImportOptions"):
                gopts = unreal.GroomImportOptions()
                if hasattr(gopts, "conversion_settings"):
                    cs = gopts.conversion_settings
                    # Blender meters*100 exported directly as Z-up; keep scale (1,1,1) and test Y mirror in bounds report!
                    cs.set_editor_property("rotation", unreal.Vector(0.0, 0.0, 0.0))
                    cs.set_editor_property("scale", unreal.Vector(1.0, 1.0, 1.0))
                task.options = gopts
            at.import_asset_tasks([task])
            gasset = eal.load_asset(dst_path)
            if gasset is None and task.imported_object_paths:
                gasset = eal.load_asset(task.imported_object_paths[0])
            if gasset is None:
                unreal.log_warning(
                    f"[ImportAssets] Groom failed to import: {abc.name} (paths={task.imported_object_paths})"
                )
                continue
            info: dict[str, Any] = {
                "path": gasset.get_path_name(),
                "class": gasset.get_class().get_name(),
            }
            for _prop in ("bounds",):
                if hasattr(gasset, "get_bounds"):
                    try:
                        gb = gasset.get_bounds()
                        info["origin"] = _vec(gb.origin)
                        info["box_extent"] = _vec(gb.box_extent)
                    except Exception:
                        pass
            try:
                groups = gasset.get_editor_property("hair_groups_info")
                info["groups"] = [
                    {
                        "num_curves": int(g.get_editor_property("num_curves")),
                        "num_guides": int(g.get_editor_property("num_guides")),
                        "max_curve_length": round(
                            float(g.get_editor_property("max_curve_length")), 3
                        ),
                    }
                    for g in groups
                ]
            except Exception as exc:
                info["groups_err"] = str(exc)
            groom_bounds[gname] = info
            eal.save_asset(gasset.get_path_name())
            unreal.log(f"[ImportAssets] Groom imported: {gname} -> {info}")

        (OUT_DIR / "groom_bounds.json").write_text(
            json.dumps(groom_bounds, indent=2), encoding="utf-8"
        )
    else:
        unreal.log("[ImportAssets] Skipping Groom import (not in UE_IMPORT_SCOPE)")

    # Key chirality sanity print (when FBXs were re-imported)
    if p_sk is not None and r_sk is not None:
        for label, d, keys in (
            ("PIANO", p_sk, ("piano_root", "key_021", "key_060", "key_108", "pedal_sustain")),
            (
                "RACCOON",
                r_sk,
                (
                    "pelvis",
                    "chest",
                    "neck",
                    "head",
                    "ear_l",
                    "ear_r",
                    "clavicle_l",
                    "clavicle_r",
                    "upperarm_l",
                    "upperarm_r",
                    "lowerarm_l",
                    "lowerarm_r",
                    "tail_01",
                ),
            ),
        ):
            for k in keys:
                if k in d["bones"]:
                    unreal.log(
                        f"[ImportAssets] {label} {k}: comp={d['bones'][k]['comp_translation']}"
                    )


if __name__ == "__main__":
    _main_unreal()
