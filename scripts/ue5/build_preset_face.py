#!/usr/bin/env python3
"""Build a non-destructive native 4K UE 5.7 MetaHuman preset face mesh for comparison.

Duplicates `/MetaHumanCharacter/Optional/Presets/<NAME>` into
`/Game/PianoStage/StudioTwin/Presets/MHC_Preset_<NAME>`, applies the exact same 15
`NORMALLY_FIT_BODY_TARGETS` used by Studio Twin so the neck seam aligns cleanly with
`SKM_StudioTwin_Body`, exports the preset's native `T_Face_Editable_Basecolor_0` &
`T_Face_Editable_Normal_4` PNGs + `SKM_Preset_<NAME>_Face` (with native `DNAAsset`),
and never touches `SKM_StudioTwin_Face` or `SKM_StudioTwin_Body`.

Run via UnrealEditor-Cmd:
    TWIN_PRESET_NAME=Kelvin VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json DISPLAY=:10 \\
      /mnt/sandisk/UnrealEngine/UE_5.7/Engine/Binaries/Linux/UnrealEditor-Cmd \\
      /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -ExecutePythonScript=/home/zhen/Documents/piano-cover/scripts/ue5/build_preset_face.py \\
      -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import traceback
import zlib
from pathlib import Path
from typing import Any

NORMALLY_FIT_BODY_TARGETS = {
    "height": 176.0,
    "masculine/feminine": -0.65,
    "muscularity": -0.35,
    "fat": -0.25,
    "chest": 91.5,
    "waist": 77.5,
    "hip": 94.0,
    "bicep": 28.5,
    "forearm": 24.8,
    "wrist": 16.5,
    "hand_circumference": 19.6,
    "neck": 36.2,
    "neck_base": 40.0,
    "thigh": 52.5,
    "calf": 35.5,
}

OUT_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5/studio_twin/presets")


def _write_png_rgb(path: Path, width: int, height: int, rgb_bytes: bytes) -> None:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    stride = width * 3
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1)] = 0
        raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgb_bytes[
            y * stride : (y + 1) * stride
        ]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _blit_and_import_texture(
    unreal: Any,
    world: Any,
    tex: Any,
    out_png: Path,
    tex_dst_dir: str,
    asset_name: str,
    is_normal: bool,
) -> dict[str, Any]:
    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary
    mel = unreal.MaterialEditingLibrary
    sx = int(tex.blueprint_get_size_x()) if hasattr(tex, "blueprint_get_size_x") else 1024
    sy = int(tex.blueprint_get_size_y()) if hasattr(tex, "blueprint_get_size_y") else 1024
    if sx <= 0 or sy <= 0:
        sx, sy = 1024, 1024

    tmp_dir = "/Game/PianoStage/StudioTwin/Presets/_Blit"
    if not eal.does_directory_exist(tmp_dir):
        eal.make_directory(tmp_dir)
    mat_name = f"_M_BlitPreset_{'N' if is_normal else 'SRGB'}"
    mat_path = f"{tmp_dir}/{mat_name}"
    if eal.does_asset_exist(mat_path):
        eal.delete_asset(mat_path)
    mat = at.create_asset(mat_name, tmp_dir, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    samp = mel.create_material_expression(
        mat, unreal.MaterialExpressionTextureSampleParameter2D, -500, 0
    )
    samp.set_editor_property("parameter_name", unreal.Name("SrcTex"))
    if is_normal:
        dtex = unreal.load_asset("/Engine/EngineMaterials/DefaultNormal")
        if dtex:
            samp.set_editor_property("texture", dtex)
        samp.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -250, 0)
        mul.set_editor_property("const_b", 0.5)
        add = mel.create_material_expression(mat, unreal.MaterialExpressionAdd, -100, 0)
        add.set_editor_property("const_b", 0.5)
        mel.connect_material_expressions(samp, "RGB", mul, "A")
        mel.connect_material_expressions(mul, "", add, "A")
        mel.connect_material_property(add, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    else:
        dtex = unreal.load_asset("/Engine/EngineResources/DefaultTexture")
        if dtex:
            samp.set_editor_property("texture", dtex)
        samp.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
        mel.connect_material_property(samp, "RGB", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    mel.recompile_material(mat)
    eal.save_asset(mat_path)

    mid = unreal.MaterialLibrary.create_dynamic_material_instance(world, mat)
    mid.set_texture_parameter_value("SrcTex", tex)
    rt_fmt = (
        unreal.TextureRenderTargetFormat.RTF_RGBA8
        if is_normal
        else unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB
    )
    rt = unreal.RenderingLibrary.create_render_target2d(
        world, sx, sy, rt_fmt, unreal.LinearColor(1, 0, 1, 1), False
    )
    unreal.RenderingLibrary.clear_render_target2d(world, rt, unreal.LinearColor(1, 0, 1, 1))
    unreal.RenderingLibrary.draw_material_to_render_target(world, rt, mid)
    samples = unreal.RenderingLibrary.read_render_target(world, rt, False)
    rgb = bytearray(sx * sy * 3)
    sum_r = 0
    for idx, c in enumerate(samples):
        rgb[idx * 3] = int(c.r)
        rgb[idx * 3 + 1] = int(c.g)
        rgb[idx * 3 + 2] = int(c.b)
        sum_r += int(c.r)
    _write_png_rgb(out_png, sx, sy, bytes(rgb))

    dst_asset = f"{tex_dst_dir}/{asset_name}"
    if eal.does_asset_exist(dst_asset):
        eal.delete_asset(dst_asset)
    itask = unreal.AssetImportTask()
    itask.filename = str(out_png)
    itask.destination_path = tex_dst_dir
    itask.destination_name = asset_name
    itask.automated = True
    itask.save = True
    itask.replace_existing = True
    at.import_asset_tasks([itask])
    imp = eal.load_asset(dst_asset)
    imp.set_editor_property("srgb", not is_normal)
    imp.set_editor_property(
        "compression_settings",
        unreal.TextureCompressionSettings.TC_NORMALMAP
        if is_normal
        else unreal.TextureCompressionSettings.TC_DEFAULT,
    )
    eal.save_asset(imp.get_path_name())
    mean_r = round(sum_r / max(1, len(samples)), 1)
    unreal.log(
        f"[PresetFace] Blit+imported {asset_name} ({sx}x{sy}, meanR={mean_r}) -> {dst_asset}"
    )
    return {"png": str(out_png), "dst": imp.get_path_name(), "size": [sx, sy], "meanR": mean_r}


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    preset_name = os.environ.get("TWIN_PRESET_NAME", "Kelvin").strip()
    src_preset = f"/MetaHumanCharacter/Optional/Presets/{preset_name}"
    preset_root = "/Game/PianoStage/StudioTwin/Presets"
    mhc_dst = f"{preset_root}/MHC_Preset_{preset_name}"
    face_dst = f"{preset_root}/SKM_Preset_{preset_name}_Face"
    tex_dst = f"{preset_root}/Textures_{preset_name}"
    out_meta = OUT_DIR / f"preset_{preset_name.lower()}_report.json"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    mh_sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)

    if not eal.does_asset_exist(src_preset):
        raise FileNotFoundError(f"MetaHuman preset missing: {src_preset}")
    for d in (preset_root, tex_dst):
        if not eal.does_directory_exist(d):
            eal.make_directory(d)
    if eal.does_asset_exist(mhc_dst):
        eal.delete_asset(mhc_dst)
    character = eal.duplicate_asset(src_preset, mhc_dst)
    if character is None:
        raise RuntimeError(f"Failed duplicating {src_preset} -> {mhc_dst}")
    eal.save_asset(mhc_dst)

    if not mh_sub.try_add_object_to_edit(character):
        raise RuntimeError("try_add_object_to_edit returned False")

    preview_actor = None
    report: dict[str, Any] = {"preset": preset_name, "src": src_preset, "faceDst": face_dst}
    try:
        # Match Studio Twin's exact 176 cm normally-fit body so the neck seam aligns cleanly
        cs = list(mh_sub.get_body_constraints(character))
        c_map = {str(c.name).lower().replace(" ", "_"): c for c in cs}
        for k, val in NORMALLY_FIT_BODY_TARGETS.items():
            if k not in c_map:
                continue
            c = c_map[k]
            lo = getattr(c, "min_measurement", val)
            hi = getattr(c, "max_measurement", val)
            c.is_active = True
            c.target_measurement = max(float(lo), min(float(hi), float(val)))
        mh_sub.set_body_constraints(character, list(c_map.values()))
        mh_sub.commit_body_state(character)

        # Keep preset's native scanned face/pores, only disable underwear
        if hasattr(character, "preview_material_type"):
            character.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
        mh_sub.assemble_for_preview(character=character)
        eal.save_asset(mhc_dst)

        preview_actor = mh_sub.spawn_meta_human_actor(character=character)
        if preview_actor is None:
            raise RuntimeError("spawn_meta_human_actor returned None")

        src_face = None
        cand_tex: dict[str, Any] = {}
        for smc in preview_actor.get_components_by_class(unreal.SkeletalMeshComponent):
            if smc.get_name() == "Face":
                src_face = smc.get_skeletal_mesh_asset()
                snames = list(smc.get_material_slot_names())
                for i in range(smc.get_num_materials()):
                    sn = str(snames[i]) if i < len(snames) else ""
                    mat = smc.get_material(i)
                    if mat and ("head_shader_shader" in sn or "Skin_Head" in mat.get_name()):
                        report["nativeHeadMat"] = mat.get_path_name()
                        for pname in ("Basecolor", "Normal"):
                            if pname in cand_tex:
                                continue
                            with contextlib.suppress(Exception):
                                tv = mat.get_texture_parameter_value(pname)
                                if tv is not None:
                                    cand_tex[pname] = tv
                break
        if src_face is None:
            raise RuntimeError("Transient Face skeletal mesh missing")

        # Fallback: MetaHuman character.synthesized_face_textures
        if "Basecolor" not in cand_tex or "Normal" not in cand_tex:
            with contextlib.suppress(Exception):
                sft = character.get_editor_property("synthesized_face_textures")
                for k, v in sft.items():
                    ks = str(k)
                    if "BASECOLOR" in ks and "ANIMATED" not in ks and "Basecolor" not in cand_tex:
                        cand_tex["Basecolor"] = v
                    elif "NORMAL" in ks and "ANIMATED" not in ks and "Normal" not in cand_tex:
                        cand_tex["Normal"] = v

        # Duplicate transient face mesh cleanly
        if eal.does_asset_exist(face_dst):
            eal.delete_asset(face_dst)
        pkg_path, asset_name = face_dst.rsplit("/", 1)
        face_mesh = at.duplicate_asset(asset_name, pkg_path, src_face)
        if face_mesh is None and hasattr(eal, "duplicate_loaded_asset"):
            face_mesh = eal.duplicate_loaded_asset(src_face, face_dst)
        if face_mesh is None:
            raise RuntimeError(f"Failed duplicating transient preset face -> {face_dst}")
        eal.save_asset(face_mesh.get_path_name())
        face_mesh = eal.load_asset(face_dst)

        face_aud = [
            a.get_class().get_name()
            for a in (face_mesh.get_editor_property("asset_user_data") or [])
        ]
        report["faceHasDNA"] = "DNAAsset" in face_aud
        report["faceAUD"] = face_aud

        # Blit transient GPU textures -> PNG -> re-import into Textures_<preset>/
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        exported_tex: dict[str, dict[str, Any]] = {}
        for pname, tval in cand_tex.items():
            safe_n = f"T_{preset_name}_{pname}"
            out_png = OUT_DIR / f"{safe_n}.png"
            exported_tex[pname] = _blit_and_import_texture(
                unreal,
                world,
                tval,
                out_png,
                tex_dst,
                safe_n,
                is_normal=(pname == "Normal"),
            )
        report["headTextures"] = exported_tex
        f_mats = list(face_mesh.get_editor_property("materials"))
        report["slots"] = [str(sm.get_editor_property("material_slot_name")) for sm in f_mats]
        out_meta.write_text(json.dumps(report, indent=2), encoding="utf-8")
        unreal.log(f"[PresetFace] COMPLETE -> {out_meta}")
    except Exception:
        unreal.log_error("[PresetFace] FAILED:\n" + traceback.format_exc())
        raise
    finally:
        if preview_actor is not None:
            with contextlib.suppress(Exception):
                eas.destroy_actor(preview_actor)
        if mh_sub.is_object_added_for_editing(character):
            mh_sub.remove_object_to_edit(character)


if __name__ == "__main__":
    _main_unreal()
