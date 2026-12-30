#!/usr/bin/env python3
"""Assemble /Game/Maps/PianoRecitalMap in UE 5.7 with:
  - Photoreal MetaHuman hands/forearms (`SKM_PianistHands` + `MI_PianistHands` + `T_HandsOnlyHideMask`)
  - Cute furry 3D Raccoon (`SKM_Raccoon` + 8 HairStrands `UGroomComponent`s = 56,288 strands)
  - 2.5D hand-drawn wax-crayon piano (`SKM_CrayonPiano` + Unlit crayon & inverted-hull outline mats)
  - 3 baked `UAnimSequence`s (801 frames @ 30 fps) from `ue5_motion_solved.json`
  - 3 steady `CineCameraActor`s (`Cam_Hero`, `Cam_HandsCloseup`, `Cam_RaccoonFace`)
  - Sequencer asset `/Game/Sequencer/LS_NickeyPiano` (+ preview sequences for MRQ)

Run:
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json DISPLAY=:10 \\
      /mnt/sandisk/UnrealEngine/UE_5.7/Engine/Binaries/Linux/UnrealEditor-Cmd \\
      /mnt/sandisk/UnrealEngine/PianoStage/PianoStage.uproject \\
      -RenderOffScreen -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput \\
      -ExecutePythonScript=/home/zhen/Documents/piano-cover/scripts/ue5/build_piano_stage.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

STAGE_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5")
MOTION_PATH = STAGE_DIR / "ue5_motion_solved.json"
MANIFEST_PATH = STAGE_DIR / "assets/export_manifest.json"
REPORT_PATH = STAGE_DIR / "stage_build_report.json"

MAT_DIR = "/Game/PianoStage/Materials"
ANIM_DIR = "/Game/PianoStage/Animations"
SEQ_DIR = "/Game/Sequencer"
MAP_PATH = "/Game/Maps/PianoRecitalMap"


def _main_unreal() -> None:
    import unreal  # type: ignore[import-not-found]

    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary
    mel = unreal.MaterialEditingLibrary
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)

    for d in (MAT_DIR, ANIM_DIR, SEQ_DIR, "/Game/Maps"):
        if not eal.does_directory_exist(d):
            eal.make_directory(d)

    def make_unlit_tex_mat(name: str, tex_path: str, two_sided: bool = False) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        mat.set_editor_property("two_sided", two_sided)
        tex = unreal.load_asset(tex_path)
        sample = mel.create_material_expression(
            mat, unreal.MaterialExpressionTextureSample, -320, 0
        )
        sample.texture = tex
        mel.connect_material_property(sample, "RGB", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def make_crayon_lit_mat(
        name: str,
        tex_path: str,
        normal_path: str | None = None,
        roughness: float = 0.86,
        specular: float = 0.14,
        metallic: float = 0.0,
        emissive_lift: float = 0.24,
        two_sided: bool = False,
    ) -> Any:
        """Shadow-receiving 2.5D wax-crayon PBR material with subtle self-emissive lift."""
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        mat.set_editor_property("two_sided", two_sided)
        tex = unreal.load_asset(tex_path)
        s = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -420, -100)
        s.texture = tex
        mel.connect_material_property(s, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
        if emissive_lift > 0.0:
            mul = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -180, -20)
            lift = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -360, 60)
            lift.r = emissive_lift
            mel.connect_material_expressions(s, "RGB", mul, "A")
            mel.connect_material_expressions(lift, "", mul, "B")
            mel.connect_material_property(mul, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 140)
        rgh.r = roughness
        mel.connect_material_property(rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)
        spc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 220)
        spc.r = specular
        mel.connect_material_property(spc, "", unreal.MaterialProperty.MP_SPECULAR)
        if metallic > 0.0:
            met = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 300)
            met.r = metallic
            mel.connect_material_property(met, "", unreal.MaterialProperty.MP_METALLIC)
        if normal_path is not None:
            ntex = unreal.load_asset(normal_path)
            if ntex is not None:
                ns = mel.create_material_expression(
                    mat, unreal.MaterialExpressionTextureSample, -420, 360
                )
                ns.texture = ntex
                ns.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL
                mel.connect_material_property(ns, "RGB", unreal.MaterialProperty.MP_NORMAL)
        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def make_cornea_mat(name: str) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property(
            "translucency_lighting_mode",
            unreal.TranslucencyLightingMode.TLM_SURFACE,
        )
        col = mel.create_material_expression(
            mat, unreal.MaterialExpressionConstant3Vector, -300, -80
        )
        col.constant = unreal.LinearColor(0.95, 0.96, 1.0, 1.0)
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        op = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 40)
        op.r = 0.08
        mel.connect_material_property(op, "", unreal.MaterialProperty.MP_OPACITY)
        rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 120)
        rgh.r = 0.015
        mel.connect_material_property(rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)
        spc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 200)
        spc.r = 1.0
        mel.connect_material_property(spc, "", unreal.MaterialProperty.MP_SPECULAR)
        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def make_unlit_solid_mat(
        name: str, rgb: tuple[float, float, float], two_sided: bool = False
    ) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            return eal.load_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
        mat.set_editor_property("two_sided", two_sided)
        col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -280, 0)
        col.constant = unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0)
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def make_pbr_mat(
        name: str,
        rgb: tuple[float, float, float],
        roughness: float,
        metallic: float = 0.0,
        specular: float = 0.5,
        tex_path: str | None = None,
        normal_path: str | None = None,
        emissive_rgb: tuple[float, float, float] | None = None,
    ) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        if tex_path is not None:
            tex = unreal.load_asset(tex_path)
            s = mel.create_material_expression(
                mat, unreal.MaterialExpressionTextureSample, -340, -80
            )
            s.texture = tex
            mel.connect_material_property(s, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
        else:
            col = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant3Vector, -320, -80
            )
            col.constant = unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0)
            mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 80)
        rgh.r = roughness
        mel.connect_material_property(rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)
        if metallic > 0.0:
            met = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 170)
            met.r = metallic
            mel.connect_material_property(met, "", unreal.MaterialProperty.MP_METALLIC)
        spc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 250)
        spc.r = specular
        mel.connect_material_property(spc, "", unreal.MaterialProperty.MP_SPECULAR)
        if normal_path is not None:
            ntex = unreal.load_asset(normal_path)
            if ntex is not None:
                ns = mel.create_material_expression(
                    mat, unreal.MaterialExpressionTextureSample, -380, 380
                )
                ns.texture = ntex
                ns.sampler_type = unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL
                mel.connect_material_property(ns, "RGB", unreal.MaterialProperty.MP_NORMAL)
        if emissive_rgb is not None:
            em = mel.create_material_expression(
                mat, unreal.MaterialExpressionConstant3Vector, -320, 340
            )
            em.constant = unreal.LinearColor(emissive_rgb[0], emissive_rgb[1], emissive_rgb[2], 1.0)
            mel.connect_material_property(em, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def make_hair_mat(
        name: str,
        rgb: tuple[float, float, float],
        roughness: float = 0.42,
        scatter: float = 0.35,
        specular: float = 0.55,
    ) -> Any:
        full = f"{MAT_DIR}/{name}"
        if eal.does_asset_exist(full):
            eal.delete_asset(full)
        mat = at.create_asset(name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_HAIR)
        mat.set_editor_property("used_with_hair_strands", True)
        col = mel.create_material_expression(
            mat, unreal.MaterialExpressionConstant3Vector, -320, -100
        )
        col.constant = unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0)
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 60)
        rgh.r = roughness
        mel.connect_material_property(rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)
        spc = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 150)
        spc.r = specular
        mel.connect_material_property(spc, "", unreal.MaterialProperty.MP_SPECULAR)
        sct = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -320, 240)
        sct.r = scatter
        mel.connect_material_property(
            sct, "", unreal.MaterialProperty.MP_METALLIC
        )  # Scatter pin maps via MP_METALLIC in MSM_HAIR
        mel.recompile_material(mat)
        eal.save_asset(full)
        return mat

    def assign_slots(mesh: Any, slot_map: dict[str, Any], label: str) -> None:
        mats = list(mesh.get_editor_property("materials"))
        for sm in mats:
            sname = str(sm.get_editor_property("material_slot_name"))
            if sname in slot_map:
                sm.set_editor_property("material_interface", slot_map[sname])
                unreal.log(f"[Stage] {label} slot {sname} -> {slot_map[sname].get_name()}")
            else:
                unreal.log_warning(f"[Stage] {label} unmapped slot: {sname}")
        mesh.set_editor_property("materials", mats)
        eal.save_asset(mesh.get_path_name())

    # ------------------------------------------------------------------
    # 1. Load Core Assets
    # ------------------------------------------------------------------
    mh_mesh = eal.load_asset("/Game/PianoStage/MetaHuman/SKM_PianistHands")
    piano_mesh = eal.load_asset("/Game/PianoStage/Piano/SKM_CrayonPiano")
    raccoon_mesh = eal.load_asset("/Game/PianoStage/Raccoon/SKM_Raccoon")
    if not mh_mesh or not piano_mesh or not raccoon_mesh:
        raise RuntimeError(
            f"Missing SkeletalMesh assets: mh={mh_mesh}, piano={piano_mesh}, raccoon={raccoon_mesh}"
        )

    # ------------------------------------------------------------------
    # 2. Photoreal MetaHuman Hands Material (`MI_PianistHands`)
    # ------------------------------------------------------------------
    base_body_mat = unreal.load_asset("/MetaHumanCharacter/Materials/MI_Skin_Body_MHC")
    mh_mic_path = f"{MAT_DIR}/MI_PianistHands"
    if eal.does_asset_exist(mh_mic_path):
        eal.delete_asset(mh_mic_path)
    mh_mic = at.create_asset(
        "MI_PianistHands",
        MAT_DIR,
        unreal.MaterialInstanceConstant,
        unreal.MaterialInstanceConstantFactoryNew(),
    )
    mel.set_material_instance_parent(mh_mic, base_body_mat)
    for pname, tpath in (
        ("Basecolor", "/MetaHumanCharacter/Optional/BodyTextures/T_Skin_V1_Body_BC"),
        ("Basecolor Original", "/MetaHumanCharacter/Optional/BodyTextures/T_Skin_V1_Body_BC"),
        ("Normal", "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0011_Body_N"),
        (
            "Normal Original",
            "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0011_Body_N",
        ),
        ("Cavity", "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0011_Body_Ca"),
        (
            "Micro Skin Details Normal",
            "/MetaHumanCharacter/Lookdev_UHM/Skin/Textures/T_SkinMicroNormal",
        ),
        (
            "Bent Normal",
            "/MetaHumanCharacter/Lookdev_UHM/Common/Textures/T_MH_BentNormal_AO",
        ),
        ("HideMaskTexture", "/Game/PianoStage/Textures/T_HandsOnlyHideMask"),
    ):
        tex = unreal.load_asset(tpath)
        if tex:
            mel.set_material_instance_texture_parameter_value(mh_mic, pname, tex)
            unreal.log(f"[Stage] MI_PianistHands {pname} -> {tex.get_name()}")
        else:
            unreal.log_warning(f"[Stage] Missing texture {tpath}")
    for vname, vcol in (
        ("Basecolor Global Multiply", (0.76, 0.54, 0.43, 1.0)),
        ("Basecolor Body Hands Main", (0.96, 0.86, 0.80, 1.0)),
        ("Basecolor Body Hands Nails", (1.12, 0.94, 0.89, 1.0)),
        ("Basecolor Concavity Color Multiply", (0.64, 0.46, 0.40, 1.0)),
        ("Basecolor Convexity Color Multiply", (1.06, 1.01, 0.98, 1.0)),
        ("Basecolor Micro Cavity Color Multiply", (0.94, 0.90, 0.88, 1.0)),
    ):
        mel.set_material_instance_vector_parameter_value(mh_mic, vname, unreal.LinearColor(*vcol))
    for sname, sval in (
        ("Normal Global Strength", 1.50),
        ("Normal Body", 1.45),
        ("Normal Body Hands Main", 1.95),
        ("Normal Body Hands Palm", 1.65),
        ("Normal Body Arms Main", 1.50),
        ("Normal Body Hands Nails", 1.35),
        ("Normal Flatten", 0.0),
        ("Micro Skin Normal Strength", 1.15),
        ("Micro Skin Tiling", 2.0),
        ("Material AO Power", 1.25),
        ("Fake AO Strength", 0.36),
        ("Fake AO Saturation", 1.12),
        ("Fuzz Opacity", 0.08),
        ("Fuzz Body Hands Main", 0.26),
        ("Fuzz Body Hands Palm", 0.0),
        ("Fuzz Body Hands Nails", 0.0),
        ("Roughness Body Hands Main", 0.48),
        ("Roughness Body Arms Main", 0.54),
        ("Roughness Body Hands Palm", 0.46),
        ("Roughness Body Hands Nails", 0.12),
        ("Roughness Concavity Multiply", 1.24),
        ("Roughness Convexity Multiply", 0.78),
        ("Specular Body Hands Main", 0.52),
        ("Specular Body Hands Nails", 0.98),
        ("Scatter Distance Global Multiply", 1.05),
        ("Scatter Distance Body Hands Main", 1.18),
        ("Roughness UI Multiply", 1.0),
        ("HideMaskMaxCullValue", 0.1),
        ("HideMaskMinKeepValue", 0.9),
    ):
        mel.set_material_instance_scalar_parameter_value(mh_mic, sname, sval)
    if hasattr(mel, "set_material_instance_static_switch_parameter_value"):
        for sw_name in (
            "Use Normal Map",
            "Basecolor Region Adjustments",
            "Normal Region Adjustments",
            "Use Cavity",
            "Basecolor Cavity Adjustments",
            "Roughness Cavity Adjustments",
            "Specular Cavity Adjustments",
            "Use Micro Skin Details",
            "Use Bent Normal",
            "Use Material AO",
            "UseFakeAO",
            "Use Scatter Compensation",
        ):
            try:
                mel.set_material_instance_static_switch_parameter_value(mh_mic, sw_name, True)
                unreal.log(f"[Stage] MI_PianistHands static switch '{sw_name}' -> True")
            except Exception as exc:
                unreal.log_warning(f"[Stage] Could not set {sw_name}: {exc}")
    mel.update_material_instance(mh_mic)
    eal.save_asset(mh_mic_path)
    assign_slots(mh_mesh, {"body_shader_shader": mh_mic}, "MetaHuman")

    # ------------------------------------------------------------------
    # 3. Shadow-Receiving 2.5D Wax-Crayon Piano + Parisian Salon Materials
    # ------------------------------------------------------------------
    piano_mats = {
        "M_CrayonIvory": make_crayon_lit_mat(
            "M_CrayonIvory",
            "/Game/PianoStage/Textures/T_Crayon_Ivory",
            normal_path="/Game/PianoStage/Textures/T_Crayon_Paper_N",
            roughness=0.84,
            specular=0.16,
            emissive_lift=0.18,
        ),
        "M_CrayonEbony": make_crayon_lit_mat(
            "M_CrayonEbony",
            "/Game/PianoStage/Textures/T_Crayon_Ebony",
            normal_path="/Game/PianoStage/Textures/T_Crayon_Paper_N",
            roughness=0.86,
            specular=0.18,
            emissive_lift=0.18,
        ),
        "M_CrayonWood": make_crayon_lit_mat(
            "M_CrayonWood",
            "/Game/PianoStage/Textures/T_Crayon_Wood",
            normal_path="/Game/PianoStage/Textures/T_Crayon_Wood_N",
            roughness=0.82,
            specular=0.18,
            emissive_lift=0.24,
        ),
        "M_CrayonScore": make_crayon_lit_mat(
            "M_CrayonScore",
            "/Game/PianoStage/Textures/T_Crayon_Score",
            normal_path="/Game/PianoStage/Textures/T_Crayon_Paper_N",
            roughness=0.92,
            specular=0.08,
            emissive_lift=0.28,
            two_sided=True,
        ),
        "M_CrayonBrass": make_crayon_lit_mat(
            "M_CrayonBrass",
            "/Game/PianoStage/Textures/T_Crayon_Brass",
            normal_path="/Game/PianoStage/Textures/T_Crayon_Paper_N",
            roughness=0.38,
            specular=0.72,
            metallic=0.68,
            emissive_lift=0.18,
        ),
        "M_CrayonBench": make_crayon_lit_mat(
            "M_CrayonBench",
            "/Game/PianoStage/Textures/T_Crayon_Bench",
            normal_path="/Game/PianoStage/Textures/T_Crayon_Paper_N",
            roughness=0.88,
            specular=0.14,
            emissive_lift=0.20,
        ),
        "M_CrayonFelt": make_pbr_mat(
            "M_CrayonFelt", (0.36, 0.025, 0.040), roughness=0.96, specular=0.08
        ),
        "M_CrayonSteel": make_pbr_mat(
            "M_CrayonSteel", (0.78, 0.76, 0.72), roughness=0.24, metallic=0.92, specular=0.85
        ),
        "M_CrayonOutline": make_unlit_solid_mat(
            "M_CrayonOutline", (0.032, 0.026, 0.024), two_sided=False
        ),
    }
    assign_slots(piano_mesh, piano_mats, "CrayonPiano")

    m_salon_center = make_crayon_lit_mat(
        "M_SalonCenter",
        "/Game/PianoStage/Textures/T_Scene_SalonCenter",
        roughness=0.94,
        specular=0.06,
        emissive_lift=0.82,
        two_sided=True,
    )
    m_salon_side = make_crayon_lit_mat(
        "M_SalonSide",
        "/Game/PianoStage/Textures/T_Scene_SalonSide",
        roughness=0.94,
        specular=0.06,
        emissive_lift=0.78,
        two_sided=True,
    )
    m_floor_rug = make_pbr_mat(
        "M_FloorRug",
        (0.85, 0.78, 0.68),
        roughness=0.78,
        specular=0.20,
        tex_path="/Game/PianoStage/Textures/T_Scene_FloorRug",
        normal_path="/Game/PianoStage/Textures/T_Scene_FloorRug_N",
    )
    m_floor_outer = make_crayon_lit_mat(
        "M_FloorOuter",
        "/Game/PianoStage/Textures/T_Crayon_Wood",
        normal_path="/Game/PianoStage/Textures/T_Crayon_Wood_N",
        roughness=0.76,
        specular=0.22,
        emissive_lift=0.14,
    )
    m_ceiling = make_unlit_solid_mat("M_SalonCeiling", (0.86, 0.78, 0.64), two_sided=True)
    m_lamp_brass = make_pbr_mat(
        "M_LampBrass", (0.82, 0.62, 0.24), roughness=0.24, metallic=0.92, specular=0.88
    )
    m_lamp_shade = make_pbr_mat(
        "M_LampShade",
        (0.98, 0.90, 0.72),
        roughness=0.80,
        specular=0.12,
        emissive_rgb=(1.9, 1.35, 0.72),
    )
    m_dust_mote = make_unlit_solid_mat("M_DustMote", (2.8, 2.1, 1.15), two_sided=True)

    # ------------------------------------------------------------------
    # 4. Cute Furry 3D Raccoon Materials + 10 HairStrands Fur Materials
    # ------------------------------------------------------------------
    raccoon_mats = {
        "M_TuxNavy": make_pbr_mat(
            "M_TuxNavy",
            (0.015, 0.022, 0.054),
            roughness=0.84,
            specular=0.18,
        ),
        "M_TuxSatin": make_pbr_mat(
            "M_TuxSatin", (0.028, 0.032, 0.048), roughness=0.22, specular=0.68
        ),
        "M_ShirtIvory": make_pbr_mat(
            "M_ShirtIvory", (0.94, 0.90, 0.84), roughness=0.64, specular=0.22
        ),
        "M_BowTie": make_pbr_mat("M_BowTie", (0.28, 0.022, 0.036), roughness=0.34, specular=0.52),
        "M_Brass": make_pbr_mat(
            "M_Brass", (0.85, 0.66, 0.26), roughness=0.22, metallic=0.92, specular=0.85
        ),
        "M_ShoeBlack": make_pbr_mat(
            "M_ShoeBlack", (0.016, 0.016, 0.018), roughness=0.14, specular=0.78
        ),
        "M_RaccoonHeadSkin": make_pbr_mat(
            "M_RaccoonHeadSkin",
            (0.45, 0.37, 0.30),
            roughness=0.86,
            tex_path="/Game/PianoStage/Textures/T_RaccoonHead_BC",
        ),
        "M_RaccoonEarSkin": make_pbr_mat(
            "M_RaccoonEarSkin",
            (0.20, 0.16, 0.14),
            roughness=0.86,
            tex_path="/Game/PianoStage/Textures/T_RaccoonEar_BC",
        ),
        "M_RaccoonTailSkin": make_pbr_mat(
            "M_RaccoonTailSkin",
            (0.28, 0.24, 0.20),
            roughness=0.86,
            tex_path="/Game/PianoStage/Textures/T_RaccoonTail_BC",
        ),
        "M_EyeIris": make_pbr_mat("M_EyeIris", (0.09, 0.036, 0.010), roughness=0.04, specular=0.96),
        "M_EyePupil": make_pbr_mat(
            "M_EyePupil", (0.004, 0.003, 0.003), roughness=0.02, specular=0.98
        ),
        "M_EyeCornea": make_cornea_mat("M_EyeCornea"),
        "M_EyeGlint": make_unlit_solid_mat("M_EyeGlint", (2.4, 2.2, 1.9)),
        "M_Nose": make_pbr_mat(
            "M_Nose",
            (0.016, 0.013, 0.013),
            roughness=0.14,
            specular=0.88,
            normal_path="/Game/PianoStage/Textures/T_Nose_Leather_N",
        ),
        "M_Eyelid": make_pbr_mat("M_Eyelid", (0.030, 0.024, 0.020), roughness=0.72, specular=0.22),
        "M_Whisker": make_pbr_mat("M_Whisker", (0.94, 0.90, 0.84), roughness=0.36, specular=0.45),
    }
    assign_slots(raccoon_mesh, raccoon_mats, "Raccoon")

    hair_mats = {
        "GR_RaccoonFur_Head_Taupe": make_hair_mat(
            "M_Fur_Taupe", (0.24, 0.17, 0.12), roughness=0.48, scatter=0.26
        ),
        "GR_RaccoonFur_Head_Warm": make_hair_mat(
            "M_Fur_Warm", (0.34, 0.22, 0.13), roughness=0.46, scatter=0.30
        ),
        "GR_RaccoonFur_Head_Cream": make_hair_mat(
            "M_Fur_Cream", (0.76, 0.68, 0.57), roughness=0.46, scatter=0.36
        ),
        "GR_RaccoonFur_Head_Mask": make_hair_mat(
            "M_Fur_Mask", (0.014, 0.011, 0.010), roughness=0.42, scatter=0.10
        ),
        "GR_RaccoonFur_Head_Guard": make_hair_mat(
            "M_Fur_Guard", (0.86, 0.79, 0.69), roughness=0.38, scatter=0.44
        ),
        "GR_RaccoonFur_Ear_Dark": make_hair_mat(
            "M_Fur_EarDark", (0.032, 0.025, 0.021), roughness=0.46, scatter=0.14
        ),
        "GR_RaccoonFur_Ear_Cream": make_hair_mat(
            "M_Fur_EarCream", (0.82, 0.75, 0.64), roughness=0.46, scatter=0.38
        ),
        "GR_RaccoonFur_Tail_Dark": make_hair_mat(
            "M_Fur_TailDark", (0.032, 0.025, 0.022), roughness=0.44, scatter=0.22
        ),
        "GR_RaccoonFur_Tail_Cream": make_hair_mat(
            "M_Fur_TailCream", (0.72, 0.64, 0.52), roughness=0.46, scatter=0.34
        ),
        "GR_RaccoonFur_Tail_Guard": make_hair_mat(
            "M_Fur_TailGuard", (0.84, 0.77, 0.66), roughness=0.38, scatter=0.44
        ),
    }

    # ------------------------------------------------------------------
    # 5. Bake 3 Synchronized `UAnimSequence`s via UE 5.7 `IAnimationDataController`
    # ------------------------------------------------------------------
    motion = json.loads(MOTION_PATH.read_text(encoding="utf-8"))
    fps = int(motion["fps"])
    n_frames = int(motion["frameCount"])
    mh_sk = json.loads((STAGE_DIR / "skm_body_skeleton.json").read_text(encoding="utf-8"))["bones"]
    rc_sk = json.loads((STAGE_DIR / "raccoon_skeleton.json").read_text(encoding="utf-8"))["bones"]
    pn_sk = json.loads((STAGE_DIR / "piano_skeleton.json").read_text(encoding="utf-8"))["bones"]

    def bake_anim_sequence(
        asset_name: str,
        target_mesh: Any,
        ref_bones: dict[str, Any],
        rot_tracks: dict[str, list[list[float]]],
        pelvis_loc: list[list[float]] | None = None,
        pelvis_bone: str = "pelvis",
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
        ctrl.set_frame_rate(unreal.FrameRate(fps, 1), False)
        ctrl.set_number_of_frames(unreal.FrameNumber(n_frames), False)

        ones = [unreal.Vector(1.0, 1.0, 1.0)] * n_frames
        # Write animated tracks
        for bname, q_list in rot_tracks.items():
            if bname not in ref_bones:
                continue
            ref = ref_bones[bname]
            rt_v = unreal.Vector(*ref["local_translation"])
            rs_v = unreal.Vector(*ref["local_scale"])
            if pelvis_loc is not None and bname == pelvis_bone:
                pos_keys = [unreal.Vector(*p) for p in pelvis_loc]
            else:
                pos_keys = [rt_v] * n_frames
            rot_keys = [unreal.Quat(q[0], q[1], q[2], q[3]) for q in q_list]
            sca_keys = (
                [rs_v] * n_frames if any(abs(c - 1.0) > 1e-4 for c in ref["local_scale"]) else ones
            )
            if hasattr(ctrl, "add_bone_curve"):
                ctrl.add_bone_curve(unreal.Name(bname), False)
            ctrl.set_bone_track_keys(unreal.Name(bname), pos_keys, rot_keys, sca_keys, False)

        # Ensure root scale=100 is preserved cleanly on Blender-exported armatures!
        for root_name in ("PianoArmature", "RaccoonArmature"):
            if root_name in ref_bones and root_name not in rot_tracks:
                ref = ref_bones[root_name]
                if hasattr(ctrl, "add_bone_curve"):
                    ctrl.add_bone_curve(unreal.Name(root_name), False)
                ctrl.set_bone_track_keys(
                    unreal.Name(root_name),
                    [unreal.Vector(*ref["local_translation"])] * n_frames,
                    [unreal.Quat(*ref["local_rotation_xyzw"])] * n_frames,
                    [unreal.Vector(*ref["local_scale"])] * n_frames,
                    False,
                )

        if hasattr(ctrl, "notify_populated"):
            ctrl.notify_populated()
        ctrl.close_bracket(False)
        eal.save_asset(full_path)
        unreal.log(
            f"[Stage] Baked {asset_name}: {len(rot_tracks)} tracks, {n_frames} frames @ {fps} fps"
        )
        return anim

    anim_scope_env = os.environ.get("UE_ANIM_SCOPE", "all").strip().lower()
    if anim_scope_env == "all":
        anim_scopes = {"metahuman", "raccoon", "piano"}
    elif anim_scope_env == "none":
        anim_scopes = set()
    else:
        anim_scopes = {s.strip() for s in anim_scope_env.split(",") if s.strip()}
    unreal.log(f"[Stage] UE_ANIM_SCOPE={anim_scope_env!r} -> {sorted(anim_scopes)}")

    def get_or_bake_anim(
        scope_key: str,
        asset_name: str,
        target_mesh: Any,
        ref_bones: dict[str, Any],
        rot_tracks: dict[str, list[list[float]]],
        pelvis_loc: list[list[float]] | None = None,
        pelvis_bone: str = "pelvis",
    ) -> Any:
        full_path = f"{ANIM_DIR}/{asset_name}"
        if scope_key not in anim_scopes and eal.does_asset_exist(full_path):
            anim = eal.load_asset(full_path)
            if anim is not None:
                unreal.log(f"[Stage] Reused existing {asset_name}")
                return anim
        return bake_anim_sequence(
            asset_name,
            target_mesh,
            ref_bones,
            rot_tracks,
            pelvis_loc=pelvis_loc,
            pelvis_bone=pelvis_bone,
        )

    as_mh = get_or_bake_anim(
        "metahuman",
        "AS_MetaHumanHands",
        mh_mesh,
        mh_sk,
        motion["metahuman"]["rot_tracks"],
        pelvis_loc=motion["metahuman"]["pelvis_loc"],
        pelvis_bone="pelvis",
    )
    as_rc = get_or_bake_anim(
        "raccoon",
        "AS_RaccoonBody",
        raccoon_mesh,
        rc_sk,
        motion["raccoon"]["rot_tracks"],
        pelvis_loc=motion["raccoon"]["pelvis_loc"],
        pelvis_bone="pelvis",
    )
    as_pn = get_or_bake_anim(
        "piano", "AS_CrayonPiano", piano_mesh, pn_sk, motion["piano"]["rot_tracks"]
    )

    # ------------------------------------------------------------------
    # 6. Build `/Game/Maps/PianoRecitalMap`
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
    sph_mesh = eal.load_asset("/Engine/BasicShapes/Sphere")

    # Outer honey-oak parlor subfloor (Z = -72.0 cm) + centered ornate recital rug overlay (Z = -71.68 cm)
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

    # Cohesive Nano Banana 2 Parisian Music Salon surround (4 walls + warm cream ceiling)
    for wlabel, wloc, wrot, wscale, wmat in (
        (
            "SalonCenterWall",
            (0.0, 310.0, 118.0),
            unreal.Rotator(pitch=0.0, yaw=0.0, roll=90.0),
            (7.6, 3.8, 1.0),
            m_salon_center,
        ),
        (
            "SalonBackWall",
            (0.0, -290.0, 118.0),
            unreal.Rotator(pitch=0.0, yaw=180.0, roll=90.0),
            (7.6, 3.8, 1.0),
            m_salon_center,
        ),
        (
            "SalonSideL",
            (350.0, 10.0, 118.0),
            unreal.Rotator(pitch=0.0, yaw=-90.0, roll=90.0),
            (6.6, 3.8, 1.0),
            m_salon_side,
        ),
        (
            "SalonSideR",
            (-350.0, 10.0, 118.0),
            unreal.Rotator(pitch=0.0, yaw=90.0, roll=90.0),
            (6.6, 3.8, 1.0),
            m_salon_side,
        ),
        (
            "SalonCeiling",
            (0.0, 10.0, 305.0),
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

    # 2 practical vintage brass floor lamps flanking the stage with warm light pools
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

        pt = eas.spawn_actor_from_class(unreal.PointLight, unreal.Vector(lx, ly, 66.0))
        pt.set_actor_label(f"LampLight_{li}")
        plc = pt.light_component
        plc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        plc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
        plc.set_editor_property("intensity", 2.10)
        plc.set_editor_property("light_color", unreal.Color(255, 206, 138, 255))
        plc.set_editor_property("attenuation_radius", 380.0)
        plc.set_editor_property("cast_shadows", False)

    # Subtle golden floating dust motes strictly in the window shafts behind the piano!
    for mi, (mx, my, mz, ms) in enumerate(
        (
            (-82.0, 165.0, 68.0, 0.011),
            (-44.0, 185.0, 92.0, 0.013),
            (18.0, 195.0, 78.0, 0.010),
            (64.0, 175.0, 98.0, 0.012),
            (98.0, 205.0, 62.0, 0.011),
            (-108.0, 155.0, 48.0, 0.009),
            (-24.0, 215.0, 118.0, 0.014),
            (48.0, 220.0, 112.0, 0.012),
            (-64.0, 235.0, 134.0, 0.013),
            (12.0, 160.0, 56.0, 0.009),
        )
    ):
        dm = eas.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(mx, my, mz))
        dm.set_actor_label(f"DustMote_{mi}")
        dm.static_mesh_component.set_static_mesh(sph_mesh)
        dm.set_actor_scale3d(unreal.Vector(ms, ms, ms))
        dm.static_mesh_component.set_material(0, m_dust_mote)
        dm.static_mesh_component.set_editor_property("cast_shadow", False)

    # Spawn 3 hero SkeletalMeshActors aligned in Canonical UE World Frame!
    def spawn_skm(label: str, mesh: Any, yaw_deg: float, anim: Any) -> Any:
        act = eas.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0.0, 0.0, 0.0))
        act.set_actor_label(label)
        act.set_actor_rotation(unreal.Rotator(pitch=0.0, yaw=yaw_deg, roll=0.0), False)
        comp = act.skeletal_mesh_component
        comp.set_skeletal_mesh_asset(mesh)
        comp.set_animation_mode(unreal.AnimationMode.ANIMATION_SINGLE_NODE)
        comp.override_animation_data(anim, True, False, 0.0, 1.0)
        comp.set_forced_lod(1)  # LOD0 for crisp hands/nails/cuffs!
        return act

    piano_act = spawn_skm("CrayonPiano", piano_mesh, 180.0, as_pn)
    raccoon_act = spawn_skm("Raccoon", raccoon_mesh, 180.0, as_rc)
    mh_act = spawn_skm("MetaHumanHands", mh_mesh, 0.0, as_mh)

    # Attach 8 color-grouped Groom HairStrands actors onto Raccoon `head` / `tail_01` sockets!
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rc_comp = raccoon_act.skeletal_mesh_component
    groom_report: dict[str, Any] = {}
    for abc_name, gmeta in manifest["grooms"].items():
        gname = f"GR_{abc_name.removesuffix('.abc')}"
        gasset = eal.load_asset(f"/Game/PianoStage/Raccoon/Grooms/{gname}")
        if gasset is None:
            unreal.log_warning(f"[Stage] Missing GroomAsset {gname}")
            continue
        attach_bone = gmeta["attach_bone"]
        # Invert bone rest rotation so upright Z-up Groom curves align exactly with the sculpted head/tail!
        bq = rc_sk[attach_bone]["comp_rotation_xyzw"]
        bn = math.sqrt(sum(c * c for c in bq)) or 1.0
        inv_quat = unreal.Quat(-bq[0] / bn, -bq[1] / bn, -bq[2] / bn, bq[3] / bn)
        inv_rot = inv_quat.rotator()

        gact = eas.spawn_actor_from_class(unreal.GroomActor, unreal.Vector(0.0, 0.0, 0.0))
        gact.set_actor_label(f"Groom_{gname}")
        gcomp = gact.groom_component
        gcomp.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        gcomp.set_groom_asset(gasset)
        if gname in hair_mats:
            gcomp.set_material(0, hair_mats[gname])
        gact.attach_to_component(
            rc_comp,
            unreal.Name(attach_bone),
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        # Cancel RaccoonArmature local_scale=100 and bone rest rotation!
        gcomp.set_relative_location(unreal.Vector(0.0, 0.0, 0.0), False, True)
        gcomp.set_relative_rotation(inv_rot, False, True)
        gcomp.set_relative_scale3d(unreal.Vector(0.01, 0.01, 0.01))
        groom_report[gname] = {
            "attach_bone": attach_bone,
            "strands": gmeta["strands"],
            "inv_rot_pyr": [round(inv_rot.pitch, 3), round(inv_rot.yaw, 3), round(inv_rot.roll, 3)],
            "material": hair_mats[gname].get_name() if gname in hair_mats else None,
        }
        unreal.log(
            f"[Stage] Attached GroomActor {gname} -> bone '{attach_bone}' ({gmeta['strands']} strands, inv_rot={inv_rot})"
        )

    # Cinema Lumen Golden-Hour Salon Lighting + subtle volumetric atmosphere
    fog = eas.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0.0, 0.0, 20.0))
    fog.set_actor_label("SalonAtmosphereFog")
    fcomp = fog.component
    fcomp.set_editor_property("fog_density", 0.0012)
    fcomp.set_editor_property(
        "fog_inscattering_luminance", unreal.LinearColor(1.0, 0.85, 0.62, 1.0)
    )
    if hasattr(fcomp, "set_volumetric_fog"):
        fcomp.set_volumetric_fog(True)

    sky = eas.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0.0, 0.0, 260.0))
    sky.set_actor_label("StudioSkyLight")
    sky.light_component.set_editor_property("intensity", 0.34)
    sky.light_component.set_editor_property("real_time_capture", False)

    def add_rect(
        label: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        intensity: float,
        rgb: tuple[int, int, int],
        w: float,
        h: float,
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
        lc.set_editor_property("cast_shadows", True)
        return act

    # Bright sunlit golden-hour key sculpting raccoon, piano, & crisp finger contact shadows!
    add_rect(
        "KeyLight", (-115.0, 35.0, 145.0), (0.0, -24.0, 12.0), 2.65, (255, 238, 212), 140.0, 110.0
    )
    add_rect(
        "FillLight", (135.0, -55.0, 105.0), (0.0, -24.0, 12.0), 0.95, (228, 236, 255), 160.0, 120.0
    )
    # Warm golden rim backlight lighting the plush fur halo against the Parisian salon!
    add_rect(
        "RimLight", (35.0, -150.0, 98.0), (0.0, -54.0, 24.0), 2.40, (255, 232, 196), 95.0, 95.0
    )
    # Raking grazing hand light carving knuckles, dorsal extensor tendons, and bony contours!
    add_rect(
        "HandsLight", (-72.0, -16.0, 26.0), (0.0, -4.0, 1.0), 0.58, (255, 240, 220), 62.0, 36.0
    )

    ppv = eas.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 30.0))
    ppv.set_actor_label("StudioPostProcess")
    ppv.set_editor_property("unbound", True)
    ppv.settings.set_editor_property("override_auto_exposure_apply_physical_camera_exposure", True)
    ppv.settings.set_editor_property("auto_exposure_apply_physical_camera_exposure", False)
    ppv.settings.set_editor_property("override_auto_exposure_method", True)
    ppv.settings.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
    ppv.settings.set_editor_property("override_auto_exposure_bias", True)
    ppv.settings.set_editor_property("auto_exposure_bias", 0.38)
    ppv.settings.set_editor_property("override_bloom_intensity", True)
    ppv.settings.set_editor_property("bloom_intensity", 0.18)
    ppv.settings.set_editor_property("override_bloom_threshold", True)
    ppv.settings.set_editor_property("bloom_threshold", 1.35)
    ppv.settings.set_editor_property("override_vignette_intensity", True)
    ppv.settings.set_editor_property("vignette_intensity", 0.16)

    # 3 Steady CineCameraActors (zero per-note wobble!)
    def add_cam(
        label: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        focal_mm: float,
        fstop: float = 4.0,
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

    cam_hero = add_cam("Cam_Hero", (-172.0, 32.0, 58.0), (0.0, -18.0, 17.5), 27.0, fstop=4.0)
    cam_hands = add_cam("Cam_HandsCloseup", (-34.0, -32.0, 24.0), (0.0, -2.5, 0.5), 44.0, fstop=2.8)
    cam_face = add_cam("Cam_RaccoonFace", (-28.0, 18.0, 42.0), (0.0, -56.0, 31.0), 36.0, fstop=2.5)
    cam_side = add_cam("Cam_SideKeys", (-108.0, -14.0, 18.0), (18.0, 4.0, 4.0), 38.0, fstop=3.2)

    les.save_current_level()
    unreal.log(f"[Stage] Saved {MAP_PATH}")

    # ------------------------------------------------------------------
    # 7. Create Multi-Camera LevelSequence (`LS_NickeyPiano`) + 4 Preview Sequences
    # ------------------------------------------------------------------
    def make_sequence(seq_name: str, cam_segments: list[tuple[int, int, Any]]) -> Any:
        spath = f"{SEQ_DIR}/{seq_name}"
        if eal.does_asset_exist(spath):
            eal.delete_asset(spath)
        seq = at.create_asset(
            seq_name, SEQ_DIR, unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
        )
        seq.set_display_rate(unreal.FrameRate(fps, 1))
        seq.set_playback_start(0)
        seq.set_playback_end(n_frames)

        # Bind 3 animated SkeletalMeshActors
        for act, anim in ((piano_act, as_pn), (raccoon_act, as_rc), (mh_act, as_mh)):
            b = seq.add_possessable(act)
            trk = b.add_track(unreal.MovieSceneSkeletalAnimationTrack)
            sec = trk.add_section()
            sec.set_range(0, n_frames)
            params = unreal.MovieSceneSkeletalAnimationParams()
            params.animation = anim
            sec.set_editor_property("params", params)

        # Multi-segment Camera Cut Track (unique camera bindings cached)
        cam_bindings: dict[str, Any] = {}
        cut_trk = seq.add_track(unreal.MovieSceneCameraCutTrack)
        for s0, s1, cam_act in cam_segments:
            cname = cam_act.get_actor_label()
            if cname not in cam_bindings:
                cam_bindings[cname] = seq.add_possessable(cam_act)
            cut_sec = cut_trk.add_section()
            cut_sec.set_range(s0, s1)
            bid = unreal.MovieSceneObjectBindingID()
            bid.set_editor_property("guid", cam_bindings[cname].get_id())
            cut_sec.set_editor_property("camera_binding_id", bid)

        eal.save_asset(spath)
        unreal.log(f"[Stage] Saved LevelSequence {spath} ({len(cam_segments)} camera cuts)")
        return seq

    # 5-segment musical phrasing camera choreography across 26.7s (801 frames @ 30 fps)
    make_sequence(
        "LS_NickeyPiano",
        [
            (0, 180, cam_hero),
            (180, 345, cam_hands),
            (345, 465, cam_face),
            (465, 615, cam_side),
            (615, n_frames, cam_hero),
        ],
    )
    make_sequence("LS_PreviewHero", [(0, n_frames, cam_hero)])
    make_sequence("LS_PreviewHands", [(0, n_frames, cam_hands)])
    make_sequence("LS_PreviewFace", [(0, n_frames, cam_face)])
    make_sequence("LS_PreviewSide", [(0, n_frames, cam_side)])

    report = {
        "map": MAP_PATH,
        "frames": n_frames,
        "fps": fps,
        "grooms_attached": groom_report,
        "actors": {
            "piano": piano_act.get_actor_label(),
            "raccoon": raccoon_act.get_actor_label(),
            "metahuman": mh_act.get_actor_label(),
        },
        "cameras": {
            "hero": "Cam_Hero",
            "hands": "Cam_HandsCloseup",
            "face": "Cam_RaccoonFace",
            "side": "Cam_SideKeys",
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    unreal.log(f"[Stage] Wrote {REPORT_PATH}")


if __name__ == "__main__":
    _main_unreal()
