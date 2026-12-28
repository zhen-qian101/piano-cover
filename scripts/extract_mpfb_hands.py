#!/usr/bin/env python3
"""Extract CC0 realistic forearm+hand meshes & flat bone rigs from MPFB2 (MakeHuman).

Run inside Blender (without `--factory-startup`, or with user extensions enabled):
    /home/zhen/.local/bin/blender -b -P scripts/extract_mpfb_hands.py -- \\
      --out outputs/stage2_blender/assets/mpfb_hands.blend \\
      --meta outputs/stage2_blender/assets/mpfb_hands_meta.json

Saves `MPFB_Armature_LH`, `MPFB_Hand_LH`, `MPFB_Armature_RH`, `MPFB_Hand_RH` into
a clean self-contained `.blend` file so `render_blender_recital.py` can append
them under `--factory-startup` with zero extension overhead.

Safe to lint/import outside Blender (`import bpy` is strictly guarded).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Extract CC0 MPFB2 realistic hands.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/stage2_blender/assets/mpfb_hands.blend"),
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=Path("outputs/stage2_blender/assets/mpfb_hands_meta.json"),
    )
    return parser.parse_args(argv)


def _dynamic_import_mpfb(module_suffix: str, attr_name: str) -> Any:
    for mod_name in list(sys.modules):
        if mod_name.endswith(module_suffix):
            mod = importlib.import_module(mod_name)
            if hasattr(mod, attr_name):
                return getattr(mod, attr_name)
    for prefix in ("bl_ext.user_default.mpfb", "mpfb"):
        full_name = f"{prefix}.{module_suffix.removeprefix('mpfb.')}"
        try:
            mod = importlib.import_module(full_name)
            if hasattr(mod, attr_name):
                return getattr(mod, attr_name)
        except Exception:
            continue
    raise RuntimeError(
        f"Could not locate MPFB2 symbol '{module_suffix}.{attr_name}'. "
        "Ensure the MPFB2 extension is installed and enabled in user_default."
    )


def _kept_bones_for_side(s: str) -> tuple[list[str], list[str]]:
    """Return (armature_bones_to_keep, mesh_vgroup_names_to_keep) for side 'L' or 'R'."""
    hand_bones = [
        f"lowerarm02.{s}",
        f"wrist.{s}",
        f"metacarpal1.{s}",
        f"metacarpal2.{s}",
        f"metacarpal3.{s}",
        f"metacarpal4.{s}",
    ]
    for fi in range(1, 6):
        for seg in range(1, 4):
            hand_bones.append(f"finger{fi}-{seg}.{s}")
    # Include lowerarm01 weights on the mesh so ~14 cm of forearm slides inside the cuff cleanly.
    vgroups = [f"lowerarm01.{s}", *hand_bones]
    return hand_bones, vgroups


def _main_blender() -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]

    args = _parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.meta.parent.mkdir(parents=True, exist_ok=True)

    # Clear default scene objects cleanly while keeping loaded extensions active.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    HumanService = _dynamic_import_mpfb("mpfb.services.humanservice", "HumanService")
    basemesh = HumanService.create_human(scale=0.1, feet_on_ground=True)
    rig = HumanService.add_builtin_rig(basemesh, "default")
    bpy.context.view_layer.update()

    print(
        f"[mpfb] Base human verts={len(basemesh.data.vertices)}, "
        f"polys={len(basemesh.data.polygons)}, "
        f"materials={[m.name if m else None for m in basemesh.data.materials]}"
    )
    arm_bones_all = [
        b.name
        for b in rig.data.bones
        if any(k in b.name.lower() for k in ("lowerarm", "wrist", "metacarpal", "finger"))
    ]
    print(f"[mpfb] Hand/arm bones ({len(arm_bones_all)}): {arm_bones_all}")
    vg_names = [
        vg.name
        for vg in basemesh.vertex_groups
        if any(k in vg.name.lower() for k in ("lowerarm", "wrist", "metacarpal", "finger"))
    ]
    print(f"[mpfb] Hand/arm vertex groups ({len(vg_names)}): {vg_names}")

    # Make sure basemesh starts un-selected / object mode
    bpy.ops.object.mode_set(mode="OBJECT")
    kept_objects: list[Any] = []
    meta: dict[str, Any] = {"sides": {}}

    for s, side in (("L", "LH"), ("R", "RH")):
        bones_to_keep, vg_to_keep = _kept_bones_for_side(s)
        existing_bones = set(rig.data.bones.keys())
        actual_keep = [b for b in bones_to_keep if b in existing_bones]
        missing = [b for b in bones_to_keep if b not in existing_bones]
        if missing:
            raise RuntimeError(f"[mpfb] Missing expected {side} bones: {missing}")

        # Duplicate mesh & trim strictly to hand + forearm vertices
        hand_obj = basemesh.copy()
        hand_obj.data = basemesh.data.copy()
        hand_obj.name = f"MPFB_Hand_{side}"
        bpy.context.scene.collection.objects.link(hand_obj)

        vg_index_map = {vg.name: vg.index for vg in hand_obj.vertex_groups}
        keep_vg_indices = {vg_index_map[n] for n in vg_to_keep if n in vg_index_map}
        lower1_idx = vg_index_map.get(f"lowerarm01.{s}")
        wrist_head_w = rig.matrix_world @ rig.data.bones[f"wrist.{s}"].head_local
        elbow_head_w = rig.matrix_world @ rig.data.bones[f"lowerarm01.{s}"].head_local
        forearm_dir = (wrist_head_w - elbow_head_w).normalized()

        verts_to_keep: set[int] = set()
        for v in hand_obj.data.vertices:
            w_sum = 0.0
            w_low1 = 0.0
            for g in v.groups:
                if g.group in keep_vg_indices:
                    w_sum += g.weight
                if lower1_idx is not None and g.group == lower1_idx:
                    w_low1 = g.weight
            if w_sum < 0.05:
                continue
            # Trim forearm tightly at ~8.5 cm behind wrist so zero stray elbow verts survive.
            vw = hand_obj.matrix_world @ v.co
            along = (vw - wrist_head_w).dot(forearm_dir)
            if along < -0.088 and w_low1 > 0.05:
                continue
            verts_to_keep.add(v.index)

        bm = bmesh.new()
        bm.from_mesh(hand_obj.data)
        bm.verts.ensure_lookup_table()
        del_verts = [v for v in bm.verts if v.index not in verts_to_keep]
        bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(hand_obj.data)
        bm.free()
        hand_obj.data.polygons.foreach_set("use_smooth", [True] * len(hand_obj.data.polygons))
        hand_obj.data.update()

        # Transfer lowerarm01 weights onto lowerarm02 so forearm verts inside cuffs move cleanly.
        low1_vg = hand_obj.vertex_groups.get(f"lowerarm01.{s}")
        low2_vg = hand_obj.vertex_groups.get(f"lowerarm02.{s}")
        if low1_vg is not None and low2_vg is not None:
            for v in hand_obj.data.vertices:
                w1 = 0.0
                w2 = 0.0
                for g in v.groups:
                    if g.group == low1_vg.index:
                        w1 = g.weight
                    elif g.group == low2_vg.index:
                        w2 = g.weight
                if w1 > 0.0:
                    low2_vg.add([v.index], min(1.0, w1 + w2), "REPLACE")

        # Keep sculpted `fingernails` mask group alongside active bone groups
        keep_vg_set = set(actual_keep) | {"fingernails"}
        for vg in list(hand_obj.vertex_groups):
            if vg.name not in keep_vg_set:
                hand_obj.vertex_groups.remove(vg)

        # Renormalize bone weights per vertex so Blender Armature deformation never stretches outliers.
        nail_vg = hand_obj.vertex_groups.get("fingernails")
        nail_idx = nail_vg.index if nail_vg is not None else -1
        for v in hand_obj.data.vertices:
            bone_gs = [
                (g.group, g.weight) for g in v.groups if g.group != nail_idx and g.weight > 0.0
            ]
            w_tot = sum(w for _, w in bone_gs)
            if w_tot > 1e-5 and abs(w_tot - 1.0) > 1e-3:
                for gi, gw in bone_gs:
                    hand_obj.vertex_groups[gi].add([v.index], gw / w_tot, "REPLACE")
        hand_obj.data.materials.clear()

        # Duplicate armature, drop non-hand bones, and flatten parent links for zero-error retargeting
        arm_obj = rig.copy()
        arm_obj.data = rig.data.copy()
        arm_obj.name = f"MPFB_Armature_{side}"
        bpy.context.scene.collection.objects.link(arm_obj)

        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        keep_bone_set = set(actual_keep)
        for eb in list(arm_obj.data.edit_bones):
            if eb.name not in keep_bone_set:
                arm_obj.data.edit_bones.remove(eb)
        for eb in arm_obj.data.edit_bones:
            eb.use_connect = False
            eb.parent = None
        bpy.ops.object.mode_set(mode="OBJECT")

        # Reset pose & bind hand mesh cleanly to isolated hand armature
        hand_obj.parent = arm_obj
        hand_obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
        for mod in list(hand_obj.modifiers):
            if mod.type == "ARMATURE":
                mod.object = arm_obj
            else:
                hand_obj.modifiers.remove(mod)
        if not any(m.type == "ARMATURE" for m in hand_obj.modifiers):
            amod = hand_obj.modifiers.new("Armature", "ARMATURE")
            amod.object = arm_obj

        # Bake armature rest orientation into identity world transform for easy appending
        arm_obj.location = (0.0, 0.0, 0.0)
        arm_obj.rotation_euler = (0.0, 0.0, 0.0)
        arm_obj.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

        bones_meta: dict[str, Any] = {}
        for b in arm_obj.data.bones:
            h = b.head_local
            t = b.tail_local
            bones_meta[b.name] = {
                "head": [round(float(h.x), 5), round(float(h.y), 5), round(float(h.z), 5)],
                "tail": [round(float(t.x), 5), round(float(t.y), 5), round(float(t.z), 5)],
                "length": round(float((t - h).length), 5),
            }
        w_h = arm_obj.data.bones[f"wrist.{s}"].head_local
        m1_h = arm_obj.data.bones[f"finger3-1.{s}"].head_local
        mt_t = arm_obj.data.bones[f"finger3-3.{s}"].tail_local
        side_info = {
            "verts": len(hand_obj.data.vertices),
            "polys": len(hand_obj.data.polygons),
            "bone_count": len(arm_obj.data.bones),
            "wrist_to_mid_mcp_m": round(float((m1_h - w_h).length), 5),
            "mid_mcp_to_tip_m": round(float((mt_t - m1_h).length), 5),
            "uv_layers": [uv.name for uv in hand_obj.data.uv_layers],
            "bones": bones_meta,
        }
        meta["sides"][side] = side_info
        kept_objects.extend([arm_obj, hand_obj])
        print(
            f"[mpfb] {side}: verts={side_info['verts']} polys={side_info['polys']} "
            f"bones={side_info['bone_count']} wrist->midMCP={side_info['wrist_to_mid_mcp_m']:.4f}m "
            f"midMCP->tip={side_info['mid_mcp_to_tip_m']:.4f}m uvs={side_info['uv_layers']}"
        )

    # Remove original full body/rig before saving
    bpy.data.objects.remove(basemesh, do_unlink=True)
    bpy.data.objects.remove(rig, do_unlink=True)
    args.meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()), check_existing=False)
    print(f"[mpfb] Saved {args.out} ({len(kept_objects)} objects) and {args.meta}")


if __name__ == "__main__":
    _main_blender()
