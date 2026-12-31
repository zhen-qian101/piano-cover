#!/usr/bin/env python3
"""Generate UE 5.7 mixed-media recital assets via headless Blender 4.5 LTS.

Outputs into `outputs/stage3_ue5/assets/`:
  - `CrayonPiano.fbx` (Steinway Model D scale, 89 bones: piano_root + key_021..key_108 + pedal_sustain,
    with sketchy inverted-hull `M_CrayonOutline` shells on case, lid, bench, and every key!)
  - `RaccoonBody.fbx` (cute fuller-proportioned concert raccoon in midnight-indigo velvet tuxedo,
    open French cuffs sized for MetaHuman forearms, rigged head/ears/eyelids/tail/arms/legs)
  - `RaccoonFur_*.abc` (8 color-grouped Groom HairCurves totaling ~48k tapered, combed, curled
    strands exported in bone-local coordinates for rock-solid UE 5.7 HairStrands attachment!)
  - `export_manifest.json` (exact rest landmarks, bone lists, Groom attachment metadata)

Shared coordinate convention (Blender meters, 1 wk = 0.0235 m):
  +X = right (treble / high notes), -X = left (bass / low notes)
  +Y = forward (toward piano keys / lid)
  +Z = up (Z = 0 = white-key top surface; floor = -0.71675 m; bench top = -0.24675 m)

Run:
    /home/zhen/.local/bin/blender -b --factory-startup -P scripts/ue5/generate_assets.py
"""

from __future__ import annotations

import array
import json
import math
import random
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = REPO_ROOT / "outputs/stage3_ue5/assets"

WK_M = 0.0235
FLOOR_Z_WK = -30.5
BENCH_TOP_Z_WK = -10.5
RACCOON_BASE_Y_WK = -24.5

KEY_BACK_Y_WK = 3.1
WHITE_KEY_WIDTH = 0.94
WHITE_KEY_LENGTH = 6.2
WHITE_KEY_HEIGHT = 0.72
BLACK_KEY_WIDTH = 0.58
BLACK_KEY_LENGTH = 3.95
BLACK_KEY_HEIGHT = 0.54
BLACK_KEY_TOP_Z = 0.52
BLACK_CLASSES = frozenset({1, 3, 6, 8, 10})
BLACK_OFFSET_FRAC = {1: -0.09, 3: 0.09, 6: -0.11, 8: 0.0, 10: 0.11}


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 <= edge1:
        t = _clamp01((x - edge0) / max(1e-6, edge1 - edge0))
    else:
        t = _clamp01((edge0 - x) / max(1e-6, edge0 - edge1))
    return t * t * (3.0 - 2.0 * t)


def _gauss(d2: float, sigma: float) -> float:
    return math.exp(-d2 / (2.0 * sigma * sigma))


def _hash2(ix: int, iy: int) -> float:
    n = (ix * 374761393 + iy * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0x1000000)


def _build_piano_key_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    white_idx = 0
    half_w = 26.0
    for midi in range(21, 109):
        pc = midi % 12
        is_black = pc in BLACK_CLASSES
        if not is_black:
            specs.append(
                {
                    "midi": midi,
                    "is_black": False,
                    "center_x": -half_w + white_idx + 0.5,
                    "width": WHITE_KEY_WIDTH,
                    "length": WHITE_KEY_LENGTH,
                    "height": WHITE_KEY_HEIGHT,
                    "top_z": 0.0,
                    "center_y": 0.0,
                }
            )
            white_idx += 1
        else:
            crack_x = -half_w + white_idx
            specs.append(
                {
                    "midi": midi,
                    "is_black": True,
                    "center_x": crack_x + BLACK_OFFSET_FRAC[pc],
                    "width": BLACK_KEY_WIDTH,
                    "length": BLACK_KEY_LENGTH,
                    "height": BLACK_KEY_HEIGHT,
                    "top_z": BLACK_KEY_TOP_Z,
                    "center_y": 1.125,  # toward piano back (+Y)
                }
            )
    return specs


def _head_fur_probs(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    """Return (taupe, cream, dark_mask) probabilities for a unit direction on the head."""
    # Cream muzzle, wide plush cheek ruffs, chin, and adorable brow spots
    muzzle_w = _smoothstep(0.22, 0.62, dy) * _gauss(dx * dx * 2.5 + (dz + 0.30) ** 2 * 4.0, 0.60)
    cheek_w = (
        _smoothstep(-0.22, 0.44, dy)
        * _smoothstep(-0.02, -0.34, dz)
        * _smoothstep(0.14, 0.52, abs(dx))
    )
    brow_w = _smoothstep(0.30, 0.68, dy) * _gauss(
        (abs(dx) - 0.33) ** 2 * 5.2 + (dz - 0.44) ** 2 * 14.0, 0.38
    )
    cw = _clamp01(max(muzzle_w * 1.25, cheek_w * 1.22, brow_w * 1.18))

    # Classic dark espresso teardrop bandit mask framing big glossy eyes + delicate forehead stripe
    drop_z = 0.09 - 0.11 * _clamp01((abs(dx) - 0.30) / 0.42)
    mask_eye = _gauss((abs(dx) - 0.39) ** 2 * 2.6 + (dz - drop_z) ** 2 * 8.2, 0.42)
    mask_bridge = _gauss(dx * dx * 8.5 + (dz - 0.09) ** 2 * 13.0, 0.29) * _smoothstep(
        0.34, 0.72, dy
    )
    forehead_stripe = _gauss(dx * dx * 18.0 + (dz - 0.34) ** 2 * 4.2, 0.32) * _smoothstep(
        0.28, 0.68, dy
    )
    mask_raw = max(mask_eye, mask_bridge * 0.92, forehead_stripe * 0.68) * _smoothstep(
        -0.18, 0.22, dy
    )
    mw = _smoothstep(0.20, 0.46, mask_raw)

    dark_p = mw
    cream_p = cw * (1.0 - mw)
    taupe_p = max(0.0, 1.0 - dark_p - cream_p)
    tot = dark_p + cream_p + taupe_p
    return taupe_p / tot, cream_p / tot, dark_p / tot


def _main_blender() -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Euler, Vector  # type: ignore[import-not-found]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_abc in OUT_DIR.glob("RaccoonFur_*.abc"):
        old_abc.unlink()

    def clear_scene() -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def make_mat(name: str, rgba: tuple[float, float, float, float], rough: float = 0.5) -> Any:
        m = bpy.data.materials.get(name)
        if m is None:
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            bsdf = m.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = rgba
                bsdf.inputs["Roughness"].default_value = rough
        return m

    def add_inverted_outline(
        src_obj: Any,
        thickness_m: float,
        outline_mat: Any,
        seed: int = 1,
        wobble_m: float = 0.0006,
    ) -> Any:
        """Build an inverted-hull sketchy charcoal outline shell around a mesh."""
        bm = bmesh.new()
        bm.from_mesh(src_obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.normal_update()
        # Smooth vertex normals for gap-free extruded hull silhouettes
        for vi, v in enumerate(bm.verts):
            n = v.normal.copy()
            if n.length < 1e-6:
                continue
            wob = (
                math.sin(v.co.x * 43.0 + seed * 1.7)
                + math.cos(v.co.y * 37.0 - seed * 2.3)
                + math.sin(v.co.z * 51.0 + vi * 0.13)
            ) * (wobble_m / 3.0)
            v.co += n * (thickness_m + wob)
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        omesh = bpy.data.meshes.new(f"{src_obj.name}_OutlineMesh")
        bm.to_mesh(omesh)
        bm.free()
        omesh.polygons.foreach_set("use_smooth", [True] * len(omesh.polygons))
        omesh.materials.append(outline_mat)
        oobj = bpy.data.objects.new(f"{src_obj.name}_Outline", omesh)
        bpy.context.scene.collection.objects.link(oobj)
        # Copy TRS explicitly — matrix_world is still identity before depsgraph update!
        oobj.location = src_obj.location.copy()
        oobj.rotation_euler = src_obj.rotation_euler.copy()
        oobj.scale = src_obj.scale.copy()
        return oobj

    def box_part(
        name: str,
        size_wk: tuple[float, float, float],
        center_wk: tuple[float, float, float],
        mat: Any,
        bevel_m: float = 0.002,
        rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
        uv_scale: float = 2.0,
    ) -> Any:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        sx, sy, sz = (size_wk[0] * WK_M, size_wk[1] * WK_M, size_wk[2] * WK_M)
        bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
        if bevel_m > 0.0:
            bmesh.ops.bevel(
                bm,
                geom=list(bm.edges),
                offset=min(bevel_m, min(sx, sy, sz) * 0.18),
                segments=2,
                affect="EDGES",
                clamp_overlap=True,
            )
        uv_l = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            ax, ay, az = abs(f.normal.x), abs(f.normal.y), abs(f.normal.z)
            for loop in f.loops:
                co = loop.vert.co
                if az >= ax and az >= ay:
                    u, v = co.x * uv_scale, co.y * uv_scale
                elif ay >= ax:
                    u, v = co.x * uv_scale, co.z * uv_scale
                else:
                    u, v = co.y * uv_scale, co.z * uv_scale
                loop[uv_l].uv = (u + 0.5, v + 0.5)
        mesh = bpy.data.meshes.new(f"{name}Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (center_wk[0] * WK_M, center_wk[1] * WK_M, center_wk[2] * WK_M)
        obj.rotation_euler = rot_euler
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def cyl_part(
        name: str,
        radius_wk: float,
        height_wk: float,
        center_wk: tuple[float, float, float],
        mat: Any,
        segs: int = 18,
        rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Any:
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segs,
            radius1=radius_wk * WK_M,
            radius2=radius_wk * WK_M,
            depth=height_wk * WK_M,
        )
        uv_l = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for loop in f.loops:
                co = loop.vert.co
                ang = math.atan2(co.y, co.x) / math.tau + 0.5
                loop[uv_l].uv = (ang, co.z / max(1e-4, height_wk * WK_M) + 0.5)
        mesh = bpy.data.meshes.new(f"{name}Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (center_wk[0] * WK_M, center_wk[1] * WK_M, center_wk[2] * WK_M)
        obj.rotation_euler = rot_euler
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def join_and_skin_single(
        objs: list[Any], arm_obj: Any, bone_name: str, target_name: str
    ) -> Any:
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        if len(objs) > 1:
            bpy.ops.object.join()
        merged = bpy.context.active_object
        merged.name = target_name
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        vg = merged.vertex_groups.new(name=bone_name)
        vg.add(list(range(len(merged.data.vertices))), 1.0, "REPLACE")
        merged.parent = arm_obj
        mod = merged.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        return merged

    # ==================================================================
    # 1. Build & Export 2.5D Wax-Crayon Concert Grand Piano (`CrayonPiano.fbx`)
    # ==================================================================
    clear_scene()
    m_iv = make_mat("M_CrayonIvory", (0.97, 0.94, 0.88, 1.0), 0.72)
    m_eb = make_mat("M_CrayonEbony", (0.12, 0.11, 0.14, 1.0), 0.78)
    m_wd = make_mat("M_CrayonWood", (0.16, 0.13, 0.11, 1.0), 0.82)
    m_sc = make_mat("M_CrayonScore", (0.95, 0.92, 0.84, 1.0), 0.86)
    m_br = make_mat("M_CrayonBrass", (0.82, 0.64, 0.27, 1.0), 0.65)
    m_bn = make_mat("M_CrayonBench", (0.24, 0.19, 0.17, 1.0), 0.86)
    m_ol = make_mat("M_CrayonOutline", (0.09, 0.08, 0.07, 1.0), 1.0)
    m_felt = make_mat("M_CrayonFelt", (0.48, 0.06, 0.08, 1.0), 0.94)
    m_steel = make_mat("M_CrayonSteel", (0.78, 0.76, 0.72, 1.0), 0.28)

    key_specs = _build_piano_key_specs()

    # Create Piano Armature (89 bones: piano_root + 88 key_### + pedal_sustain)
    p_arm_d = bpy.data.armatures.new("PianoArmatureData")
    p_arm = bpy.data.objects.new("PianoArmature", p_arm_d)
    bpy.context.scene.collection.objects.link(p_arm)
    bpy.context.view_layer.objects.active = p_arm
    bpy.ops.object.mode_set(mode="EDIT")
    peb = p_arm_d.edit_bones
    b_root = peb.new("piano_root")
    b_root.head = Vector((0.0, 0.0, 0.0))
    b_root.tail = Vector((0.0, 0.0, 0.12))

    for sp in key_specs:
        bn = f"key_{sp['midi']:03d}"
        kb = peb.new(bn)
        kb.head = Vector((sp["center_x"] * WK_M, KEY_BACK_Y_WK * WK_M, sp["top_z"] * WK_M))
        kb.tail = Vector((sp["center_x"] * WK_M, (KEY_BACK_Y_WK - 2.0) * WK_M, sp["top_z"] * WK_M))
        kb.parent = b_root
        kb.use_connect = False

    b_ped = peb.new("pedal_sustain")
    b_ped.head = Vector((2.2 * WK_M, 10.5 * WK_M, (FLOOR_Z_WK + 4.4) * WK_M))
    b_ped.tail = Vector((2.2 * WK_M, 4.5 * WK_M, (FLOOR_Z_WK + 4.4) * WK_M))
    b_ped.parent = b_root
    b_ped.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    # Static grand piano case + bench + legs + lyre + propped lid + sheet music (skinned to piano_root)
    static_parts: list[Any] = []
    # Main keybed slab & cheek blocks
    static_parts.append(
        box_part("Keybed", (57.6, 10.6, 2.2), (0.0, 1.4, -1.85), m_wd, 0.004, uv_scale=1.6)
    )
    static_parts.append(
        box_part("CheekL", (2.6, 9.6, 3.8), (-27.6, 0.9, 0.9), m_wd, 0.005, uv_scale=1.8)
    )
    static_parts.append(
        box_part("CheekR", (2.6, 9.6, 3.8), (27.6, 0.9, 0.9), m_wd, 0.005, uv_scale=1.8)
    )
    static_parts.append(
        box_part("Fallboard", (53.2, 1.4, 3.8), (0.0, 4.0, 1.9), m_wd, 0.004, uv_scale=1.8)
    )
    static_parts.append(
        box_part("FrontLip", (57.6, 0.7, 1.1), (0.0, -3.55, -0.92), m_wd, 0.002, uv_scale=2.0)
    )
    # Classic crimson Steinway keybed felt rail tucked cleanly behind the 88 keys
    static_parts.append(
        box_part("KeybedFelt", (53.2, 0.42, 0.42), (0.0, 3.22, 0.62), m_felt, 0.001, uv_scale=4.0)
    )
    # Rear sculpted grand body rim
    rim_bm = bmesh.new()
    # Steinway D-inspired bentside outline (x, y in wk)
    rim_pts = [
        (-28.8, 3.8),
        (28.8, 3.8),
        (28.8, 17.5),
        (24.0, 26.5),
        (14.5, 36.0),
        (7.5, 48.0),
        (2.0, 56.5),
        (-9.5, 60.0),
        (-21.5, 55.0),
        (-28.8, 42.0),
    ]
    z_bot = -3.4 * WK_M
    z_top = 8.4 * WK_M
    bot_vs = [rim_bm.verts.new((px * WK_M, py * WK_M, z_bot)) for px, py in rim_pts]
    top_vs = [rim_bm.verts.new((px * WK_M, py * WK_M, z_top)) for px, py in rim_pts]
    n_rp = len(rim_pts)
    for i in range(n_rp):
        j = (i + 1) % n_rp
        rim_bm.faces.new([bot_vs[i], bot_vs[j], top_vs[j], top_vs[i]])
    rim_bm.faces.new(list(reversed(bot_vs)))
    rim_bm.faces.new(top_vs)
    bmesh.ops.recalc_face_normals(rim_bm, faces=rim_bm.faces)
    uv_r = rim_bm.loops.layers.uv.new("UVMap")
    for f in rim_bm.faces:
        ax, ay, az = abs(f.normal.x), abs(f.normal.y), abs(f.normal.z)
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_r].uv = (
                (co.x * 1.3 + 0.5, co.y * 1.3 + 0.5)
                if az > max(ax, ay)
                else (co.x * 1.2 + co.y * 0.8, co.z * 2.0 + 0.5)
            )
    rim_mesh = bpy.data.meshes.new("GrandRimMesh")
    rim_bm.to_mesh(rim_mesh)
    rim_bm.free()
    rim_mesh.materials.append(m_wd)
    rim_obj = bpy.data.objects.new("GrandRim", rim_mesh)
    bpy.context.scene.collection.objects.link(rim_obj)
    static_parts.append(rim_obj)

    # Curved upper & lower Steinway rim moldings along bentside contour
    cx_rim = sum(px for px, _ in rim_pts) / n_rp
    cy_rim = sum(py for _, py in rim_pts) / n_rp
    for mlabel, mz0, mz1, mexp in (
        ("GrandMoldTop", 7.85 * WK_M, 8.75 * WK_M, 1.028),
        ("GrandMoldBot", -3.75 * WK_M, -2.95 * WK_M, 1.028),
    ):
        mbm = bmesh.new()
        mpts = [
            (cx_rim + (px - cx_rim) * mexp, cy_rim + (py - cy_rim) * mexp) for px, py in rim_pts
        ]
        mb_vs = [mbm.verts.new((px * WK_M, py * WK_M, mz0)) for px, py in mpts]
        mt_vs = [mbm.verts.new((px * WK_M, py * WK_M, mz1)) for px, py in mpts]
        for i in range(n_rp):
            j = (i + 1) % n_rp
            mbm.faces.new([mb_vs[i], mb_vs[j], mt_vs[j], mt_vs[i]])
        mbm.faces.new(list(reversed(mb_vs)))
        mbm.faces.new(mt_vs)
        bmesh.ops.recalc_face_normals(mbm, faces=mbm.faces)
        uvm = mbm.loops.layers.uv.new("UVMap")
        for f in mbm.faces:
            for loop in f.loops:
                loop[uvm].uv = (loop.vert.co.x * 1.4 + 0.5, loop.vert.co.z * 2.2 + 0.5)
        mm = bpy.data.meshes.new(f"{mlabel}Mesh")
        mbm.to_mesh(mm)
        mbm.free()
        mm.materials.append(m_wd)
        mo = bpy.data.objects.new(mlabel, mm)
        bpy.context.scene.collection.objects.link(mo)
        static_parts.append(mo)

    # Golden cast-iron soundboard harp plate + raised radial structural struts + tuning pinblock + damper rail + 42 strings!
    harp_bm = bmesh.new()
    h_bot = [
        harp_bm.verts.new((px * 0.90 * WK_M, (py * 0.88 + 1.8) * WK_M, 8.45 * WK_M))
        for px, py in rim_pts
    ]
    h_top = [
        harp_bm.verts.new((px * 0.90 * WK_M, (py * 0.88 + 1.8) * WK_M, 8.85 * WK_M))
        for px, py in rim_pts
    ]
    for i in range(n_rp):
        j = (i + 1) % n_rp
        harp_bm.faces.new([h_bot[i], h_bot[j], h_top[j], h_top[i]])
    harp_bm.faces.new(h_top)
    bmesh.ops.recalc_face_normals(harp_bm, faces=harp_bm.faces)
    uv_h = harp_bm.loops.layers.uv.new("UVMap")
    for f in harp_bm.faces:
        for loop in f.loops:
            loop[uv_h].uv = (loop.vert.co.x * 1.6 + 0.5, loop.vert.co.y * 1.6 + 0.5)
    harp_mesh = bpy.data.meshes.new("HarpMesh")
    harp_bm.to_mesh(harp_mesh)
    harp_bm.free()
    harp_mesh.materials.append(m_br)
    harp_obj = bpy.data.objects.new("GrandHarp", harp_mesh)
    bpy.context.scene.collection.objects.link(harp_obj)
    static_parts.append(harp_obj)

    # Raised gilt cast-iron frame struts inside the open harp
    for s_idx, (x0, y0, x1, y1) in enumerate(
        (
            (-22.5, 9.0, -21.0, 48.0),
            (-11.0, 9.5, -9.5, 53.0),
            (1.5, 9.5, 3.0, 47.0),
            (14.0, 9.5, 19.5, 29.0),
            (-24.0, 22.0, 21.0, 18.0),
        )
    ):
        dx, dy = (x1 - x0), (y1 - y0)
        ln = math.hypot(dx, dy)
        ang = math.atan2(dy, dx) - math.pi / 2
        strut = box_part(
            f"HarpStrut_{s_idx}",
            (1.15, ln, 0.85),
            ((x0 + x1) * 0.5, (y0 + y1) * 0.5, 9.25),
            m_br,
            0.002,
            rot_euler=(0.0, 0.0, ang),
        )
        static_parts.append(strut)

    # Tuning pinblock bar + crimson felt damper rail
    static_parts.append(
        box_part("PinBlock", (50.0, 4.2, 0.65), (0.0, 8.2, 9.20), m_wd, 0.002, uv_scale=2.2)
    )
    static_parts.append(
        box_part("DamperFelt", (47.0, 1.4, 0.55), (-1.5, 14.5, 9.55), m_felt, 0.001, uv_scale=3.0)
    )

    # 42 angled diagonal brass (bass overstrung) & steel (tenor/treble) piano strings + tuning pins
    for si in range(28):
        u = si / 27.0
        sx0 = -23.0 + u * 45.0
        sy0 = 8.4
        sx1 = -21.0 + u * 42.5
        sy1 = 51.0 - (u**1.35) * 32.0
        dx, dy = (sx1 - sx0), (sy1 - sy0)
        ln = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        st = cyl_part(
            f"StringSteel_{si}",
            0.065,
            ln,
            ((sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, 9.38),
            m_steel,
            segs=6,
            rot_euler=(0.0, math.pi / 2, ang),
        )
        static_parts.append(st)
    for bi in range(14):
        u = bi / 13.0
        sx0 = -22.5 + u * 13.0
        sy0 = 9.0
        sx1 = -4.0 + u * 10.5
        sy1 = 49.0 - u * 10.0
        dx, dy = (sx1 - sx0), (sy1 - sy0)
        ln = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        st = cyl_part(
            f"StringBass_{bi}",
            0.105,
            ln,
            ((sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, 9.62),
            m_br,
            segs=6,
            rot_euler=(0.0, math.pi / 2, ang),
        )
        static_parts.append(st)
    # 2 rows of tiny brass tuning pins along pinblock
    for pi in range(24):
        px = -22.5 + (pi / 23.0) * 45.0
        for py in (7.4, 9.0):
            static_parts.append(
                cyl_part(f"TuningPin_{pi}_{py}", 0.16, 0.85, (px, py, 9.65), m_steel, segs=6)
            )

    # Propped angled lid pivoted along bass spine (-28.8 wk) + 2 brass lid hinges
    lid_bm = bmesh.new()
    lid_bot = [lid_bm.verts.new(((px + 28.8) * WK_M, py * WK_M, 0.0)) for px, py in rim_pts]
    lid_top = [lid_bm.verts.new(((px + 28.8) * WK_M, py * WK_M, 1.05 * WK_M)) for px, py in rim_pts]
    for i in range(n_rp):
        j = (i + 1) % n_rp
        lid_bm.faces.new([lid_bot[i], lid_bot[j], lid_top[j], lid_top[i]])
    lid_bm.faces.new(list(reversed(lid_bot)))
    lid_bm.faces.new(lid_top)
    bmesh.ops.recalc_face_normals(lid_bm, faces=lid_bm.faces)
    uv_l = lid_bm.loops.layers.uv.new("UVMap")
    for f in lid_bm.faces:
        for loop in f.loops:
            loop[uv_l].uv = (loop.vert.co.x * 1.2 + 0.1, loop.vert.co.y * 1.2 + 0.1)
    lid_mesh = bpy.data.meshes.new("GrandLidMesh")
    lid_bm.to_mesh(lid_mesh)
    lid_bm.free()
    lid_mesh.materials.append(m_wd)
    lid_obj = bpy.data.objects.new("GrandLid", lid_mesh)
    lid_obj.location = (-28.8 * WK_M, 0.0, 9.2 * WK_M)
    lid_obj.rotation_euler = (0.0, -0.50, 0.0)  # tilted open toward audience/right!
    bpy.context.scene.collection.objects.link(lid_obj)
    static_parts.append(lid_obj)
    for hy in (11.5, 34.0):
        static_parts.append(
            box_part(f"LidHinge_{hy}", (0.75, 2.4, 0.55), (-28.9, hy, 8.95), m_br, 0.001)
        )

    # Lid prop stick + brass tip cup
    static_parts.append(
        cyl_part(
            "LidProp", 0.42, 24.5, (19.5, 19.0, 20.5), m_wd, segs=12, rot_euler=(0.0, 0.25, 0.0)
        )
    )
    static_parts.append(cyl_part("LidPropCup", 0.58, 1.2, (16.4, 19.0, 8.95), m_br, segs=12))

    # Music stand, bottom ledge, side stays, & gently arched curled double-page sheet music!
    static_parts.append(
        box_part(
            "MusicDesk",
            (21.6, 0.72, 7.8),
            (0.0, 6.75, 13.30),
            m_wd,
            0.003,
            rot_euler=(-0.34, 0.0, 0.0),
            uv_scale=1.8,
        )
    )
    static_parts.append(
        box_part(
            "MusicLedge",
            (24.4, 2.0, 0.65),
            (0.0, 4.95, 9.25),
            m_wd,
            0.002,
            rot_euler=(-0.34, 0.0, 0.0),
            uv_scale=2.0,
        )
    )
    for sx_s in (-9.6, 9.6):
        static_parts.append(
            box_part(f"MusicStay_{sx_s}", (0.7, 3.0, 0.8), (sx_s, 7.6, 10.6), m_wd, 0.002)
        )
    # Gently arched double-page curled parchment with exact 0..1 UVs
    sc_bm = bmesh.new()
    sw, sh = 18.8 * WK_M * 0.5, 7.4 * WK_M * 0.5
    nx_p, nz_p = 18, 6
    pgrid: list[list[Any]] = []
    for iz in range(nz_p + 1):
        vz = iz / nz_p
        row = []
        for ix in range(nx_p + 1):
            ux = ix / nx_p
            px = (ux - 0.5) * 2.0 * sw
            pz = (vz - 0.5) * 2.0 * sh
            # Gentle spine dip at ux=0.5 + soft convex arch across left/right pages + subtle top corner curl
            page_u = abs(ux - 0.5) * 2.0
            arch_y = -math.sin(page_u * math.pi) * 0.007 - (page_u**2.4) * (vz**2.0) * 0.004
            row.append(sc_bm.verts.new((px, arch_y, pz)))
        pgrid.append(row)
    uv_sc = sc_bm.loops.layers.uv.new("UVMap")
    for iz in range(nz_p):
        for ix in range(nx_p):
            f = sc_bm.faces.new(
                [pgrid[iz][ix], pgrid[iz][ix + 1], pgrid[iz + 1][ix + 1], pgrid[iz + 1][ix]]
            )
            uvs = (
                (ix / nx_p, iz / nz_p),
                ((ix + 1) / nx_p, iz / nz_p),
                ((ix + 1) / nx_p, (iz + 1) / nz_p),
                (ix / nx_p, (iz + 1) / nz_p),
            )
            for lp, uvp in zip(f.loops, uvs, strict=True):
                lp[uv_sc].uv = uvp
    sc_mesh = bpy.data.meshes.new("SheetMusicMesh")
    sc_bm.to_mesh(sc_mesh)
    sc_bm.free()
    sc_mesh.polygons.foreach_set("use_smooth", [True] * len(sc_mesh.polygons))
    sc_mesh.materials.append(m_sc)
    sc_obj = bpy.data.objects.new("SheetMusic", sc_mesh)
    sc_obj.location = (0.0, 6.08 * WK_M, 13.15 * WK_M)
    sc_obj.rotation_euler = (-0.34, 0.0, 0.0)
    bpy.context.scene.collection.objects.link(sc_obj)
    static_parts.append(sc_obj)

    # 3 stepped tapered Steinway legs + square capital blocks + brass ferrules/casters + pedal lyre
    leg_h = 26.8
    leg_z = -3.4 - leg_h * 0.5
    for lx, ly in ((-23.5, 11.5), (23.5, 11.5), (-8.5, 51.0)):
        static_parts.append(box_part(f"LegCap_{lx}", (4.4, 4.4, 4.2), (lx, ly, -5.5), m_wd, 0.004))
        static_parts.append(cyl_part(f"LegRing_{lx}", 1.88, 1.4, (lx, ly, -8.2), m_wd, segs=16))
        # Tapered octagonal/round leg shaft
        lbm = bmesh.new()
        bmesh.ops.create_cone(
            lbm,
            cap_ends=True,
            cap_tris=False,
            segments=16,
            radius1=1.08 * WK_M,
            radius2=1.72 * WK_M,
            depth=20.0 * WK_M,
        )
        uvl = lbm.loops.layers.uv.new("UVMap")
        for f in lbm.faces:
            for loop in f.loops:
                co = loop.vert.co
                loop[uvl].uv = (math.atan2(co.y, co.x) / math.tau + 0.5, co.z * 2.2 + 0.5)
        lm = bpy.data.meshes.new(f"LegShaftMesh_{lx}")
        lbm.to_mesh(lm)
        lbm.free()
        lm.polygons.foreach_set("use_smooth", [True] * len(lm.polygons))
        lm.materials.append(m_wd)
        lo = bpy.data.objects.new(f"Leg_{lx}", lm)
        lo.location = (lx * WK_M, ly * WK_M, (leg_z - 1.6) * WK_M)
        bpy.context.scene.collection.objects.link(lo)
        static_parts.append(lo)
        static_parts.append(
            cyl_part(f"LegFerrule_{lx}", 1.16, 1.6, (lx, ly, FLOOR_Z_WK + 1.85), m_br, segs=14)
        )
        static_parts.append(
            cyl_part(f"Caster_{lx}", 1.12, 0.95, (lx, ly, FLOOR_Z_WK + 0.48), m_br, segs=12)
        )
    static_parts.append(
        box_part("LyreBox", (8.2, 2.2, 3.2), (0.0, 10.5, FLOOR_Z_WK + 4.4), m_wd, 0.003)
    )
    static_parts.append(cyl_part("LyreRodL", 0.45, 24.5, (-2.8, 10.5, -14.8), m_wd, segs=10))
    static_parts.append(cyl_part("LyreRodR", 0.45, 24.5, (2.8, 10.5, -14.8), m_wd, segs=10))
    static_parts.append(
        box_part("PedalSoft", (1.2, 5.2, 0.45), (-2.2, 7.6, FLOOR_Z_WK + 4.4), m_br, 0.002)
    )
    static_parts.append(
        box_part("PedalSost", (1.2, 5.2, 0.45), (0.0, 7.6, FLOOR_Z_WK + 4.4), m_br, 0.002)
    )

    # Tufted concert piano bench with cushioned skirt + brass height knobs
    static_parts.append(
        box_part(
            "BenchTop",
            (33.5, 14.5, 3.4),
            (0.0, RACCOON_BASE_Y_WK, BENCH_TOP_Z_WK - 1.7),
            m_bn,
            0.012,
            uv_scale=2.2,
        )
    )
    static_parts.append(
        box_part(
            "BenchFrame",
            (31.5, 12.8, 2.6),
            (0.0, RACCOON_BASE_Y_WK, BENCH_TOP_Z_WK - 4.4),
            m_wd,
            0.004,
            uv_scale=2.0,
        )
    )
    for sx_b in (-16.2, 16.2):
        static_parts.append(
            cyl_part(
                f"BenchKnob_{sx_b}",
                0.78,
                0.9,
                (sx_b, RACCOON_BASE_Y_WK, BENCH_TOP_Z_WK - 4.4),
                m_wd,
                segs=12,
                rot_euler=(0.0, math.pi / 2, 0.0),
            )
        )
    for bx in (-14.2, 14.2):
        for by in (RACCOON_BASE_Y_WK - 5.2, RACCOON_BASE_Y_WK + 5.2):
            static_parts.append(
                box_part(
                    f"BenchLeg_{bx}_{by}", (1.9, 1.9, 15.8), (bx, by, FLOOR_Z_WK + 7.9), m_wd, 0.003
                )
            )
            static_parts.append(
                cyl_part(
                    f"BenchFoot_{bx}_{by}", 0.96, 1.0, (bx, by, FLOOR_Z_WK + 0.5), m_br, segs=10
                )
            )

    # Add sketchy inverted-hull charcoal outlines (skip tiny strings/pins/hinges/felt/sheet music!)
    skip_outline_prefixes = (
        "SheetMusic",
        "GrandHarp",
        "StringSteel_",
        "StringBass_",
        "TuningPin_",
        "LidHinge_",
        "KeybedFelt",
        "DamperFelt",
        "HarpStrut_",
        "LegFerrule_",
        "LidPropCup",
        "BenchFoot_",
    )
    outlines_static: list[Any] = []
    for idx_s, part in enumerate(static_parts):
        if part.name.startswith(skip_outline_prefixes):
            continue
        thick = 0.0038 if part.name in ("GrandRim", "GrandLid", "Keybed", "BenchTop") else 0.0026
        outlines_static.append(
            add_inverted_outline(part, thick, m_ol, seed=idx_s + 1, wobble_m=0.0009)
        )

    static_obj = join_and_skin_single(
        static_parts + outlines_static, p_arm, "piano_root", "PianoStaticMesh"
    )

    # Sustain pedal (skinned to `pedal_sustain`)
    ped_sus = box_part("PedalSustain", (1.35, 5.8, 0.50), (2.2, 7.6, FLOOR_Z_WK + 4.4), m_br, 0.002)
    ped_ol = add_inverted_outline(ped_sus, 0.0022, m_ol, seed=99, wobble_m=0.0004)
    ped_obj = join_and_skin_single([ped_sus, ped_ol], p_arm, "pedal_sustain", "PedalSustainMesh")

    # Build ALL 88 individual keys + per-key inverted-hull outlines skinned to `key_###`
    key_meshes: list[Any] = []
    for sp in key_specs:
        is_blk = sp["is_black"]
        kmat = m_eb if is_blk else m_iv
        kcz = sp["top_z"] - sp["height"] * 0.5
        kobj = box_part(
            f"Key_{sp['midi']:03d}",
            (sp["width"], sp["length"], sp["height"]),
            (sp["center_x"], sp["center_y"], kcz),
            kmat,
            bevel_m=0.0016 if not is_blk else 0.0014,
            uv_scale=4.2 if not is_blk else 5.5,
        )
        # Slightly bolder crisp charcoal key border!
        kol = add_inverted_outline(
            kobj,
            0.0010 if not is_blk else 0.0012,
            m_ol,
            seed=sp["midi"],
            wobble_m=0.00020,
        )
        key_meshes.append((f"key_{sp['midi']:03d}", kobj))
        key_meshes.append((f"key_{sp['midi']:03d}", kol))

    # Merge all 88 keys + their outlines into ONE SkeletalMesh (`PianoKeysMesh`) with exact per-key vertex groups
    bpy.ops.object.select_all(action="DESELECT")
    key_vgroup_ranges: list[tuple[str, int, int]] = []
    # Assign vertex groups BEFORE joining so Blender merges vertex groups cleanly by name!
    for bn, ko in key_meshes:
        vg = ko.vertex_groups.new(name=bn)
        vg.add(list(range(len(ko.data.vertices))), 1.0, "REPLACE")
        ko.select_set(True)
    bpy.context.view_layer.objects.active = key_meshes[0][1]
    bpy.ops.object.join()
    keys_merged = bpy.context.active_object
    keys_merged.name = "PianoKeysMesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    keys_merged.parent = p_arm
    kmod = keys_merged.modifiers.new("Armature", "ARMATURE")
    kmod.object = p_arm
    del key_vgroup_ranges

    # Export CrayonPiano.fbx
    piano_fbx = OUT_DIR / "CrayonPiano.fbx"
    bpy.ops.object.select_all(action="DESELECT")
    for o in (p_arm, static_obj, ped_obj, keys_merged):
        o.select_set(True)
    bpy.context.view_layer.objects.active = p_arm
    bpy.ops.export_scene.fbx(
        filepath=str(piano_fbx),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=False,
        axis_forward="-Y",
        axis_up="Z",
        apply_scale_options="FBX_SCALE_ALL",
        mesh_smooth_type="FACE",
    )
    piano_bones_count = len(p_arm.data.bones)
    print(
        f"[Assets] Exported {piano_fbx} ({piano_fbx.stat().st_size} bytes, bones={piano_bones_count})"
    )

    # ==================================================================
    # 2. Build & Export Cute Furry 3D Raccoon (`RaccoonBody.fbx` + Groom `.abc`s)
    # ==================================================================
    clear_scene()
    m_tux = make_mat("M_TuxNavy", (0.048, 0.062, 0.118, 1.0), 0.72)
    m_satin = make_mat("M_TuxSatin", (0.065, 0.072, 0.095, 1.0), 0.24)
    m_shirt = make_mat("M_ShirtIvory", (0.94, 0.91, 0.85, 1.0), 0.65)
    m_bow = make_mat("M_BowTie", (0.38, 0.048, 0.068, 1.0), 0.36)
    m_rbrass = make_mat("M_Brass", (0.85, 0.68, 0.30, 1.0), 0.25)
    m_shoe = make_mat("M_ShoeBlack", (0.025, 0.025, 0.028, 1.0), 0.14)
    m_head_skin = make_mat("M_RaccoonHeadSkin", (0.48, 0.40, 0.33, 1.0), 0.82)
    m_ear_skin = make_mat("M_RaccoonEarSkin", (0.22, 0.17, 0.15, 1.0), 0.82)
    m_tail_skin = make_mat("M_RaccoonTailSkin", (0.30, 0.26, 0.22, 1.0), 0.84)
    m_iris = make_mat("M_EyeIris", (0.08, 0.032, 0.010, 1.0), 0.03)
    m_pupil = make_mat("M_EyePupil", (0.005, 0.004, 0.004, 1.0), 0.02)
    m_glint = make_mat("M_EyeGlint", (1.0, 0.98, 0.94, 1.0), 0.05)
    m_cornea = make_mat("M_EyeCornea", (0.98, 0.99, 1.0, 1.0), 0.01)
    m_nose = make_mat("M_Nose", (0.018, 0.015, 0.015, 1.0), 0.12)
    m_eyelid = make_mat("M_Eyelid", (0.038, 0.032, 0.029, 1.0), 0.72)
    m_whisker = make_mat("M_Whisker", (0.94, 0.91, 0.85, 1.0), 0.38)

    def r_bl(rx: float, ry: float, rz: float) -> Vector:
        return Vector((rx * WK_M, (RACCOON_BASE_Y_WK + ry) * WK_M, (BENCH_TOP_Z_WK + rz) * WK_M))

    # Build clean 25-bone RaccoonArmature (matches MetaHuman seated arm span!)
    r_arm_d = bpy.data.armatures.new("RaccoonArmatureData")
    r_arm = bpy.data.objects.new("RaccoonArmature", r_arm_d)
    bpy.context.scene.collection.objects.link(r_arm)
    bpy.context.view_layer.objects.active = r_arm
    bpy.ops.object.mode_set(mode="EDIT")
    reb = r_arm_d.edit_bones

    # Shared landmarks saved to export_manifest.json for exact UE5 solver synchronization!
    bone_defs_wk: list[
        tuple[str, tuple[float, float, float], tuple[float, float, float], str | None]
    ] = [
        ("pelvis", (0.0, 0.0, 1.4), (0.0, 0.0, 5.6), None),
        ("spine_lower", (0.0, 0.0, 5.6), (0.0, 0.2, 10.6), "pelvis"),
        ("spine_upper", (0.0, 0.2, 10.6), (0.0, 0.4, 15.6), "spine_lower"),
        ("chest", (0.0, 0.4, 15.6), (0.0, 0.5, 19.6), "spine_upper"),
        ("neck", (0.0, 0.5, 19.6), (0.0, 0.55, 21.2), "chest"),
        ("head", (0.0, 0.55, 21.2), (0.0, 0.85, 29.0), "neck"),
        ("ear_l", (-4.0, 0.30, 29.0), (-4.7, 0.25, 32.8), "head"),
        ("ear_r", (4.0, 0.30, 29.0), (4.7, 0.25, 32.8), "head"),
        ("eyelid_l", (-2.05, 4.15, 25.3), (-2.05, 5.2, 25.3), "head"),
        ("eyelid_r", (2.05, 4.15, 25.3), (2.05, 5.2, 25.3), "head"),
        ("tail_01", (0.0, -4.6, 1.8), (0.0, -8.8, 5.8), "pelvis"),
        ("tail_02", (0.0, -8.8, 5.8), (0.0, -13.2, 11.4), "tail_01"),
        ("tail_03", (0.0, -13.2, 11.4), (0.0, -16.8, 17.6), "tail_02"),
    ]
    for sgn, sf in ((-1.0, "l"), (1.0, "r")):
        bone_defs_wk.extend(
            [
                (f"clavicle_{sf}", (sgn * 1.8, 0.4, 17.8), (sgn * 6.9, 0.4, 17.8), "chest"),
                (f"upperarm_{sf}", (sgn * 6.9, 0.4, 17.8), (sgn * 8.4, 5.4, 8.6), f"clavicle_{sf}"),
                (f"lowerarm_{sf}", (sgn * 8.4, 5.4, 8.6), (sgn * 7.0, 14.8, 9.6), f"upperarm_{sf}"),
                (f"thigh_{sf}", (sgn * 3.1, 0.8, 2.0), (sgn * 3.8, 9.8, 1.1), "pelvis"),
                (f"shin_{sf}", (sgn * 3.8, 9.8, 1.1), (sgn * 3.8, 12.0, -17.6), f"thigh_{sf}"),
                (f"foot_{sf}", (sgn * 3.8, 12.0, -17.6), (sgn * 3.8, 17.6, -18.8), f"shin_{sf}"),
            ]
        )

    raccoon_bone_meta: dict[str, Any] = {}
    for bn, h_wk, t_wk, par in bone_defs_wk:
        b = reb.new(bn)
        b.head = r_bl(*h_wk)
        b.tail = r_bl(*t_wk)
        if par is not None:
            b.parent = reb[par]
            b.use_connect = False
        raccoon_bone_meta[bn] = {
            "parent": par,
            "head_m": [round(float(x), 5) for x in b.head],
            "tail_m": [round(float(x), 5) for x in b.tail],
        }
    bpy.ops.object.mode_set(mode="OBJECT")

    def finalize_skinned(obj: Any, weights_per_vert: list[dict[str, float]]) -> Any:
        vgs: dict[str, Any] = {}
        for vi, wd in enumerate(weights_per_vert):
            tot = sum(wd.values())
            if tot <= 1e-6:
                continue
            for bn, wv in wd.items():
                if wv <= 1e-4:
                    continue
                if bn not in vgs:
                    vgs[bn] = obj.vertex_groups.new(name=bn)
                vgs[bn].add([vi], wv / tot, "REPLACE")
        obj.parent = r_arm
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = r_arm
        return obj

    def assign_front_sph_uv(mesh: Any) -> None:
        uv_l = mesh.uv_layers.new(name="UVMap") if not mesh.uv_layers else mesh.uv_layers[0]
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                d = co.normalized()
                u = math.atan2(d.x, d.y) / math.tau + 0.5
                v = math.asin(max(-1.0, min(1.0, d.z))) / math.pi + 0.5
                uv_l.data[li].uv = (u, v)

    # --- Sculpted Tuxedo Torso & Shirt Bib ---
    torso_bm = bmesh.new()
    n_tr, n_ta = 48, 72
    t_grid: list[list[Any]] = []
    t_weights: list[dict[str, float]] = []
    for i in range(n_tr + 1):
        zn = i / n_tr
        rz = -0.4 + zn * 20.4
        broad = 0.80 + 0.36 * _smoothstep(0.18, 0.86, zn)
        waist = 1.0 - 0.16 * math.exp(-(((zn - 0.38) / 0.20) ** 2))
        pad = 0.82 * math.exp(-(((zn - 0.88) / 0.10) ** 2))
        collar_t = 1.0 - 0.44 * _smoothstep(0.89, 1.0, zn)
        row = []
        for j in range(n_ta):
            ang = (j / n_ta) * math.tau
            ca, sa = math.cos(ang), math.sin(ang)
            rx = (7.25 * broad * waist + pad * (abs(ca) ** 2.0)) * collar_t
            ry = (4.68 * (0.94 + 0.08 * _smoothstep(0.25, 0.85, zn)) * waist) * collar_t
            co = r_bl(ca * rx, sa * ry + 0.42 * _smoothstep(0.30, 0.95, zn), rz)
            row.append(torso_bm.verts.new(co))
            t_weights.append(
                {
                    "pelvis": max(0.0, 1.0 - _smoothstep(2.0, 7.6, rz)),
                    "spine_lower": _smoothstep(2.0, 6.2, rz) * (1.0 - _smoothstep(8.2, 12.6, rz)),
                    "spine_upper": _smoothstep(7.4, 11.4, rz) * (1.0 - _smoothstep(13.6, 17.4, rz)),
                    "chest": _smoothstep(12.2, 16.6, rz),
                }
            )
        t_grid.append(row)
    uv_tj = torso_bm.loops.layers.uv.new("UVMap")
    for i in range(n_tr):
        for j in range(n_ta):
            jn = (j + 1) % n_ta
            f = torso_bm.faces.new(
                [t_grid[i][j], t_grid[i][jn], t_grid[i + 1][jn], t_grid[i + 1][j]]
            )
            f.material_index = 0
            for lp in f.loops:
                lp[uv_tj].uv = ((j / n_ta) * 3.0, (i / n_tr) * 2.2)
    bmesh.ops.recalc_face_normals(torso_bm, faces=torso_bm.faces)
    t_mesh = bpy.data.meshes.new("TuxedoTorsoMesh")
    torso_bm.to_mesh(t_mesh)
    torso_bm.free()
    t_mesh.polygons.foreach_set("use_smooth", [True] * len(t_mesh.polygons))
    t_mesh.materials.append(m_tux)
    torso_obj = bpy.data.objects.new("RaccoonTuxedo", t_mesh)
    bpy.context.scene.collection.objects.link(torso_obj)
    finalize_skinned(torso_obj, t_weights)

    # Helper matching outer chest surface radius at (rz, ang_x_ratio)
    def _torso_front_pt(x_wk: float, rz: float, out_m: float = 0.0) -> Vector:
        zn = _clamp01((rz + 0.4) / 20.4)
        broad = 0.80 + 0.36 * _smoothstep(0.18, 0.86, zn)
        waist = 1.0 - 0.16 * math.exp(-(((zn - 0.38) / 0.20) ** 2))
        pad = 0.82 * math.exp(-(((zn - 0.88) / 0.10) ** 2))
        collar_t = 1.0 - 0.44 * _smoothstep(0.89, 1.0, zn)
        rx_b = max(1e-3, (7.25 * broad * waist + pad * 0.1) * collar_t)
        ry_b = (4.68 * (0.94 + 0.08 * _smoothstep(0.25, 0.85, zn)) * waist) * collar_t
        ca = max(-0.96, min(0.96, x_wk / rx_b))
        sa = math.sqrt(max(0.0, 1.0 - ca * ca))
        p = r_bl(x_wk, sa * ry_b + 0.42 * _smoothstep(0.30, 0.95, zn), rz)
        p.y += out_m
        return p

    # Separate smooth pleated ivory shirt V-bib (ZERO stair-stepping!)
    sb_bm = bmesh.new()
    n_sr_b, n_sc_b = 22, 16
    sb_grid: list[list[Any]] = []
    sb_w: list[dict[str, float]] = []
    for ir in range(n_sr_b + 1):
        t = ir / n_sr_b
        rz = 6.2 + t * 13.4
        half_w = 0.32 + 2.55 * (t**0.92)
        row = []
        for ic in range(n_sc_b + 1):
            u = (ic / n_sc_b) * 2.0 - 1.0
            # Subtle tailored vertical tuxedo pleats!
            pleat = math.sin(u * math.pi * 6.0) * 0.0014 * (1.0 - abs(u) * 0.4)
            pt = _torso_front_pt(u * half_w, rz, out_m=0.0038 + pleat)
            row.append(sb_bm.verts.new(pt))
            sb_w.append(
                {
                    "spine_lower": max(0.0, 1.0 - _smoothstep(7.0, 11.2, rz)),
                    "spine_upper": _smoothstep(7.0, 11.0, rz) * (1.0 - _smoothstep(13.2, 17.0, rz)),
                    "chest": _smoothstep(12.2, 16.4, rz),
                }
            )
        sb_grid.append(row)
    for ir in range(n_sr_b):
        for ic in range(n_sc_b):
            sb_bm.faces.new(
                [sb_grid[ir][ic], sb_grid[ir][ic + 1], sb_grid[ir + 1][ic + 1], sb_grid[ir + 1][ic]]
            )
    bmesh.ops.solidify(sb_bm, geom=list(sb_bm.faces), thickness=0.003)
    sb_w = sb_w + sb_w
    bmesh.ops.recalc_face_normals(sb_bm, faces=sb_bm.faces)
    sb_mesh = bpy.data.meshes.new("ShirtBibMesh")
    sb_bm.to_mesh(sb_mesh)
    sb_bm.free()
    sb_mesh.polygons.foreach_set("use_smooth", [True] * len(sb_mesh.polygons))
    sb_mesh.materials.append(m_shirt)
    shirt_bib_obj = bpy.data.objects.new("RaccoonShirtBib", sb_mesh)
    bpy.context.scene.collection.objects.link(shirt_bib_obj)
    finalize_skinned(shirt_bib_obj, sb_w)

    # 2 tiny brass tuxedo shirt studs down the shirt bib center
    stud_objs: list[Any] = []
    for rz_st in (11.2, 14.4):
        sp_loc = _torso_front_pt(0.0, rz_st, out_m=0.0072)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=12, ring_count=8, radius=0.22 * WK_M, location=sp_loc
        )
        so = bpy.context.active_object
        so.name = f"ShirtStud_{rz_st}"
        so.data.materials.append(m_rbrass)
        finalize_skinned(so, [{"chest": 1.0}] * len(so.data.vertices))
        stud_objs.append(so)

    # Separate crisp beveled 3D peaked satin lapels hugging the tuxedo V-opening!
    lapel_objs: list[Any] = []
    for sgn, sf in ((-1.0, "l"), (1.0, "r")):
        lp_bm = bmesh.new()
        n_lr = 24
        l_grid: list[list[Any]] = []
        l_w: list[dict[str, float]] = []
        for ir in range(n_lr + 1):
            t = ir / n_lr
            rz = 6.0 + t * 13.8
            x_in = sgn * (0.28 + 2.45 * (t**0.92))
            # Sweeps wider at peaked upper lapel (t ~ 0.72), then tucks into collar!
            w_lap = 0.55 + 1.45 * math.sin(min(1.0, t * 1.15) * math.pi * 0.85)
            if t > 0.72:
                w_lap += 0.35 * math.sin(((t - 0.72) / 0.28) * math.pi)
            x_out = x_in + sgn * w_lap
            row = []
            for ic in range(5):
                u = ic / 4.0
                xm = x_in + (x_out - x_in) * u
                # Gentle arched silk sheen profile sitting cleanly proud of both shirt & velvet jacket
                arch = 0.0056 + math.sin(u * math.pi) * 0.0030
                row.append(lp_bm.verts.new(_torso_front_pt(xm, rz, out_m=arch)))
                l_w.append(
                    {
                        "spine_lower": max(0.0, 1.0 - _smoothstep(7.0, 11.2, rz)),
                        "spine_upper": _smoothstep(7.0, 11.0, rz)
                        * (1.0 - _smoothstep(13.2, 17.0, rz)),
                        "chest": _smoothstep(12.2, 16.4, rz),
                    }
                )
            l_grid.append(row)
        for ir in range(n_lr):
            for ic in range(4):
                vs = [
                    l_grid[ir][ic],
                    l_grid[ir][ic + 1],
                    l_grid[ir + 1][ic + 1],
                    l_grid[ir + 1][ic],
                ]
                lp_bm.faces.new(vs if sgn > 0 else list(reversed(vs)))
        bmesh.ops.solidify(lp_bm, geom=list(lp_bm.faces), thickness=0.0045)
        l_w = l_w + l_w
        bmesh.ops.recalc_face_normals(lp_bm, faces=lp_bm.faces)
        lpm = bpy.data.meshes.new(f"LapelMesh_{sf}")
        lp_bm.to_mesh(lpm)
        lp_bm.free()
        lpm.polygons.foreach_set("use_smooth", [True] * len(lpm.polygons))
        lpm.materials.append(m_satin)
        lpo = bpy.data.objects.new(f"RaccoonLapel_{sf}", lpm)
        bpy.context.scene.collection.objects.link(lpo)
        finalize_skinned(lpo, l_w)
        lapel_objs.append(lpo)

    # Folded ivory silk pocket square on left chest
    ps_loc = _torso_front_pt(3.85, 13.8, out_m=0.0065)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=ps_loc)
    pocket_sq_obj = bpy.context.active_object
    pocket_sq_obj.name = "RaccoonPocketSquare"
    pocket_sq_obj.scale = (1.15 * WK_M, 0.22 * WK_M, 0.82 * WK_M)
    pocket_sq_obj.rotation_euler = (-0.08, 0.14, 0.28)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    pocket_sq_obj.data.materials.append(m_shirt)
    finalize_skinned(pocket_sq_obj, [{"chest": 1.0}] * len(pocket_sq_obj.data.vertices))
    tux_extra_objs: list[Any] = [shirt_bib_obj, pocket_sq_obj, *lapel_objs, *stud_objs]

    # Peaked jacket tails flaring gently behind bench
    tail_bm = bmesh.new()
    for sgn in (-1.0, 1.0):
        t_pts = [
            (sgn * 0.25, -4.4, 2.0),
            (sgn * 4.8, -3.5, 2.0),
            (sgn * 5.2, -5.6, -4.5),
            (sgn * 0.45, -6.5, -5.2),
            (sgn * 4.4, -7.8, -12.0),
            (sgn * 0.75, -8.5, -13.0),
        ]
        vs = [tail_bm.verts.new(r_bl(*p)) for p in t_pts]
        tail_bm.faces.new([vs[0], vs[1], vs[2], vs[3]])
        tail_bm.faces.new([vs[3], vs[2], vs[4], vs[5]])
    bmesh.ops.solidify(tail_bm, geom=list(tail_bm.faces), thickness=0.35 * WK_M)
    bmesh.ops.recalc_face_normals(tail_bm, faces=tail_bm.faces)
    jt_mesh = bpy.data.meshes.new("JacketTailsMesh")
    tail_bm.to_mesh(jt_mesh)
    tail_bm.free()
    jt_mesh.polygons.foreach_set("use_smooth", [True] * len(jt_mesh.polygons))
    jt_mesh.materials.append(m_tux)
    jt_obj = bpy.data.objects.new("JacketTails", jt_mesh)
    bpy.context.scene.collection.objects.link(jt_obj)
    finalize_skinned(jt_obj, [{"pelvis": 1.0}] * len(jt_mesh.vertices))

    # Smooth claret-burgundy butterfly bow tie at collar
    bow_parts = []
    for sgn in (-1.0, 1.0):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=24,
            ring_count=16,
            radius=1.0,
            location=r_bl(sgn * 1.15, 4.35, 19.35),
        )
        bw = bpy.context.active_object
        bw.name = f"BowWing_{'l' if sgn < 0 else 'r'}"
        bw.scale = (1.12 * WK_M, 0.28 * WK_M, 0.66 * WK_M)
        bw.rotation_euler = (0.0, sgn * 0.14, sgn * -0.18)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        for v in bw.data.vertices:
            pinch = 0.45 + 0.62 * _clamp01(abs(v.co.x) / (1.05 * WK_M))
            v.co.z *= pinch
        bw.data.polygons.foreach_set("use_smooth", [True] * len(bw.data.polygons))
        bw.data.materials.append(m_bow)
        bow_parts.append(bw)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=20,
        ring_count=14,
        radius=1.0,
        location=r_bl(0.0, 4.50, 19.35),
    )
    bk = bpy.context.active_object
    bk.name = "BowKnot"
    bk.scale = (0.44 * WK_M, 0.34 * WK_M, 0.42 * WK_M)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bk.data.polygons.foreach_set("use_smooth", [True] * len(bk.data.polygons))
    bk.data.materials.append(m_bow)
    bow_parts.append(bk)
    bow_obj = join_and_skin_single(bow_parts, r_arm, "chest", "RaccoonBowTie")

    # Sculpted sleeved arms + open French white dress-shirt cuffs (hollow rings hugging MetaHuman forearms!)
    sleeve_objs: list[Any] = []
    for sgn, sf in ((-1.0, "l"), (1.0, "r")):
        p_root = r_bl(sgn * 4.5, 0.4, 17.6)
        p_sh = r_bl(sgn * 6.9, 0.4, 17.8)
        p_el = r_bl(sgn * 8.4, 5.4, 8.6)
        p_wr = r_bl(sgn * 7.0, 14.8, 9.6)
        # Sleeve ends ~3.2 wk behind wrist so crisp white French shirt cuff extends gracefully over MetaHuman forearm
        p_cuff_end = p_wr + (p_el - p_wr).normalized() * (1.2 * WK_M)
        ctrl = [p_root, p_sh, p_sh.lerp(p_el, 0.52), p_el, p_el.lerp(p_cuff_end, 0.5), p_cuff_end]

        def _bs(t: float, cc: list[Vector] = ctrl) -> Vector:
            pts = list(cc)
            while len(pts) > 1:
                pts = [pts[k].lerp(pts[k + 1], t) for k in range(len(pts) - 1)]
            return pts[0]

        s_bm = bmesh.new()
        n_sr, n_sa = 40, 32
        samples = [_bs(i / n_sr) for i in range(n_sr + 1)]
        prev_t = (samples[1] - samples[0]).normalized()
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(prev_t.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        norm = prev_t.cross(up_ref).normalized()
        binorm = prev_t.cross(norm).normalized()
        s_grid: list[list[Any]] = []
        s_w: list[dict[str, float]] = []
        for i in range(n_sr + 1):
            t = i / n_sr
            tan = (samples[min(n_sr, i + 1)] - samples[max(0, i - 1)]).normalized()
            if i > 0:
                rq = prev_t.rotation_difference(tan)
                norm = (rq @ norm).normalized()
                binorm = tan.cross(norm).normalized()
                prev_t = tan
            # Taper from plush shoulder to widened open French cuff so MetaHuman forearms never graze!
            rx = (2.70 + (2.38 - 2.70) * _smoothstep(0.08, 0.96, t)) * WK_M
            ry = (2.80 + (2.24 - 2.80) * _smoothstep(0.08, 0.96, t)) * WK_M
            # Subtle organic wool sleeve crease folds around inner elbow (zero cuff distortion)
            fold = (
                math.exp(-(((t - 0.46) / 0.12) ** 2)) * 0.0022 * (1.0 - _smoothstep(0.68, 0.85, t))
            )
            row = []
            for j in range(n_sa):
                ang = (j / n_sa) * math.tau
                ripple = fold * math.sin(t * 28.0 + ang * 2.0)
                pt = (
                    samples[i]
                    + norm * (math.cos(ang) * (rx + ripple))
                    + binorm * (math.sin(ang) * (ry + ripple))
                )
                row.append(s_bm.verts.new(pt))
                s_w.append(
                    {
                        "chest": max(0.0, 1.0 - _smoothstep(0.0, 0.16, t)) * 0.5,
                        f"clavicle_{sf}": _smoothstep(0.0, 0.08, t)
                        * (1.0 - _smoothstep(0.10, 0.28, t)),
                        f"upperarm_{sf}": _smoothstep(0.06, 0.22, t)
                        * (1.0 - _smoothstep(0.32, 0.66, t)),
                        f"lowerarm_{sf}": _smoothstep(0.32, 0.66, t),
                    }
                )
            s_grid.append(row)
        uv_sl = s_bm.loops.layers.uv.new("UVMap")
        for i in range(n_sr):
            for j in range(n_sa):
                jn = (j + 1) % n_sa
                f = s_bm.faces.new(
                    [s_grid[i][j], s_grid[i][jn], s_grid[i + 1][jn], s_grid[i + 1][j]]
                )
                # Last 3 rings = crisp ivory French dress-shirt cuff!
                f.material_index = 1 if i >= n_sr - 3 else 0
                for lp in f.loops:
                    lp[uv_sl].uv = ((j / n_sa) * 2.0, (i / n_sr) * 2.4)
        bmesh.ops.solidify(s_bm, geom=list(s_bm.faces), thickness=0.004)
        # Re-pad weights for solidified inner vertices
        s_w = s_w + s_w
        bmesh.ops.recalc_face_normals(s_bm, faces=s_bm.faces)
        smesh = bpy.data.meshes.new(f"RaccoonSleeveMesh_{sf}")
        s_bm.to_mesh(smesh)
        s_bm.free()
        smesh.polygons.foreach_set("use_smooth", [True] * len(smesh.polygons))
        smesh.materials.append(m_tux)
        smesh.materials.append(m_shirt)
        sobj = bpy.data.objects.new(f"RaccoonSleeve_{sf}", smesh)
        bpy.context.scene.collection.objects.link(sobj)
        finalize_skinned(sobj, s_w)
        sleeve_objs.append(sobj)

        # Tiny brass French cufflink on outer cuff edge
        cl_loc = samples[n_sr - 1] + norm * (sgn * 2.26 * WK_M)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=12, ring_count=8, radius=0.28 * WK_M, location=cl_loc
        )
        cl = bpy.context.active_object
        cl.name = f"Cufflink_{sf}"
        cl.data.materials.append(m_rbrass)
        finalize_skinned(cl, [{f"lowerarm_{sf}": 1.0}] * len(cl.data.vertices))
        sleeve_objs.append(cl)

    # Seated Tuxedo Trousers & glossy shoes
    leg_objs: list[Any] = []
    for sgn, sf in ((-1.0, "l"), (1.0, "r")):
        thigh = cyl_part(
            f"Thigh_{sf}",
            2.25,
            9.8,
            (sgn * 3.5, RACCOON_BASE_Y_WK + 5.2, BENCH_TOP_Z_WK + 1.5),
            m_tux,
            segs=18,
            rot_euler=(math.pi / 2 + 0.09, 0.0, sgn * -0.07),
        )
        shin = cyl_part(
            f"Shin_{sf}",
            1.85,
            18.8,
            (sgn * 3.8, RACCOON_BASE_Y_WK + 10.9, BENCH_TOP_Z_WK - 8.2),
            m_tux,
            segs=18,
            rot_euler=(0.12, 0.0, 0.0),
        )
        shoe = box_part(
            f"Shoe_{sf}",
            (2.9, 6.2, 2.0),
            (sgn * 3.8, RACCOON_BASE_Y_WK + 14.5, FLOOR_Z_WK + 1.05),
            m_shoe,
            0.012,
        )
        leg_objs.append(join_and_skin_single([thigh], r_arm, f"thigh_{sf}", f"RaccoonThigh_{sf}"))
        leg_objs.append(join_and_skin_single([shin], r_arm, f"shin_{sf}", f"RaccoonShin_{sf}"))
        leg_objs.append(join_and_skin_single([shoe], r_arm, f"foot_{sf}", f"RaccoonShoe_{sf}"))

    # --- Raccoon Head (Phase 2 Hunyuan3D-2mv Hero Sculpt when available, else procedural) ---
    hunyuan_glb = OUT_DIR / "raccoon_head_hunyuan.glb"
    hunyuan_meta_path = OUT_DIR / "raccoon_head_hunyuan_meta.json"
    use_hunyuan = hunyuan_glb.exists() and hunyuan_meta_path.exists()
    head_origin_m = r_bl(0.0, 0.55, 23.1 if use_hunyuan else 25.0)
    tail_origin_m = r_bl(0.0, -4.6, 1.8)

    # Neck ruff sphere (skinned to `neck`) tucked inside collar bridging cleanly into sculpted neck
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=28,
        ring_count=18,
        radius=1.0,
        location=r_bl(0.0, 0.45, 19.6 if use_hunyuan else 20.6),
    )
    neck_obj = bpy.context.active_object
    neck_obj.name = "RaccoonNeckRuff"
    neck_obj.scale = (
        (2.45 * WK_M, 2.20 * WK_M, 1.65 * WK_M)
        if use_hunyuan
        else (3.4 * WK_M, 2.9 * WK_M, 2.3 * WK_M)
    )
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_front_sph_uv(neck_obj.data)
    neck_obj.data.polygons.foreach_set("use_smooth", [True] * len(neck_obj.data.polygons))
    neck_obj.data.materials.append(m_head_skin if use_hunyuan else m_shirt)
    finalize_skinned(neck_obj, [{"neck": 1.0}] * len(neck_obj.data.vertices))

    # Helper used for procedural fallback
    def sculpt_head_local(d: Vector) -> Vector:
        x, y, z = d.x, d.y, d.z
        sx, sy, sz = x * 5.25, y * 4.45, z * 4.40
        cheek_l = _gauss((sx + 3.85) ** 2 + (sy - 0.55) ** 2 + (sz + 1.05) ** 2, 2.35)
        cheek_r = _gauss((sx - 3.85) ** 2 + (sy - 0.55) ** 2 + (sz + 1.05) ** 2, 2.35)
        sx += (cheek_r - cheek_l) * 2.35
        sz -= (cheek_l + cheek_r) * 0.30
        crown = _gauss(sx * sx * 1.1 + (sy - 0.25) ** 2 * 1.2 + (sz - 4.1) ** 2, 1.4)
        sz += crown * 0.52
        sock_l = _gauss((sx + 2.05) ** 2 + (sz - 0.45) ** 2 * 1.2, 1.15) * _clamp01(
            (sy - 1.2) / 2.2
        )
        sock_r = _gauss((sx - 2.05) ** 2 + (sz - 0.45) ** 2 * 1.2, 1.15) * _clamp01(
            (sy - 1.2) / 2.2
        )
        sy -= (sock_l + sock_r) * 0.36
        brow = _gauss(sx * sx * 0.35 + (sz - 1.58) ** 2 * 1.6, 1.15) * _clamp01((sy - 1.2) / 2.2)
        sy += brow * 0.38
        muzzle = _gauss(sx * sx * 0.90 + (sz + 1.12) ** 2 * 1.12, 1.88) * _clamp01((sy - 0.8) / 2.8)
        sy += muzzle * 1.58
        sz -= muzzle * 0.22
        chin = _gauss(sx * sx + (sz + 2.30) ** 2, 1.38) * _clamp01((sy - 1.4) / 2.4)
        sy += chin * 0.50
        return Vector((sx * WK_M, sy * WK_M, sz * WK_M))

    hunyuan_meta: dict[str, Any] | None = None
    head_vcols_np: Any = None
    if use_hunyuan:
        import numpy as np

        hunyuan_meta = json.loads(hunyuan_meta_path.read_text(encoding="utf-8"))
        prev_objs = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(hunyuan_glb))
        new_objs = [o for o in bpy.data.objects if o not in prev_objs]
        mesh_objs = [o for o in new_objs if o.type == "MESH"]
        if not mesh_objs:
            raise RuntimeError(f"No mesh imported from {hunyuan_glb}")
        head_obj = mesh_objs[0]
        for o in new_objs:
            if o != head_obj:
                bpy.data.objects.remove(o, do_unlink=True)
        head_obj.name = "RaccoonHead"
        head_obj.parent = None
        # Force XYZ rotation_mode (glTF importer sets QUATERNION, which ignores rotation_euler!)
        head_obj.rotation_mode = "XYZ"
        head_obj.rotation_euler = (-math.pi / 2.0, 0.0, 0.0)
        head_obj.location = (0.0, 0.0, 0.0)
        bpy.ops.object.select_all(action="DESELECT")
        head_obj.select_set(True)
        bpy.context.view_layer.objects.active = head_obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        # Verify canonical orientation: nose tip (+Y), ears (+Z ~ +0.1688), flat neck (-Z ~ -0.1688)
        ys_chk = [v.co.y for v in head_obj.data.vertices]
        zs_chk = [v.co.z for v in head_obj.data.vertices]
        xs_chk = [v.co.x for v in head_obj.data.vertices]
        print(
            f"[Assets] Hunyuan head pre-trim bounds: "
            f"x=[{min(xs_chk):.4f},{max(xs_chk):.4f}] "
            f"y=[{min(ys_chk):.4f},{max(ys_chk):.4f}] "
            f"z=[{min(zs_chk):.4f},{max(zs_chk):.4f}]"
        )
        if max(zs_chk) < 0.155 or max(ys_chk) > 0.155:
            raise RuntimeError("Hunyuan head Z-up orientation check failed after transform_apply!")
        nt_m = hunyuan_meta["nose_tip_m"]
        el_m = hunyuan_meta["eye_l_m"]
        # Trim lower flared bust shoulders below neck base so it tucks cleanly inside tuxedo collar!
        bm_h = bmesh.new()
        bm_h.from_mesh(head_obj.data)
        rm_neck = [v for v in bm_h.verts if v.co.z < -0.118]
        if rm_neck:
            bmesh.ops.delete(bm_h, geom=rm_neck, context="VERTS")
        # Gently taper bottom neck ring slightly inward to fit inside collar opening
        for v in bm_h.verts:
            if v.co.z < -0.082:
                t_tap = _clamp01((-0.082 - v.co.z) / 0.036)
                v.co.x *= 1.0 - 0.16 * t_tap
                v.co.y *= 1.0 - 0.16 * t_tap
        bm_h.to_mesh(head_obj.data)
        bm_h.free()
        head_obj.data.update()

        # Read projected Nano Banana 2 vertex colors (Blender 4.5 stores glTF COLOR_0 in color_attributes)
        h_mesh = head_obj.data
        n_v = len(h_mesh.vertices)
        head_vcols_np = np.full((n_v, 3), 0.45, dtype=np.float32)
        if h_mesh.color_attributes:
            ca = h_mesh.color_attributes[0]
            if ca.domain == "POINT":
                raw = np.empty(n_v * 4, dtype=np.float32)
                ca.data.foreach_get("color", raw)
                head_vcols_np = raw.reshape((n_v, 4))[:, :3].copy()
            else:
                cnt_c = np.zeros(n_v, dtype=np.float32)
                acc_c = np.zeros((n_v, 3), dtype=np.float32)
                raw = np.empty(len(h_mesh.loops) * 4, dtype=np.float32)
                ca.data.foreach_get("color", raw)
                lcols = raw.reshape((len(h_mesh.loops), 4))[:, :3]
                for li, lp in enumerate(h_mesh.loops):
                    acc_c[lp.vertex_index] += lcols[li]
                    cnt_c[lp.vertex_index] += 1.0
                good = cnt_c > 0
                head_vcols_np[good] = acc_c[good] / cnt_c[good, None]
        # Blender 4.5 glTF color_attributes are already sRGB (verified R mean ~0.502); keep directly!
        head_vcols_np = np.clip(head_vcols_np, 0.0, 1.0).astype(np.float32)

        # Assign spherical UVs and bake smooth Gaussian-blended 1024x1024 T_RaccoonHead_BC.png!
        assign_front_sph_uv(h_mesh)
        v_pts = np.array([list(v.co) for v in h_mesh.vertices], dtype=np.float32)
        v_norms = v_pts / np.maximum(np.linalg.norm(v_pts, axis=1, keepdims=True), 1e-6)
        tex_sz = 1024
        ug, vg = np.meshgrid(
            np.linspace(0.0, 1.0, tex_sz, dtype=np.float32),
            np.linspace(0.0, 1.0, tex_sz, dtype=np.float32),
        )
        az = (ug - 0.5) * math.tau
        el = (vg - 0.5) * math.pi
        ce = np.cos(el)
        dirs = np.stack([ce * np.sin(az), ce * np.cos(az), np.sin(el)], axis=-1).reshape((-1, 3))
        out_rgb = np.zeros((len(dirs), 3), dtype=np.float32)
        v_t = v_norms.T
        chunk = 8192
        for i0 in range(0, len(dirs), chunk):
            d_c = dirs[i0 : i0 + chunk]
            dots = d_c @ v_t
            top_k = np.argpartition(dots, -8, axis=1)[:, -8:]
            top_d = np.take_along_axis(dots, top_k, axis=1)
            w_k = np.exp((top_d - top_d.max(axis=1, keepdims=True)) / 0.0025)
            w_k /= np.maximum(w_k.sum(axis=1, keepdims=True), 1e-6)
            c_k = head_vcols_np[top_k]
            out_rgb[i0 : i0 + chunk] = np.sum(c_k * w_k[:, :, None], axis=1)
        rgba_flat = np.ones((len(dirs), 4), dtype=np.float32)
        rgba_flat[:, :3] = np.clip(out_rgb, 0.0, 1.0)
        tex_out = OUT_DIR / "textures/T_RaccoonHead_BC.png"
        tex_out.parent.mkdir(parents=True, exist_ok=True)
        b_img = bpy.data.images.new("T_RaccoonHead_BC", width=tex_sz, height=tex_sz, alpha=False)
        b_img.colorspace_settings.name = "sRGB"
        b_img.pixels.foreach_set(rgba_flat.ravel())
        b_img.filepath_raw = str(tex_out)
        b_img.file_format = "PNG"
        b_img.save()
        bpy.data.images.remove(b_img)
        print(
            f"[Assets] Baked Hunyuan T_RaccoonHead_BC.png ({tex_sz}x{tex_sz}, "
            f"verts={n_v}, faces={len(h_mesh.polygons)}, lum_mean={float(head_vcols_np.mean()):.3f})"
        )

        # Place sculpted head at head_origin_m and skin 100% to `head`
        head_obj.location = head_origin_m
        h_mesh.polygons.foreach_set("use_smooth", [True] * len(h_mesh.polygons))
        h_mesh.materials.clear()
        h_mesh.materials.append(m_head_skin)
        h_mesh.update()
        finalize_skinned(head_obj, [{"head": 1.0}] * len(h_mesh.vertices))
        eye_l_rel = Vector(el_m)
        eye_r_rel = Vector(hunyuan_meta["eye_r_m"])
        nose_rel = Vector((float(nt_m[0]), float(nt_m[1]) - 0.008, float(nt_m[2]) - 0.008))
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=72, ring_count=52, radius=1.0, location=head_origin_m
        )
        head_obj = bpy.context.active_object
        head_obj.name = "RaccoonHead"
        assign_front_sph_uv(head_obj.data)
        for v in head_obj.data.vertices:
            v.co = sculpt_head_local(v.co.normalized())
        head_obj.data.polygons.foreach_set("use_smooth", [True] * len(head_obj.data.polygons))
        head_obj.data.update()
        head_obj.data.materials.append(m_head_skin)
        finalize_skinned(head_obj, [{"head": 1.0}] * len(head_obj.data.vertices))
        eye_l_rel = Vector((-2.08 * WK_M, 3.68 * WK_M, 0.56 * WK_M))
        eye_r_rel = Vector((2.08 * WK_M, 3.68 * WK_M, 0.56 * WK_M))
        nose_rel = Vector((0.0, 5.95 * WK_M, -1.18 * WK_M))

    # Cute wet pebbled nose seated flush over nose_rel
    nose_rad = (0.76 * WK_M) if use_hunyuan else (0.80 * WK_M)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=28,
        ring_count=20,
        radius=nose_rad,
        location=head_origin_m + nose_rel,
    )
    nose_obj = bpy.context.active_object
    nose_obj.name = "RaccoonNose"
    nose_obj.scale = (1.20, 0.68, 0.78) if use_hunyuan else (1.14, 0.72, 0.80)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign_front_sph_uv(nose_obj.data)
    for v in nose_obj.data.vertices:
        for s_n in (-1.0, 1.0):
            nd = (v.co.x - s_n * 0.34 * WK_M) ** 2 + (v.co.z + 0.14 * WK_M) ** 2
            if v.co.y > 0.0:
                v.co.y -= _gauss(nd / (WK_M * WK_M), 0.22) * 0.0022
    nose_obj.data.polygons.foreach_set("use_smooth", [True] * len(nose_obj.data.polygons))
    nose_obj.data.update()
    nose_obj.data.materials.append(m_nose)
    finalize_skinned(nose_obj, [{"head": 1.0}] * len(nose_obj.data.vertices))

    face_objs: list[Any] = [nose_obj]
    eye_rad = (0.88 * WK_M) if use_hunyuan else (1.08 * WK_M)
    eye_pairs = (
        (
            ("l", 1.0, eye_l_rel + Vector((0.0, -0.011, 0.0))),
            ("r", -1.0, eye_r_rel + Vector((0.0, -0.011, 0.0))),
        )
        if use_hunyuan
        else (("l", -1.0, eye_l_rel), ("r", 1.0, eye_r_rel))
    )
    for sf, sgn, eye_rel_pos in eye_pairs:
        eye_c = head_origin_m + eye_rel_pos
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=40, ring_count=30, radius=eye_rad, location=eye_c
        )
        eye = bpy.context.active_object
        eye.name = f"Eye_{sf}"
        eye.data.polygons.foreach_set("use_smooth", [True] * len(eye.data.polygons))
        eye.data.materials.append(m_iris)
        finalize_skinned(eye, [{"head": 1.0}] * len(eye.data.vertices))
        face_objs.append(eye)

        e_sc = eye_rad / (1.08 * WK_M)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=32,
            ring_count=24,
            radius=0.88 * WK_M * e_sc,
            location=eye_c
            + Vector((sgn * 0.08 * WK_M * e_sc, 0.28 * WK_M * e_sc, 0.02 * WK_M * e_sc)),
        )
        pup = bpy.context.active_object
        pup.name = f"Pupil_{sf}"
        pup.data.polygons.foreach_set("use_smooth", [True] * len(pup.data.polygons))
        pup.data.materials.append(m_pupil)
        finalize_skinned(pup, [{"head": 1.0}] * len(pup.data.vertices))
        face_objs.append(pup)

        # Outer glossy refractive cornea dome catching real salon lamp/window reflections
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=28, ring_count=20, radius=1.105 * WK_M * e_sc, location=eye_c
        )
        cornea = bpy.context.active_object
        cornea.name = f"Cornea_{sf}"
        cornea.data.polygons.foreach_set("use_smooth", [True] * len(cornea.data.polygons))
        cornea.data.materials.append(m_cornea)
        finalize_skinned(cornea, [{"head": 1.0}] * len(cornea.data.vertices))
        face_objs.append(cornea)

        # Delicate smaller corneal catchlights
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=12,
            ring_count=8,
            radius=0.145 * WK_M * e_sc,
            location=eye_c
            + Vector(((sgn * 0.06 + 0.26) * WK_M * e_sc, 1.045 * WK_M * e_sc, 0.34 * WK_M * e_sc)),
        )
        gl1 = bpy.context.active_object
        gl1.name = f"Glint1_{sf}"
        gl1.data.materials.append(m_glint)
        finalize_skinned(gl1, [{"head": 1.0}] * len(gl1.data.vertices))
        face_objs.append(gl1)

        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=10,
            ring_count=8,
            radius=0.065 * WK_M * e_sc,
            location=eye_c
            + Vector(((sgn * 0.06 - 0.18) * WK_M * e_sc, 1.015 * WK_M * e_sc, -0.24 * WK_M * e_sc)),
        )
        gl2 = bpy.context.active_object
        gl2.name = f"Glint2_{sf}"
        gl2.data.materials.append(m_glint)
        finalize_skinned(gl2, [{"head": 1.0}] * len(gl2.data.vertices))
        face_objs.append(gl2)

        # Soft dark curved upper lash arc framing the glossy eyes
        lcd = bpy.data.curves.new(f"Lash_{sf}", type="CURVE")
        lcd.dimensions = "3D"
        lcd.bevel_depth = 0.052 * WK_M * e_sc
        lcd.bevel_resolution = 2
        lsp = lcd.splines.new("BEZIER")
        lsp.bezier_points.add(2)
        for li_p, (lx, ly, lz) in enumerate(
            (
                (-0.78, 0.65, 0.56),
                (0.0, 0.96, 0.94),
                (0.78, 0.62, 0.52),
            )
        ):
            bp = lsp.bezier_points[li_p]
            bp.co = eye_c + Vector((sgn * lx * WK_M * e_sc, ly * WK_M * e_sc, lz * WK_M * e_sc))
            bp.radius = 0.72 if li_p != 1 else 1.0
            bp.handle_left_type = "AUTO"
            bp.handle_right_type = "AUTO"
        lo_lash = bpy.data.objects.new(f"LashObj_{sf}", lcd)
        bpy.context.scene.collection.objects.link(lo_lash)
        bpy.ops.object.select_all(action="DESELECT")
        lo_lash.select_set(True)
        bpy.context.view_layer.objects.active = lo_lash
        bpy.ops.object.convert(target="MESH")
        lo_lash = bpy.context.active_object
        lo_lash.data.materials.append(m_eyelid)
        finalize_skinned(lo_lash, [{"head": 1.0}] * len(lo_lash.data.vertices))
        face_objs.append(lo_lash)

        # Hinged eyelid shell skinned to `eyelid_l/r` (rotated back open at rest!)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=24, ring_count=16, radius=1.13 * WK_M * e_sc, location=eye_c
        )
        lid = bpy.context.active_object
        lid.name = f"Eyelid_{sf}"
        bm_l = bmesh.new()
        bm_l.from_mesh(lid.data)
        rm = [v for v in bm_l.verts if v.co.z < -0.02 * WK_M]
        if rm:
            bmesh.ops.delete(bm_l, geom=rm, context="VERTS")
        bm_l.to_mesh(lid.data)
        bm_l.free()
        lid.data.polygons.foreach_set("use_smooth", [True] * len(lid.data.polygons))
        lid.data.materials.append(m_eyelid)
        lid.rotation_euler = (-1.10, 0.0, 0.0)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        finalize_skinned(lid, [{f"eyelid_{sf}": 1.0}] * len(lid.data.vertices))
        face_objs.append(lid)

        # Separate procedural ears only when NOT using Hunyuan3D-2mv (Hunyuan includes sculpted ears!)
        if not use_hunyuan:
            ear_c = r_bl(sgn * 4.05, 0.30, 29.0)
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=36, ring_count=28, radius=1.0, location=ear_c
            )
            ear = bpy.context.active_object
            ear.name = f"Ear_{sf}"
            assign_front_sph_uv(ear.data)
            for v in ear.data.vertices:
                ex, ey, ez = v.co.x * 2.35, v.co.y * 0.95, v.co.z * 2.85
                if ey > 0.0:
                    ey -= _gauss(ex * ex + (ez + 0.1) ** 2, 1.45) * 0.62
                v.co = Vector((ex * WK_M, ey * WK_M, ez * WK_M))
            ear.rotation_euler = (-0.10, sgn * 0.36, sgn * -0.25)
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            ear.data.polygons.foreach_set("use_smooth", [True] * len(ear.data.polygons))
            ear.data.materials.append(m_ear_skin)
            finalize_skinned(ear, [{f"ear_{sf}": 1.0}] * len(ear.data.vertices))
            face_objs.append(ear)

        # 4 graceful curved whiskers per cheek emerging from sculpted muzzle pads
        w_base_y = (nose_rel.y - 0.018) / WK_M if use_hunyuan else 5.15
        w_base_z = (nose_rel.z - 0.008) / WK_M if use_hunyuan else -1.55
        for wi, (dz, dy, tilt, l_wk) in enumerate(
            (
                (0.32, -0.05, 0.14, 4.3),
                (0.08, 0.05, 0.04, 4.7),
                (-0.18, 0.0, -0.08, 4.2),
                (-0.42, -0.10, -0.16, 3.6),
            )
        ):
            cd = bpy.data.curves.new(f"Whisker_{sf}_{wi}", type="CURVE")
            cd.dimensions = "3D"
            cd.bevel_depth = 0.022 * WK_M
            cd.bevel_resolution = 2
            sp = cd.splines.new("BEZIER")
            sp.bezier_points.add(2)
            for pi, (wx, wy, wz) in enumerate(
                (
                    (sgn * 1.25, w_base_y + dy, w_base_z + dz),
                    (sgn * (1.25 + l_wk * 0.52), w_base_y - 0.25 + dy, w_base_z + dz + tilt * 0.8),
                    (sgn * (1.25 + l_wk), w_base_y - 1.15 + dy, w_base_z - 0.30 + dz + tilt * 1.3),
                )
            ):
                bp = sp.bezier_points[pi]
                bp.co = head_origin_m + Vector((wx * WK_M, wy * WK_M, wz * WK_M))
                bp.radius = 1.0 - pi * 0.36
                bp.handle_left_type = "AUTO"
                bp.handle_right_type = "AUTO"
            wo = bpy.data.objects.new(f"WhiskerObj_{sf}_{wi}", cd)
            bpy.context.scene.collection.objects.link(wo)
            bpy.ops.object.select_all(action="DESELECT")
            wo.select_set(True)
            bpy.context.view_layer.objects.active = wo
            bpy.ops.object.convert(target="MESH")
            wo = bpy.context.active_object
            wo.data.materials.append(m_whisker)
            finalize_skinned(wo, [{"head": 1.0}] * len(wo.data.vertices))
            face_objs.append(wo)

    # Lush ringed raccoon tail (locked 100% to tail_01 so fur & core wag in lockstep!)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32, ring_count=36, radius=1.0, location=tail_origin_m
    )
    tail_obj = bpy.context.active_object
    tail_obj.name = "RaccoonTail"
    tmesh = tail_obj.data
    uv_tl = tmesh.uv_layers.new(name="UVMap") if not tmesh.uv_layers else tmesh.uv_layers[0]
    t_weights_tail: list[dict[str, float]] = []
    for poly in tmesh.polygons:
        for li in poly.loop_indices:
            co = tmesh.vertices[tmesh.loops[li].vertex_index].co
            uv_tl.data[li].uv = (
                math.atan2(co.x, co.y) / math.tau + 0.5,
                _clamp01((co.z + 1.0) * 0.5),
            )
    for v in tmesh.vertices:
        t = (v.co.z + 1.0) * 0.5
        rad_mul = (1.0 + math.sin(t * math.pi * 0.88) * 1.48) * (1.28 if t > 0.05 else 0.72)
        v.co = Vector(
            (
                v.co.x * rad_mul * 0.94 * WK_M,
                (v.co.y * rad_mul * 0.94 - t * 11.8 - math.sin(t * math.pi) * 2.1) * WK_M,
                (t * 13.0 + (t * t) * 3.4) * WK_M,
            )
        )
        t_weights_tail.append({"tail_01": 1.0})
    tmesh.polygons.foreach_set("use_smooth", [True] * len(tmesh.polygons))
    tmesh.update()
    tmesh.materials.append(m_tail_skin)
    finalize_skinned(tail_obj, t_weights_tail)

    # Export RaccoonBody.fbx
    all_raccoon_objs = [
        r_arm,
        torso_obj,
        jt_obj,
        bow_obj,
        neck_obj,
        head_obj,
        tail_obj,
        *tux_extra_objs,
        *sleeve_objs,
        *leg_objs,
        *face_objs,
    ]
    raccoon_fbx = OUT_DIR / "RaccoonBody.fbx"
    bpy.ops.object.select_all(action="DESELECT")
    for o in all_raccoon_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = r_arm
    bpy.ops.export_scene.fbx(
        filepath=str(raccoon_fbx),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=False,
        axis_forward="-Y",
        axis_up="Z",
        apply_scale_options="FBX_SCALE_ALL",
        mesh_smooth_type="FACE",
    )
    print(
        f"[Assets] Exported {raccoon_fbx} ({raccoon_fbx.stat().st_size} bytes, bones={len(r_arm.data.bones)})"
    )

    # ==================================================================
    # 3. Export Color-Grouped Real UE5 Groom HairStrands (`RaccoonFur_*.abc`)
    #    Each Groom lives in its parent bone's local head space (meters -> UE cm via scale=100!).
    # ==================================================================
    rng = random.Random(2026)

    def export_hair_group(
        filename: str,
        strands: list[tuple[list[Vector], float, float]],
    ) -> int:
        if not strands:
            return 0
        hc = bpy.data.hair_curves.new(filename.removesuffix(".abc"))
        hc.add_curves([len(pts) for pts, _, _ in strands])
        flat_pos = array.array("f")
        flat_rad = array.array("f")
        for pts, r_root, r_tip in strands:
            n = len(pts)
            denom = max(1, n - 1)
            for k, p in enumerate(pts):
                t = k / denom
                # Pre-rotate so Blender Alembic Y-up export `(x,+z,-y)` lands at UE SKM `(x,-y,+z)`!
                flat_pos.append(p.x)
                flat_pos.append(-p.z)
                flat_pos.append(-p.y)
                flat_rad.append(r_root + (r_tip - r_root) * (t**0.85))
        hc.points.foreach_set("position", flat_pos)
        if "radius" not in hc.attributes:
            hc.attributes.new("radius", "FLOAT", "POINT")
        hc.attributes["radius"].data.foreach_set("value", flat_rad)
        obj = bpy.data.objects.new(filename.removesuffix(".abc"), hc)
        bpy.context.scene.collection.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        out_path = OUT_DIR / filename
        bpy.ops.wm.alembic_export(
            filepath=str(out_path),
            selected=True,
            export_hair=True,
            curves_as_mesh=False,
            uvs=False,
            normals=False,
            global_scale=100.0,  # Blender meters -> UE cm!
        )
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.hair_curves.remove(hc, do_unlink=True)
        return len(strands)

    def make_strand(
        root: Vector,
        normal: Vector,
        comb_dir: Vector,
        length_m: float,
        droop: float,
        curl_amp: float,
        clump_tip: Vector | None = None,
        clump_pull: float = 0.0,
    ) -> list[Vector]:
        n_pts = 5
        pts = [root.copy()]
        ref = Vector((0.0, 0.0, 1.0)) if abs(normal.z) < 0.88 else Vector((1.0, 0.0, 0.0))
        tan = normal.cross(ref).normalized()
        phase = rng.uniform(0.0, math.tau)
        for k in range(1, n_pts):
            t = k / (n_pts - 1)
            dir_v = (normal * (1.0 - 0.62 * t) + comb_dir * (0.62 * t)).normalized()
            p = root + dir_v * (length_m * t)
            p.z -= droop * (t * t) * length_m
            p += tan * (math.sin(t * math.pi * 1.4 + phase) * curl_amp * t)
            if clump_tip is not None and clump_pull > 0.0:
                target_p = root + (clump_tip - root) * t
                pull = clump_pull * (t**1.35)
                p = p.lerp(target_p, pull)
            pts.append(p)
        return pts

    # Head-local 3-layer clumped fur groups (relative to `head` bone head = r_bl(0.0, 0.55, 21.2))
    head_bone_origin = r_bl(0.0, 0.55, 21.2)
    head_center_rel = head_origin_m - head_bone_origin
    groups_head: dict[str, list[tuple[list[Vector], float, float]]] = {
        "taupe": [],
        "warm": [],
        "cream": [],
        "mask": [],
        "guard": [],
    }
    ear_groups: dict[str, list[tuple[list[Vector], float, float]]] = {"dark": [], "cream": []}

    if use_hunyuan and hunyuan_meta is not None and head_vcols_np is not None:
        # Area-weighted triangle sampler directly on the Hunyuan3D-2mv hero sculpt!
        h_mesh = head_obj.data
        h_mesh.calc_loop_triangles()
        tris = h_mesh.loop_triangles
        h_verts = [v.co.copy() for v in h_mesh.vertices]
        h_vnorms = [v.normal.copy() for v in h_mesh.vertices]
        tri_verts: list[tuple[int, int, int]] = []
        cum_areas: list[float] = []
        tot_area = 0.0
        for tri in tris:
            i0, i1, i2 = int(tri.vertices[0]), int(tri.vertices[1]), int(tri.vertices[2])
            area = float(tri.area)
            if area <= 1e-10:
                continue
            tot_area += area
            tri_verts.append((i0, i1, i2))
            cum_areas.append(tot_area)
        import bisect

        ear_z_min = float(hunyuan_meta["ear_z_min_m"])
        eye_skip_r = 0.94 * WK_M
        nose_skip_r = 0.80 * WK_M
        # Socket centers match Blender eye placement (`y - 0.011`)
        sock_l = eye_l_rel + Vector((0.0, -0.011, 0.0))
        sock_r = eye_r_rel + Vector((0.0, -0.011, 0.0))

        def _sample_hunyuan_pt() -> tuple[Vector, Vector, tuple[float, float, float]]:
            r_a = rng.random() * tot_area
            ti = min(len(tri_verts) - 1, bisect.bisect_left(cum_areas, r_a))
            i0, i1, i2 = tri_verts[ti]
            u, v = rng.random(), rng.random()
            if u + v > 1.0:
                u, v = 1.0 - u, 1.0 - v
            w = 1.0 - u - v
            p = h_verts[i0] * w + h_verts[i1] * u + h_verts[i2] * v
            nrm = (h_vnorms[i0] * w + h_vnorms[i1] * u + h_vnorms[i2] * v).normalized()
            c0, c1, c2 = head_vcols_np[i0], head_vcols_np[i1], head_vcols_np[i2]
            cr = float(c0[0] * w + c1[0] * u + c2[0] * v)
            cg = float(c0[1] * w + c1[1] * u + c2[1] * v)
            cb = float(c0[2] * w + c1[2] * u + c2[2] * v)
            return p, nrm, (cr, cg, cb)

        def _hunyuan_comb_len(p: Vector, nrm: Vector) -> tuple[Vector, float, bool]:
            is_ear = p.z > ear_z_min and abs(p.x) > 0.042
            if is_ear:
                flow = Vector((math.copysign(0.28, p.x), 0.14, 0.78)).normalized()
                ln = rng.uniform(0.0085, 0.0135)
            else:
                # Short velvety snout/face, fuller plush cheeks/crown/nape
                is_muzzle = p.y > 0.075 and p.z < 0.055
                is_cheek = abs(p.x) > 0.075 and p.z < 0.040
                flow = Vector((p.x * 3.8, -0.55, -0.62)).normalized()
                if is_muzzle:
                    ln = rng.uniform(0.0065, 0.0102)
                elif is_cheek:
                    ln = rng.uniform(0.014, 0.020)
                else:
                    ln = rng.uniform(0.0115, 0.0175)
            t_comb = flow - nrm * float(flow.dot(nrm))
            if t_comb.length < 1e-4:
                t_comb = Vector((0.0, -0.5, -0.86)).normalized()
            else:
                t_comb.normalize()
            # Natural ~38 deg shingled plush loft following every sculpted contour!
            comb = (t_comb * 0.78 + nrm * 0.62).normalized()
            return comb, ln, is_ear

        def _classify_hunyuan(
            p: Vector, rgb: tuple[float, float, float], is_ear: bool
        ) -> tuple[str, bool]:
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            warmth = rgb[0] - rgb[2]
            if is_ear:
                return ("dark" if lum < 0.42 else "cream"), True
            if lum < 0.34:
                return "mask", False
            if lum > 0.62:
                return "cream", False
            if warmth > 0.09 and rng.random() < 0.50:
                return "warm", False
            return "taupe", False

        def _skip_face_feature(p: Vector) -> bool:
            if (p - sock_l).length < eye_skip_r or (p - sock_r).length < eye_skip_r:
                return True
            if (p - nose_rel).length < nose_skip_r:
                return True
            return p.z < -0.115

        # Layer 1: Ultra-dense plush woolly undercoat (105k strands hiding every skin facet!)
        for _ in range(105000):
            p, nrm, rgb = _sample_hunyuan_pt()
            if _skip_face_feature(p):
                continue
            comb, base_len, is_ear = _hunyuan_comb_len(p, nrm)
            grp, use_ear = _classify_hunyuan(p, rgb, is_ear)
            root = head_center_rel + p
            pts = make_strand(
                root,
                nrm,
                comb,
                base_len * 0.80 * rng.uniform(0.86, 1.14),
                droop=0.10,
                curl_amp=0.0012,
            )
            if use_ear:
                ear_groups[grp].append((pts, 0.00118, 0.00036))
            else:
                groups_head[grp].append((pts, 0.00148, 0.00048))

        # Layer 2: Surface-clumped plush mid-coat (720 clumps x 118 strands + Layer 3 backlit guard sheen!)
        for _ in range(720):
            p0, n0, rgb0 = _sample_hunyuan_pt()
            if _skip_face_feature(p0):
                continue
            comb0, base_len, is_ear0 = _hunyuan_comb_len(p0, n0)
            g_root = head_center_rel + p0
            g_len = base_len * rng.uniform(0.92, 1.12)
            g_tip = g_root + (n0 * 0.34 + comb0 * 0.66).normalized() * g_len
            g_tip.z -= 0.08 * g_len
            ref = Vector((0.0, 0.0, 1.0)) if abs(n0.z) < 0.88 else Vector((1.0, 0.0, 0.0))
            t1 = n0.cross(ref).normalized()
            t2 = n0.cross(t1).normalized()
            for _m in range(118):
                off = t1 * rng.gauss(0.0, 0.0048) + t2 * rng.gauss(0.0, 0.0048)
                p = p0 + off
                if _skip_face_feature(p):
                    continue
                grp, use_ear = _classify_hunyuan(p, rgb0, is_ear0)
                root = head_center_rel + p
                ln = g_len * rng.uniform(0.84, 1.10)
                pts = make_strand(
                    root,
                    n0,
                    comb0,
                    ln,
                    droop=0.10,
                    curl_amp=0.0014,
                    clump_tip=g_tip,
                    clump_pull=rng.uniform(0.32, 0.48),
                )
                if use_ear:
                    ear_groups[grp].append((pts, 0.00105, 0.00028))
                else:
                    groups_head[grp].append((pts, 0.00120, 0.00028))
                    if grp != "mask" and p.y < 0.085 and rng.random() < 0.22:
                        gp = make_strand(
                            root,
                            n0,
                            comb0,
                            ln * rng.uniform(1.10, 1.22),
                            droop=0.08,
                            curl_amp=0.0018,
                            clump_tip=g_tip,
                            clump_pull=0.20,
                        )
                        groups_head["guard"].append((gp, 0.00072, 0.00014))

        # Subtle lower neck ruff tucked cleanly into collar (zero oversized white bib!)
        for _ in range(9000):
            th = rng.uniform(0.0, math.tau)
            u = rng.uniform(-0.72, 0.60)
            sr = math.sqrt(max(0.0, 1.0 - u * u))
            d = Vector((sr * math.cos(th), sr * math.sin(th), u))
            root = Vector((d.x * 2.40 * WK_M, d.y * 2.15 * WK_M, -1.5 * WK_M + d.z * 1.5 * WK_M))
            comb = Vector((d.x * 0.40, d.y * 0.30, -0.86)).normalized()
            pts = make_strand(root, d, comb, rng.uniform(0.014, 0.022), droop=0.20, curl_amp=0.0015)
            groups_head["taupe" if d.y < 0.15 else "cream"].append((pts, 0.00135, 0.00040))
    else:

        def _sample_head_unit() -> Vector:
            u = rng.uniform(-1.0, 1.0)
            th = rng.uniform(0.0, math.tau)
            sr = math.sqrt(max(0.0, 1.0 - u * u))
            return Vector((sr * math.cos(th), sr * math.sin(th), u))

        def _head_fur_metrics(d: Vector) -> tuple[float, float, float, Vector]:
            face_short = _clamp01(
                max(
                    _gauss((abs(d.x) - 0.40) ** 2 * 2.2 + (d.z - 0.14) ** 2 * 2.6, 0.30)
                    * _smoothstep(0.25, 0.65, d.y),
                    _gauss(d.x * d.x * 1.6 + (d.z + 0.28) ** 2 * 2.0, 0.34)
                    * _smoothstep(0.32, 0.72, d.y),
                )
            )
            cheek_boost = (
                _smoothstep(0.25, 0.75, abs(d.x))
                * _smoothstep(-0.20, 0.50, d.y)
                * _smoothstep(0.15, -0.35, d.z)
            )
            length = (0.0145 + 0.0085 * cheek_boost) * (1.0 - 0.52 * face_short)
            nrm = d.normalized()
            comb = Vector((nrm.x * 0.6, nrm.y * 0.3 - 0.35, -0.65)).normalized()
            if cheek_boost > 0.25:
                comb = Vector((math.copysign(0.84, d.x), -0.22, -0.34)).normalized()
            return face_short, cheek_boost, length, comb

        # Layer 1: Dense plush woolly undercoat (~70k shorter, thicker head strands!)
        for _ in range(70000):
            d = _sample_head_unit()
            p_rel = sculpt_head_local(d)
            if (p_rel - eye_l_rel).length < 1.12 * WK_M or (p_rel - eye_r_rel).length < 1.12 * WK_M:
                continue
            if (p_rel - nose_rel).length < 0.85 * WK_M:
                continue
            pt, pc, pm = _head_fur_probs(d.x, d.y, d.z)
            roll = rng.random()
            if roll < pm:
                grp = "mask"
            elif roll < pm + pc:
                grp = "cream"
            else:
                grp = "warm" if rng.random() < 0.38 else "taupe"
            _fs, _cb, base_len, comb = _head_fur_metrics(d)
            root = head_center_rel + p_rel
            pts = make_strand(
                root,
                d.normalized(),
                comb,
                base_len * 0.76 * rng.uniform(0.86, 1.14),
                droop=0.16,
                curl_amp=0.0014,
            )
            groups_head[grp].append((pts, 0.00130, 0.00042))

        # Layer 2: Thick plush clumped mid-coat (~80k strands clustered around 680 clump guides!)
        n_clumps_head = 680
        for _ in range(n_clumps_head):
            d0 = _sample_head_unit()
            p0 = sculpt_head_local(d0)
            if (p0 - eye_l_rel).length < 1.14 * WK_M or (p0 - eye_r_rel).length < 1.14 * WK_M:
                continue
            if (p0 - nose_rel).length < 0.88 * WK_M:
                continue
            fs, _cb, base_len, comb0 = _head_fur_metrics(d0)
            guide_root = head_center_rel + p0
            guide_len = base_len * rng.uniform(0.90, 1.12)
            guide_tip = (
                guide_root + (d0.normalized() * 0.38 + comb0 * 0.62).normalized() * guide_len
            )
            guide_tip.z -= 0.18 * guide_len
            ref = Vector((0.0, 0.0, 1.0)) if abs(d0.z) < 0.88 else Vector((1.0, 0.0, 0.0))
            t1 = d0.cross(ref).normalized()
            t2 = d0.cross(t1).normalized()
            for _m in range(118):
                d = (d0 + t1 * rng.gauss(0.0, 0.048) + t2 * rng.gauss(0.0, 0.048)).normalized()
                p_rel = sculpt_head_local(d)
                if (p_rel - eye_l_rel).length < 1.12 * WK_M or (
                    p_rel - eye_r_rel
                ).length < 1.12 * WK_M:
                    continue
                if (p_rel - nose_rel).length < 0.85 * WK_M:
                    continue
                _pt, pc, pm = _head_fur_probs(d.x, d.y, d.z)
                roll = rng.random()
                if roll < pm:
                    grp = "mask"
                elif roll < pm + pc:
                    grp = "cream"
                else:
                    grp = "warm" if rng.random() < 0.44 else "taupe"
                root = head_center_rel + p_rel
                len_m = guide_len * rng.uniform(0.84, 1.12)
                pts = make_strand(
                    root,
                    d.normalized(),
                    comb0,
                    len_m,
                    droop=0.16,
                    curl_amp=0.0018,
                    clump_tip=guide_tip,
                    clump_pull=rng.uniform(0.36, 0.54),
                )
                groups_head[grp].append((pts, 0.00105, 0.00024))
                if fs < 0.25 and grp != "mask" and rng.random() < 0.22:
                    g_pts = make_strand(
                        root,
                        d.normalized(),
                        comb0,
                        len_m * rng.uniform(1.12, 1.24),
                        droop=0.10,
                        curl_amp=0.0020,
                        clump_tip=guide_tip,
                        clump_pull=0.20,
                    )
                    groups_head["guard"].append((g_pts, 0.00072, 0.00015))

        for _ in range(12000):
            dx = rng.uniform(-0.82, 0.82)
            dz = rng.uniform(-0.22, 0.38)
            dy_sq = 1.0 - dx * dx - dz * dz
            if dy_sq <= 0.06:
                continue
            d = Vector((dx, math.sqrt(dy_sq), dz))
            _pt, _pc, pm = _head_fur_probs(d.x, d.y, d.z)
            if pm < 0.42:
                continue
            p_rel = sculpt_head_local(d)
            if (p_rel - eye_l_rel).length < 1.12 * WK_M or (p_rel - eye_r_rel).length < 1.12 * WK_M:
                continue
            comb = Vector((d.x * 0.72, d.y * 0.2 - 0.30, -0.58)).normalized()
            pts = make_strand(
                head_center_rel + p_rel,
                d.normalized(),
                comb,
                rng.uniform(0.0075, 0.0115),
                droop=0.10,
                curl_amp=0.0009,
            )
            groups_head["mask"].append((pts, 0.00110, 0.00032))

        for _ in range(14000):
            th = rng.uniform(0.0, math.tau)
            u = rng.uniform(-0.72, 0.65)
            sr = math.sqrt(max(0.0, 1.0 - u * u))
            d = Vector((sr * math.cos(th), sr * math.sin(th), u))
            root = Vector((d.x * 3.35 * WK_M, d.y * 2.85 * WK_M, -0.6 * WK_M + d.z * 2.1 * WK_M))
            comb = Vector((d.x * 0.45, d.y * 0.35, -0.82)).normalized()
            pts = make_strand(root, d, comb, rng.uniform(0.013, 0.021), droop=0.22, curl_amp=0.0018)
            groups_head["cream"].append((pts, 0.00120, 0.00034))

        for sgn, _sf in ((-1.0, "l"), (1.0, "r")):
            rot_e = Euler((-0.10, sgn * 0.36, sgn * -0.25), "XYZ").to_matrix()
            ear_rel = r_bl(sgn * 4.05, 0.30, 29.0) - head_bone_origin
            for _ in range(12000):
                u = rng.uniform(-1.0, 1.0)
                th = rng.uniform(0.0, math.tau)
                sr = math.sqrt(max(0.0, 1.0 - u * u))
                d = Vector((sr * math.cos(th), sr * math.sin(th), u))
                ex, ey, ez = d.x * 2.35, d.y * 0.95, d.z * 2.85
                if ey > 0.0:
                    ey -= _gauss(ex * ex + (ez + 0.1) ** 2, 1.45) * 0.62
                p_loc = rot_e @ Vector((ex * WK_M, ey * WK_M, ez * WK_M))
                n_loc = (rot_e @ d).normalized()
                is_cream = d.y > 0.10 or d.z > 0.42 or abs(d.x) > 0.78
                pts = make_strand(
                    ear_rel + p_loc,
                    n_loc,
                    Vector((sgn * 0.25, 0.08, 0.72)).normalized(),
                    rng.uniform(0.010, 0.015) if is_cream else rng.uniform(0.0075, 0.0115),
                    droop=0.08,
                    curl_amp=0.0012,
                )
                ear_groups["cream" if is_cream else "dark"].append((pts, 0.00100, 0.00028))

    # Striped ultra-plush short/thick 3-layer raccoon tail fur (zero bare cone peek-through!)
    tail_groups: dict[str, list[tuple[list[Vector], float, float]]] = {
        "dark": [],
        "cream": [],
        "guard": [],
    }

    def _tail_surface(t: float, th: float) -> tuple[Vector, Vector, Vector]:
        rad_mul = (1.0 + math.sin(t * math.pi * 0.88) * 1.48) * 1.28
        sr = math.sqrt(max(0.04, 1.0 - (2.0 * t - 1.0) ** 2))
        cx = 0.0
        cy = (-t * 11.8 - math.sin(t * math.pi) * 2.1) * WK_M
        cz = (t * 13.0 + (t * t) * 3.4) * WK_M
        rt = rad_mul * 0.96 * sr * WK_M
        root = Vector((cx + math.cos(th) * rt, cy + math.sin(th) * rt, cz))
        # Exact orthonormal frame around the curved tail spine so strands shingle 360 deg without ever dipping inside!
        t_tan = Vector(
            (0.0, -11.8 - math.pi * math.cos(t * math.pi) * 2.1, 13.0 + 6.8 * t)
        ).normalized()
        b_x = Vector((1.0, 0.0, 0.0))
        b_y = t_tan.cross(b_x).normalized()
        nrm = (b_x * math.cos(th) + b_y * math.sin(th)).normalized()
        # Tight plush shingled loft sweeping smoothly toward the tip!
        comb = (t_tan * 0.84 + nrm * 0.54).normalized()
        return root, nrm, comb

    # Tail Layer 1: Dense thick shingled undercoat (~36k — plush velvety coverage from all angles!)
    for _ in range(36000):
        t = rng.uniform(0.02, 0.995)
        th = rng.uniform(0.0, math.tau)
        root, nrm, comb = _tail_surface(t, th)
        jitter = math.sin(th * 3.0) * 0.015
        is_cream = math.sin((t + jitter) * math.pi * 9.0) > 0.0
        pts = make_strand(root, nrm, comb, rng.uniform(0.020, 0.029), droop=0.04, curl_amp=0.0014)
        tail_groups["cream" if is_cream else "dark"].append((pts, 0.00210, 0.00065))

    # Tail Layer 2: Thick soft clumped ringed mid-coat (~28k) + compact backlit guard halo
    for _ in range(280):
        t0 = rng.uniform(0.04, 0.97)
        th0 = rng.uniform(0.0, math.tau)
        r0, n0, c0 = _tail_surface(t0, th0)
        glen = rng.uniform(0.024, 0.034)
        gtip = r0 + (n0 * 0.35 + c0 * 0.65).normalized() * glen
        gtip.z -= 0.04 * glen
        for _m in range(100):
            t = max(0.02, min(0.995, t0 + rng.gauss(0.0, 0.024)))
            th = th0 + rng.gauss(0.0, 0.18)
            root, nrm, comb = _tail_surface(t, th)
            jitter = math.sin(th * 3.0) * 0.015
            is_cream = math.sin((t + jitter) * math.pi * 9.0) > 0.0
            ln = glen * rng.uniform(0.86, 1.12)
            pts = make_strand(
                root,
                nrm,
                comb,
                ln,
                droop=0.04,
                curl_amp=0.0016,
                clump_tip=gtip,
                clump_pull=rng.uniform(0.25, 0.38),
            )
            tail_groups["cream" if is_cream else "dark"].append((pts, 0.00165, 0.00042))
            if is_cream and rng.random() < 0.32:
                gp = make_strand(
                    root,
                    nrm,
                    comb,
                    ln * 1.12,
                    droop=0.03,
                    curl_amp=0.0020,
                    clump_tip=gtip,
                    clump_pull=0.18,
                )
                tail_groups["guard"].append((gp, 0.00090, 0.00020))

    # Extra thick plush tail-tip cap strands burying the top sphere pole cleanly
    for _ in range(2500):
        t = rng.uniform(0.92, 0.998)
        th = rng.uniform(0.0, math.tau)
        root, nrm, comb = _tail_surface(t, th)
        pts = make_strand(root, nrm, comb, rng.uniform(0.018, 0.026), droop=0.03, curl_amp=0.0012)
        tail_groups["dark"].append((pts, 0.00190, 0.00055))

    groom_manifest: dict[str, Any] = {}
    for gname, gstrands, attach_bone in (
        ("RaccoonFur_Head_Taupe.abc", groups_head["taupe"], "head"),
        ("RaccoonFur_Head_Warm.abc", groups_head["warm"], "head"),
        ("RaccoonFur_Head_Cream.abc", groups_head["cream"], "head"),
        ("RaccoonFur_Head_Mask.abc", groups_head["mask"], "head"),
        ("RaccoonFur_Head_Guard.abc", groups_head["guard"], "head"),
        ("RaccoonFur_Ear_Dark.abc", ear_groups["dark"], "head"),
        ("RaccoonFur_Ear_Cream.abc", ear_groups["cream"], "head"),
        ("RaccoonFur_Tail_Dark.abc", tail_groups["dark"], "tail_01"),
        ("RaccoonFur_Tail_Cream.abc", tail_groups["cream"], "tail_01"),
        ("RaccoonFur_Tail_Guard.abc", tail_groups["guard"], "tail_01"),
    ):
        cnt = export_hair_group(gname, gstrands)
        groom_manifest[gname] = {
            "strands": cnt,
            "attach_bone": attach_bone,
            "bytes": (OUT_DIR / gname).stat().st_size,
        }
        print(f"[Assets] Groom {gname}: {cnt} strands ({groom_manifest[gname]['bytes']} bytes)")

    manifest = {
        "wk_m": WK_M,
        "floor_z_wk": FLOOR_Z_WK,
        "bench_top_z_wk": BENCH_TOP_Z_WK,
        "raccoon_base_y_wk": RACCOON_BASE_Y_WK,
        "key_back_y_wk": KEY_BACK_Y_WK,
        "piano_fbx": str(piano_fbx),
        "piano_bones": piano_bones_count,
        "raccoon_fbx": str(raccoon_fbx),
        "raccoon_bones": raccoon_bone_meta,
        "grooms": groom_manifest,
        "total_groom_strands": sum(v["strands"] for v in groom_manifest.values()),
    }
    manifest_path = OUT_DIR / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Assets] Wrote {manifest_path} (total fur strands={manifest['total_groom_strands']})")


if __name__ == "__main__":
    _main_blender()
