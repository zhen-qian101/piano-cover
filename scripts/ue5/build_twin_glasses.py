#!/usr/bin/env python3
"""Build precision-fitted round brushed-silver spectacles from UE facial landmarks.

Reads `outputs/stage3_ue5/studio_twin/studio_twin_face_landmarks.json` (standing ref-pose
cm in UE coords: +X left, +Y front, +Z up) and exports
`outputs/stage3_ue5/studio_twin/SM_StudioTwin_Glasses_Cinema.fbx` with 3 material slots:
  - `M_GlassesFrame`   (brushed titanium silver rims, arch bridge, hinges, gooseneck arms, temples)
  - `M_GlassesNosePad` (translucent oval silicone nose pads hugging nasal sidewalls + ear tips)
  - `M_GlassesLens`    (gently convex meniscus optical lenses)

Run:
    blender --background --python-exit-code 1 --python /home/zhen/Documents/piano-cover/scripts/ue5/build_twin_glasses.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/zhen/Documents/piano-cover")
TWIN_DIR = REPO_ROOT / "outputs/stage3_ue5/studio_twin"
LANDMARKS_PATH = TWIN_DIR / "studio_twin_face_landmarks.json"
OUT_FBX = TWIN_DIR / "SM_StudioTwin_Glasses_Cinema.fbx"


def _main_blender() -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Matrix, Vector  # type: ignore[import-not-found]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not LANDMARKS_PATH.exists():
        raise FileNotFoundError(f"Missing face landmarks JSON: {LANDMARKS_PATH}")
    data = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))["landmarks"]

    def ue_cm_to_bl_m(name: str) -> Vector:
        if name not in data:
            raise KeyError(f"Landmark '{name}' missing in {LANDMARKS_PATH}")
        x, y, z = data[name]["comp_translation"]
        # UE ref-pose cm (+X left, +Y front, +Z up) -> Blender world meters (+X left, -Y front, +Z up)
        return Vector((x * 0.01, -y * 0.01, z * 0.01))

    eye_l = ue_cm_to_bl_m("FACIAL_L_Eye")
    eye_r = ue_cm_to_bl_m("FACIAL_R_Eye")
    nose_b = ue_cm_to_bl_m("FACIAL_C_NoseBridge")
    temple_l = ue_cm_to_bl_m("FACIAL_L_Temple")
    temple_r = ue_cm_to_bl_m("FACIAL_R_Temple")
    ear_l = ue_cm_to_bl_m("FACIAL_L_Ear")
    ear_r = ue_cm_to_bl_m("FACIAL_R_Ear")

    cm = 0.01
    mm = 0.001
    eye_mid = 0.5 * (eye_l + eye_r)
    # In Blender coords, front is -Y!
    y_lens = min(eye_mid.y - 3.65 * cm, nose_b.y - 1.25 * cm)
    # Center rim horizontally near eye center, slightly widened for balanced round frame proportion
    half_pd = 0.5 * abs(eye_l.x - eye_r.x)
    rim_x_off = max(half_pd, 3.05 * cm) + 0.12 * cm
    lens_r = 2.30 * cm  # 4.60 cm round lens diameter
    rim_z = eye_mid.z - 0.18 * cm
    panto_rad = math.radians(6.0)  # Top of rim tilts slightly forward (-Y), bottom tucked (+Y)

    print(
        f"[TwinGlasses] eye_mid={tuple(round(v, 4) for v in eye_mid)}, "
        f"nose_b={tuple(round(v, 4) for v in nose_b)}, "
        f"ear_l={tuple(round(v, 4) for v in ear_l)}, y_lens={y_lens:.4f}, lens_r={lens_r:.4f}"
    )

    def make_mat(
        name: str, rgba: tuple[float, float, float, float], rough: float, met: float
    ) -> Any:
        m = bpy.data.materials.new(name=name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = rough
            bsdf.inputs["Metallic"].default_value = met
        return m

    m_frame = make_mat("M_GlassesFrame", (0.50, 0.52, 0.55, 1.0), 0.24, 0.92)
    m_pad = make_mat("M_GlassesNosePad", (0.86, 0.84, 0.82, 1.0), 0.35, 0.0)
    m_lens = make_mat("M_GlassesLens", (0.90, 0.95, 0.99, 1.0), 0.02, 0.0)

    def panto_pt(center: Vector, lx: float, lz: float, ly: float = 0.0) -> Vector:
        # Local rim coords: +lx left, +lz up, -ly forward
        ry = ly * math.cos(panto_rad) - lz * math.sin(panto_rad)
        rz = ly * math.sin(panto_rad) + lz * math.cos(panto_rad)
        return Vector((center.x + lx, center.y + ry, center.z + rz))

    def add_tube(
        name: str,
        pts: list[Vector],
        radii: list[float] | float,
        mat: Any,
        closed: bool = False,
        sides: int = 12,
    ) -> Any:
        curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 12
        curve_data.bevel_depth = 1.0
        curve_data.bevel_resolution = max(2, sides // 3)
        curve_data.use_fill_caps = not closed
        spline = curve_data.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        for i, p in enumerate(pts):
            spline.points[i].co = (p.x, p.y, p.z, 1.0)
            r = radii[i] if isinstance(radii, list) else radii
            spline.points[i].radius = r
        spline.use_cyclic_u = closed
        obj = bpy.data.objects.new(name, curve_data)
        bpy.context.scene.collection.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    def add_convex_lens(name: str, center: Vector, radius: float, mat: Any) -> Any:
        bm = bmesh.new()
        n_ang = 48
        n_rad = 6
        bulge = 1.6 * mm  # Gentle convex meniscus forward (-Y)
        rings: list[list[Any]] = []
        v_ctr = bm.verts.new(panto_pt(center, 0.0, 0.0, -bulge))
        for ri in range(1, n_rad + 1):
            frac = ri / float(n_rad)
            rr = radius * frac
            ly = -bulge * (1.0 - frac * frac)
            ring = []
            for ai in range(n_ang):
                ang = (2.0 * math.pi * ai) / n_ang
                ring.append(
                    bm.verts.new(panto_pt(center, rr * math.cos(ang), rr * math.sin(ang), ly))
                )
            rings.append(ring)
        for ai in range(n_ang):
            a_next = (ai + 1) % n_ang
            bm.faces.new((v_ctr, rings[0][a_next], rings[0][ai]))
        for ri in range(n_rad - 1):
            for ai in range(n_ang):
                a_next = (ai + 1) % n_ang
                bm.faces.new(
                    (rings[ri][ai], rings[ri][a_next], rings[ri + 1][a_next], rings[ri + 1][ai])
                )
        bm.normal_update()
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    parts: list[Any] = []

    # 1. Left & right round brushed-silver rims + meniscus lenses
    c_l = Vector((eye_mid.x + rim_x_off, y_lens, rim_z))
    c_r = Vector((eye_mid.x - rim_x_off, y_lens, rim_z))
    n_rim = 56
    for side, ctr in (("L", c_l), ("R", c_r)):
        pts_rim = [
            panto_pt(
                ctr,
                lens_r * math.cos(2.0 * math.pi * i / n_rim),
                lens_r * math.sin(2.0 * math.pi * i / n_rim),
                0.0,
            )
            for i in range(n_rim)
        ]
        parts.append(add_tube(f"Rim_{side}", pts_rim, 1.25 * mm, m_frame, closed=True))
        parts.append(add_convex_lens(f"Lens_{side}", ctr, lens_r - 0.5 * mm, m_lens))

    # 2. Curved arch saddle bridge across nose bridge (clears bridge cleanly)
    bridge_x = rim_x_off - lens_r + 0.08 * cm
    bridge_z_end = rim_z + 0.52 * cm
    bridge_pts = []
    n_br = 18
    for i in range(n_br + 1):
        u = i / float(n_br)
        ang = u * math.pi
        lx = bridge_x * math.cos(ang)  # +bridge_x -> -bridge_x
        arch_z = bridge_z_end - rim_z + 0.38 * cm * math.sin(ang)
        arch_y = (nose_b.y - 0.35 * cm - y_lens) * math.sin(ang)
        bridge_pts.append(panto_pt(Vector((eye_mid.x, y_lens, rim_z)), lx, arch_z, arch_y))
    parts.append(add_tube("Bridge", bridge_pts, 1.20 * mm, m_frame, closed=False))

    # 3. Gooseneck nose-pad arms + translucent oval silicone nose pads hugging nasal sidewalls
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        ctr = c_l if sgn > 0 else c_r
        p0 = panto_pt(ctr, -sgn * (lens_r - 0.05 * cm), -0.05 * cm, 0.12 * cm)
        p1 = p0 + Vector((-sgn * 0.22 * cm, 0.55 * cm, -0.20 * cm))
        p2 = Vector((eye_mid.x + sgn * 0.96 * cm, nose_b.y - 0.55 * cm, nose_b.z - 0.95 * cm))
        p3 = Vector((eye_mid.x + sgn * 0.88 * cm, nose_b.y - 0.25 * cm, nose_b.z - 1.15 * cm))
        parts.append(add_tube(f"PadArm_{side}", [p0, p1, p2, p3], 0.58 * mm, m_frame, closed=False))

        # Oval translucent silicone nose pad tilted to sit flush along nasal wall
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=1.0)
        scale_mat = Matrix.Diagonal((1.0 * mm, 2.2 * mm, 3.8 * mm, 1.0))
        bmesh.ops.transform(bm, matrix=scale_mat, verts=bm.verts)
        pmesh = bpy.data.meshes.new(f"NosePad_{side}")
        bm.to_mesh(pmesh)
        bm.free()
        pad_obj = bpy.data.objects.new(f"NosePad_{side}", pmesh)
        bpy.context.scene.collection.objects.link(pad_obj)
        pad_obj.location = p3
        pad_obj.rotation_euler = (
            math.radians(-18.0),
            sgn * math.radians(24.0),
            sgn * math.radians(-14.0),
        )
        pad_obj.data.materials.append(m_pad)
        for poly in pad_obj.data.polygons:
            poly.use_smooth = True
        parts.append(pad_obj)

    # 4. Endpieces, barrel hinges, tapered temples clearing cheekbones & hooking behind both ears
    for side, sgn, tmpl, ear in (("L", 1.0, temple_l, ear_l), ("R", -1.0, temple_r, ear_r)):
        ctr = c_l if sgn > 0 else c_r
        hinge_a = panto_pt(ctr, sgn * (lens_r + 0.02 * cm), 0.30 * cm, 0.05 * cm)
        hinge_b = hinge_a + Vector((sgn * 0.42 * cm, 0.38 * cm, 0.04 * cm))
        parts.append(
            add_tube(f"Endpiece_{side}", [hinge_a, hinge_b], 1.45 * mm, m_frame, closed=False)
        )

        # Temple path: clear temple landmark laterally by +0.65 cm -> ear top groove -> hook behind ear
        t_x_mid = sgn * max(abs(hinge_b.x), abs(tmpl.x) + 0.65 * cm)
        ear_x = sgn * max(abs(ear.x) + 0.18 * cm, abs(tmpl.x) + 0.45 * cm)
        ear_top = Vector((ear_x, ear.y - 0.55 * cm, ear.z + 1.85 * cm))
        ear_back = Vector((ear_x - sgn * 0.12 * cm, ear.y + 0.78 * cm, ear.z + 1.45 * cm))
        ear_drop = Vector((ear_x - sgn * 0.25 * cm, ear.y + 1.75 * cm, ear.z - 0.15 * cm))
        ear_tip = Vector((ear_x - sgn * 0.30 * cm, ear.y + 2.05 * cm, ear.z - 1.25 * cm))

        # Smooth temple straight section -> curved behind-ear hook
        ctrl_pts = [
            hinge_b,
            Vector((t_x_mid, tmpl.y - 0.4 * cm, hinge_b.z + 0.12 * cm)),
            Vector((ear_x, ear.y - 2.6 * cm, ear_top.z + 0.08 * cm)),
            ear_top,
            ear_back,
            ear_drop,
            ear_tip,
        ]
        # Sample smooth Catmull-Rom / quadratic spline sub-points
        dense: list[Vector] = []
        for i in range(len(ctrl_pts) - 1):
            p_prev = ctrl_pts[max(0, i - 1)]
            p_a = ctrl_pts[i]
            p_b = ctrl_pts[i + 1]
            p_next = ctrl_pts[min(len(ctrl_pts) - 1, i + 2)]
            for s in range(6):
                t = s / 6.0
                t2 = t * t
                t3 = t2 * t
                pt = 0.5 * (
                    (2.0 * p_a)
                    + (-p_prev + p_b) * t
                    + (2.0 * p_prev - 5.0 * p_a + 4.0 * p_b - p_next) * t2
                    + (-p_prev + 3.0 * p_a - 3.0 * p_b + p_next) * t3
                )
                dense.append(pt)
        dense.append(ctrl_pts[-1])

        # Split metal temple shaft & slim matte-silicone rear ear-tip sleeve
        split_idx = int(len(dense) * 0.72)
        radii_metal = [
            1.10 * mm - 0.25 * mm * (i / max(1, split_idx)) for i in range(split_idx + 1)
        ]
        parts.append(add_tube(f"Temple_{side}", dense[: split_idx + 1], radii_metal, m_frame))
        tip_pts = dense[split_idx:]
        radii_tip = [
            1.25 * mm - 0.20 * mm * (i / max(1, len(tip_pts) - 1)) for i in range(len(tip_pts))
        ]
        parts.append(add_tube(f"EarTip_{side}", tip_pts, radii_tip, m_pad))

    # Join all parts into ONE clean StaticMesh FBX keeping all 3 material slots
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    glasses = bpy.context.active_object
    glasses.name = "SM_StudioTwin_Glasses_Cinema"
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    bpy.ops.object.select_all(action="DESELECT")
    glasses.select_set(True)
    bpy.context.view_layer.objects.active = glasses
    bpy.ops.export_scene.fbx(
        filepath=str(OUT_FBX),
        use_selection=True,
        object_types={"MESH"},
        add_leaf_bones=False,
        bake_anim=False,
        axis_forward="-Y",
        axis_up="Z",
        apply_scale_options="FBX_SCALE_ALL",
        mesh_smooth_type="FACE",
    )
    print(
        f"[TwinGlasses] Exported {OUT_FBX} ({OUT_FBX.stat().st_size} bytes, "
        f"verts={len(glasses.data.vertices)}, mats={[m.name for m in glasses.data.materials]})"
    )


if __name__ == "__main__":
    _main_blender()
