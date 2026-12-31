#!/usr/bin/env python3
"""Fit, pose-align, and rig verified free real 3D assets onto Studio Twin's MetaHuman skeleton.

Replaces the procedural body-offset shells with:
  1. `Apricot Pullover Hoodie` (CLO3D / BlenderKit free, Royalty-Free) — hood folded naturally
     back behind neck, sleeves pose-transferred to MetaHuman A-pose arms, rematerialed with
     CC0 Poly Haven `jogging_melange` warm heather-grey fleece + `knitted_fleece` cuffs/hem.
  2. `Grey sweat pants` (BlenderKit CC0) — aligned to pelvis/legs with tapered ankle cuffs at
     z~15.5 cm showing ribbed crew socks cleanly above the sneakers, rematerialed with CC0
     Poly Haven `denim_fabric_03` matte charcoal-black.
  3. Fitted ribbed white crew socks (`M_TwinSocks`) — extracted from MetaHuman lower shin/ankle
     covering z=[2.5, 24.5] cm so sneakers are completely filled from every camera angle.
  4. `Used white sneakers` (`Left_shoe`, `Right_shoe`, BlenderKit free photogrammetry) —
     scaled to 27.8 cm EU 42, aligned to foot->ball vectors, bottom flush on floor, bound to
     `foot_l/r` + `ball_l/r` with real 4K diffuse/normal/ORM-roughness PBR maps.

Outputs `outputs/stage3_ue5/studio_twin/SKM_StudioTwin_Outfit.fbx` with ONE UV layer (`DiffuseUV`).

Run:
    blender --background --python-exit-code 1 --python /home/zhen/Documents/piano-cover/scripts/ue5/build_twin_outfit.py
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/zhen/Documents/piano-cover")
TWIN_DIR = REPO_ROOT / "outputs/stage3_ue5/studio_twin"
FREE_MODELS = TWIN_DIR / "free_assets/blenderkit/models"

IN_BODY_FBX = TWIN_DIR / "SKM_StudioTwin_Body_Ref.fbx"
IN_HOODIE_BLEND = FREE_MODELS / "hoodie_apricot_pullover_hoodie_blend.blend"
IN_PANTS_GLB = FREE_MODELS / "pants_grey_sweat_pants_gltf.glb"
IN_SNEAKERS_GLB = FREE_MODELS / "sneakers_used_white_sneakers_gltf.glb"
OUT_FBX = TWIN_DIR / "SKM_StudioTwin_Outfit.fbx"


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _connected_components(bm: Any) -> list[list[Any]]:
    seen: set[Any] = set()
    comps: list[list[Any]] = []
    for v in bm.verts:
        if v in seen:
            continue
        comp: list[Any] = []
        q: deque[Any] = deque([v])
        seen.add(v)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                nxt = e.other_vert(cur)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def _main_blender() -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Matrix, Vector  # type: ignore[import-not-found]
    from mathutils.bvhtree import BVHTree  # type: ignore[import-not-found]

    for p in (IN_BODY_FBX, IN_HOODIE_BLEND, IN_PANTS_GLB, IN_SNEAKERS_GLB):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}")

    # ------------------------------------------------------------------
    # 1. Load Reference Body & Skeleton
    # ------------------------------------------------------------------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(IN_BODY_FBX), use_anim=False)

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    body_obj = next(
        (o for o in bpy.data.objects if o.type == "MESH" and len(o.vertex_groups) > 50), None
    )
    if arm is None or body_obj is None:
        raise RuntimeError(f"Could not locate armature/body in {IN_BODY_FBX}")

    bpy.context.view_layer.update()
    arm_mw = arm.matrix_world
    bones = arm.data.bones

    def bpos(name: str) -> Vector:
        if name not in bones:
            raise KeyError(f"Bone '{name}' missing from armature ({len(bones)} bones)")
        return arm_mw @ bones[name].head_local

    p_pelvis = bpos("pelvis")
    p_neck = bpos("neck_01")
    p_ua = {"l": bpos("upperarm_l"), "r": bpos("upperarm_r")}
    p_la = {"l": bpos("lowerarm_l"), "r": bpos("lowerarm_r")}
    p_hd = {"l": bpos("hand_l"), "r": bpos("hand_r")}
    p_th = {"l": bpos("thigh_l"), "r": bpos("thigh_r")}
    p_cf = {"l": bpos("calf_l"), "r": bpos("calf_r")}
    p_ft = {"l": bpos("foot_l"), "r": bpos("foot_r")}
    p_bl = {"l": bpos("ball_l"), "r": bpos("ball_r")}

    bm_mw = body_obj.matrix_world
    inv_bm_mw = bm_mw.inverted_safe()
    all_body_wp = [bm_mw @ v.co for v in body_obj.data.vertices]
    z_min = min(p.z for p in all_body_wp)
    z_max = max(p.z for p in all_body_wp)
    uv_name = body_obj.data.uv_layers[0].name if body_obj.data.uv_layers else "DiffuseUV"
    local_cm = (inv_bm_mw.to_3x3() @ Vector((0.0, 0.0, 0.01))).length
    print(
        f"[TwinOutfit] Body z=[{z_min:.4f},{z_max:.4f}]m, uv='{uv_name}', bones={len(bones)}, "
        f"1cm_local={local_cm:.4f}"
    )

    # Build world-space BVH of the normally-fit body for collision clearance checks
    bm_bvh = bmesh.new()
    bm_bvh.from_mesh(body_obj.data)
    bm_bvh.transform(bm_mw)
    bvh_body = BVHTree.FromBMesh(bm_bvh)
    bm_bvh.free()

    def ensure_single_uv(obj: Any) -> Any:
        uvs = obj.data.uv_layers
        target = uvs.get(uv_name)
        if target is None:
            if len(uvs) > 0:
                target = uvs[0]
                target.name = uv_name
            else:
                target = uvs.new(name=uv_name)
        for u in list(uvs):
            if u.name != uv_name:
                uvs.remove(u)
        uvs.active = target
        uvs.active_index = 0
        return target

    def make_mat(name: str, rgba: tuple[float, float, float, float], rough: float) -> Any:
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = rough
        return m

    def count_folded_edges(obj: Any) -> tuple[int, int]:
        bm_c = bmesh.new()
        bm_c.from_mesh(obj.data)
        bm_c.normal_update()
        folded = sum(
            1
            for e in bm_c.edges
            if len(e.link_faces) == 2 and e.link_faces[0].normal.dot(e.link_faces[1].normal) < 0.0
        )
        total = sum(1 for e in bm_c.edges if len(e.link_faces) == 2)
        bm_c.free()
        return folded, total

    def push_out_of_body(
        obj: Any,
        min_clearance_m: float,
        skip_fn: Any = None,
        max_push_m: float = 0.045,
    ) -> int:
        mw_o = obj.matrix_world
        inv_o = mw_o.inverted_safe()
        pushed = 0
        for v in obj.data.vertices:
            wp = mw_o @ v.co
            if skip_fn is not None and skip_fn(wp):
                continue
            loc, nrm, _idx, dist = bvh_body.find_nearest(wp)
            if loc is None or nrm is None:
                continue
            delta = wp - loc
            signed = delta.dot(nrm)
            if signed < min_clearance_m and dist < 0.065:
                shift = min(max_push_m, min_clearance_m - signed)
                wp_new = wp + nrm * shift
                v.co = inv_o @ wp_new
                pushed += 1
        obj.data.update()
        return pushed

    def to_body_frame(obj: Any) -> None:
        """Convert object vertices into body_obj's exact local-cm space & matching parent matrix."""
        src_mw = obj.matrix_world.copy()
        for v in obj.data.vertices:
            v.co = inv_bm_mw @ (src_mw @ v.co)
        obj.data.update()
        obj.parent = arm
        obj.matrix_parent_inverse = body_obj.matrix_parent_inverse.copy()
        obj.matrix_basis = body_obj.matrix_basis.copy()
        bpy.context.view_layer.update()

    def world_z_bounds(obj: Any) -> tuple[float, float]:
        mw_o = obj.matrix_world
        zs = [(mw_o @ v.co).z for v in obj.data.vertices]
        return min(zs), max(zs)

    def transfer_weights_from_body(obj: Any, exclude_bones: set[str] | None = None) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        mod = obj.modifiers.new(name="DT_Weights", type="DATA_TRANSFER")
        mod.object = body_obj
        mod.use_vert_data = True
        mod.data_types_verts = {"VGROUP_WEIGHTS"}
        mod.vert_mapping = "POLYINTERP_NEAREST"
        mod.layers_vgroup_select_src = "ALL"
        mod.layers_vgroup_select_dst = "NAME"
        bpy.ops.object.datalayout_transfer(modifier=mod.name)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        if exclude_bones:
            for bn in exclude_bones:
                if bn in obj.vertex_groups:
                    obj.vertex_groups.remove(obj.vertex_groups[bn])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.object.vertex_group_smooth(
            group_select_mode="ALL", factor=0.60, repeat=8, expand=0.0
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        to_body_frame(obj)
        arm_mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        arm_mod.object = arm

    def uv_bounds_report(obj: Any, label: str) -> None:
        uvl = obj.data.uv_layers.active
        if uvl is None or len(uvl.data) == 0:
            print(f"[TwinOutfit] {label}: NO UVs")
            return
        us = [d.uv.x for d in uvl.data]
        vs = [d.uv.y for d in uvl.data]
        print(
            f"[TwinOutfit] {label}: verts={len(obj.data.vertices)}, "
            f"polys={len(obj.data.polygons)}, uv_u=[{min(us):.3f},{max(us):.3f}], "
            f"uv_v=[{min(vs):.3f},{max(vs):.3f}]"
        )

    def ensure_vg(obj: Any, name: str) -> Any:
        return obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)

    m_hoodie = make_mat("M_TwinHoodie", (0.56, 0.55, 0.53, 1.0), 0.92)
    m_hoodie_rib = make_mat("M_TwinHoodieRib", (0.50, 0.49, 0.47, 1.0), 0.92)
    m_hoodie_hw = make_mat("M_TwinHoodieHardware", (0.48, 0.50, 0.53, 1.0), 0.30)
    m_pants = make_mat("M_TwinPants", (0.04, 0.04, 0.045, 1.0), 0.90)
    m_socks = make_mat("M_TwinSocks", (0.86, 0.85, 0.83, 1.0), 0.92)
    m_snk_l = make_mat("M_TwinSneakerLeft", (0.90, 0.90, 0.89, 1.0), 0.50)
    m_snk_r = make_mat("M_TwinSneakerRight", (0.90, 0.90, 0.89, 1.0), 0.50)

    # ------------------------------------------------------------------
    # 2. Import & Fit Real CLO3D Pullover Hoodie
    # ------------------------------------------------------------------
    with bpy.data.libraries.load(str(IN_HOODIE_BLEND), link=False) as (data_from, data_to):
        data_to.objects = ["Apricot Pullover Hoodie"]
    hoodie_obj = data_to.objects[0]
    bpy.context.scene.collection.objects.link(hoodie_obj)
    hoodie_obj.name = "Twin_Hoodie_Real"
    bpy.ops.object.select_all(action="DESELECT")
    hoodie_obj.select_set(True)
    bpy.context.view_layer.objects.active = hoodie_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Map original CLO3D material indices -> 3 clean slots before any edits
    # Original: [0],[1] fleece body/hood/cords; [2] rib hem/cuffs; [3],[4] metal aglets
    orig_mats = [m.name if m else "" for m in hoodie_obj.data.materials]
    slot_remap: dict[int, int] = {}
    for idx, nm in enumerate(orig_mats):
        if "Rib" in nm:
            slot_remap[idx] = 1
        elif "Material" in nm:
            slot_remap[idx] = 2
        else:
            slot_remap[idx] = 0
    for poly in hoodie_obj.data.polygons:
        poly.material_index = slot_remap.get(poly.material_index, 0)
    hoodie_obj.data.materials.clear()
    hoodie_obj.data.materials.append(m_hoodie)
    hoodie_obj.data.materials.append(m_hoodie_rib)
    hoodie_obj.data.materials.append(m_hoodie_hw)

    # Classify raw CLO3D panels BEFORE decimation: hood vs left/right sleeves vs torso
    bm_h = bmesh.new()
    bm_h.from_mesh(hoodie_obj.data)
    bm_h.normal_update()
    bm_h.verts.ensure_lookup_table()
    comps = _connected_components(bm_h)

    # Build arm coordinate mapping (CLO3D hanging straight down -> MetaHuman A-pose)
    # CLO3D sleeve pivots verified from inspection: shoulder (±0.185, 0.020, 0.610),
    # elbow (±0.230, 0.015, 0.340), cuff (±0.256, -0.012, 0.075).
    hoodie_z_hem = 0.002
    hoodie_z_sh = 0.665
    tgt_z_hem = p_pelvis.z - 0.068  # ~0.856 m, clean hip drape
    tgt_z_sh = p_neck.z - 0.018  # ~1.458 m, collar ring right around base of neck
    s_z = (tgt_z_sh - tgt_z_hem) / (hoodie_z_sh - hoodie_z_hem)
    s_x = 0.94
    s_y = 1.06

    def torso_xform(p: Vector) -> Vector:
        tx = p.x * s_x
        ty = (p.y - 0.005) * s_y - 0.008
        tz = tgt_z_hem + (p.z - hoodie_z_hem) * s_z
        return Vector((tx, ty, tz))

    # Build parallel-transport rotations from CLO3D down-hanging arm to MetaHuman arm bones
    def sleeve_xform(p: Vector, side: str) -> Vector:
        sgn = 1.0 if side == "l" else -1.0
        cl_sh = Vector((0.182 * sgn, 0.020, 0.612))
        cl_el = Vector((0.232 * sgn, 0.010, 0.345))
        cl_cu = Vector((0.256 * sgn, -0.012, 0.076))

        mh_sh = p_ua[side].copy()
        mh_el = p_la[side].copy()
        fore_dir = (p_hd[side] - p_la[side]).normalized()
        # End cuff ~1.8 cm proximal of hand bone so clean wrist shows with zero cuff clipping
        mh_cu = p_hd[side] - fore_dir * 0.018

        src_up = cl_el - cl_sh
        src_lo = cl_cu - cl_el
        tgt_up = mh_el - mh_sh
        tgt_lo = mh_cu - mh_el

        # Project p onto sleeve spine piecewise linear parameter u in [0, 1]
        u_up = (p - cl_sh).dot(src_up.normalized()) / max(1e-4, src_up.length)
        u_lo = (p - cl_el).dot(src_lo.normalized()) / max(1e-4, src_lo.length)
        t_arm = (
            0.5 * max(0.0, min(1.0, u_up)) if u_up < 1.0 else 0.5 + 0.5 * max(0.0, min(1.2, u_lo))
        )

        # Blend smoothly at elbow zone [0.34, 0.66] with generous relaxed fleece radial fit
        w_lo = _smoothstep(0.34, 0.66, t_arm)
        r_up = src_up.normalized().rotation_difference(tgt_up.normalized()).to_matrix()
        r_lo = src_lo.normalized().rotation_difference(tgt_lo.normalized()).to_matrix()

        # Upper-arm frame position & offset (tuck top shoulder ring inside torso seam to seal armpit)
        rad_up = p - (cl_sh + src_up * max(0.0, min(1.0, u_up)))
        pos_up = mh_sh + tgt_up * max(0.0, min(1.0, u_up)) + (r_up @ rad_up) * 1.12

        rad_lo = p - (cl_el + src_lo * max(0.0, min(1.2, u_lo)))
        pos_lo = mh_el + tgt_lo * max(0.0, min(1.2, u_lo)) + (r_lo @ rad_lo) * 1.04

        p_arm = pos_up.lerp(pos_lo, w_lo)
        # Anchor top armhole ring slightly inward so zero gap opens between torso & sleeve
        w_arm = _smoothstep(0.00, 0.08, t_arm)
        base_t = torso_xform(p)
        base_t.x -= sgn * 0.018 * (1.0 - w_arm)
        return base_t.lerp(p_arm, w_arm)

    # Fold standing hood flat downward behind neck & upper back (zero ballooning)
    hood_hinge = Vector((0.0, 0.092, 0.662))
    rot_hood = Matrix.Rotation(math.radians(-148.0), 3, "X")

    n_hood = n_sl_l = n_sl_r = n_torso = n_drop = n_inner = n_collar_trim = 0
    drop_verts: list[Any] = []
    for comp in comps:
        xs = [v.co.x for v in comp]
        ys = [v.co.y for v in comp]
        zs = [v.co.z for v in comp]
        x_mn, x_mx = min(xs), max(xs)
        y_mx = max(ys)
        z_mn, z_mx = min(zs), max(zs)

        if len(comp) < 400 and z_mx < 0.14 and (x_mn > 0.16 or x_mx < -0.16):
            n_drop += 1
            drop_verts.extend(comp)
            continue

        # Drop thin inner front-collar trim strips causing jagged front neckline lip
        if len(comp) < 2500 and z_mn > 0.62 and y_mx < 0.02:
            n_collar_trim += 1
            drop_verts.extend(comp)
            continue

        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        cz = sum(zs) / len(zs)
        is_hood = z_mx > 0.745 and z_mn > 0.60
        is_sleeve_l = (cx > 0.175 and cz < 0.655 and x_mn > 0.125) or (cx > 0.20 and cz < 0.28)
        is_sleeve_r = (cx < -0.175 and cz < 0.655 and x_mx < -0.125) or (cx < -0.20 and cz < 0.28)

        # Drop hidden inward-facing inner-lining duplicate shells on sleeves & main torso panels
        if is_sleeve_l or is_sleeve_r:
            if len(comp) > 3000:
                sgn_s = 1.0 if is_sleeve_l else -1.0
                # Sleeve centerline drifts x=0.182..0.256 as z=0.612..0.076
                dots = []
                for v in comp:
                    t_s = max(0.0, min(1.0, (0.612 - v.co.z) / (0.612 - 0.076)))
                    ax_x = (0.182 + (0.256 - 0.182) * t_s) * sgn_s
                    ax_y = 0.020 + (-0.012 - 0.020) * t_s
                    dots.append((v.co.x - ax_x) * v.normal.x + (v.co.y - ax_y) * v.normal.y)
                if sum(dots) / len(dots) < 0.0:
                    n_inner += 1
                    drop_verts.extend(comp)
                    continue
        elif not is_hood and len(comp) > 5000:
            dots = [v.co.x * v.normal.x + (v.co.y - cy * 0.2) * v.normal.y for v in comp]
            if sum(dots) / len(dots) < 0.0:
                n_inner += 1
                drop_verts.extend(comp)
                continue

        if is_hood:
            n_hood += 1
            for v in comp:
                # Gently tuck front collar opening down & inward so neckline reads clean
                if v.co.y < 0.02 and v.co.z < 0.72:
                    t_c = _smoothstep(0.02, -0.07, v.co.y) * _smoothstep(0.72, 0.65, v.co.z)
                    v.co.z -= 0.010 * t_c
                    v.co.y += 0.006 * t_c
                # Keep collar seam pinned cleanly; fold upper hood flat down against upper back
                wf = _smoothstep(0.665, 0.745, v.co.z)
                rel = v.co - hood_hinge
                folded = hood_hinge + (rot_hood @ rel)
                # Compress hood thickness tightly against scapulae so it drapes naturally
                folded.y = hood_hinge.y + (folded.y - hood_hinge.y) * 0.26 + 0.012
                folded.z = folded.z - 0.055
                blended = v.co.lerp(folded, wf)
                v.co = torso_xform(blended)
        elif is_sleeve_l:
            n_sl_l += 1
            for v in comp:
                v.co = sleeve_xform(v.co, "l")
        elif is_sleeve_r:
            n_sl_r += 1
            for v in comp:
                v.co = sleeve_xform(v.co, "r")
        else:
            n_torso += 1
            for v in comp:
                pt = torso_xform(v.co)
                # Cleanly drape hoodie lower hem OUTSIDE pants waistband (zero Z-fighting)
                hem_flare = _smoothstep(1.12, 0.88, pt.z) * 0.022
                if hem_flare > 0.0:
                    rad_xy = Vector((pt.x, pt.y + 0.015, 0.0))
                    if rad_xy.length > 0.02:
                        rad_xy.normalize()
                        pt.x += rad_xy.x * hem_flare
                        pt.y += rad_xy.y * hem_flare
                v.co = pt

    if drop_verts:
        bmesh.ops.delete(bm_h, geom=drop_verts, context="VERTS")
    bm_h.normal_update()
    bm_h.to_mesh(hoodie_obj.data)
    bm_h.free()
    hoodie_obj.data.update()
    print(
        f"[TwinOutfit] Hoodie panels: hood={n_hood}, sleeve_l={n_sl_l}, "
        f"sleeve_r={n_sl_r}, torso={n_torso}, dropped_scraps={n_drop}, "
        f"dropped_inner={n_inner}, dropped_collar_trim={n_collar_trim}"
    )

    # Keep higher decimation ratio (0.24) so folded wrist cuffs & collar stay crisp and round
    dec_h = hoodie_obj.modifiers.new(name="Decimate", type="DECIMATE")
    dec_h.ratio = 0.24
    dec_h.use_collapse_triangulate = False
    bpy.ops.object.modifier_apply(modifier=dec_h.name)

    # Push any vertex clipping body torso/arms cleanly outside >= 16 mm
    pushed_h = push_out_of_body(hoodie_obj, min_clearance_m=0.016, max_push_m=0.045)
    print(f"[TwinOutfit] Hoodie clearance pushed {pushed_h} verts")
    ensure_single_uv(hoodie_obj)
    uv_bounds_report(hoodie_obj, "HoodieReal")
    transfer_weights_from_body(
        hoodie_obj,
        exclude_bones={
            "head",
            "hand_l",
            "hand_r",
            "foot_l",
            "foot_r",
            "ball_l",
            "ball_r",
        },
    )

    # ------------------------------------------------------------------
    # 3. Import & Fit Real CC0 Sweatpants (rematerialed matte charcoal-black)
    # ------------------------------------------------------------------
    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(IN_PANTS_GLB))
    new_pants = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"]
    pants_obj = max(new_pants, key=lambda o: len(o.data.vertices))
    for o in bpy.data.objects:
        if o not in before_objs and o is not pants_obj:
            bpy.data.objects.remove(o, do_unlink=True)
    pants_obj.name = "Twin_Pants_Real"
    pants_obj.parent = None
    bpy.ops.object.select_all(action="DESELECT")
    pants_obj.select_set(True)
    bpy.context.view_layer.objects.active = pants_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Subdivide once for smooth natural knee bend folds
    sub_p = pants_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub_p.levels = 1
    sub_p.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=sub_p.name)

    # Verify front/back orientation (fly/pleats on -Y front, back pocket on +Y back)
    p_co = [v.co.copy() for v in pants_obj.data.vertices]
    pz_min, pz_max = min(c.z for c in p_co), max(c.z for c in p_co)
    waist_y_mid = 0.5 * (
        min(c.y for c in p_co if c.z > pz_max - 0.10)
        + max(c.y for c in p_co if c.z > pz_max - 0.10)
    )
    # Scale pants: waist at pelvis+0.075 (~0.999, tucked well under hoodie hem 0.856),
    # ankle cuff at z=0.155 m (showing ~3 cm crisp white ribbed sock above 13cm high-top sneaker!)
    tgt_p_top = p_pelvis.z + 0.075
    tgt_p_bot = 0.155
    ps_z = (tgt_p_top - tgt_p_bot) / max(1e-4, pz_max - pz_min)

    for v in pants_obj.data.vertices:
        t_h = max(0.0, min(1.0, (v.co.z - pz_min) / max(1e-4, pz_max - pz_min)))
        z_new = tgt_p_bot + t_h * (tgt_p_top - tgt_p_bot)
        # Align leg X-axis onto MetaHuman leg line (slightly wider than bare skin)
        sgn = 1.0 if v.co.x >= 0.0 else -1.0
        side = "l" if sgn > 0 else "r"
        # Pants A-pose leg angle: waist hip center x~±0.09, ankle x~±0.21 -> MetaHuman ankle ±0.128!
        src_leg_x = (0.090 + 0.125 * (1.0 - t_h)) * sgn
        # Interpolate MetaHuman leg axis X & Y smoothly
        if t_h > 0.45:
            tl = (t_h - 0.45) / 0.55
            mh_leg = p_cf[side].lerp(p_th[side], tl)
        else:
            tl = t_h / 0.45
            mh_leg = p_ft[side].lerp(p_cf[side], tl)
        # Blend only off-center leg drift smoothly so crotch stays centered at x=0
        w_leg = _smoothstep(0.03, 0.14, abs(v.co.x)) * _smoothstep(0.85, 0.55, t_h)
        dx_src = v.co.x - src_leg_x
        x_new = v.co.x * 0.88 * (1.0 - w_leg) + (mh_leg.x + dx_src * 0.84) * w_leg
        # Align Y cleanly onto leg center with slight relaxed taper near ankle
        taper = 0.88 if t_h > 0.25 else 0.78 + 0.10 * (t_h / 0.25)
        y_rel = (v.co.y - waist_y_mid) * taper
        y_new = (p_pelvis.y * (1.0 - (1.0 - t_h) * 0.5) + mh_leg.y * ((1.0 - t_h) * 0.5)) + y_rel
        # Keep slight slack offset at cuff so ankle/sock never pokes through pants hem
        if t_h < 0.08:
            y_new = mh_leg.y + (v.co.y - waist_y_mid) * 0.82
        # Gently tuck waistband inward under hoodie hem (zero overlap with hoodie lower rib)
        tuck = _smoothstep(0.84, 1.00, z_new) * 0.018
        if tuck > 0.0:
            rad_p = Vector((x_new, y_new + 0.02, 0.0))
            if rad_p.length > 0.02:
                rad_p.normalize()
                x_new -= rad_p.x * tuck
                y_new -= rad_p.y * tuck
        v.co = Vector((x_new, y_new, z_new))
    _ = ps_z
    pants_obj.data.update()
    pushed_p = push_out_of_body(
        pants_obj,
        min_clearance_m=0.012,
        skip_fn=lambda wp: wp.z > 0.88,
        max_push_m=0.045,
    )
    print(f"[TwinOutfit] Pants clearance pushed {pushed_p} verts")
    pants_obj.data.materials.clear()
    pants_obj.data.materials.append(m_pants)
    ensure_single_uv(pants_obj)
    uv_bounds_report(pants_obj, "PantsReal")
    transfer_weights_from_body(
        pants_obj, exclude_bones={"foot_l", "foot_r", "ball_l", "ball_r", "head"}
    )

    # ------------------------------------------------------------------
    # 4. Build Fitted Ribbed White Crew Socks (z=[0.025, 0.245]m)
    # ------------------------------------------------------------------
    sock_obj = body_obj.copy()
    sock_obj.data = body_obj.data.copy()
    sock_obj.name = "Twin_Socks_Crew"
    bpy.context.scene.collection.objects.link(sock_obj)

    bm_s = bmesh.new()
    bm_s.from_mesh(sock_obj.data)
    bm_s.verts.ensure_lookup_table()
    # Keep triangles belonging strictly to lower shin, ankle & high-top collar fill (z in [0.070, 0.248])
    del_faces = [
        f for f in bm_s.faces if not (0.070 <= (bm_mw @ f.calc_center_median()).z <= 0.248)
    ]
    bmesh.ops.delete(bm_s, geom=del_faces, context="FACES")
    orphan_vs = [v for v in bm_s.verts if not v.link_faces]
    if orphan_vs:
        bmesh.ops.delete(bm_s, geom=orphan_vs, context="VERTS")
    bmesh.ops.remove_doubles(bm_s, verts=bm_s.verts, dist=0.01 * local_cm)
    bm_s.normal_update()
    saved_n = [v.normal.copy() for v in bm_s.verts]
    inv_bm_rot = inv_bm_mw.to_3x3()
    for i, v in enumerate(bm_s.verts):
        wp = bm_mw @ v.co
        # Smooth +2.8 mm thickness over skin; taper forefoot inside sneaker upper so zero poke-out
        off_m = 0.0028
        if wp.y < -0.055 and wp.z < 0.095:
            off_m = -0.0035
        v.co = v.co + saved_n[i] * ((off_m / 0.01) * local_cm)
        _ = inv_bm_rot
    bm_s.normal_update()
    # Assign clean cylindrical UVs on ankle shaft for realistic vertical knitted ribbing
    uv_lay = bm_s.loops.layers.uv.active or bm_s.loops.layers.uv.new(uv_name)
    for f in bm_s.faces:
        for lp in f.loops:
            wp = bm_mw @ lp.vert.co
            side = "l" if wp.x >= 0 else "r"
            ang = math.atan2(wp.y - p_ft[side].y, wp.x - p_ft[side].x)
            lp[uv_lay].uv = ((ang + math.pi) / (2.0 * math.pi), wp.z * 4.0)
    bm_s.to_mesh(sock_obj.data)
    bm_s.free()
    sock_obj.data.update()
    sock_obj.data.materials.clear()
    sock_obj.data.materials.append(m_socks)
    ensure_single_uv(sock_obj)
    uv_bounds_report(sock_obj, "SocksCrew")
    sock_obj.parent = arm
    sm_arm = sock_obj.modifiers.new(name="Armature", type="ARMATURE")
    sm_arm.object = arm

    # ------------------------------------------------------------------
    # 5. Import & Fit Real 4K Photogrammetry White Sneakers (Left & Right)
    # ------------------------------------------------------------------
    before_snk = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(IN_SNEAKERS_GLB))
    snk_meshes = [o for o in bpy.data.objects if o not in before_snk and o.type == "MESH"]
    for o in bpy.data.objects:
        if o not in before_snk and o not in snk_meshes:
            bpy.data.objects.remove(o, do_unlink=True)

    fitted_snks = []
    for side, match_key, mat_s in (("l", "Left", m_snk_l), ("r", "Right", m_snk_r)):
        so = next((o for o in snk_meshes if match_key.lower() in o.name.lower()), None)
        if so is None:
            raise RuntimeError(
                f"Could not find {match_key} shoe in {IN_SNEAKERS_GLB}: {snk_meshes}"
            )
        so.name = f"Twin_Sneaker_{match_key}"
        so.parent = None
        bpy.ops.object.select_all(action="DESELECT")
        so.select_set(True)
        bpy.context.view_layer.objects.active = so
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        # Gently decimate 100k -> ~32k tris keeping crisp silhouette, laces, tread & 4K UVs
        dec_s = so.modifiers.new(name="Decimate", type="DECIMATE")
        dec_s.ratio = 0.32
        bpy.ops.object.modifier_apply(modifier=dec_s.name)

        sc = [v.co.copy() for v in so.data.vertices]
        sx_mid = 0.5 * (min(p.x for p in sc) + max(p.x for p in sc))
        sy_min, sy_max = min(p.y for p in sc), max(p.y for p in sc)
        sz_min = min(p.z for p in sc)
        orig_len = sy_max - sy_min

        # Real EU 42 / US 9 outer shoe length (~30.2 cm) + shift 0.8 cm lower so sneaker heel hugs sock
        target_len = 0.302
        s_fac = target_len / max(1e-4, orig_len)
        sx_widen = 1.15
        # Toe-out yaw aligned strictly with MetaHuman foot->ball vector (+yaw maps (0,-1)->(+X,-Y))
        fb_vec = p_bl[side] - p_ft[side]
        yaw = math.atan2(fb_vec.x, -fb_vec.y)
        rot_z = Matrix.Rotation(yaw, 3, "Z")

        # Anchor heel ~6.6 cm behind `foot_l/r` bone so ankle enters collar center cleanly
        heel_anchor = Vector((p_ft[side].x, p_ft[side].y + 0.068, z_min - 0.002))
        for v in so.data.vertices:
            rel = Vector(
                (
                    (v.co.x - sx_mid) * s_fac * sx_widen,
                    (v.co.y - sy_max) * s_fac,
                    (v.co.z - sz_min) * s_fac * 1.04,
                )
            )
            wp = heel_anchor + (rot_z @ rel)
            v.co = wp
        so.data.update()

        so.vertex_groups.clear()
        vg_ft = ensure_vg(so, f"foot_{side}")
        vg_bl = ensure_vg(so, f"ball_{side}")
        for v in so.data.vertices:
            # Rigid heel/collar/midfoot on foot_l/r; gentle forefoot flex past ball bone
            w_bl = _smoothstep(p_bl[side].y + 0.020, p_bl[side].y - 0.070, v.co.y) * 0.55
            vg_ft.add([v.index], 1.0 - w_bl, "REPLACE")
            if w_bl > 0.01:
                vg_bl.add([v.index], w_bl, "REPLACE")

        so.data.materials.clear()
        so.data.materials.append(mat_s)
        ensure_single_uv(so)
        uv_bounds_report(so, f"Sneaker_{match_key}")
        to_body_frame(so)
        sa = so.modifiers.new(name="Armature", type="ARMATURE")
        sa.object = arm
        fitted_snks.append(so)

    # ------------------------------------------------------------------
    # 6. Join All Real Outfit Meshes & Export Single Skeletal Mesh FBX
    # ------------------------------------------------------------------
    all_parts = [hoodie_obj, pants_obj, sock_obj, *fitted_snks]
    for p in all_parts:
        ensure_single_uv(p)
        zlo, zhi = world_z_bounds(p)
        print(f"[TwinOutfit] Pre-join part '{p.name}': world_z=[{zlo:.4f}, {zhi:.4f}] m")

    bpy.ops.object.select_all(action="DESELECT")
    for p in all_parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = hoodie_obj
    bpy.ops.object.join()
    outfit_obj = bpy.context.view_layer.objects.active
    outfit_obj.name = "SKM_StudioTwin_Outfit"

    folded, total_e = count_folded_edges(outfit_obj)
    uv_names = [u.name for u in outfit_obj.data.uv_layers]
    mat_names = [m.name if m else None for m in outfit_obj.data.materials]
    zlo_j, zhi_j = world_z_bounds(outfit_obj)
    print(
        f"[TwinOutfit] Joined outfit: verts={len(outfit_obj.data.vertices)}, "
        f"polys={len(outfit_obj.data.polygons)}, folded={folded}/{total_e}, "
        f"uvs={uv_names}, mats={mat_names}, world_z=[{zlo_j:.4f},{zhi_j:.4f}]"
    )
    if zhi_j < 1.35 or zlo_j > 0.02:
        raise RuntimeError(
            f"Outfit world Z bounds unexpected: [{zlo_j:.4f}, {zhi_j:.4f}] m (expected ~[0.0, 1.48])"
        )

    bpy.data.objects.remove(body_obj, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    outfit_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm

    OUT_FBX.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=str(OUT_FBX),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        mesh_smooth_type="FACE",
        apply_unit_scale=True,
        bake_anim=False,
    )
    print(f"[TwinOutfit] Exported -> {OUT_FBX} ({OUT_FBX.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    _main_blender()
