#!/usr/bin/env python3
"""Prepare, conform (from scratch, normally fit), bake, and import Studio Twin assets.

Strictly READ-ONLY against `/mnt/sandisk/UnrealEngine/AvatarStage/`.
All generated files live under `outputs/stage3_ue5/studio_twin/` and `/Game/PianoStage/StudioTwin/`.

Modes:
  1. UE 5.7 from-scratch MetaHuman conform + body sculpt + FBX/skeleton/texture export:
       UnrealEditor-Cmd ... -ExecutePythonScript=scripts/ue5/setup_studio_twin_assets.py -- --ue-conform
  2. Blender exact UV-triangle body geometry dump (in UE ref-pose cm):
       blender --background --python-exit-code 1 --python scripts/ue5/setup_studio_twin_assets.py -- --dump-body-geo
  3. Conda Python NB2 seamless outfit PBR + 3D-to-UV photoreal hand/nail/hide-mask baking:
       python scripts/ue5/setup_studio_twin_assets.py --prepare-textures
  4. UE 5.7 cinema & NB2 texture import:
       UnrealEditor-Cmd ... -ExecutePythonScript=scripts/ue5/setup_studio_twin_assets.py -- --import-textures
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/zhen/Documents/piano-cover")
AVATAR_EXPORT_DIR = Path("/mnt/sandisk/UnrealEngine/AvatarStage/Saved/StudioTwinExport")
OUT_DIR = REPO_ROOT / "outputs/stage3_ue5/studio_twin"
RAW_TEX_DIR = OUT_DIR / "raw_body_tex"

SRC_FACE_BC = AVATAR_EXPORT_DIR / "StudioTwin_Face_Basecolor.png"
SRC_TS13_BC = AVATAR_EXPORT_DIR / "StudioTwin_TS13_Basecolor.png"
SRC_TS13_NM = AVATAR_EXPORT_DIR / "StudioTwin_TS13_Normal.png"
SRC_TARGET_GLB = AVATAR_EXPORT_DIR / "SM_StudioTwin_TargetHead.glb"

ARTIFACT_DIR = Path("/home/zhen/.gemini/antigravity-cli/brain/aa2b782e-d9ba-44c0-940b-bbd1e5d9f78b")
NB2_HOODIE_FLEECE = ARTIFACT_DIR / "heather_warm_grey_french_terry_texture_1798704182263.jpg"
NB2_HOODIE_RIB = ARTIFACT_DIR / "heather_grey_ribbed_knit_swatch_1798704183483.jpg"
NB2_PANTS_TWILL = ARTIFACT_DIR / "charcoal_cotton_twill_texture_1798704183142.jpg"
NB2_SNEAKER_LEATHER = ARTIFACT_DIR / "offwhite_tumbled_calfskin_leather_1798704221152.jpg"
NB2_HAND_SKIN = ARTIFACT_DIR / "skin_texture_tileable_albedo_1798704230107.jpg"

FREE_ASSETS_DIR = OUT_DIR / "free_assets"
TEN24_DIR = FREE_ASSETS_DIR / "ten24"
TEN24_SKIN_BC = TEN24_DIR / "ten24_skin_patch_bc.png"
TEN24_SKIN_NM = TEN24_DIR / "ten24_skin_patch_nm.png"
PH_DIR = FREE_ASSETS_DIR / "polyhaven"
EXTRACTED_DIR = FREE_ASSETS_DIR / "extracted"
PH_HDRI_STUDY = PH_DIR / "brown_photostudio_01/brown_photostudio_01_2k.hdr"

OUT_FACE_BC = OUT_DIR / "T_TwinFace_BC_Cinema.png"
OUT_BODY_BC = OUT_DIR / "T_TwinBody_BC_Cinema.png"
OUT_BODY_NM = OUT_DIR / "T_TwinBody_N_Cinema.png"
OUT_BODY_RG = OUT_DIR / "T_TwinBody_R_Cinema.png"
OUT_HIDE_MASK = OUT_DIR / "T_TwinBodyHideMask.png"
OUT_TEX_META = OUT_DIR / "twin_tex_meta.json"
OUT_BODY_FBX = OUT_DIR / "SKM_StudioTwin_Body_Ref.fbx"
OUT_BODY_GEO = OUT_DIR / "body_uv_geo.npz"
OUT_BODY_SKEL = OUT_DIR / "studio_twin_body_skeleton.json"
OUT_FACE_LANDMARKS = OUT_DIR / "studio_twin_face_landmarks.json"
OUT_SETUP_REPORT = OUT_DIR / "setup_report.json"

DEST_ROOT = "/Game/PianoStage/StudioTwin"
MHC_PATH = f"{DEST_ROOT}/MHC_StudioTwin"
FACE_DST = f"{DEST_ROOT}/SKM_StudioTwin_Face"
BODY_DST = f"{DEST_ROOT}/SKM_StudioTwin_Body"
TEX_DIR = f"{DEST_ROOT}/Textures"
MAT_DIR = f"{DEST_ROOT}/Materials"
GROOM_DIR = f"{DEST_ROOT}/Grooms"
PROPS_DIR = f"{DEST_ROOT}/Props"
ANIM_DIR = f"{DEST_ROOT}/Animations"
TEMP_DIR = f"{DEST_ROOT}/TempConform"

KEY_BODY_BONES = (
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "spine_04",
    "spine_05",
    "neck_01",
    "neck_02",
    "head",
    "thigh_l",
    "calf_l",
    "foot_l",
    "ball_l",
    "thigh_r",
    "calf_r",
    "foot_r",
    "ball_r",
    "clavicle_l",
    "upperarm_l",
    "lowerarm_l",
    "lowerarm_twist_01_l",
    "lowerarm_twist_02_l",
    "hand_l",
    "index_metacarpal_l",
    "middle_metacarpal_l",
    "ring_metacarpal_l",
    "pinky_metacarpal_l",
    "thumb_01_l",
    "thumb_02_l",
    "thumb_03_l",
    "index_01_l",
    "index_02_l",
    "index_03_l",
    "middle_01_l",
    "middle_02_l",
    "middle_03_l",
    "ring_01_l",
    "ring_02_l",
    "ring_03_l",
    "pinky_01_l",
    "pinky_02_l",
    "pinky_03_l",
    "clavicle_r",
    "upperarm_r",
    "lowerarm_r",
    "lowerarm_twist_01_r",
    "lowerarm_twist_02_r",
    "hand_r",
    "index_metacarpal_r",
    "middle_metacarpal_r",
    "ring_metacarpal_r",
    "pinky_metacarpal_r",
    "thumb_01_r",
    "thumb_02_r",
    "thumb_03_r",
    "index_01_r",
    "index_02_r",
    "index_03_r",
    "middle_01_r",
    "middle_02_r",
    "middle_03_r",
    "ring_01_r",
    "ring_02_r",
    "ring_03_r",
    "pinky_01_r",
    "pinky_02_r",
    "pinky_03_r",
)

FACE_LANDMARK_BONES = (
    "head",
    "neck_01",
    "neck_02",
    "FACIAL_C_NoseBridge",
    "FACIAL_C_NoseTip",
    "FACIAL_L_Eye",
    "FACIAL_R_Eye",
    "FACIAL_L_Ear",
    "FACIAL_R_Ear",
    "FACIAL_L_Temple",
    "FACIAL_R_Temple",
    "FACIAL_L_CheekOuter",
    "FACIAL_R_CheekOuter",
    "FACIAL_C_Forehead",
)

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


def _parse_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    with path.open("rb") as f:
        magic, _ver, _length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"Not a valid GLB file: {path}")
        clen, _ctype = struct.unpack("<I4s", f.read(8))
        gltf = json.loads(f.read(clen))
        blen, _btype = struct.unpack("<I4s", f.read(8))
        bin_data = f.read(blen)
    return gltf, bin_data


def _dump_body_geo_blender() -> None:
    """Dump exact triangulated UV-to-3D geometry from SKM_StudioTwin_Body_Ref.fbx in UE cm."""
    import bpy  # type: ignore[import-not-found]
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not OUT_BODY_FBX.exists():
        raise FileNotFoundError(f"Missing body reference FBX: {OUT_BODY_FBX}")
    bpy.ops.import_scene.fbx(filepath=str(OUT_BODY_FBX), use_anim=False)

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    body = next(
        (o for o in bpy.data.objects if o.type == "MESH" and len(o.vertex_groups) > 50), None
    )
    if arm is None or body is None:
        raise RuntimeError("Could not locate armature + body mesh in FBX")

    bpy.context.view_layer.update()
    mw = body.matrix_world
    nrm_mat = mw.to_3x3().inverted_safe().transposed()
    mesh = body.data
    mesh.calc_loop_triangles()
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise RuntimeError("Body mesh missing UV layer")

    n_tris = len(mesh.loop_triangles)
    tri_pos = np.zeros((n_tris, 3, 3), dtype=np.float32)
    tri_nrm = np.zeros((n_tris, 3, 3), dtype=np.float32)
    tri_uv = np.zeros((n_tris, 3, 2), dtype=np.float32)

    for ti, lt in enumerate(mesh.loop_triangles):
        for k in range(3):
            vi = lt.vertices[k]
            li = lt.loops[k]
            wp = mw @ mesh.vertices[vi].co
            wn = (nrm_mat @ mesh.vertices[vi].normal).normalized()
            uv = uv_layer.data[li].uv
            # Convert Blender world meters (+X left, -Y front, +Z up) -> UE ref-pose cm (+X left, +Y front, +Z up)
            tri_pos[ti, k] = (wp.x * 100.0, -wp.y * 100.0, wp.z * 100.0)
            tri_nrm[ti, k] = (wn.x, -wn.y, wn.z)
            # Convert Blender UV (bottom-left) -> UE/PNG UV (top-left)
            tri_uv[ti, k] = (uv.x % 1.0, 1.0 - uv.y)

    # Sanity check against studio_twin_body_skeleton.json
    skel = json.loads(OUT_BODY_SKEL.read_text(encoding="utf-8"))["bones"]
    hl_arm = arm.matrix_world @ arm.data.bones["hand_l"].head_local
    hl_ue = np.array([hl_arm.x * 100.0, -hl_arm.y * 100.0, hl_arm.z * 100.0])
    hl_json = np.array(skel["hand_l"]["comp_translation"])
    diff_cm = float(np.linalg.norm(hl_ue - hl_json))

    avg_pos = tri_pos.mean(axis=1)
    h_mask = (np.abs(avg_pos[:, 0]) > 38.0) & (avg_pos[:, 2] > 82.0) & (avg_pos[:, 2] < 118.0)
    h_uv = tri_uv[h_mask]
    np.savez_compressed(
        OUT_BODY_GEO,
        tri_pos=tri_pos,
        tri_nrm=tri_nrm,
        tri_uv=tri_uv,
    )
    print(
        f"[TwinGeo] Wrote {OUT_BODY_GEO}: tris={n_tris}, hand_tris={int(h_mask.sum())}, "
        f"hand_v=[{h_uv[:, :, 1].min():.3f}, {h_uv[:, :, 1].max():.3f}], "
        f"hand_l_vs_json_err={diff_cm:.4f} cm"
    )


def _flatten_and_tile(img_rgb: Any, sigma: float = 64.0) -> Any:
    """Remove low-freq lighting gradient and blend borders seamlessly via half-shift mask."""
    import numpy as np
    from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]

    arr = np.asarray(img_rgb, dtype=np.float32)
    h, w, _ = arr.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    arr = arr[y0 : y0 + s, x0 : x0 + s]
    if s != 1024:
        from PIL import Image

        arr = np.asarray(
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize(
                (1024, 1024), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )

    mean_col = arr.mean(axis=(0, 1), keepdims=True)
    blur = np.stack(
        [gaussian_filter(arr[:, :, c], sigma=sigma, mode="wrap") for c in range(3)], axis=-1
    )
    flat = np.clip(arr - blur + mean_col, 0.0, 255.0)

    # Seamless cross-fade against half-shifted copy using cosine diamond window
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 1024), np.linspace(0.0, 1.0, 1024), indexing="ij")
    wx = np.sin(np.pi * xx) ** 0.75
    wy = np.sin(np.pi * yy) ** 0.75
    w_mask = (wx * wy)[:, :, None]
    shifted = np.roll(np.roll(flat, 512, axis=0), 512, axis=1)
    tiled = flat * w_mask + shifted * (1.0 - w_mask)
    return tiled


def _height_to_normal(height: Any, strength: float = 2.0) -> Any:
    """Compute tileable tangent-space normal map RGB uint8 from float height."""
    import numpy as np

    h = height.astype(np.float32)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -gx
    ny = gy  # DX/UE tangent green-up convention
    nz = np.ones_like(h)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack(
        [(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5],
        axis=-1,
    )
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def _bake_outfit_pbr(
    src_path: Path,
    prefix: str,
    normal_strength: float,
    r_range: tuple[float, float],
    target_luma: float | None = None,
    desaturate: float = 0.0,
) -> dict[str, str]:
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]

    if not src_path.exists():
        raise FileNotFoundError(f"Missing NB2 texture swatch: {src_path}")
    tiled = _flatten_and_tile(Image.open(src_path).convert("RGB"), sigma=64.0)
    luma = 0.2126 * tiled[:, :, 0] + 0.7152 * tiled[:, :, 1] + 0.0722 * tiled[:, :, 2]

    if desaturate > 0.0:
        tiled = tiled * (1.0 - desaturate) + luma[:, :, None] * desaturate
    if target_luma is not None:
        cur_m = max(1.0, float(luma.mean()))
        tiled = np.clip(tiled * (target_luma / cur_m), 0.0, 255.0)
        luma = 0.2126 * tiled[:, :, 0] + 0.7152 * tiled[:, :, 1] + 0.0722 * tiled[:, :, 2]

    # Normalized height for tangent normal & roughness variation
    h_lo, h_hi = np.percentile(luma, [2, 98])
    h_norm = np.clip((luma - h_lo) / max(1.0, h_hi - h_lo), 0.0, 1.0)
    # Remove ultra-high noise speckle slightly before Sobel
    h_smooth = gaussian_filter(h_norm, sigma=0.7, mode="wrap")
    normal_u8 = _height_to_normal(h_smooth, strength=normal_strength)

    # Higher raised yarn/pebble = slightly lower roughness; crevices = matte higher roughness
    r_min, r_hi = r_range
    r_map = r_hi - h_norm * (r_hi - r_min)
    r_u8 = np.clip(r_map * 255.0, 0.0, 255.0).astype(np.uint8)

    bc_path = OUT_DIR / f"{prefix}_BC.png"
    nm_path = OUT_DIR / f"{prefix}_N.png"
    rg_path = OUT_DIR / f"{prefix}_R.png"
    Image.fromarray(np.clip(tiled, 0.0, 255.0).astype(np.uint8), mode="RGB").save(
        bc_path, optimize=True
    )
    Image.fromarray(normal_u8, mode="RGB").save(nm_path, optimize=True)
    Image.fromarray(r_u8, mode="L").save(rg_path, optimize=True)
    print(
        f"[TwinPrep] Baked {prefix}: luma={float(luma.mean()):.1f}, "
        f"r=[{float(r_map.min()):.2f},{float(r_map.max()):.2f}]"
    )
    return {"bc": str(bc_path), "n": str(nm_path), "r": str(rg_path)}


def _rasterize_uv_buffers(
    tri_pos: Any, tri_nrm: Any, tri_uv: Any, tri_mask: Any, size: int
) -> tuple[Any, Any, Any]:
    """Exact barycentric UV rasterization of 3D positions (cm) & normals for selected triangles."""
    import numpy as np

    pos_buf = np.zeros((size, size, 3), dtype=np.float32)
    nrm_buf = np.zeros((size, size, 3), dtype=np.float32)
    cov_buf = np.zeros((size, size), dtype=bool)

    sel = np.where(tri_mask)[0]
    for ti in sel:
        uvs = tri_uv[ti] * (size - 1)
        # Skip degenerate wrap-across triangles spanning more than 0.35 in UV space
        if (uvs[:, 0].max() - uvs[:, 0].min()) > size * 0.35 or (
            uvs[:, 1].max() - uvs[:, 1].min()
        ) > size * 0.35:
            continue
        x0, y0 = uvs[0]
        x1, y1 = uvs[1]
        x2, y2 = uvs[2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-5:
            continue
        ix_min = max(0, int(math.floor(min(x0, x1, x2))))
        ix_max = min(size - 1, int(math.ceil(max(x0, x1, x2))))
        iy_min = max(0, int(math.floor(min(y0, y1, y2))))
        iy_max = min(size - 1, int(math.ceil(max(y0, y1, y2))))
        if ix_min > ix_max or iy_min > iy_max:
            continue

        xs = np.arange(ix_min, ix_max + 1, dtype=np.float32)[None, :]
        ys = np.arange(iy_min, iy_max + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not inside.any():
            continue

        p = tri_pos[ti]
        n = tri_nrm[ti]
        pi = w0[:, :, None] * p[0] + w1[:, :, None] * p[1] + w2[:, :, None] * p[2]
        ni = w0[:, :, None] * n[0] + w1[:, :, None] * n[1] + w2[:, :, None] * n[2]
        sub_pos = pos_buf[iy_min : iy_max + 1, ix_min : ix_max + 1]
        sub_nrm = nrm_buf[iy_min : iy_max + 1, ix_min : ix_max + 1]
        sub_cov = cov_buf[iy_min : iy_max + 1, ix_min : ix_max + 1]
        sub_pos[inside] = pi[inside]
        sub_nrm[inside] = ni[inside]
        sub_cov[inside] = True

    # Normalize interpolated normals
    nlen = np.linalg.norm(nrm_buf, axis=-1, keepdims=True)
    valid = cov_buf & (nlen[:, :, 0] > 1e-6)
    nrm_buf[valid] /= nlen[valid]
    return pos_buf, nrm_buf, cov_buf


def _bake_polyhaven_pbr(
    ph_id: str,
    prefix: str,
    r_range: tuple[float, float],
    target_luma: float | None = None,
    desaturate: float = 0.0,
    tint_rgb: tuple[float, float, float] | None = None,
    size: int = 2048,
) -> dict[str, str]:
    """Load real CC0 Poly Haven 2K PBR maps (nor_dx for UE5) and save tuned outfit textures."""
    import numpy as np
    from PIL import Image

    tdir = PH_DIR / ph_id
    bc_src = tdir / f"{ph_id}_Diffuse.png"
    nm_src = tdir / f"{ph_id}_nor_dx.png"
    rg_src = tdir / f"{ph_id}_Rough.png"
    for p in (bc_src, nm_src, rg_src):
        if not p.exists():
            raise FileNotFoundError(f"Missing Poly Haven map: {p}")

    bc_arr = np.asarray(
        Image.open(bc_src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    luma = 0.2126 * bc_arr[:, :, 0] + 0.7152 * bc_arr[:, :, 1] + 0.0722 * bc_arr[:, :, 2]
    if desaturate > 0.0:
        bc_arr = bc_arr * (1.0 - desaturate) + luma[:, :, None] * desaturate
    if target_luma is not None:
        cur_m = max(1.0, float(luma.mean()))
        bc_arr = np.clip(bc_arr * (target_luma / cur_m), 0.0, 255.0)
    if tint_rgb is not None:
        bc_arr = np.clip(bc_arr * np.array(tint_rgb, dtype=np.float32)[None, None, :], 0.0, 255.0)
    luma_out = 0.2126 * bc_arr[:, :, 0] + 0.7152 * bc_arr[:, :, 1] + 0.0722 * bc_arr[:, :, 2]

    nm_im = Image.open(nm_src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    rg_raw = np.asarray(
        Image.open(rg_src).convert("L").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    rg_01 = rg_raw / 255.0
    r_lo, r_hi = r_range
    rg_mapped = np.clip(
        r_lo
        + (rg_01 - float(rg_01.min()))
        * (r_hi - r_lo)
        / max(0.05, float(rg_01.max() - rg_01.min())),
        r_lo,
        r_hi,
    )

    bc_path = OUT_DIR / f"{prefix}_BC.png"
    nm_path = OUT_DIR / f"{prefix}_N.png"
    rg_path = OUT_DIR / f"{prefix}_R.png"
    Image.fromarray(np.clip(bc_arr, 0.0, 255.0).astype(np.uint8), mode="RGB").save(
        bc_path, optimize=True
    )
    nm_im.save(nm_path, optimize=True)
    Image.fromarray(np.clip(rg_mapped * 255.0, 0.0, 255.0).astype(np.uint8), mode="L").save(
        rg_path, optimize=True
    )
    print(
        f"[TwinPrep] PolyHaven {ph_id} -> {prefix}: luma={float(luma_out.mean()):.1f}, "
        f"r=[{float(rg_mapped.min()):.2f},{float(rg_mapped.max()):.2f}]"
    )
    return {"bc": str(bc_path), "n": str(nm_path), "r": str(rg_path)}


def _bake_real_sneaker_pbr(side_label: str, size: int = 2048) -> dict[str, str]:
    """Prepare crisp white photogrammetry sneaker maps (extracting G channel from glTF ORM)."""
    import numpy as np
    from PIL import Image

    bc_src = EXTRACTED_DIR / f"{side_label}_shoe_diffuse.png"
    nm_src = EXTRACTED_DIR / f"{side_label}_shoe_normal.png"
    orm_src = EXTRACTED_DIR / f"{side_label}_shoe_roughness.png"
    for p in (bc_src, nm_src, orm_src):
        if not p.exists():
            raise FileNotFoundError(f"Missing extracted sneaker map: {p}")

    bc_arr = np.asarray(
        Image.open(bc_src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    # Cleanly lift mildly dingy beige white leather toward crisp off-white while keeping stitch/tread contrast
    bc_01 = np.clip(bc_arr / 255.0, 0.0, 1.0)
    luma = 0.2126 * bc_01[:, :, 0] + 0.7152 * bc_01[:, :, 1] + 0.0722 * bc_01[:, :, 2]
    # Stronger clean-white leather lift so sneakers read unmistakably crisp white even in shadow
    leather_mask = np.clip((luma - 0.42) / 0.28, 0.0, 1.0)[:, :, None]
    lifted = np.clip((bc_01**0.72) * np.array([1.14, 1.15, 1.18])[None, None, :], 0.0, 0.98)
    out_bc = bc_01 * (1.0 - 0.90 * leather_mask) + lifted * (0.90 * leather_mask)

    # glTF ORM stores Roughness strictly in GREEN channel
    orm_arr = np.asarray(
        Image.open(orm_src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    rg_g = np.clip(orm_arr[:, :, 1] / 255.0, 0.34, 0.88)

    # Flip normal Y (OpenGL +Y -> DirectX/UE5 -Y)
    nm_arr = np.asarray(
        Image.open(nm_src).convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    ).copy()
    nm_arr[:, :, 1] = 255 - nm_arr[:, :, 1]

    prefix = f"T_Sneaker{side_label}"
    bc_path = OUT_DIR / f"{prefix}_BC.png"
    nm_path = OUT_DIR / f"{prefix}_N.png"
    rg_path = OUT_DIR / f"{prefix}_R.png"
    Image.fromarray(np.clip(out_bc * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB").save(
        bc_path, optimize=True
    )
    Image.fromarray(nm_arr, mode="RGB").save(nm_path, optimize=True)
    Image.fromarray(np.clip(rg_g * 255.0, 0.0, 255.0).astype(np.uint8), mode="L").save(
        rg_path, optimize=True
    )
    print(
        f"[TwinPrep] Real sneaker {side_label}: meanRGB={(out_bc.mean(axis=(0, 1)) * 255).round(1)}, "
        f"r=[{float(rg_g.min()):.2f},{float(rg_g.max()):.2f}]"
    )
    return {"bc": str(bc_path), "n": str(nm_path), "r": str(rg_path)}


def _paint_hand_and_nails(
    base_bc_arr: Any,
    base_nm_arr: Any,
    neck_med_srgb: list[float],
    geo_path: Path,
    skel_path: Path,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Bake 4096x4096 smooth matte Ten24 photogrammetry hand skin, soft tendons & 3-zone nails."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_dilation, gaussian_filter  # type: ignore[import-untyped]

    size = 4096
    geo = np.load(geo_path)
    tri_pos = geo["tri_pos"]
    tri_nrm = geo["tri_nrm"]
    tri_uv = geo["tri_uv"]
    skel = json.loads(skel_path.read_text(encoding="utf-8"))["bones"]

    # Harmonize body albedo hue/luminance to match StudioTwin neck border warmly
    bc = base_bc_arr.astype(np.float32).copy()
    nm = base_nm_arr.astype(np.float32).copy()
    valid_skin = (bc.mean(axis=-1) > 85.0) & (bc.mean(axis=-1) < 245.0)
    if valid_skin.any():
        cur_med = np.array(
            [float(np.median(bc[:, :, c][valid_skin])) for c in range(3)], dtype=np.float32
        )
    else:
        cur_med = np.array([196.0, 158.0, 130.0], dtype=np.float32)
    tgt = np.array([206.0, 162.0, 126.0], dtype=np.float32)
    gain = np.clip(tgt / np.maximum(cur_med, 1.0), 0.5, 2.4)
    bc = np.clip(bc * gain[None, None, :], 0.0, 255.0)

    # Silky natural youthful skin roughness (0.54 base, matte without looking chalky)
    rg = np.full((size, size), 0.54, dtype=np.float32)

    # Rasterize hand+distal-wrist region strictly using exact UV triangles at 4K density
    avg_p = tri_pos.mean(axis=1)
    hand_tri_mask = (np.abs(avg_p[:, 0]) > 34.0) & (avg_p[:, 2] > 80.0) & (avg_p[:, 2] < 120.0)
    pos_buf, nrm_buf, cov = _rasterize_uv_buffers(tri_pos, tri_nrm, tri_uv, hand_tri_mask, size)
    hand_soft = gaussian_filter(cov.astype(np.float32), sigma=4.0)
    hand_soft = np.clip(hand_soft * 1.4, 0.0, 1.0)

    # Flatten coarse T_Chr0012_Body_N by 90% on hands so zero blister/orange-peel bumps remain
    flat_n = np.array([128.0, 128.0, 255.0], dtype=np.float32)[None, None, :]
    nm = nm * (1.0 - 0.90 * hand_soft[:, :, None]) + flat_n * (0.90 * hand_soft[:, :, None])

    # 1. Real Ten24 8K photogrammetry dorsal hand skin albedo + fine micro-normal
    if TEN24_SKIN_BC.exists() and TEN24_SKIN_NM.exists():
        t24_bc_tile = _flatten_and_tile(Image.open(TEN24_SKIN_BC).convert("RGB"), sigma=64.0)
        # Mildly soften high-contrast forearm hair dark streaks while preserving real dermal pores
        t24_luma = (
            0.2126 * t24_bc_tile[:, :, 0]
            + 0.7152 * t24_bc_tile[:, :, 1]
            + 0.0722 * t24_bc_tile[:, :, 2]
        )
        t24_mean = t24_bc_tile.mean(axis=(0, 1), keepdims=True)
        t24_soft = t24_mean + (t24_bc_tile - t24_mean) * 0.55
        t24_tile_4k = np.tile(t24_soft, (4, 4, 1))[:size, :size]
        t24_mottle = t24_tile_4k - t24_tile_4k.mean(axis=(0, 1), keepdims=True)
        bc += t24_mottle * (0.32 * hand_soft[:, :, None])

        # Real Ten24 Level_02_Normal high-passed so zero low-freq curvature slope transfers
        t24_nm_raw = _flatten_and_tile(Image.open(TEN24_SKIN_NM).convert("RGB"), sigma=48.0)
        t24_nm_4k = np.tile(t24_nm_raw, (4, 4, 1))[:size, :size]
        t24_dn = t24_nm_4k - 127.5
        # Convert Y from OpenGL (+Y) to DirectX/UE5 (-Y) with subtle lifelike micro-pore detail
        nm[:, :, 0] = np.clip(nm[:, :, 0] + t24_dn[:, :, 0] * 0.26 * hand_soft, 0.0, 255.0)
        nm[:, :, 1] = np.clip(nm[:, :, 1] - t24_dn[:, :, 1] * 0.26 * hand_soft, 0.0, 255.0)

        t24_lf = t24_luma - gaussian_filter(t24_luma, sigma=10.0, mode="wrap")
        t24_lf_4k = np.tile(t24_lf, (4, 4))[:size, :size]
        rg += np.clip(-t24_lf_4k / 240.0, -0.025, 0.035) * hand_soft
    else:
        raise FileNotFoundError(
            f"Missing Ten24 photogrammetry skin patch: {TEN24_SKIN_BC} / {TEN24_SKIN_NM}"
        )

    # Extra height perturbation accumulator for soft tendons, subtle knuckle lines & nail edges
    extra_h = np.zeros((size, size), dtype=np.float32)
    nail_px_total = 0
    finger_stats: dict[str, int] = {}

    for side, sgn in (("l", 1.0), ("r", -1.0)):
        p_hand = np.array(skel[f"hand_{side}"]["comp_translation"], dtype=np.float32)
        p_idx = np.array(skel[f"index_01_{side}"]["comp_translation"], dtype=np.float32)
        p_mid = np.array(skel[f"middle_01_{side}"]["comp_translation"], dtype=np.float32)
        p_pnk = np.array(skel[f"pinky_01_{side}"]["comp_translation"], dtype=np.float32)

        # Dorsal palm normal points away from palm (compute via cross of index->pinky and hand->mid)
        v_fwd = p_mid - p_hand
        v_fwd /= max(1e-6, float(np.linalg.norm(v_fwd)))
        v_acr = p_pnk - p_idx
        v_acr /= max(1e-6, float(np.linalg.norm(v_acr)))
        dorsal_palm = np.cross(v_acr, v_fwd) * sgn
        dorsal_palm /= max(1e-6, float(np.linalg.norm(dorsal_palm)))
        # Ensure dorsal points predominantly outward/up (+Z in A-pose)
        if dorsal_palm[2] < 0.0:
            dorsal_palm = -dorsal_palm

        side_mask = cov & (pos_buf[:, :, 0] * sgn > 34.0)
        ys_s, xs_s = np.where(side_mask)
        if len(ys_s) == 0:
            continue
        p_s = pos_buf[ys_s, xs_s]
        n_s = nrm_buf[ys_s, xs_s]

        # 2. Dorsal extensor tendon ridges + subtle blue-olive subcutaneous veins
        palm_len = float(np.linalg.norm(p_mid - p_hand))
        rel_p = p_s - p_hand[None, :]
        n_dot_dors = n_s @ dorsal_palm
        dors_w = np.clip((n_dot_dors - 0.15) / 0.65, 0.0, 1.0)
        if (dors_w > 0.05).any():
            rays = [
                np.array(skel[f"{fn}_01_{side}"]["comp_translation"], dtype=np.float32) - p_hand
                for fn in ("index", "middle", "ring", "pinky")
            ]
            # Tendon ridges along each ray
            tendon_w = np.zeros(len(p_s), dtype=np.float32)
            ray_ts = []
            for rvec in rays:
                rlen = float(np.linalg.norm(rvec))
                rdir = rvec / max(1e-6, rlen)
                t_r = rel_p @ rdir
                perp = np.linalg.norm(rel_p - t_r[:, None] * rdir[None, :], axis=-1)
                env_f = np.where(
                    (t_r > 0.8) & (t_r < rlen + 0.8),
                    np.maximum(0.0, np.sin(np.clip(t_r / rlen, 0.0, 1.0) * math.pi)) ** 0.7,
                    0.0,
                )
                tendon_w = np.maximum(tendon_w, env_f * np.exp(-((perp / 0.34) ** 2)))
                ray_ts.append((t_r / rlen, perp))
            tw = tendon_w * dors_w
            bc[ys_s, xs_s] += np.array([7.5, 5.5, 4.0], dtype=np.float32)[None, :] * tw[:, None]
            extra_h[ys_s, xs_s] += 0.42 * tw

            # Subtle organic dorsal veins in inter-metacarpal valleys (opacity ~7%)
            for (ta, pa), (tb, pb) in zip(ray_ts[:-1], ray_ts[1:], strict=True):
                mid_t = 0.5 * (ta + tb)
                wave = 0.25 * np.sin(mid_t * 11.0 + sgn * 1.4)
                valley = np.exp(-(((pa - pb - wave) / 0.24) ** 2))
                v_env = np.where(
                    (mid_t > 0.16) & (mid_t < 0.86),
                    np.maximum(0.0, np.sin(np.clip((mid_t - 0.16) / 0.70, 0.0, 1.0) * math.pi))
                    ** 0.8,
                    0.0,
                )
                vw = valley * v_env * dors_w * 0.08
                vein_col = np.array([105.0, 126.0, 128.0], dtype=np.float32)
                bc[ys_s, xs_s] = (
                    bc[ys_s, xs_s] * (1.0 - vw[:, None]) + vein_col[None, :] * vw[:, None]
                )
            _ = palm_len

        # 3. Knuckle warm capillary blush + fine transverse flexion skin creases (MCP/PIP/DIP)
        for fn in ("thumb", "index", "middle", "ring", "pinky"):
            p1 = np.array(skel[f"{fn}_01_{side}"]["comp_translation"], dtype=np.float32)
            p2 = np.array(skel[f"{fn}_02_{side}"]["comp_translation"], dtype=np.float32)
            p3 = np.array(skel[f"{fn}_03_{side}"]["comp_translation"], dtype=np.float32)
            f_dir = p3 - p2
            f_len = float(np.linalg.norm(f_dir))
            f_dir /= max(1e-6, f_len)
            f_dorsal = dorsal_palm - f_dir * float(np.dot(dorsal_palm, f_dir))
            if fn == "thumb":
                # Thumb rotates outward; orient dorsal roughly orthogonal away from palm center
                cand = p3 - p_idx
                f_dorsal = cand - f_dir * float(np.dot(cand, f_dir))
                if f_dorsal[2] < 0.1:
                    f_dorsal = dorsal_palm - f_dir * float(np.dot(dorsal_palm, f_dir))
            f_dorsal /= max(1e-6, float(np.linalg.norm(f_dorsal)))

            for j_pt, j_rad, blush_s, crease_amp in (
                (p1, 1.05, 0.065, 0.08),
                (p2, 0.78, 0.075, 0.16),
                (p3, 0.65, 0.060, 0.12),
            ):
                d_vec = p_s - j_pt[None, :]
                dist = np.linalg.norm(d_vec, axis=-1)
                nd = np.clip((n_s @ f_dorsal - 0.15) / 0.75, 0.0, 1.0)
                kn = np.exp(-((dist / j_rad) ** 2)) * nd
                if (kn > 0.02).any():
                    # Warm healthy rosy capillary blush (+R, -G, -B) and subtle sheen
                    blush_col = np.array([204.0, 142.0, 124.0], dtype=np.float32)
                    bw = kn * blush_s
                    bc[ys_s, xs_s] = (
                        bc[ys_s, xs_s] * (1.0 - bw[:, None]) + blush_col[None, :] * bw[:, None]
                    )
                    rg[ys_s, xs_s] -= 0.045 * kn
                    # Fine transverse knuckle skin crease ripples along finger axis
                    axial = d_vec @ f_dir
                    rip = np.cos(axial * 19.0) * np.exp(-((axial / 0.52) ** 2))
                    extra_h[ys_s, xs_s] += crease_amp * rip * kn

            # Fingernail spans t_nail in [0, 1] along dorsal distal phalanx (covers thumb..pinky!)
            dist_phalanx_len = max(1.3, min(3.0, f_len * 0.92))
            rel3 = p_s - p3[None, :]
            ax3 = rel3 @ f_dir
            lat3 = np.linalg.norm(
                rel3
                - ax3[:, None] * f_dir[None, :]
                - (rel3 @ f_dorsal)[:, None] * f_dorsal[None, :],
                axis=-1,
            )
            nd3 = n_s @ f_dorsal
            t_start = dist_phalanx_len * 0.26
            t_end = dist_phalanx_len * 1.18
            t_nail = (ax3 - t_start) / max(0.5, t_end - t_start)
            half_w = 0.56 if fn == "thumb" else (0.36 if fn == "pinky" else 0.45)
            u_nail = lat3 / half_w
            rx_env = 1.0 - 0.16 * ((t_nail - 0.55) * 2.0) ** 2
            nail_r = np.sqrt(
                (np.clip(u_nail / np.maximum(0.25, rx_env), 0.0, 4.0)) ** 2
                + (np.clip((t_nail - 0.5) * 2.0, -4.0, 4.0)) ** 2
            )
            nail_gate = (
                (nd3 > 0.22)
                & (rel3 @ f_dorsal > 0.04)
                & (ax3 > t_start - 0.35)
                & (ax3 < t_end + 0.35)
            )
            in_nail = nail_gate & (nail_r < 1.0)
            n_px = int(in_nail.sum())
            finger_stats[f"{fn}_{side}"] = n_px
            nail_px_total += n_px

            # Soft cuticle fold darkening just proximal of nail root (t in [-0.14, 0.06])
            cuticle = nail_gate & (u_nail < 1.05) & (t_nail >= -0.18) & (t_nail < 0.08)
            if cuticle.any():
                cw = np.exp(-(((t_nail[cuticle] + 0.02) / 0.08) ** 2)) * (
                    1.0 - np.clip(u_nail[cuticle], 0.0, 1.0) ** 2
                )
                cy, cx = ys_s[cuticle], xs_s[cuticle]
                cut_col = np.array([186.0, 132.0, 118.0], dtype=np.float32)
                bc[cy, cx] = bc[cy, cx] * (1.0 - 0.18 * cw[:, None]) + cut_col[None, :] * (
                    0.18 * cw[:, None]
                )
                extra_h[cy, cx] -= 0.70 * cw

            if n_px > 0:
                ny_i, nx_i = ys_s[in_nail], xs_s[in_nail]
                tn = np.clip(t_nail[in_nail], 0.0, 1.0)
                un = np.clip(u_nail[in_nail], 0.0, 1.0)
                nr = np.clip(nail_r[in_nail], 0.0, 1.0)
                edge_aa = np.clip((1.0 - nr) / 0.12, 0.0, 1.0)

                # Zone A: Healthy living translucent rose-pink nail bed
                bed_col = np.array([212.0, 156.0, 140.0], dtype=np.float32)
                # Zone B: Delicate pale lunula crescent near nail root
                lun_r = np.sqrt((un / 0.78) ** 2 + ((tn - 0.04) / 0.22) ** 2)
                lun_w = np.clip((1.0 - lun_r) / 0.30, 0.0, 1.0) * np.clip(tn / 0.06, 0.0, 1.0)
                lun_col = np.array([232.0, 208.0, 198.0], dtype=np.float32)
                # Zone C: Crisp natural translucent off-white free edge
                tip_w = np.clip((tn - 0.84) / 0.08, 0.0, 1.0)
                tip_col = np.array([236.0, 226.0, 212.0], dtype=np.float32)

                ncol = bed_col[None, :] * (1.0 - 0.38 * lun_w[:, None]) + lun_col[None, :] * (
                    0.38 * lun_w[:, None]
                )
                ncol = ncol * (1.0 - 0.78 * tip_w[:, None]) + tip_col[None, :] * (
                    0.78 * tip_w[:, None]
                )
                # Richer lateral nail-fold shadow framing the nail plate
                lat_sh = 1.0 - 0.18 * (un**3)
                ncol *= lat_sh[:, None]

                bc[ny_i, nx_i] = bc[ny_i, nx_i] * (1.0 - edge_aa[:, None]) + ncol * edge_aa[:, None]
                rg[ny_i, nx_i] = rg[ny_i, nx_i] * (1.0 - edge_aa) + 0.20 * edge_aa
                # Subtle longitudinal keratin micro-striation + gentle plate raise
                striation = 0.08 * np.sin((rel3[in_nail] @ np.cross(f_dir, f_dorsal)) * 42.0)
                extra_h[ny_i, nx_i] += 0.45 * edge_aa + striation

            # Soft rosy fingertip pad warmth
            tip_pt = p3 + f_dir * (dist_phalanx_len * 0.72)
            d_tip = np.linalg.norm(p_s - tip_pt[None, :], axis=-1)
            pad_w = np.exp(-((d_tip / 0.85) ** 2)) * np.clip((-nd3 + 0.35) / 0.85, 0.0, 1.0) * 0.06
            bc[ys_s, xs_s] = (
                bc[ys_s, xs_s] * (1.0 - pad_w[:, None])
                + np.array([185.0, 118.0, 106.0])[None, :] * pad_w[:, None]
            )

    # Blend gentle anatomical height relief into Ten24 normal map (smooth young hands)
    extra_smooth = gaussian_filter(extra_h, sigma=1.6)
    eh_n_u8 = _height_to_normal(extra_smooth, strength=0.60).astype(np.float32)
    eh_dn = (eh_n_u8 - 127.5) * 0.28 * hand_soft[:, :, None]
    nm[:, :, :2] = np.clip(nm[:, :, :2] + eh_dn[:, :, :2], 0.0, 255.0)
    # Re-normalize Z channel
    nx = (nm[:, :, 0] / 255.0) * 2.0 - 1.0
    ny = (nm[:, :, 1] / 255.0) * 2.0 - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.01, 1.0))
    nm[:, :, 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0.0, 255.0)

    # Dilate hand coverage slightly into gutters to avoid mip bleed
    _ = binary_dilation(cov, iterations=2)
    stats = {
        "base_skin_med_srgb": [round(float(x), 1) for x in cur_med],
        "target_neck_srgb": neck_med_srgb,
        "gain": [round(float(x), 3) for x in gain],
        "nail_px_total": nail_px_total,
        "finger_nail_px": finger_stats,
    }
    return (
        np.clip(np.nan_to_num(bc, nan=180.0), 0.0, 255.0).astype(np.uint8),
        np.clip(np.nan_to_num(nm, nan=128.0), 0.0, 255.0).astype(np.uint8),
        np.clip(np.nan_to_num(rg, nan=0.44) * 255.0, 0.0, 255.0).astype(np.uint8),
        stats,
    )


def prepare_textures() -> dict[str, Any]:
    """Bake face HF pores, 4 NB2 seamless outfit PBR sets, photoreal hands/nails, and hide mask."""
    import numpy as np
    from PIL import Image, ImageFilter
    from scipy.ndimage import gaussian_filter  # type: ignore[import-untyped]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for src in (SRC_FACE_BC, SRC_TS13_BC, OUT_BODY_GEO, OUT_BODY_SKEL):
        if not src.exists():
            raise FileNotFoundError(f"Missing prerequisite input: {src}")

    # 1. Face pore-detail restoration onto StudioTwin face Basecolor (weight=0.55)
    face_img = Image.open(SRC_FACE_BC).convert("RGB")
    ts13_img = (
        Image.open(SRC_TS13_BC).convert("RGB").resize(face_img.size, Image.Resampling.LANCZOS)
    )
    face_arr = np.asarray(face_img, dtype=np.float32)
    ts13_arr = np.asarray(ts13_img, dtype=np.float32)
    ts13_blur = np.stack([gaussian_filter(ts13_arr[:, :, c], sigma=3.5) for c in range(3)], axis=-1)
    cinema_arr = np.clip(face_arr + 0.55 * (ts13_arr - ts13_blur), 0.0, 255.0).astype(np.uint8)
    Image.fromarray(cinema_arr, mode="RGB").save(OUT_FACE_BC, optimize=True)

    h, w, _ = cinema_arr.shape
    neck_patch = cinema_arr[int(h * 0.88) : int(h * 0.96), int(w * 0.35) : int(w * 0.65)]
    neck_med_srgb = [round(float(np.median(neck_patch[:, :, c])), 2) for c in range(3)]
    neck_med_lin = [round((v / 255.0) ** 2.2, 4) for v in neck_med_srgb]
    print(f"[TwinPrep] Wrote {OUT_FACE_BC} (neck_med_srgb={neck_med_srgb})")

    # 2. Bake CC0 Poly Haven photo-scanned fabric PBR sets + real photogrammetry sneaker PBRs
    outfit_tex = {
        "hoodie_fleece": _bake_polyhaven_pbr(
            "jogging_melange",
            "T_HoodieFleece",
            r_range=(0.88, 0.96),
            target_luma=126.0,
            desaturate=0.35,
            tint_rgb=(1.02, 1.00, 0.98),
        ),
        "hoodie_rib": _bake_polyhaven_pbr(
            "knitted_fleece",
            "T_HoodieRib",
            r_range=(0.88, 0.96),
            target_luma=112.0,
            desaturate=0.85,
            tint_rgb=(1.02, 1.00, 0.98),
        ),
        "pants_twill": _bake_polyhaven_pbr(
            "denim_fabric_03",
            "T_PantsTwill",
            r_range=(0.86, 0.95),
            target_luma=26.0,
            desaturate=0.92,
        ),
        "socks_rib": _bake_polyhaven_pbr(
            "knitted_fleece",
            "T_SocksRib",
            r_range=(0.88, 0.96),
            target_luma=232.0,
            desaturate=0.90,
            tint_rgb=(1.01, 1.00, 0.98),
        ),
        "sneaker_left": _bake_real_sneaker_pbr("Left", size=2048),
        "sneaker_right": _bake_real_sneaker_pbr("Right", size=2048),
    }

    # 3. Bake 4096x4096 smooth matte Ten24 photogrammetry hand/nail textures
    raw_bc = RAW_TEX_DIR / "T_Skin_V2_Body_BC.tga"
    raw_nm = RAW_TEX_DIR / "T_Body_Base_N.tga"
    if raw_bc.exists():
        base_bc_arr = np.asarray(
            Image.open(raw_bc).convert("RGB").resize((4096, 4096), Image.Resampling.LANCZOS)
        )
    else:
        print(f"[TwinPrep] WARN: {raw_bc} missing, synthesizing neutral skin base")
        base_bc_arr = np.full((4096, 4096, 3), neck_med_srgb, dtype=np.uint8)
    if raw_nm.exists():
        base_nm_arr = np.asarray(
            Image.open(raw_nm).convert("RGB").resize((4096, 4096), Image.Resampling.LANCZOS)
        )
    else:
        print(f"[TwinPrep] WARN: {raw_nm} missing, synthesizing flat normal base")
        base_nm_arr = np.full((4096, 4096, 3), (128, 128, 255), dtype=np.uint8)

    body_bc_u8, body_nm_u8, body_rg_u8, hand_stats = _paint_hand_and_nails(
        base_bc_arr, base_nm_arr, neck_med_srgb, OUT_BODY_GEO, OUT_BODY_SKEL
    )
    Image.fromarray(body_bc_u8, mode="RGB").save(OUT_BODY_BC, optimize=True)
    Image.fromarray(body_nm_u8, mode="RGB").save(OUT_BODY_NM, optimize=True)
    Image.fromarray(body_rg_u8, mode="L").save(OUT_BODY_RG, optimize=True)
    print(f"[TwinPrep] Wrote 4K photoreal body/hand/nail maps: {hand_stats}")

    # 4. Rebuild 2048x2048 hide mask from exact normally-fit body_uv_geo.npz
    geo = np.load(OUT_BODY_GEO)
    tri_pos = geo["tri_pos"]
    tri_uv = geo["tri_uv"]
    skel = json.loads(OUT_BODY_SKEL.read_text(encoding="utf-8"))["bones"]
    avg_p = tri_pos.mean(axis=1)
    # Keep neck above collarbone line (z > 143.0 cm) + lower shin/ankle zone inside socks (z in [6, 24])
    keep_tri = (avg_p[:, 2] > 143.0) | ((avg_p[:, 2] > 6.0) & (avg_p[:, 2] < 24.0))
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        pw = np.array(skel[f"hand_{side}"]["comp_translation"], dtype=np.float32)
        pla = np.array(skel[f"lowerarm_{side}"]["comp_translation"], dtype=np.float32)
        prox = pla - pw
        prox /= max(1e-6, float(np.linalg.norm(prox)))
        prox_dist_cm = (avg_p - pw[None, :]) @ prox
        keep_tri |= (
            (avg_p[:, 0] * sgn > 30.0)
            & (avg_p[:, 2] > 80.0)
            & (avg_p[:, 2] < 120.0)
            & (prox_dist_cm < 7.8)
        )

    _pos_b, _nrm_b, cov_keep = _rasterize_uv_buffers(
        tri_pos, np.zeros_like(tri_pos), tri_uv, keep_tri, 1024
    )
    m_1k = cov_keep.astype(np.uint8) * 255
    m_img = Image.fromarray(m_1k, mode="L").filter(ImageFilter.MaxFilter(9))
    m_2k = np.asarray(m_img.resize((2048, 2048), Image.Resampling.BILINEAR), dtype=np.uint8)
    m_2k = np.where(m_2k >= 110, 255, 0).astype(np.uint8)
    Image.fromarray(m_2k, mode="L").save(OUT_HIDE_MASK, optimize=True)
    kept_frac = float((m_2k > 0).mean())
    print(
        f"[TwinPrep] Wrote {OUT_HIDE_MASK} (kept_tris={int(keep_tri.sum())}, kept_px_frac={kept_frac:.4f})"
    )

    meta = {
        "face_bc_cinema": str(OUT_FACE_BC),
        "body_bc_cinema": str(OUT_BODY_BC),
        "body_nm_cinema": str(OUT_BODY_NM),
        "body_rg_cinema": str(OUT_BODY_RG),
        "hide_mask": str(OUT_HIDE_MASK),
        "outfit_textures": outfit_tex,
        "neck_median_srgb": neck_med_srgb,
        "neck_median_linear": neck_med_lin,
        "hand_stats": hand_stats,
        "kept_pixel_fraction": round(kept_frac, 4),
    }
    OUT_TEX_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[TwinPrep] Wrote {OUT_TEX_META}")
    return meta


def _vec(v: Any) -> list[float]:
    return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]


def _quat(q: Any) -> list[float]:
    return [round(float(q.x), 7), round(float(q.y), 7), round(float(q.z), 7), round(float(q.w), 7)]


def _ue_conform_from_scratch() -> None:
    """Create MHC_StudioTwin from FactoryNew (NO Kelvin), sculpt normally-fit body, conform face."""
    import traceback

    import unreal  # type: ignore[import-not-found]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_TEX_DIR.mkdir(parents=True, exist_ok=True)
    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary
    eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    mh_sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)

    for d in (DEST_ROOT, TEX_DIR, MAT_DIR, GROOM_DIR, PROPS_DIR, ANIM_DIR):
        if not eal.does_directory_exist(d):
            eal.make_directory(d)

    def set_bool_prop(obj: Any, names: tuple[str, ...], val: bool) -> str | None:
        for n in names:
            if hasattr(obj, n):
                try:
                    setattr(obj, n, val)
                    return n
                except Exception:
                    pass
            try:
                obj.set_editor_property(n, val)
                return n
            except Exception:
                pass
        return None

    def duplicate_transient_mesh(src_mesh: Any, dst_path: str) -> Any:
        if eal.does_asset_exist(dst_path):
            eal.delete_asset(dst_path)
        pkg_path, asset_name = dst_path.rsplit("/", 1)
        dup = None
        try:
            dup = at.duplicate_asset(asset_name, pkg_path, src_mesh)
        except Exception as exc:
            unreal.log_warning(f"[TwinSetup] duplicate_asset failed for {dst_path}: {exc}")
        if dup is None and hasattr(eal, "duplicate_loaded_asset"):
            dup = eal.duplicate_loaded_asset(src_mesh, dst_path)
        if dup is None:
            raise RuntimeError(f"Failed duplicating transient mesh -> {dst_path}")
        eal.save_asset(dup.get_path_name())
        reloaded = eal.load_asset(dst_path)
        if reloaded is None:
            raise RuntimeError(f"Reload failed after saving {dst_path}")
        return reloaded

    def import_target_sm(src_glb: Path, dest_dir: str, dest_name: str) -> Any:
        if not eal.does_directory_exist(dest_dir):
            eal.make_directory(dest_dir)
        for p in list(eal.list_assets(dest_dir, recursive=True)):
            eal.delete_asset(p)
        task = unreal.AssetImportTask()
        task.filename = str(src_glb)
        task.destination_path = dest_dir
        task.destination_name = dest_name
        task.automated = True
        task.save = True
        task.replace_existing = True
        at.import_asset_tasks([task])
        cands = list(task.imported_object_paths or []) + list(
            eal.list_assets(dest_dir, recursive=True)
        )
        seen: set[str] = set()
        for p in cands:
            bp = str(p).split(".")[0]
            if bp in seen:
                continue
            seen.add(bp)
            obj = eal.load_asset(bp)
            if obj and obj.get_class().get_name() == "StaticMesh":
                return obj
        raise RuntimeError(f"Failed importing StaticMesh from {src_glb}: {cands}")

    def export_tex_tga(asset_path: str, out_file: Path) -> bool:
        obj = unreal.load_asset(asset_path)
        if obj is None:
            unreal.log_warning(f"[TwinSetup] Missing UE texture for export: {asset_path}")
            return False
        if out_file.exists():
            out_file.unlink()
        etask = unreal.AssetExportTask()
        etask.object = obj
        etask.filename = str(out_file)
        etask.selected = False
        etask.replace_identical = True
        etask.prompt = False
        etask.automated = True
        etask.exporter = unreal.TextureExporterTGA()
        ok = bool(unreal.Exporter.run_asset_export_task(etask)) and out_file.exists()
        unreal.log(f"[TwinSetup] Export TGA {asset_path} -> {out_file.name}: ok={ok}")
        return ok

    def lm_rms_cm(a: list[Any], b: list[Any]) -> float:
        n = min(len(a), len(b))
        if n == 0:
            return 0.0
        s = sum(
            float(a[i].x - b[i].x) ** 2 + float(a[i].y - b[i].y) ** 2 + float(a[i].z - b[i].z) ** 2
            for i in range(n)
        )
        return math.sqrt(s / n)

    if eal.does_asset_exist(MHC_PATH):
        eal.delete_asset(MHC_PATH)
    # Create brand-new MetaHumanCharacter FROM SCRATCH (NO Kelvin preset!)
    character = at.create_asset(
        "MHC_StudioTwin",
        DEST_ROOT,
        unreal.MetaHumanCharacter,
        unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew),
    )
    if character is None:
        raise RuntimeError(f"Failed creating MetaHumanCharacterFactoryNew asset at {MHC_PATH}")
    eal.save_asset(MHC_PATH)
    if not mh_sub.try_add_object_to_edit(character):
        raise RuntimeError("try_add_object_to_edit returned False")

    report: dict[str, Any] = {"basePreset": "MetaHumanCharacterFactoryNew (from scratch)"}
    preview_actor = None
    try:
        # 1. Sculpt normally-fit adult male body BEFORE face conform
        cs = list(mh_sub.get_body_constraints(character))
        c_map = {str(c.name).lower().replace(" ", "_"): c for c in cs}
        before_vals = {k: round(float(v.target_measurement), 2) for k, v in c_map.items()}
        applied_targets: dict[str, float] = {}
        for k, val in NORMALLY_FIT_BODY_TARGETS.items():
            if k not in c_map:
                unreal.log_warning(f"[TwinSetup] Body constraint '{k}' missing")
                continue
            c = c_map[k]
            lo = getattr(c, "min_measurement", val)
            hi = getattr(c, "max_measurement", val)
            clamped = max(float(lo), min(float(hi), float(val)))
            c.is_active = True
            c.target_measurement = clamped
            applied_targets[k] = round(clamped, 2)
        mh_sub.set_body_constraints(character, list(c_map.values()))
        mh_sub.commit_body_state(character)
        cs_after = {
            str(c.name).lower().replace(" ", "_"): round(float(c.target_measurement), 2)
            for c in mh_sub.get_body_constraints(character)
        }
        report["bodyBefore"] = {k: before_vals.get(k) for k in applied_targets}
        report["bodyTargets"] = applied_targets
        report["bodyCommitted"] = {k: cs_after.get(k) for k in applied_targets}
        unreal.log(f"[TwinSetup] Body before:    {report['bodyBefore']}")
        unreal.log(f"[TwinSetup] Body committed: {report['bodyCommitted']}")

        # 2. Conform face from StudioTwin target head mesh
        lms_before = list(mh_sub.get_face_landmarks(character))
        target_sm = import_target_sm(SRC_TARGET_GLB, TEMP_DIR, "SM_StudioTwin_TargetHead")
        params = unreal.ImportFromTemplateParams()
        p_uv = set_bool_prop(
            params,
            ("match_vertices_by_uvs", "b_match_vertices_by_uvs", "bMatchVerticesByUVs"),
            True,
        )
        p_eye = set_bool_prop(
            params, ("use_eye_meshes", "b_use_eye_meshes", "bUseEyeMeshes"), False
        )
        p_teeth = set_bool_prop(
            params, ("use_teeth_mesh", "b_use_teeth_mesh", "bUseTeethMesh"), False
        )
        p_neck = set_bool_prop(params, ("adapt_neck", "b_adapt_neck", "bAdaptNeck"), True)
        try:
            params.alignment_options = unreal.MetaHumanAlignmentOptions.SCALING_ROTATION_TRANSLATION
        except Exception as exc:
            unreal.log_warning(f"[TwinSetup] alignment_options warning: {exc}")
        unreal.log(
            f"[TwinSetup] ImportFromTemplateParams props: uv={p_uv} eye={p_eye} teeth={p_teeth} neck={p_neck}"
        )

        rc = mh_sub.import_from_template(character, target_sm, None, None, None, params)
        lms_after = list(mh_sub.get_face_landmarks(character))
        rms_imp = lm_rms_cm(lms_before, lms_after)
        report["importErrorCode"] = str(rc)
        report["landmarkCount"] = len(lms_before)
        report["landmarkRmsAfterImportCm"] = round(rms_imp, 4)
        unreal.log(f"[TwinSetup] ImportFromTemplate rc={rc}, landmark RMS={rms_imp:.4f} cm")
        if rc != unreal.ImportErrorCode.SUCCESS:
            raise RuntimeError(f"FactoryNew import_from_template failed: {rc}")

        mh_sub.commit_face_state(character)

        # Warm East-Asian skin tone (no underwear!)
        character.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
        skin_props = unreal.MetaHumanCharacterSkinProperties()
        skin_props.u = 0.24
        skin_props.v = 0.15
        skin_props.show_top_underwear = False
        skin_props.body_texture_index = 2
        skin_props.face_texture_index = 27
        skin_props.roughness = 1.0
        skin_settings = unreal.MetaHumanCharacterSkinSettings()
        skin_settings.skin = skin_props
        skin_settings.enable_texture_overrides = False
        mh_sub.commit_skin_settings(character=character, skin_settings=skin_settings)

        mh_sub.assemble_for_preview(character=character)
        eal.save_asset(MHC_PATH)

        preview_actor = mh_sub.spawn_meta_human_actor(character=character)
        if preview_actor is None:
            raise RuntimeError("spawn_meta_human_actor returned None")

        src_face = None
        src_body = None
        for smc in preview_actor.get_components_by_class(unreal.SkeletalMeshComponent):
            cname = smc.get_name()
            if cname == "Face":
                src_face = smc.get_skeletal_mesh_asset()
            elif cname == "Body":
                src_body = smc.get_skeletal_mesh_asset()
        if src_face is None or src_body is None:
            raise RuntimeError(f"Missing transient meshes: face={src_face}, body={src_body}")

        face_mesh = duplicate_transient_mesh(src_face, FACE_DST)
        body_mesh = duplicate_transient_mesh(src_body, BODY_DST)
        face_aud = [
            a.get_class().get_name()
            for a in (face_mesh.get_editor_property("asset_user_data") or [])
        ]
        body_aud = [
            a.get_class().get_name()
            for a in (body_mesh.get_editor_property("asset_user_data") or [])
        ]
        report["faceHasDNA"] = "DNAAsset" in face_aud
        report["bodyHasDNA"] = "DNAAsset" in body_aud
        unreal.log(f"[TwinSetup] Persisted Face AUD={face_aud}, Body AUD={body_aud}")
        if not report["faceHasDNA"]:
            raise RuntimeError(f"SKM_StudioTwin_Face LOST DNAAsset! AUD={face_aud}")

        # Export SKM_StudioTwin_Body -> FBX
        if OUT_BODY_FBX.exists():
            OUT_BODY_FBX.unlink()
        fbx_opts = unreal.FbxExportOption()
        fbx_opts.set_editor_property("ascii", False)
        fbx_opts.set_editor_property("level_of_detail", False)
        fbx_opts.set_editor_property("collision", False)
        fbx_opts.set_editor_property("force_front_x_axis", False)
        etask = unreal.AssetExportTask()
        etask.object = body_mesh
        etask.filename = str(OUT_BODY_FBX)
        etask.selected = False
        etask.replace_identical = True
        etask.prompt = False
        etask.automated = True
        etask.options = fbx_opts
        etask.exporter = unreal.SkeletalMeshExporterFBX()
        ok = unreal.Exporter.run_asset_export_task(etask)
        if not ok or not OUT_BODY_FBX.exists():
            raise RuntimeError(f"FBX export failed for {OUT_BODY_FBX}")
        report["fbxBytes"] = OUT_BODY_FBX.stat().st_size
        unreal.log(f"[TwinSetup] Exported {OUT_BODY_FBX} ({report['fbxBytes']} bytes)")

        # Dump full-body skeleton transforms
        mod = unreal.SkeletonModifier()
        mod.set_skeletal_mesh(body_mesh)
        all_names = [str(n) for n in mod.get_all_bone_names()]
        bones: dict[str, Any] = {}
        for bn in KEY_BODY_BONES:
            if bn not in all_names:
                continue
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
        OUT_BODY_SKEL.write_text(
            json.dumps(
                {
                    "mesh_path": body_mesh.get_path_name(),
                    "skeleton_path": body_mesh.get_editor_property("skeleton").get_path_name(),
                    "total_bone_count": len(all_names),
                    "all_bone_names": all_names,
                    "bones": bones,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        report["totalBoneCount"] = len(all_names)
        report["dumpedBoneCount"] = len(bones)
        unreal.log(
            f"[TwinSetup] Dumped {len(bones)}/{len(all_names)} body bones -> {OUT_BODY_SKEL}"
        )

        # Dump exact standing ref-pose facial landmarks for precision eyeglasses fitting
        fmod = unreal.SkeletonModifier()
        fmod.set_skeletal_mesh(face_mesh)
        f_names = [str(n) for n in fmod.get_all_bone_names()]
        face_lms: dict[str, Any] = {}
        for fn in FACE_LANDMARK_BONES:
            if fn not in f_names:
                continue
            ct = fmod.get_bone_transform(fn, True)
            face_lms[fn] = {
                "comp_translation": _vec(ct.translation),
                "comp_rotation_xyzw": _quat(ct.rotation),
            }
        OUT_FACE_LANDMARKS.write_text(
            json.dumps({"mesh_path": face_mesh.get_path_name(), "landmarks": face_lms}, indent=2),
            encoding="utf-8",
        )
        unreal.log(f"[TwinSetup] Dumped {len(face_lms)} face landmarks -> {OUT_FACE_LANDMARKS}")

        # Export native UE body textures for offline hand/nail/tone baking
        exported_raw: dict[str, bool] = {}
        exported_raw["bc"] = export_tex_tga(
            "/MetaHumanCharacter/Optional/BodyTextures/T_Skin_V2_Body_BC",
            RAW_TEX_DIR / "T_Skin_V2_Body_BC.tga",
        )
        for key, cands, out_name in (
            (
                "n",
                (
                    "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0012_Body_N",
                    "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0005_Body_N",
                ),
                "T_Body_Base_N.tga",
            ),
            (
                "ca",
                (
                    "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0012_Body_Ca",
                    "/MetaHumanCharacter/Optional/BodyTextures/SurfaceDetail/T_Chr0005_Body_Ca",
                ),
                "T_Body_Base_Ca.tga",
            ),
        ):
            ok_c = False
            for cand in cands:
                if export_tex_tga(cand, RAW_TEX_DIR / out_name):
                    ok_c = True
                    break
            exported_raw[key] = ok_c
        report["rawBodyTexturesExported"] = exported_raw

        OUT_SETUP_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        unreal.log(f"[TwinSetup] CONFORM COMPLETE -> {OUT_SETUP_REPORT}")
    except Exception:
        unreal.log_error("[TwinSetup] FAILED:\n" + traceback.format_exc())
        raise
    finally:
        if preview_actor is not None:
            with contextlib.suppress(Exception):
                eas.destroy_actor(preview_actor)
        if mh_sub.is_object_added_for_editing(character):
            mh_sub.remove_object_to_edit(character)
        if eal.does_directory_exist(TEMP_DIR):
            for p in list(eal.list_assets(TEMP_DIR, recursive=True)):
                eal.delete_asset(p)
            eal.delete_directory(TEMP_DIR)


def _ue_import_textures() -> None:
    """Import baked face, photoreal body/hand/nail, hide mask, and 12 NB2 outfit textures."""
    import unreal  # type: ignore[import-not-found]

    at = unreal.AssetToolsHelpers.get_asset_tools()
    eal = unreal.EditorAssetLibrary
    if not eal.does_directory_exist(TEX_DIR):
        eal.make_directory(TEX_DIR)

    def import_tex(src_file: Path, asset_name: str, is_srgb: bool, comp: Any) -> str:
        if not src_file.exists():
            raise FileNotFoundError(f"Missing texture to import: {src_file}")
        dst_path = f"{TEX_DIR}/{asset_name}"
        if eal.does_asset_exist(dst_path):
            eal.delete_asset(dst_path)
        task = unreal.AssetImportTask()
        task.filename = str(src_file)
        task.destination_path = TEX_DIR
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
        unreal.log(f"[TwinTex] Imported {asset_name} (srgb={is_srgb}) -> {tex.get_path_name()}")
        return tex.get_path_name()

    tc_def = unreal.TextureCompressionSettings.TC_DEFAULT
    tc_nrm = unreal.TextureCompressionSettings.TC_NORMALMAP
    tc_msk = unreal.TextureCompressionSettings.TC_MASKS

    specs: list[tuple[Path, str, bool, Any]] = [
        (OUT_FACE_BC, "T_TwinFace_BC_Cinema", True, tc_def),
        (SRC_TS13_NM, "T_StudioTwin_Face_Normal", False, tc_nrm),
        (OUT_HIDE_MASK, "T_TwinBodyHideMask", False, tc_msk),
        (OUT_BODY_BC, "T_TwinBody_BC_Cinema", True, tc_def),
        (OUT_BODY_NM, "T_TwinBody_N_Cinema", False, tc_nrm),
        (OUT_BODY_RG, "T_TwinBody_R_Cinema", False, tc_msk),
    ]
    for prefix in (
        "T_HoodieFleece",
        "T_HoodieRib",
        "T_PantsTwill",
        "T_SocksRib",
        "T_SneakerLeft",
        "T_SneakerRight",
    ):
        specs.extend(
            [
                (OUT_DIR / f"{prefix}_BC.png", f"{prefix}_BC", True, tc_def),
                (OUT_DIR / f"{prefix}_N.png", f"{prefix}_N", False, tc_nrm),
                (OUT_DIR / f"{prefix}_R.png", f"{prefix}_R", False, tc_msk),
            ]
        )

    for src, name, is_srgb, comp in specs:
        import_tex(src, name, is_srgb, comp)

    if PH_HDRI_STUDY.exists():
        hdri_dst = f"{TEX_DIR}/HDRI_StudySoft"
        if eal.does_asset_exist(hdri_dst):
            eal.delete_asset(hdri_dst)
        htask = unreal.AssetImportTask()
        htask.filename = str(PH_HDRI_STUDY)
        htask.destination_path = TEX_DIR
        htask.destination_name = "HDRI_StudySoft"
        htask.automated = True
        htask.save = True
        htask.replace_existing = True
        at.import_asset_tasks([htask])
        htex = eal.load_asset(hdri_dst)
        if htex is not None:
            unreal.log(
                f"[TwinTex] Imported HDRI {hdri_dst} class={htex.get_class().get_name()} "
                f"srgb={htex.get_editor_property('srgb')}"
            )
            eal.save_asset(htex.get_path_name())
        else:
            unreal.log_warning(f"[TwinTex] Failed importing HDRI {PH_HDRI_STUDY}")
    unreal.log(f"[TwinTex] COMPLETE: imported {len(specs)} textures (+ HDRI) into {TEX_DIR}")


if __name__ == "__main__":
    import os

    mode = os.environ.get("TWIN_SETUP_MODE", "").strip().lower()
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--prepare-textures", action="store_true")
    parser.add_argument("--dump-body-geo", action="store_true")
    parser.add_argument("--ue-conform", action="store_true")
    parser.add_argument("--import-textures", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.dump_body_geo or mode == "dump-body-geo":
        _dump_body_geo_blender()
    elif args.prepare_textures or mode == "prepare-textures":
        prepare_textures()
    elif args.import_textures or mode == "import-textures":
        _ue_import_textures()
    else:
        _ue_conform_from_scratch()
