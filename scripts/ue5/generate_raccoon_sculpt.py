#!/usr/bin/env python3
"""Reconstruct a sculpted hero raccoon head from a 3-view turnaround via local Hunyuan3D-2mv.

Run inside `/mnt/sandisk/hunyuan3d_venv`:
    HF_HOME=/mnt/sandisk/hf_cache PYTHONPATH=/mnt/sandisk/Hunyuan3D-2 \\
      /mnt/sandisk/hunyuan3d_venv/bin/python scripts/ue5/generate_raccoon_sculpt.py \\
      --turnaround /path/to/turnaround.jpg

Pass `--prepare-only` first to split and visually verify the 4 RGBA cutout views
(`outputs/stage3_ue5/hunyuan_views/{front,left,back,right}.png`) before running the GPU DiT.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

DEFAULT_TURNAROUND = Path(
    "/home/zhen/.gemini/antigravity-cli/brain/aa2b782e-d9ba-44c0-940b-bbd1e5d9f78b/"
    "raccoon_head_turnaround_sheet_v2_1798679331386.jpg"
)
STAGE_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5")
VIEWS_DIR = STAGE_DIR / "hunyuan_views"
ASSETS_DIR = STAGE_DIR / "assets"
RAW_GLB = ASSETS_DIR / "raccoon_head_hunyuan_raw.glb"
OUT_GLB = ASSETS_DIR / "raccoon_head_hunyuan.glb"
OUT_META = ASSETS_DIR / "raccoon_head_hunyuan_meta.json"
CHECK_PNG = ASSETS_DIR / "hunyuan_head_check.png"


def _cutout_white_bg(rgb_img: Image.Image, white_thresh: int = 242) -> Image.Image:
    """Remove pure white studio background via border flood-fill while preserving white fur."""
    from scipy import ndimage  # type: ignore[import-untyped]

    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    near_white = (
        (arr[:, :, 0] >= white_thresh)
        & (arr[:, :, 1] >= white_thresh)
        & (arr[:, :, 2] >= white_thresh)
        & (np.ptp(arr.astype(np.int16), axis=2) <= 14)
    )

    # Seed ONLY from near-white pixels touching the image border so internal cream/white fur stays opaque!
    labeled, _n = ndimage.label(near_white)
    border_labels = set(np.unique(labeled[0, :]).tolist())
    border_labels.update(np.unique(labeled[h - 1, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0]).tolist())
    border_labels.update(np.unique(labeled[:, w - 1]).tolist())
    border_labels.discard(0)
    bg = np.isin(labeled, list(border_labels))

    fg = ~bg
    # Fill any tiny enclosed holes inside fur highlights and drop stray specks
    fg = ndimage.binary_fill_holes(fg)
    fg_lbl, n_fg = ndimage.label(fg)
    if n_fg > 1:
        sizes = ndimage.sum(fg, fg_lbl, index=np.arange(1, n_fg + 1))
        main_lbl = int(np.argmax(sizes)) + 1
        fg = fg_lbl == main_lbl

    # Subtle 1px feathered edge to prevent hard stair-stepping against dark ear/mask pixels
    alpha = (fg.astype(np.uint8) * 255).copy()
    alpha_img = Image.fromarray(alpha, mode="L").filter(ImageFilter.GaussianBlur(radius=0.6))
    # Keep solid interior strictly 255 so white cheeks never go translucent
    alpha_arr = np.array(alpha_img, dtype=np.uint8, copy=True)
    eroded = ndimage.binary_erosion(fg, iterations=2)
    alpha_arr[eroded] = 255
    alpha_arr[~ndimage.binary_dilation(fg, iterations=1)] = 0

    rgba = np.dstack([arr, alpha_arr])
    return Image.fromarray(rgba, mode="RGBA")


def _crop_and_center(
    rgba: Image.Image, out_size: int = 512, height_frac: float = 0.78
) -> Image.Image:
    """Scale foreground cleanly to target vertical fraction and center inside square RGBA canvas."""
    arr = np.asarray(rgba, dtype=np.uint8)
    ys, xs = np.where(arr[:, :, 3] > 32)
    if len(xs) == 0:
        raise RuntimeError("Empty foreground mask after background removal!")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = rgba.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    target_h = out_size * height_frac
    scale = target_h / max(1, ch)
    if cw * scale > out_size * 0.88:
        scale = (out_size * 0.88) / max(1, cw)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    canvas.paste(resized, (ox, oy), resized)
    return canvas


def prepare_views(
    turnaround_path: Path, out_dir: Path = VIEWS_DIR, side_faces_right: bool = False
) -> dict[str, Path]:
    """Split 3-view sheet into aligned 512x512 RGBA `{front, left, back, right}` views."""
    from scipy import ndimage  # type: ignore[import-untyped]

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = Image.open(turnaround_path).convert("RGB")
    arr = np.asarray(sheet, dtype=np.uint8)
    h, w, _ = arr.shape

    # Locate the 3 horizontal silhouette bands via column foreground projection
    non_white = (arr[:, :, 0] < 242) | (arr[:, :, 1] < 242) | (arr[:, :, 2] < 242)
    col_has_fg = non_white.sum(axis=0) > max(8, int(h * 0.015))
    labeled_cols, n_cols = ndimage.label(col_has_fg)
    spans: list[tuple[int, int]] = []
    for lbl in range(1, n_cols + 1):
        xs = np.where(labeled_cols == lbl)[0]
        if len(xs) >= int(w * 0.08):
            spans.append((int(xs.min()), int(xs.max()) + 1))

    if len(spans) != 3:
        # Fallback to exact thirds if panels nearly touch
        third = w // 3
        spans = [(0, third), (third, 2 * third), (2 * third, w)]
        print(f"[Sculpt] Using equal thirds fallback: {spans}")
    else:
        print(f"[Sculpt] Detected 3 horizontal panel spans: {spans}")

    pad = max(12, int(w * 0.012))
    raw_panels = []
    for x0, x1 in spans:
        px0 = max(0, x0 - pad)
        px1 = min(w, x1 + pad)
        panel_rgb = sheet.crop((px0, 0, px1, h))
        panel_rgba = _cutout_white_bg(panel_rgb)
        raw_panels.append(panel_rgba)

    front_rgba = _crop_and_center(raw_panels[0])
    side_rgba = _crop_and_center(raw_panels[1])
    back_rgba = _crop_and_center(raw_panels[2])

    # Verify side profile direction: nose tip protrudes in lower-middle rows
    sa = np.asarray(side_rgba, dtype=np.uint8)[:, :, 3] > 64
    ys_s, xs_s = np.where(sa)
    y_mid_lo = int(ys_s.min() + (ys_s.max() - ys_s.min()) * 0.45)
    y_mid_hi = int(ys_s.min() + (ys_s.max() - ys_s.min()) * 0.70)
    band = sa[y_mid_lo:y_mid_hi, :]
    col_left = int(np.where(band.any(axis=0))[0].min())
    col_right = int(np.where(band.any(axis=0))[0].max())
    cx = float(xs_s.mean())
    dist_left = cx - col_left
    dist_right = col_right - cx
    detected_right = dist_right > dist_left
    print(
        f"[Sculpt] Side profile protrusion: left={dist_left:.1f}px, right={dist_right:.1f}px "
        f"(detected_faces_right={detected_right}, flag={side_faces_right})"
    )
    if side_faces_right:
        left_rgba = ImageOps.mirror(side_rgba)
        right_rgba = side_rgba
    else:
        left_rgba = side_rgba
        right_rgba = ImageOps.mirror(side_rgba)

    paths: dict[str, Path] = {}
    for name, img in (
        ("front", front_rgba),
        ("left", left_rgba),
        ("back", back_rgba),
        ("right", right_rgba),
    ):
        p = out_dir / f"{name}.png"
        img.save(p)
        paths[name] = p
        print(f"[Sculpt] Saved view {p} ({img.size})")
    return paths


def _fg_bbox(rgba_arr: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(rgba_arr[:, :, 3] > 128)
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def _sample_rgba(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear sample RGB [0,1] and alpha [0,1] at normalized UV (u right, v down)."""
    h, w, _ = arr.shape
    fx = np.clip(u, 0.0, 1.0) * (w - 1)
    fy = np.clip(v, 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[:, None]
    wy = (fy - y0)[:, None]
    c00 = arr[y0, x0].astype(np.float32) / 255.0
    c10 = arr[y0, x1].astype(np.float32) / 255.0
    c01 = arr[y1, x0].astype(np.float32) / 255.0
    c11 = arr[y1, x1].astype(np.float32) / 255.0
    c = (1 - wy) * ((1 - wx) * c00 + wx * c10) + wy * ((1 - wx) * c01 + wx * c11)
    return c[:, :3], c[:, 3]


def _auto_orient_to_blender_zup(mesh: Any) -> tuple[Any, str]:
    """Convert Hunyuan3D-2mv Y-up output to Blender Z-up (`+Y`=nose/front, `+Z`=ears up, `±X`=cheeks)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    # Candidate rotations from Y-up `(x, y, z)` to Blender Z-up `(x', y', z')` with `+Z' = +Y_old`:
    #   A: (x, +z, y)  [if old +Z is front; det = -1 so flip X -> (-x, +z, y) to keep det = +1!]
    #   B: (x, -z, y)  [if old -Z is front; det = +1]
    #   C: (z, +x, y)  [if old +X is front; det = +1]
    #   D: (-z, -x, y) [if old -X is front; det = +1]
    cands = {
        "old_+Z_front": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64),
        "old_-Z_front": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),
        "old_+X_front": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
        "old_-X_front": np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=np.float64),
    }
    best_name = "old_+Z_front"
    best_score = -1e9
    for name, mat in cands.items():
        vt = v @ mat.T
        zmin, zmax = float(vt[:, 2].min()), float(vt[:, 2].max())
        zn = (vt[:, 2] - zmin) / max(1e-6, zmax - zmin)
        # Ears sit in top 25% left/right: bilateral X symmetry should be high,
        # snout sits in middle vertical band [0.35, 0.65] protruding sharply toward +Y!
        mid = vt[(zn > 0.35) & (zn < 0.65)]
        if len(mid) < 10:
            continue
        snout_pos = float(np.percentile(mid[:, 1], 99.5))
        back_neg = float(-np.percentile(mid[:, 1], 0.5))
        # Snout end is narrower in X than back of skull!
        front_tip = mid[mid[:, 1] > np.percentile(mid[:, 1], 94.0)]
        back_tip = mid[mid[:, 1] < np.percentile(mid[:, 1], 6.0)]
        narrow_bonus = float(back_tip[:, 0].std() - front_tip[:, 0].std()) * 4.0
        top = vt[zn > 0.78]
        # Ears should have wide X spread relative to Y thickness
        ear_ratio = float(
            (top[:, 0].max() - top[:, 0].min()) / max(1e-4, top[:, 1].max() - top[:, 1].min())
        )
        # Symmetry check: snout centered near x=0
        sym_pen = abs(float(front_tip[:, 0].mean())) * 3.0
        score = (snout_pos - back_neg) + narrow_bonus + (ear_ratio - 1.0) * 0.5 - sym_pen
        print(
            f"[Sculpt] Orient candidate {name:14s}: score={score:+.4f} "
            f"(snout={snout_pos:.3f}, back={back_neg:.3f}, narrow={narrow_bonus:+.3f}, ear_r={ear_ratio:.2f})"
        )
        if score > best_score:
            best_score = score
            best_name = name
    mesh.vertices = v @ cands[best_name].T
    mesh.fix_normals()
    print(f"[Sculpt] Selected canonical orientation: {best_name}")
    return mesh, best_name


def _render_diag_sheet(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    landmarks: dict[str, list[float]],
    out_path: Path,
) -> None:
    """Fast pure-NumPy Z-buffered 4-view diagnostic render with eye/nose landmark markers."""
    size = 420
    views = [
        ("Front (+Y)", np.array([-1, 0, 0]), np.array([0, 0, 1]), np.array([0, 1, 0])),
        ("3/4 Hero", np.array([-0.75, 0.66, 0]), np.array([0, 0, 1]), np.array([0.66, 0.75, 0])),
        ("Left Side (-X)", np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([-1, 0, 0])),
        ("Back (-Y)", np.array([1, 0, 0]), np.array([0, 0, 1]), np.array([0, -1, 0])),
    ]
    sheet = Image.new("RGB", (size * 4, size), (28, 30, 34))
    draw = ImageDraw.Draw(sheet)

    # Subsample faces if very dense for instant preview (keep <= 30k faces)
    f_use = faces
    v0 = verts[f_use[:, 0]]
    v1 = verts[f_use[:, 1]]
    v2 = verts[f_use[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(fl, 1e-9))
    fc = (colors[f_use[:, 0]] + colors[f_use[:, 1]] + colors[f_use[:, 2]]) / 3.0
    centers = (v0 + v1 + v2) / 3.0

    # Common scale
    extent = max(1e-4, float(np.max(verts.max(axis=0) - verts.min(axis=0))))
    mid = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    px_scale = (size * 0.78) / extent

    for vi, (label, right, up, cam_dir) in enumerate(views):
        right = right / np.linalg.norm(right)
        up = up / np.linalg.norm(up)
        cam_dir = cam_dir / np.linalg.norm(cam_dir)
        # Keep only camera-facing triangles
        dot_c = fn @ cam_dir
        vis = dot_c > -0.05
        if not vis.any():
            continue
        p_rel = centers[vis] - mid
        depth = p_rel @ cam_dir
        # Sort back-to-front (painter's algorithm)
        order = np.argsort(depth)
        f_col = fc[vis] * (0.45 + 0.65 * np.clip(dot_c[vis], 0.0, 1.0))[:, None]
        f_col = np.clip(f_col * 255.0, 0, 255).astype(np.uint8)
        # Project triangle vertices
        pv0 = v0[vis] - mid
        pv1 = v1[vis] - mid
        pv2 = v2[vis] - mid

        def proj(
            pts: np.ndarray,
            r: np.ndarray = right,
            u: np.ndarray = up,
        ) -> tuple[np.ndarray, np.ndarray]:
            sx = size * 0.5 + (pts @ r) * px_scale
            sy = size * 0.5 - (pts @ u) * px_scale
            return sx, sy

        x0, y0 = proj(pv0)
        x1, y1 = proj(pv1)
        x2, y2 = proj(pv2)
        panel = Image.new("RGB", (size, size), (28, 30, 34))
        pd = ImageDraw.Draw(panel)
        for idx in order:
            pd.polygon(
                [
                    (float(x0[idx]), float(y0[idx])),
                    (float(x1[idx]), float(y1[idx])),
                    (float(x2[idx]), float(y2[idx])),
                ],
                fill=(int(f_col[idx, 0]), int(f_col[idx, 1]), int(f_col[idx, 2])),
            )
        # Draw detected landmarks on Front, 3/4, and Left views
        if vi in (0, 1, 2):
            for lk, lcol in (
                ("eye_l_m", (255, 60, 60)),
                ("eye_r_m", (60, 255, 90)),
                ("nose_tip_m", (80, 180, 255)),
            ):
                if lk in landmarks:
                    lp = np.array(landmarks[lk], dtype=np.float64) - mid
                    lx = size * 0.5 + float(lp @ right) * px_scale
                    ly = size * 0.5 - float(lp @ up) * px_scale
                    pd.ellipse((lx - 5, ly - 5, lx + 5, ly + 5), fill=lcol, outline=(255, 255, 255))
        pd.text((12, 10), label, fill=(235, 235, 235))
        sheet.paste(panel, (vi * size, 0))
    draw.text(
        (12, size - 22),
        "Dots: Red=eye_l (+X), Green=eye_r (-X), Blue=nose_tip (+Y)",
        fill=(210, 210, 210),
    )
    sheet.save(out_path)
    print(f"[Sculpt] Wrote diagnostic sheet {out_path}")


def postprocess_sculpt(
    raw_glb: Path,
    views_dir: Path = VIEWS_DIR,
    out_glb: Path = OUT_GLB,
    out_meta: Path = OUT_META,
    check_png: Path = CHECK_PNG,
    target_faces: int = 38000,
    target_width_m: float = 0.295,
) -> dict[str, Any]:
    """Clean, orient, scale, vertex-color project, detect landmarks, and export canonical GLB."""
    import pymeshlab  # type: ignore[import-untyped]
    import trimesh  # type: ignore[import-untyped]

    loaded = trimesh.load(raw_glb, force="mesh")
    mesh = loaded.dump(concatenate=True) if isinstance(loaded, trimesh.Scene) else loaded

    # Keep largest connected component
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda p: len(p.faces))
        print(f"[Sculpt] Kept largest component out of {len(parts)} ({len(mesh.faces)} faces)")

    # Decimate & gentle Taubin smoothing via PyMeshLab if high-poly
    if len(mesh.faces) > target_faces:
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)))
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=target_faces, preserveboundary=True, preservenormal=True
        )
        ms.apply_coord_taubin_smoothing(lambda_=0.45, mu=-0.47, stepsmoothnum=4)
        pm = ms.current_mesh()
        mesh = trimesh.Trimesh(vertices=pm.vertex_matrix(), faces=pm.face_matrix(), process=True)
        print(
            f"[Sculpt] Decimated + smoothed -> {len(mesh.vertices)} verts, {len(mesh.faces)} faces"
        )

    mesh, chosen_orient = _auto_orient_to_blender_zup(mesh)

    # Center X symmetrically, scale cheek-to-cheek width to target_width_m, center volumetric Z/Y
    v = np.asarray(mesh.vertices, dtype=np.float64)
    xmin, xmax = float(v[:, 0].min()), float(v[:, 0].max())
    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max())
    scale = target_width_m / max(1e-5, xmax - xmin)
    center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5])
    v = (v - center) * scale
    mesh.vertices = v
    mesh.fix_normals()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    vn = np.asarray(mesh.vertex_normals, dtype=np.float64)

    # Load 4 RGBA views and compute exact foreground bboxes for orthographic UV projection
    v_imgs: dict[str, tuple[np.ndarray, tuple[int, int, int, int]]] = {}
    for name in ("front", "left", "back", "right"):
        arr = np.asarray(Image.open(views_dir / f"{name}.png").convert("RGBA"), dtype=np.uint8)
        v_imgs[name] = (arr, _fg_bbox(arr))

    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    xn = np.clip((v[:, 0] - bmin[0]) / max(1e-6, bmax[0] - bmin[0]), 0.0, 1.0)
    yn = np.clip((v[:, 1] - bmin[1]) / max(1e-6, bmax[1] - bmin[1]), 0.0, 1.0)
    zn = np.clip((v[:, 2] - bmin[2]) / max(1e-6, bmax[2] - bmin[2]), 0.0, 1.0)

    def _map_box(
        u_local: np.ndarray, v_local: np.ndarray, bbox: tuple[int, int, int, int], sz: int = 512
    ) -> tuple[np.ndarray, np.ndarray]:
        x0, x1, y0, y1 = bbox
        u = (x0 + u_local * (x1 - x0)) / (sz - 1)
        vv = (y0 + v_local * (y1 - y0)) / (sz - 1)
        return u, vv

    # Canonical Z-up orthographic view assignments (verified right-handed):
    # - front (+Y facing viewer): screen-left=+X (u=0 -> xn=1), screen-right=-X (u=1 -> xn=0), v_down=1-zn
    # - back  (-Y facing viewer): screen-left=-X (u=0 -> xn=0), screen-right=+X (u=1 -> xn=1), v_down=1-zn
    # - left  (-X side, nose left): u=0 -> +Y (yn=1), u=1 -> -Y (yn=0), v_down=1-zn
    # - right (+X side, nose right): u=0 -> -Y (yn=0), u=1 -> +Y (yn=1), v_down=1-zn
    col_acc = np.zeros((len(v), 3), dtype=np.float32)
    w_acc = np.zeros((len(v), 1), dtype=np.float32)
    for name, w_raw, u_loc in (
        ("front", np.clip(vn[:, 1], 0.0, 1.0) ** 1.6, 1.0 - xn),
        ("back", np.clip(-vn[:, 1], 0.0, 1.0) ** 1.6, xn),
        ("left", np.clip(-vn[:, 0], 0.0, 1.0) ** 1.6, 1.0 - yn),
        ("right", np.clip(vn[:, 0], 0.0, 1.0) ** 1.6, yn),
    ):
        arr, bbox = v_imgs[name]
        u, vv = _map_box(u_loc, 1.0 - zn, bbox, arr.shape[0])
        rgb, alp = _sample_rgba(arr, u, vv)
        ww = (w_raw * alp)[:, None]
        col_acc += rgb * ww
        w_acc += ww

    vcol = np.divide(col_acc, np.maximum(w_acc, 1e-6))
    # Fill any top/under-chin grazing vertices with front/back average
    empty = w_acc[:, 0] < 1e-4
    if empty.any():
        vcol[empty] = np.array([0.46, 0.40, 0.34], dtype=np.float32)
    vcol = np.clip(vcol, 0.0, 1.0)
    vcol_u8 = np.hstack(
        [np.round(vcol * 255.0).astype(np.uint8), np.full((len(v), 1), 255, dtype=np.uint8)]
    )
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=vcol_u8)

    # Detect exact 3D landmarks (nose tip + symmetric glossy eye centers from dark front-mask/pupil clusters)
    # Nose tip: forward-most point near midline x=0 in snout band
    snout_mask = (np.abs(v[:, 0]) < 0.028) & (zn > 0.32) & (zn < 0.65)
    snout_vs = v[snout_mask]
    nose_idx = int(np.argmax(snout_vs[:, 1]))
    nose_tip = snout_vs[nose_idx]
    nose_tip_m = [0.0, float(nose_tip[1]), float(nose_tip[2])]

    # Eyes: darkest pixels in the inner front orbital zone (y behind nose, above nose, off midline)
    lum = 0.299 * vcol[:, 0] + 0.587 * vcol[:, 1] + 0.114 * vcol[:, 2]
    eye_band = (
        (v[:, 1] > bmax[1] * 0.18)
        & (v[:, 1] < nose_tip[1] - 0.020)
        & (vn[:, 1] > 0.35)
        & (zn > 0.50)
        & (zn < 0.72)
    )
    # Use front.png dark eye-pupil center directly projected onto front mesh surface for dead-accurate eyes!
    f_arr, f_bbox = v_imgs["front"]
    fx0, fx1, fy0, fy1 = f_bbox
    fcrop = f_arr[fy0:fy1, fx0:fx1]
    flum = 0.299 * fcrop[:, :, 0] + 0.587 * fcrop[:, :, 1] + 0.114 * fcrop[:, :, 2]
    f_alp = fcrop[:, :, 3] > 200
    ch_f, cw_f = fcrop.shape[:2]
    # Left image half (anatomical +X side) inner eye socket region
    yg, xg = np.meshgrid(np.arange(ch_f), np.arange(cw_f), indexing="ij")
    in_eye_l = (
        f_alp
        & (xg > int(cw_f * 0.26))
        & (xg < int(cw_f * 0.44))
        & (yg > int(ch_f * 0.33))
        & (yg < int(ch_f * 0.52))
        & (flum < 55.0)
    )
    if in_eye_l.sum() > 20:
        eye_u = float(xg[in_eye_l].mean()) / max(1, cw_f - 1)
        eye_v = float(yg[in_eye_l].mean()) / max(1, ch_f - 1)
        eye_x_target = float(bmax[0] - eye_u * (bmax[0] - bmin[0]))
        eye_z_target = float(bmax[2] - eye_v * (bmax[2] - bmin[2]))
    else:
        eye_x_target = 0.048
        eye_z_target = float(bmin[2] + (bmax[2] - bmin[2]) * 0.58)

    # Snap eye X/Z to actual front-facing mesh surface Y depth (symmetrized across ±X)
    near_l = (
        eye_band
        & (v[:, 0] > 0.015)
        & (np.abs(v[:, 0] - eye_x_target) < 0.025)
        & (np.abs(v[:, 2] - eye_z_target) < 0.025)
    )
    near_r = (
        eye_band
        & (v[:, 0] < -0.015)
        & (np.abs(v[:, 0] + eye_x_target) < 0.025)
        & (np.abs(v[:, 2] - eye_z_target) < 0.025)
    )
    if near_l.any() and near_r.any():
        ey_l = float(np.median(v[near_l, 1]))
        ey_r = float(np.median(v[near_r, 1]))
        eye_y = 0.5 * (ey_l + ey_r)
        eye_x = 0.5 * (abs(float(np.median(v[near_l, 0]))) + abs(float(np.median(v[near_r, 0]))))
        eye_z = 0.5 * (float(np.median(v[near_l, 2])) + float(np.median(v[near_r, 2])))
    else:
        eye_x = abs(eye_x_target)
        eye_z = eye_z_target
        eye_y = float(np.percentile(v[v[:, 1] > 0, 1], 80))

    # Fallback ear crown height (above which outer lobes are ears)
    ear_z_min_m = float(bmin[2] + (bmax[2] - bmin[2]) * 0.72)

    meta = {
        "orientation_selected": chosen_orient,
        "vertex_count": int(len(v)),
        "face_count": int(len(mesh.faces)),
        "bounds_min_m": [round(float(x), 5) for x in bmin],
        "bounds_max_m": [round(float(x), 5) for x in bmax],
        "eye_l_m": [round(float(eye_x), 5), round(float(eye_y), 5), round(float(eye_z), 5)],
        "eye_r_m": [round(float(-eye_x), 5), round(float(eye_y), 5), round(float(eye_z), 5)],
        "nose_tip_m": [round(float(x), 5) for x in nose_tip_m],
        "ear_z_min_m": round(ear_z_min_m, 5),
        "raw_glb": str(raw_glb),
        "out_glb": str(out_glb),
        "lum_stats": [
            round(float(lum.min()), 3),
            round(float(lum.mean()), 3),
            round(float(lum.max()), 3),
        ],
    }

    mesh.export(str(out_glb))
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _render_diag_sheet(v, np.asarray(mesh.faces), vcol, meta, check_png)
    print(f"[Sculpt] Exported {out_glb} ({out_glb.stat().st_size} bytes)")
    print(f"[Sculpt] Meta: {json.dumps(meta, indent=2)}")
    return meta


def run_hunyuan(
    views: dict[str, Path], raw_glb: Path = RAW_GLB, steps: int = 50, octree: int = 384
) -> Path:
    """Run cached local `tencent/Hunyuan3D-2mv` on RTX 5090."""
    import torch  # type: ignore[import-not-found]
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore[import-not-found]

    os.environ.setdefault("HF_HOME", "/mnt/sandisk/hf_cache")
    images = {k: Image.open(p).convert("RGBA") for k, p in views.items()}
    print(f"[Sculpt] Loading Hunyuan3D-2mv (steps={steps}, octree={octree})...")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv",
        variant="fp16",
    )
    mesh = pipe(
        image=images,
        num_inference_steps=steps,
        octree_resolution=octree,
        num_chunks=20000,
        generator=torch.manual_seed(2026),
        output_type="trimesh",
    )[0]
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(raw_glb))
    print(f"[Sculpt] Exported raw Hunyuan3D-2mv mesh: {raw_glb} ({raw_glb.stat().st_size} bytes)")
    return raw_glb


def main() -> None:
    parser = argparse.ArgumentParser(description="Hunyuan3D-2mv raccoon head sculpt generator.")
    parser.add_argument("--turnaround", type=Path, default=DEFAULT_TURNAROUND)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--postprocess-only", action="store_true")
    parser.add_argument("--side-faces-right", action="store_true")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--octree", type=int, default=384)
    parser.add_argument("--target-width-m", type=float, default=0.295)
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if args.postprocess_only:
        postprocess_sculpt(RAW_GLB, target_width_m=args.target_width_m)
        return

    views = prepare_views(args.turnaround, side_faces_right=args.side_faces_right)
    if args.prepare_only:
        return

    raw_glb = run_hunyuan(views, RAW_GLB, steps=args.steps, octree=args.octree)
    postprocess_sculpt(raw_glb, target_width_m=args.target_width_m)


if __name__ == "__main__":
    main()
