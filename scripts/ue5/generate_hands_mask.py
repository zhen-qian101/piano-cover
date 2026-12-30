#!/usr/bin/env python3
"""Generate a clean 2048x2048 hands+forearms-only HideMaskTexture for MetaHuman SKM_Body.

Reads `/mnt/sandisk/UnrealEngine/AvatarStage/Saved/StudioTwinExport/SKM_StudioTwin_Body.glb`
(strictly read-only!) vertex positions (`POSITION`) and UVs (`TEXCOORD_0`), classifies each
vertex as keep (hands + wrists + distal forearms) or hide (upper arms, torso, neck, legs),
and builds a crisp UV island mask via nearest-vertex Voronoi assignment inside the body UV
support (immune to glTF exporter uint16 index quirks).

MI_Skin_Body_MHC defaults:
  - `Use Body Hider = True`
  - `HideMaskMaxCullValue = 0.1`  (black = 0 = hidden)
  - `HideMaskMinKeepValue = 0.9`  (white = 255 = visible)

Outputs:
  - outputs/stage3_ue5/assets/T_HandsOnlyHideMask.png   (2048x2048 L PNG)
  - outputs/stage3_ue5/assets/debug_hands_mask.png      (1024x1024 RGB UV diagnostic)
  - outputs/stage3_ue5/assets/hands_mask_meta.json
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_GLB = Path(
    "/mnt/sandisk/UnrealEngine/AvatarStage/Saved/StudioTwinExport/SKM_StudioTwin_Body.glb"
)
DEFAULT_OUT_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5/assets")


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


def _read_accessor(gltf: dict[str, Any], bin_data: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype = {
        5126: np.float32,
        5123: np.uint16,
        5121: np.uint8,
        5125: np.uint32,
    }[acc["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    arr = np.frombuffer(bin_data, dtype=ctype, count=acc["count"] * ncomp, offset=offset)
    return arr.reshape((acc["count"], ncomp)) if ncomp > 1 else arr


def generate_hands_mask(
    glb_path: Path = DEFAULT_GLB,
    out_dir: Path = DEFAULT_OUT_DIR,
    size: int = 2048,
    min_abs_x_m: float = 0.34,
    wrist_y_min_m: float = 0.86,
    wrist_y_max_m: float = 1.18,
    forearm_proximal_cm: float = 12.0,
    flip_v: bool = False,
    invert: bool = False,
) -> dict[str, Any]:
    """Build hands+distal-forearms-only mask in UDIM-1002-wrapped [0,1]^2 UV space."""
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    out_dir.mkdir(parents=True, exist_ok=True)
    gltf, bin_data = _parse_glb(glb_path)
    prim = gltf["meshes"][0]["primitives"][0]
    pos = _read_accessor(gltf, bin_data, prim["attributes"]["POSITION"])
    uv = _read_accessor(gltf, bin_data, prim["attributes"]["TEXCOORD_0"])

    # Classify kept hand + distal forearm vertices cleanly in A-pose rest space (meters).
    # In SKM_Body A-pose: wrist center ~= (+/-0.401, 1.005), fingertips reach +/-0.535, y=0.91.
    kept_vert = np.zeros(len(pos), dtype=bool)
    side_stats: dict[str, dict[str, Any]] = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        arm_region = (pos[:, 0] * sgn > 0.25) & (pos[:, 1] > 0.85) & (pos[:, 1] < 1.28)
        wrist = np.array([sgn * 0.401, 1.005, float(pos[arm_region, 2].mean())], dtype=np.float32)
        prox_dir = np.array([-sgn * 0.62, 0.72, -0.31], dtype=np.float32)
        prox_dir /= np.linalg.norm(prox_dir)
        prox_dist_m = (pos - wrist) @ prox_dir
        keep_m = (
            (pos[:, 0] * sgn > min_abs_x_m)
            & (pos[:, 1] > wrist_y_min_m)
            & (pos[:, 1] < wrist_y_max_m)
            & (prox_dist_m < (forearm_proximal_cm * 0.01))
        )
        kept_vert |= keep_m
        kp = pos[keep_m]
        kuv = uv[keep_m]
        side_stats[side] = {
            "kept_verts": int(keep_m.sum()),
            "pos_x_range": [round(float(kp[:, 0].min()), 4), round(float(kp[:, 0].max()), 4)],
            "pos_y_range": [round(float(kp[:, 1].min()), 4), round(float(kp[:, 1].max()), 4)],
            "uv_u_range": [round(float(kuv[:, 0].min()), 4), round(float(kuv[:, 0].max()), 4)],
            "uv_v_range": [round(float(kuv[:, 1].min()), 4), round(float(kuv[:, 1].max()), 4)],
        }

    # Map UDIM 1002 u in [1,2] -> [0,1].
    all_u = np.mod(uv[:, 0], 1.0).astype(np.float32)
    all_v = np.clip(uv[:, 1], 0.0, 1.0).astype(np.float32)
    if flip_v:
        all_v = 1.0 - all_v

    # Compute mask at 1024 first via exact KD-tree over ALL vertex UVs, then upsample crisp to 2048.
    work_sz = 1024
    pts_uv = np.column_stack([all_u * (work_sz - 1), all_v * (work_sz - 1)])
    tree = cKDTree(pts_uv)

    gx, gy = np.meshgrid(np.arange(work_sz, dtype=np.float32), np.arange(work_sz, dtype=np.float32))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    dists, nn_idx = tree.query(grid_pts, workers=-1)
    dists = dists.reshape((work_sz, work_sz))
    nn_kept = kept_vert[nn_idx].reshape((work_sz, work_sz))

    # Keep pixels whose nearest body vertex is a hand/forearm vertex AND within tight UV margin
    # (9 px on 1024 grid cleanly fills palm/finger interiors without bleeding onto toe/leg islands).
    keep_px = nn_kept & (dists <= 9.0) & (all_v_grid := (gy / (work_sz - 1)) < 0.432)

    # Morphological close to fill any sparse interior gaps, tiny 2px seam bleed only.
    mask_1024 = Image.fromarray((keep_px * 255).astype(np.uint8), mode="L")
    mask_1024 = mask_1024.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask_1024 = mask_1024.filter(ImageFilter.MaxFilter(3))
    arr_1024 = np.where(np.asarray(mask_1024, dtype=np.uint8) >= 128, 255, 0).astype(np.uint8)
    del all_v_grid

    # Build RGB diagnostic showing ALL body UVs (blue-grey) vs kept hand mask (warm gold)
    all_px = dists <= 14.0
    dbg = np.full((work_sz, work_sz, 3), (20, 22, 26), dtype=np.uint8)
    dbg[all_px] = (72, 78, 92)
    dbg[arr_1024 > 127] = (242, 204, 130)
    # Mark raw kept vertices bright white
    vx = np.clip(np.round(all_u * (work_sz - 1)).astype(int), 0, work_sz - 1)
    vy = np.clip(np.round(all_v * (work_sz - 1)).astype(int), 0, work_sz - 1)
    dbg[vy[~kept_vert], vx[~kept_vert]] = (145, 92, 92)
    dbg[vy[kept_vert], vx[kept_vert]] = (255, 255, 255)
    dbg_img = Image.fromarray(dbg, mode="RGB")

    # Upsample crisply to requested output size (2048x2048)
    out_arr = arr_1024
    if size != work_sz:
        out_arr = np.asarray(
            Image.fromarray(arr_1024, mode="L").resize((size, size), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    if invert:
        out_arr = (255 - out_arr).astype(np.uint8)

    mask_path = out_dir / "T_HandsOnlyHideMask.png"
    dbg_path = out_dir / "debug_hands_mask.png"
    meta_path = out_dir / "hands_mask_meta.json"
    Image.fromarray(out_arr, mode="L").save(mask_path)
    dbg_img.save(dbg_path)

    meta = {
        "glb_source": str(glb_path),
        "size": size,
        "flip_v": flip_v,
        "invert": invert,
        "kept_verts": int(kept_vert.sum()),
        "total_verts": int(len(pos)),
        "white_fraction": round(float((out_arr > 127).mean()), 4),
        "sides": side_stats,
        "mask_path": str(mask_path),
        "debug_path": str(dbg_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MetaHuman hands-only HideMaskTexture.")
    parser.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--flip-v", action="store_true")
    parser.add_argument("--invert", action="store_true")
    args = parser.parse_args()
    generate_hands_mask(
        args.glb,
        args.out_dir,
        size=args.size,
        flip_v=args.flip_v,
        invert=args.invert,
    )


if __name__ == "__main__":
    main()
