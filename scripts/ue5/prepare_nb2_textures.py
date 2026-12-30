#!/usr/bin/env python3
"""Process Nano Banana 2 art assets into power-of-2 UE 5.7 textures & tangent-space normal maps.

Reads the verified Nano Banana 2 JPEG outputs from the conversation artifact directory and writes
production PNG textures into `outputs/stage3_ue5/assets/textures/`.

Run:
    /home/zhen/anaconda3/envs/piano-cover/bin/python scripts/ue5/prepare_nb2_textures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel

ART_DIR = Path("/home/zhen/.gemini/antigravity-cli/brain/aa2b782e-d9ba-44c0-940b-bbd1e5d9f78b")
TEX_DIR = Path("/home/zhen/Documents/piano-cover/outputs/stage3_ue5/assets/textures")

NB2_FILES = {
    "salon_center": ART_DIR / "parisian_music_salon_wall_1798637977533.jpg",
    "salon_side": ART_DIR / "parisian_music_salon_side_wall_1798638036639.jpg",
    "floor_rug": ART_DIR / "parlor_floor_rug_topdown_1798638036432.jpg",
    "piano_walnut": ART_DIR / "piano_wood_grain_texture_v2_1798637984562.jpg",
    "piano_ivory": ART_DIR / "ivory_crayon_paper_texture_1798637974097.jpg",
    "piano_ebony": ART_DIR / "ebony_crayon_piano_key_texture_1798637963398.jpg",
    "piano_score": ART_DIR / "nickey_piano_sheet_music_1798637973520.jpg",
    "tuxedo_velvet": ART_DIR / "midnight_indigo_tuxedo_fabric_texture_1798637964895.jpg",
}


def _make_seamless(arr: np.ndarray, margin: float = 0.14) -> np.ndarray:
    """Cosine-crossfade shifted halves so edges tile seamlessly without visible seams."""
    h, w, c = arr.shape
    work = arr.astype(np.float32)
    rolled = np.roll(np.roll(work, h // 2, axis=0), w // 2, axis=1)
    yy = np.linspace(0.0, 1.0, h, endpoint=False)[:, None]
    xx = np.linspace(0.0, 1.0, w, endpoint=False)[None, :]

    def _edge_weight(u: np.ndarray) -> np.ndarray:
        d = np.minimum(u, 1.0 - u)
        t = np.clip(d / max(1e-4, margin), 0.0, 1.0)
        return 0.5 - 0.5 * np.cos(np.pi * t)

    # 1 near center, 0 near borders (uses rolled version seamlessly across borders)
    mask = (_edge_weight(yy) * _edge_weight(xx))[:, :, None]
    out = work * mask + rolled * (1.0 - mask)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> Image.Image:
    """Convert normalized [0,1] heightmap to OpenGL/UE tangent-space normal map (flip Y for DX)."""
    h_f = height.astype(np.float32)
    gx = sobel(h_f, axis=1, mode="wrap")
    gy = sobel(h_f, axis=0, mode="wrap")
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(h_f)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack(
        [
            (nx * inv_len * 0.5 + 0.5) * 255.0,
            (ny * inv_len * 0.5 + 0.5) * 255.0,
            (nz * inv_len * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    return Image.fromarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _luma(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float32) / 255.0
    return 0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2]


def _save_rgb(img: Image.Image, name: str, size: tuple[int, int]) -> np.ndarray:
    resized = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    out_path = TEX_DIR / name
    resized.save(out_path, optimize=True)
    print(f"[NB2Tex] Wrote {out_path} ({size[0]}x{size[1]})")
    return np.asarray(resized)


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    for k, p in NB2_FILES.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Nano Banana 2 source image '{k}': {p}")

    # 1. Salon center & side walls (crop hand-drawn border & corner return on side wall!)
    sc = Image.open(NB2_FILES["salon_center"]).convert("RGB")
    _save_rgb(sc, "T_Scene_SalonCenter.png", (2048, 1024))

    ss = Image.open(NB2_FILES["salon_side"]).convert("RGB")
    sw, sh = ss.size
    ss_crop = ss.crop((int(sw * 0.032), int(sh * 0.092), int(sw * 0.898), int(sh * 0.928)))
    _save_rgb(ss_crop, "T_Scene_SalonSide.png", (2048, 1024))

    # 2. Parlor floor + ornate vintage recital rug
    fr = Image.open(NB2_FILES["floor_rug"]).convert("RGB")
    fr_arr = _save_rgb(fr, "T_Scene_FloorRug.png", (2048, 2048))
    fr_h = gaussian_filter(_luma(fr_arr), sigma=0.8)
    _height_to_normal(fr_h, strength=1.8).save(TEX_DIR / "T_Scene_FloorRug_N.png")
    print("[NB2Tex] Wrote T_Scene_FloorRug_N.png (2048x2048)")

    # 3. Wax-crayon piano wood, ivory, ebony (seamless-blended), & Nickey Piano sheet music
    for key, out_name, size in (
        ("piano_walnut", "T_Crayon_Wood.png", (1024, 1024)),
        ("piano_ivory", "T_Crayon_Ivory.png", (1024, 1024)),
        ("piano_ebony", "T_Crayon_Ebony.png", (1024, 1024)),
    ):
        im = Image.open(NB2_FILES[key]).convert("RGB").resize(size, Image.Resampling.LANCZOS)
        arr = _make_seamless(np.asarray(im), margin=0.14)
        # Keep ivory crisp warm cream and ebony rich velvety charcoal (not lifted grey)
        if key == "piano_ebony":
            f = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
            arr = np.clip((f**1.35) * 0.82 * 255.0, 0.0, 255.0).astype(np.uint8)
        elif key == "piano_ivory":
            f = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
            arr = np.clip((0.06 + f * 0.94) * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(TEX_DIR / out_name, optimize=True)
        print(f"[NB2Tex] Wrote seamless {TEX_DIR / out_name} ({size[0]}x{size[1]})")
        if key == "piano_walnut":
            wh = gaussian_filter(_luma(arr), sigma=0.7)
            _height_to_normal(wh, strength=2.6).save(TEX_DIR / "T_Crayon_Wood_N.png")
            print("[NB2Tex] Wrote T_Crayon_Wood_N.png (1024x1024)")
        elif key == "piano_ivory":
            # Subtle fine paper-tooth normal shared across wax-crayon piano keys & score!
            ph = _luma(arr)
            ph_hf = ph - gaussian_filter(ph, sigma=5.0)
            _height_to_normal(ph_hf, strength=3.4).save(TEX_DIR / "T_Crayon_Paper_N.png")
            print("[NB2Tex] Wrote T_Crayon_Paper_N.png (1024x1024)")

    sc_music = Image.open(NB2_FILES["piano_score"]).convert("RGB")
    _save_rgb(sc_music, "T_Crayon_Score.png", (1024, 512))

    # 4. Midnight-indigo velvet tuxedo cloth (deepened to concert navy + crisp twill normal!)
    tv = (
        Image.open(NB2_FILES["tuxedo_velvet"])
        .convert("RGB")
        .resize((1024, 1024), Image.Resampling.LANCZOS)
    )
    tv_arr = _make_seamless(np.asarray(tv), margin=0.14)
    tf = np.clip(tv_arr.astype(np.float32) / 255.0, 0.0, 1.0)
    # Deepen slightly so it reads rich midnight-navy velvet under warm Lumen salon lighting
    lin = (tf**2.2) * np.array([0.46, 0.50, 0.72], dtype=np.float32)
    srgb_deep = np.clip(lin, 0.0, 1.0) ** (1.0 / 2.2)
    tv_out = np.clip(srgb_deep * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(tv_out, mode="RGB").save(TEX_DIR / "T_Tuxedo_Velvet_BC.png", optimize=True)
    print(f"[NB2Tex] Wrote {TEX_DIR / 'T_Tuxedo_Velvet_BC.png'} (1024x1024)")
    vh = _luma(tv_arr)
    vh_hf = vh - gaussian_filter(vh, sigma=6.0)
    _height_to_normal(vh_hf, strength=4.2).save(TEX_DIR / "T_Tuxedo_Velvet_N.png")
    print("[NB2Tex] Wrote T_Tuxedo_Velvet_N.png (1024x1024)")

    # 5. Subtle pebbled wet-leather normal map for the raccoon nose!
    rng = np.random.default_rng(2026)
    coarse = gaussian_filter(
        rng.standard_normal((512, 512)).astype(np.float32), sigma=2.2, mode="wrap"
    )
    fine = gaussian_filter(
        rng.standard_normal((512, 512)).astype(np.float32), sigma=0.9, mode="wrap"
    )
    pebble = coarse * 0.65 + fine * 0.35
    # Normalize pebble cells like soft leather grain
    pebble = np.tanh(pebble * 1.4)
    _height_to_normal(pebble, strength=1.5).save(TEX_DIR / "T_Nose_Leather_N.png")
    print("[NB2Tex] Wrote T_Nose_Leather_N.png (512x512)")


if __name__ == "__main__":
    main()
