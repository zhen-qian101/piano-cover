#!/usr/bin/env python3
"""Generate 2048x2048 hand-drawn wax-crayon piano textures & raccoon fur albedo maps.

Outputs to `outputs/stage3_ue5/assets/textures/`:
  - T_Crayon_Ivory.png
  - T_Crayon_Ebony.png
  - T_Crayon_Wood.png
  - T_Crayon_Score.png
  - T_Crayon_Paper.png
  - T_Crayon_Brass.png
  - T_Crayon_Bench.png
  - T_Crayon_Backdrop.png
  - T_RaccoonHead_BC.png
  - T_RaccoonEar_BC.png
  - T_RaccoonTail_BC.png
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_PIANO = REPO_ROOT / "web/public/stage/piano"
SRC_BACKDROPS = REPO_ROOT / "web/public/stage/backdrops"
OUT_DIR = REPO_ROOT / "outputs/stage3_ue5/assets/textures"


def _fbm_noise(
    h: int, w: int, seed: int, octaves: tuple[int, ...] = (16, 48, 128, 384)
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 0.0
    for i, res in enumerate(octaves):
        amp = 0.55**i
        g = rng.random((res, max(1, int(res * w / h))), dtype=np.float32)
        up = np.asarray(
            Image.fromarray((g * 255).astype(np.uint8), mode="L").resize(
                (w, h), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        )
        acc += (up / 255.0) * amp
        weight += amp
    return acc / max(1e-6, weight)


def _wax_stroke_mask(h: int, w: int, seed: int, angle_deg: float, freq_y: int) -> np.ndarray:
    """Create directional hand-colored wax-crayon stroke streaks over cold-press paper tooth."""
    rng = np.random.default_rng(seed)
    # Build tall narrow streaks then rotate
    strip_h = freq_y
    strip_w = max(8, w // 36)
    base = rng.random((strip_h, strip_w), dtype=np.float32)
    streaks = (
        np.asarray(
            Image.fromarray((base * 255).astype(np.uint8), mode="L").resize(
                (w * 2, h * 2), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    rot = Image.fromarray((streaks * 255).astype(np.uint8), mode="L").rotate(
        angle_deg, resample=Image.Resampling.BILINEAR
    )
    arr = np.asarray(rot, dtype=np.float32) / 255.0
    cy, cx = arr.shape[0] // 2, arr.shape[1] // 2
    return arr[cy - h // 2 : cy + h // 2, cx - w // 2 : cx + w // 2]


def _make_paper_tooth(sz: int = 2048) -> np.ndarray:
    src = Image.open(SRC_PIANO / "piano_crayon_paper.webp").convert("L")
    tiled = Image.new("L", (sz, sz))
    tw, th = src.size
    for y in range(0, sz, th):
        for x in range(0, sz, tw):
            tiled.paste(src, (x, y))
    tooth_base = np.asarray(tiled, dtype=np.float32) / 255.0
    fine = _fbm_noise(sz, sz, seed=101, octaves=(64, 192, 512))
    tooth = np.clip(0.55 * tooth_base + 0.45 * fine, 0.0, 1.0)
    return tooth


def _load_tiled_crayon(name: str, sz: int = 1024) -> np.ndarray:
    src = Image.open(SRC_PIANO / name).convert("RGB")
    tiled = Image.new("RGB", (sz, sz))
    tw, th = src.size
    for y in range(0, sz, th):
        for x in range(0, sz, tw):
            tiled.paste(src, (x, y))
    return np.asarray(tiled, dtype=np.float32) / 255.0


def _apply_crayon_look(
    base_rgb: np.ndarray,
    paper_rgb: tuple[float, float, float],
    tooth: np.ndarray,
    stroke: np.ndarray,
    tooth_strength: float = 0.28,
    edge_darken: bool = False,
) -> np.ndarray:
    h, w, _ = base_rgb.shape
    paper = np.array(paper_rgb, dtype=np.float32)[None, None, :]
    # Wax clings to peaks of paper tooth, leaving warm paper speckles in valleys
    coverage = np.clip((stroke * 0.65 + tooth * 0.55 - 0.14) / 0.86, 0.0, 1.0)
    wax_alpha = np.clip(1.0 - tooth_strength * (1.0 - coverage) ** 1.35, 0.25, 1.0)
    out = paper * (1.0 - wax_alpha[..., None]) + base_rgb * wax_alpha[..., None]
    # Add subtle waxy pigment modulation along stroke ridges
    out *= 0.92 + 0.16 * stroke[..., None]
    if edge_darken:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = np.minimum(xx, w - 1 - xx) / (w * 0.12)
        dy = np.minimum(yy, h - 1 - yy) / (h * 0.10)
        e = np.clip(np.minimum(dx, dy), 0.0, 1.0)
        sketch_edge = 0.72 + 0.28 * (e**0.65)
        out *= sketch_edge[..., None]
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _save_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr).save(path, optimize=False)
    print(f"  wrote {path.name} ({arr.shape[1]}x{arr.shape[0]})")


def _generate_crayon_textures() -> None:
    sz = 1024
    tooth = _make_paper_tooth(sz)
    stroke_diag = _wax_stroke_mask(sz, sz, seed=202, angle_deg=18.0, freq_y=160)
    stroke_cross = _wax_stroke_mask(sz, sz, seed=303, angle_deg=-14.0, freq_y=200)
    stroke_len = _wax_stroke_mask(sz, sz, seed=404, angle_deg=86.0, freq_y=180)
    paper_rgb = (0.965, 0.942, 0.892)

    # 1. Warm cream paper tooth
    p_arr = np.clip(
        (np.array(paper_rgb)[None, None, :] * (0.91 + 0.13 * tooth[..., None])) * 255.0,
        0,
        255,
    ).astype(np.uint8)
    _save_png(p_arr, OUT_DIR / "T_Crayon_Paper.png")

    # 2. Ivory white keys — crisp hand-colored cream crayon with faint warm-grey pencil borders
    iv_base = _load_tiled_crayon("piano_crayon_ivory.webp", sz)
    iv_tint = 0.55 * iv_base + 0.45 * np.array([0.975, 0.955, 0.905], dtype=np.float32)
    iv_arr = _apply_crayon_look(
        iv_tint, paper_rgb, tooth, stroke_len, tooth_strength=0.30, edge_darken=True
    )
    _save_png(iv_arr, OUT_DIR / "T_Crayon_Ivory.png")

    # 3. Ebony black keys — rich velvety charcoal-indigo wax crayon with visible tooth streaks
    eb_base = _load_tiled_crayon("piano_crayon_ebony.webp", sz)
    eb_tint = 0.45 * eb_base + 0.55 * np.array([0.115, 0.108, 0.135], dtype=np.float32)
    eb_arr = _apply_crayon_look(
        eb_tint,
        paper_rgb,
        tooth,
        stroke_len * 0.7 + stroke_diag * 0.3,
        tooth_strength=0.22,
        edge_darken=True,
    )
    _save_png(eb_arr, OUT_DIR / "T_Crayon_Ebony.png")

    # 4. Grand piano wood/case — warm deep espresso-walnut wax crayon with bold cross-hatching
    wd_base = _load_tiled_crayon("piano_crayon_wood.webp", sz)
    wd_tint = 0.42 * wd_base + 0.58 * np.array([0.135, 0.112, 0.105], dtype=np.float32)
    wd_mix = 0.55 * stroke_diag + 0.45 * stroke_cross
    wd_arr = _apply_crayon_look(wd_tint, (0.90, 0.85, 0.77), tooth, wd_mix, tooth_strength=0.28)
    _save_png(wd_arr, OUT_DIR / "T_Crayon_Wood.png")

    # 5. Sheet music score page
    sc_src = (
        Image.open(SRC_PIANO / "piano_crayon_score.webp")
        .convert("RGB")
        .resize((1024, 1024), Image.Resampling.BICUBIC)
    )
    sc_src = ImageEnhance.Contrast(sc_src).enhance(1.12)
    sc_base = np.asarray(sc_src, dtype=np.float32) / 255.0
    sc_arr = _apply_crayon_look(
        sc_base, paper_rgb, tooth, stroke_diag, tooth_strength=0.18, edge_darken=True
    )
    _save_png(sc_arr, OUT_DIR / "T_Crayon_Score.png")

    # 6. Warm ochre-gold wax crayon brass (harp, strings, pedals, casters)
    br_base = np.full((sz, sz, 3), (0.83, 0.65, 0.28), dtype=np.float32)
    br_noise = _fbm_noise(sz, sz, seed=505, octaves=(24, 72, 220))
    br_base *= 0.86 + 0.28 * br_noise[..., None]
    br_arr = _apply_crayon_look(br_base, paper_rgb, tooth, stroke_diag, tooth_strength=0.26)
    _save_png(br_arr, OUT_DIR / "T_Crayon_Brass.png")

    # 7. Warm charcoal-umber tufted crayon bench
    bn_base = np.full((sz, sz, 3), (0.24, 0.19, 0.17), dtype=np.float32)
    bn_arr = _apply_crayon_look(
        bn_base,
        (0.90, 0.86, 0.79),
        tooth,
        stroke_cross * 0.6 + stroke_diag * 0.4,
        tooth_strength=0.28,
    )
    _save_png(bn_arr, OUT_DIR / "T_Crayon_Bench.png")

    # 8. Soft sketchbook recital backdrop (blends cream paper + muted studio concert wash)
    bg_img = (
        Image.open(SRC_BACKDROPS / "concert.webp")
        .convert("RGB")
        .resize((1920, 1080), Image.Resampling.BICUBIC)
    )
    bg_img = bg_img.filter(ImageFilter.GaussianBlur(radius=3.5))
    bg_base = np.asarray(bg_img, dtype=np.float32) / 255.0
    bg_tooth = _make_paper_tooth(1080)
    bg_tooth = (
        np.asarray(
            Image.fromarray((bg_tooth * 255).astype(np.uint8), mode="L").resize(
                (1920, 1080), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    # Warm sunlit cream-parchment studio vignette so the dark furry raccoon pops crisply
    yy, xx = np.mgrid[0:1080, 0:1920].astype(np.float32)
    r2 = ((xx - 960.0) / 880.0) ** 2 + ((yy - 490.0) / 560.0) ** 2
    vig = np.clip(1.0 - 0.30 * r2, 0.62, 1.0)[..., None]
    cream_wash = np.array([0.92, 0.88, 0.80], dtype=np.float32)[None, None, :]
    bg_mix = (cream_wash * 0.62 + bg_base * 0.38) * vig
    bg_mix *= 0.93 + 0.13 * bg_tooth[..., None]
    # Faint hand-drawn charcoal wainscoting/floor horizon accent
    bg_pil = Image.fromarray(np.clip(bg_mix * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(bg_pil)
    draw.line([(0, 820), (1920, 816)], fill=(120, 108, 96), width=3)
    bg_pil.save(OUT_DIR / "T_Crayon_Backdrop.png", optimize=False)
    print("  wrote T_Crayon_Backdrop.png (1920x1080)")


def _generate_raccoon_textures() -> None:
    # 1. Head fur albedo (equirectangular front-centered: u=0.5 -> +Y front, v=1 -> top +Z)
    w, h = 1024, 512
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    # Top row (iy=0) corresponds to +Z crown in PNG standard; flip lat so v_png=0 is top (+Z)!
    lat = (0.5 - vv) * math.pi
    ang = (uu - 0.5) * math.tau
    cos_l = np.cos(lat)
    dx = np.sin(ang) * cos_l
    dy = np.cos(ang) * cos_l
    dz = np.sin(lat)

    fine = _fbm_noise(h, w, seed=707, octaves=(32, 96, 256))
    tuft = _fbm_noise(h, w, seed=808, octaves=(12, 36, 96))
    gn = (fine - 0.5) * 0.14
    cn = (tuft - 0.5) * 0.11

    def sm(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
        if e0 <= e1:
            t = np.clip((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
        else:
            t = np.clip((e0 - x) / max(1e-6, e0 - e1), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def gauss(d2: np.ndarray, sig: float) -> np.ndarray:
        return np.exp(-d2 / (2.0 * sig * sig))

    # Warm silver-cinnamon-taupe crown & nape (cuter, brighter than muddy grey)
    r = 0.56 + gn + cn * 0.7
    g = 0.48 + gn * 0.92 + cn * 0.62
    b = 0.40 + gn * 0.82 + cn * 0.54

    # Plush warm snow-cream muzzle, wide cheek ruffs, chin, and adorable brow spots
    muzzle_w = sm(0.22, 0.62, dy) * gauss(dx * dx * 2.5 + (dz + 0.30) ** 2 * 4.0, 0.60)
    cheek_w = sm(-0.22, 0.44, dy) * sm(-0.02, -0.34, dz) * sm(0.14, 0.52, np.abs(dx))
    brow_w = sm(0.30, 0.68, dy) * gauss(
        (np.abs(dx) - 0.33) ** 2 * 5.2 + (dz - 0.44) ** 2 * 14.0, 0.38
    )
    # Note: in equirectangular v_png=0 -> top crown (+Z), so cheek_w lives in lower half (dz < 0)!
    cw = np.clip(np.maximum.reduce([muzzle_w * 1.25, cheek_w * 1.20, brow_w * 1.18]), 0.0, 1.0)
    r = r * (1.0 - cw) + (0.95 + gn * 0.35) * cw
    g = g * (1.0 - cw) + (0.91 + gn * 0.32) * cw
    b = b * (1.0 - cw) + (0.85 + gn * 0.28) * cw

    # Cute classic teardrop dark espresso bandit mask around big eyes + delicate forehead stripe
    drop_z = 0.09 - 0.11 * np.clip((np.abs(dx) - 0.30) / 0.42, 0.0, 1.0)
    mask_eye = gauss((np.abs(dx) - 0.39) ** 2 * 2.6 + (dz - drop_z) ** 2 * 8.2, 0.42)
    mask_bridge = gauss(dx * dx * 8.5 + (dz - 0.09) ** 2 * 13.0, 0.29) * sm(0.34, 0.72, dy)
    forehead_stripe = gauss(dx * dx * 18.0 + (dz - 0.34) ** 2 * 4.2, 0.32) * sm(0.28, 0.68, dy)
    mask_raw = np.maximum.reduce([mask_eye, mask_bridge * 0.92, forehead_stripe * 0.68]) * sm(
        -0.18, 0.22, dy
    )
    mw = sm(0.20, 0.46, mask_raw)
    r = r * (1.0 - mw) + (0.048 + gn * 0.18) * mw
    g = g * (1.0 - mw) + (0.038 + gn * 0.15) * mw
    b = b * (1.0 - mw) + (0.034 + gn * 0.13) * mw

    head_arr = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    _save_png(head_arr, OUT_DIR / "T_RaccoonHead_BC.png")

    # 2. Ear fur albedo
    ew, eh = 512, 256
    eu = (np.arange(ew, dtype=np.float32) + 0.5) / ew
    ev = (np.arange(eh, dtype=np.float32) + 0.5) / eh
    euu, evv = np.meshgrid(eu, ev)
    elat = (0.5 - evv) * math.pi
    eang = (euu - 0.5) * math.tau
    edx = np.sin(eang) * np.cos(elat)
    edy = np.cos(eang) * np.cos(elat)
    edz = np.sin(elat)
    egn = (_fbm_noise(eh, ew, seed=909, octaves=(24, 72)) - 0.5) * 0.08
    inner_cream = sm(0.02, 0.52, edy) * sm(0.88, 0.26, np.abs(edx))
    inner_blush = sm(0.18, 0.66, edy) * sm(0.68, 0.12, np.abs(edx)) * sm(0.55, -0.15, edz)
    rim = sm(0.25, 0.68, edz) * 0.96
    ecw = np.clip(np.maximum(inner_cream * 0.94, rim), 0.0, 1.0)
    er = (0.16 + egn) * (1.0 - ecw) + (0.95 + egn * 0.35) * ecw
    eg = (0.125 + egn) * (1.0 - ecw) + (0.91 + egn * 0.35) * ecw
    eb = (0.105 + egn) * (1.0 - ecw) + (0.85 + egn * 0.35) * ecw
    ebw = np.clip(inner_blush * 0.78, 0.0, 1.0)
    er = er * (1.0 - ebw) + (0.88 + egn * 0.3) * ebw
    eg = eg * (1.0 - ebw) + (0.64 + egn * 0.25) * ebw
    eb = eb * (1.0 - ebw) + (0.58 + egn * 0.22) * ebw
    _save_png(
        np.clip(np.stack([er, eg, eb], axis=-1) * 255.0, 0, 255).astype(np.uint8),
        OUT_DIR / "T_RaccoonEar_BC.png",
    )

    # 3. Ringed bushy tail albedo (v=0 tip .. v=1 base in PNG top-down)
    tw, th = 512, 512
    tu = (np.arange(tw, dtype=np.float32) + 0.5) / tw
    tv = (np.arange(th, dtype=np.float32) + 0.5) / th
    tuu, tvv = np.meshgrid(tu, tv)
    t_param = 1.0 - tvv  # 0=base .. 1=tip
    tgn = (_fbm_noise(th, tw, seed=999, octaves=(24, 72, 192)) - 0.5) * 0.10
    jitter = np.sin(tuu * math.tau * 3.0) * 0.015 + tgn * 0.18
    stripe = sm(-0.16, 0.16, np.sin((t_param + jitter) * math.pi * 9.0))
    tr = (0.075 + tgn * 0.35) * (1.0 - stripe) + (0.88 + tgn * 0.45) * stripe
    tg = (0.060 + tgn * 0.30) * (1.0 - stripe) + (0.82 + tgn * 0.40) * stripe
    tb = (0.052 + tgn * 0.26) * (1.0 - stripe) + (0.74 + tgn * 0.38) * stripe
    _save_png(
        np.clip(np.stack([tr, tg, tb], axis=-1) * 255.0, 0, 255).astype(np.uint8),
        OUT_DIR / "T_RaccoonTail_BC.png",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating textures into {OUT_DIR} ...")
    _generate_crayon_textures()
    _generate_raccoon_textures()
    print("Done.")


if __name__ == "__main__":
    main()
