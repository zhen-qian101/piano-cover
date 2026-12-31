#!/usr/bin/env python3
"""Fetch verified free assets for Studio Twin v8 into outputs/stage3_ue5/studio_twin/free_assets/.

Modes:
  --stage thumbnails   Fetch BlenderKit large thumbnails, Ten24 hand scan via HTTP Range,
                       and Poly Haven 2K CC0 fabric PBRs + EXR HDRI.
  --stage models       Download selected BlenderKit assets (passed via --assets id1,id2,...).
  --stage all          Run thumbnails (default when omitted).

All downloads stay strictly inside git-ignored `outputs/stage3_ue5/studio_twin/free_assets/`.
Uses only public, unauthenticated HTTP endpoints.
"""

from __future__ import annotations

import argparse
import json
import struct
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/zhen/Documents/piano-cover")
FREE_DIR = REPO_ROOT / "outputs/stage3_ue5/studio_twin/free_assets"
TEN24_DIR = FREE_DIR / "ten24"
BK_DIR = FREE_DIR / "blenderkit"
BK_THUMB_DIR = BK_DIR / "thumbnails"
BK_MODEL_DIR = BK_DIR / "models"
PH_DIR = FREE_DIR / "polyhaven"

TEN24_ZIP_URL = "https://s3-us-west-2.amazonaws.com/samplescan/OBJ+Package.zip"
TEN24_WANTED = [
    "OBJ Package/Colour Maps/JPG/Colour_8k.jpg",
    "OBJ Package/OBJ/Export SubD/Ten24_Sample_OBJ_SubD_Level2.OBJ",
    "OBJ Package/Normal Maps/Level_01_Normal.PSD",
    "OBJ Package/Normal Maps/Level_02_Normal.PSD",
]

BK_CANDIDATES: list[tuple[str, str, str]] = [
    ("hoodie", "apricot_pullover_hoodie", "4adb53f9-1e81-4eb8-b01d-6d635ccfc6b5"),
    ("hoodie", "male_hoodie_standing", "18c3e1a7-459a-42fb-9a01-e97fb9873f0f"),
    ("hoodie", "sportswear_tracksuit_male", "e8c3dae6-08e0-49ff-a50a-6ad2397438ba"),
    ("pants", "grey_sweat_pants", "18a63327-b118-40d6-8fd2-2a0f8e7b8f40"),
    ("pants", "cargo_pants", "2fc710d8-cd5b-425a-b0b0-24fe2c8c0a7d"),
    ("sneakers", "puma_sneakers_unisex", "edec95aa-204f-45f2-b971-6da92da3bfc3"),
    ("sneakers", "white_sneakers_photoscan_8k", "2574df22-31fb-4218-8e4c-f1e19fd227e7"),
    ("sneakers", "used_white_sneakers", "3600a74e-85a0-433d-b70a-0b6bde4b0b6c"),
    ("socks", "white_sport_socks", "0695b127-5065-438d-9f08-32c821ca3316"),
]

PH_TEXTURES = ["jogging_melange", "knitted_fleece", "denim_fabric_03", "leather_white"]
PH_HDRIS = ["brown_photostudio_01"]

UA_BROWSER = {"User-Agent": "Mozilla/5.0"}
UA_BK = {"User-Agent": "BlenderKit/3.12"}


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=headers or UA_BROWSER)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_range(url: str, start: int, end_inclusive: int, timeout: int = 180) -> bytes:
    hdrs = dict(UA_BROWSER)
    hdrs["Range"] = f"bytes={start}-{end_inclusive}"
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _download_file(url: str, dst: Path, headers: dict[str, str] | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[Fetch] Exists ({dst.stat().st_size / 1e6:.2f} MB): {dst}")
        return dst
    req = urllib.request.Request(url, headers=headers or UA_BROWSER)
    with urllib.request.urlopen(req, timeout=300) as resp:
        tmp = dst.with_suffix(dst.suffix + ".part")
        total = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
        tmp.replace(dst)
    print(f"[Fetch] Downloaded ({total / 1e6:.2f} MB): {dst}")
    return dst


def fetch_ten24_selective() -> dict[str, Any]:
    """Fetch only selected Ten24 sample scan entries via HTTP Range requests."""
    TEN24_DIR.mkdir(parents=True, exist_ok=True)
    head_req = urllib.request.Request(TEN24_ZIP_URL, method="HEAD", headers=UA_BROWSER)
    with urllib.request.urlopen(head_req, timeout=20) as r:
        total = int(r.headers["Content-Length"])

    tail_size = min(total, 65536)
    tail = _http_range(TEN24_ZIP_URL, total - tail_size, total - 1, timeout=30)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd == -1:
        raise RuntimeError("ZIP EOCD not found in Ten24 package")
    cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    cd = _http_range(TEN24_ZIP_URL, cd_off, cd_off + cd_size - 1, timeout=30)

    entries: dict[str, dict[str, int]] = {}
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_sz, uncomp_sz, nlen, elen, clen = struct.unpack_from("<IIHHH", cd, pos + 20)
        lhd_off = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", "ignore")
        entries[name] = {
            "method": comp_method,
            "comp_sz": comp_sz,
            "uncomp_sz": uncomp_sz,
            "lhd_off": lhd_off,
        }
        pos += 46 + nlen + elen + clen

    extracted: dict[str, Any] = {}
    for target in TEN24_WANTED:
        if target not in entries:
            print(f"[Ten24] Missing entry in ZIP: {target}")
            continue
        meta = entries[target]
        out_name = Path(target).name
        dst = TEN24_DIR / out_name
        # Skip PSDs > 80 MB compressed unless needed
        if out_name.lower().endswith(".psd") and meta["comp_sz"] > 80_000_000:
            print(
                f"[Ten24] Skip large PSD {out_name} (comp={meta['comp_sz'] / 1e6:.1f} MB, "
                f"uncomp={meta['uncomp_sz'] / 1e6:.1f} MB)"
            )
            extracted[out_name] = {
                "skipped_large": True,
                "comp_mb": round(meta["comp_sz"] / 1e6, 2),
                "uncomp_mb": round(meta["uncomp_sz"] / 1e6, 2),
            }
            continue
        if dst.exists() and dst.stat().st_size == meta["uncomp_sz"]:
            print(f"[Ten24] Exists ({dst.stat().st_size / 1e6:.2f} MB): {dst}")
            extracted[out_name] = {"path": str(dst), "size_mb": round(meta["uncomp_sz"] / 1e6, 2)}
            continue

        # Read local file header to compute exact payload offset
        lhd = _http_range(TEN24_ZIP_URL, meta["lhd_off"], meta["lhd_off"] + 1024, timeout=30)
        if lhd[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Bad local header for {target}")
        lh_nlen, lh_elen = struct.unpack_from("<HH", lhd, 26)
        data_off = meta["lhd_off"] + 30 + lh_nlen + lh_elen
        print(
            f"[Ten24] Fetching {out_name}: method={meta['method']}, "
            f"comp={meta['comp_sz'] / 1e6:.2f} MB -> uncomp={meta['uncomp_sz'] / 1e6:.2f} MB"
        )
        raw = _http_range(TEN24_ZIP_URL, data_off, data_off + meta["comp_sz"] - 1, timeout=300)
        if meta["method"] == 0:
            payload = raw
        elif meta["method"] == 8:
            payload = zlib.decompress(raw, -15)
        else:
            raise RuntimeError(f"Unsupported ZIP compression method {meta['method']} for {target}")
        dst.write_bytes(payload)
        print(f"[Ten24] Saved ({len(payload) / 1e6:.2f} MB): {dst}")
        extracted[out_name] = {
            "path": str(dst),
            "size_mb": round(len(payload) / 1e6, 2),
            "comp_mb": round(meta["comp_sz"] / 1e6, 2),
        }

    # Check if PSD is readable by Pillow if fetched
    for psd_name in ("Level_01_Normal.PSD", "Level_02_Normal.PSD"):
        p = TEN24_DIR / psd_name
        if p.exists():
            try:
                from PIL import Image

                Image.MAX_IMAGE_PIXELS = None
                with Image.open(p) as im:
                    extracted[psd_name]["pil_mode"] = im.mode
                    extracted[psd_name]["pil_size"] = list(im.size)
                    print(f"[Ten24] Pillow opened {psd_name}: mode={im.mode}, size={im.size}")
            except Exception as exc:
                extracted[psd_name]["pil_error"] = str(exc)
                print(f"[Ten24] Pillow failed on {psd_name}: {exc}")

    # Parse OBJ hand UVs and render visual hand crop preview
    preview_info = build_ten24_hand_preview()
    extracted["hand_preview"] = preview_info
    (TEN24_DIR / "ten24_meta.json").write_text(json.dumps(extracted, indent=2), encoding="utf-8")
    return extracted


def build_ten24_hand_preview() -> dict[str, Any]:
    """Locate extreme +/-X hand UV islands from Ten24 SubD2 OBJ and save preview PNG."""
    import numpy as np
    from PIL import Image, ImageDraw

    Image.MAX_IMAGE_PIXELS = None
    obj_path = TEN24_DIR / "Ten24_Sample_OBJ_SubD_Level2.OBJ"
    col_path = TEN24_DIR / "Colour_8k.jpg"
    if not obj_path.exists() or not col_path.exists():
        return {"ok": False, "reason": "missing_obj_or_col"}

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[list[tuple[int, int]]] = []
    with open(obj_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                uvs.append((float(parts[1]), float(parts[2])))
            elif line.startswith("f "):
                fc: list[tuple[int, int]] = []
                for tok in line.split()[1:]:
                    sp = tok.split("/")
                    vi = int(sp[0]) - 1
                    ti = int(sp[1]) - 1 if len(sp) > 1 and sp[1] else -1
                    fc.append((vi, ti))
                if len(fc) >= 3:
                    faces.append(fc)

    v_arr = np.asarray(verts, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    v_min = v_arr.min(axis=0)
    v_max = v_arr.max(axis=0)
    span = v_max - v_min
    print(f"[Ten24] OBJ verts={len(v_arr)}, uvs={len(uv_arr)}, faces={len(faces)}, span={span}")

    # Assume Y-up or Z-up: pick horizontal arm axis as the one with max extent excluding tall axis
    axes_sorted = np.argsort(span)
    tall_ax = int(axes_sorted[2])
    arm_ax = int(axes_sorted[1])
    if span[axes_sorted[2]] < span[axes_sorted[1]] * 1.1:
        # T-pose arm span may be slightly wider than height
        # Tall axis is whichever has positive head/feet asymmetry; typically Y=1
        tall_ax = 1
        arm_ax = 0
    print(f"[Ten24] Detected tall_ax={tall_ax}, arm_ax={arm_ax}")

    tall_lo = float(v_min[tall_ax] + 0.35 * span[tall_ax])
    tall_hi = float(v_min[tall_ax] + 0.78 * span[tall_ax])
    x_mid = 0.5 * (float(v_min[arm_ax]) + float(v_max[arm_ax]))
    half_arm = 0.5 * float(span[arm_ax])

    # Collect UVs of hand-tip vertices (outermost 18% of arm span on +/- side)
    left_uvs: list[tuple[float, float]] = []
    right_uvs: list[tuple[float, float]] = []
    for fc in faces:
        for vi, ti in fc:
            if ti < 0:
                continue
            vv = v_arr[vi]
            if not (tall_lo <= vv[tall_ax] <= tall_hi):
                continue
            rel = float(vv[arm_ax]) - x_mid
            if abs(rel) > 0.72 * half_arm:
                uv = (float(uv_arr[ti, 0]), float(uv_arr[ti, 1]))
                if rel > 0:
                    left_uvs.append(uv)
                else:
                    right_uvs.append(uv)

    col_im = Image.open(col_path).convert("RGB")
    w, h = col_im.size
    print(
        f"[Ten24] Colour_8k size={w}x{h}, left_hand_uv_pts={len(left_uvs)}, "
        f"right_hand_uv_pts={len(right_uvs)}"
    )

    def uv_bbox_px(pts: list[tuple[float, float]]) -> tuple[int, int, int, int]:
        arr = np.asarray(pts, dtype=np.float32)
        # Filter outliers with 2..98 percentile
        u0, u1 = float(np.percentile(arr[:, 0], 1)), float(np.percentile(arr[:, 0], 99))
        v0, v1 = float(np.percentile(arr[:, 1], 1)), float(np.percentile(arr[:, 1], 99))
        # OBJ V=0 is bottom, image Y=0 is top
        x0 = max(0, int((u0 - 0.01) * w))
        x1 = min(w, int((u1 + 0.01) * w))
        y0 = max(0, int((1.0 - v1 - 0.01) * h))
        y1 = min(h, int((1.0 - v0 + 0.01) * h))
        return (x0, y0, x1, y1)

    # Save overview with hand UV bounding boxes drawn
    overview = col_im.resize((1024, 1024), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(overview)
    crops: dict[str, Any] = {}
    crops_im: list[Image.Image] = []
    for label, pts, color in (
        ("left", left_uvs, (255, 60, 60)),
        ("right", right_uvs, (60, 200, 255)),
    ):
        if not pts:
            continue
        # Cluster hand UVs by quadrant in case dorsal & palmar are separate UV islands
        arr = np.asarray(pts, dtype=np.float32)
        # Simple 2-bin split around median U or V if wide spread
        u_span = float(np.percentile(arr[:, 0], 98) - np.percentile(arr[:, 0], 2))
        v_span = float(np.percentile(arr[:, 1], 98) - np.percentile(arr[:, 1], 2))
        bb = uv_bbox_px(pts)
        # Also save a crisp full-res crop of the largest contiguous island
        crops[label] = {
            "bbox_px": list(bb),
            "uv_span": [round(u_span, 4), round(v_span, 4)],
            "count": len(pts),
        }
        sbb = [int(c * 1024 / w) for c in bb]
        draw.rectangle(sbb, outline=color, width=3)
        crop = col_im.crop(bb)
        crop_path = TEN24_DIR / f"ten24_hand_{label}_crop.png"
        crop.save(crop_path)
        crops[label]["crop_path"] = str(crop_path)
        crops[label]["crop_size"] = list(crop.size)
        crops_im.append(crop.resize((512, 512), Image.Resampling.LANCZOS))

    # Build side-by-side preview: [8K overview w/ boxes | left hand crop | right hand crop]
    preview = Image.new("RGB", (1024 + 512 * max(1, len(crops_im)), 512), (24, 24, 24))
    preview.paste(overview.resize((512, 512), Image.Resampling.LANCZOS), (0, 0))
    # Also paste raw overview on second tile to fill cleanly if 1 crop
    x_off = 512
    for ci in crops_im:
        preview.paste(ci, (x_off, 0))
        x_off += 512
    preview_path = TEN24_DIR / "ten24_hand_crop_preview.png"
    preview.crop((0, 0, x_off, 512)).save(preview_path)
    overview_path = TEN24_DIR / "ten24_colour8k_overview.jpg"
    overview.save(overview_path, quality=92)
    print(f"[Ten24] Wrote preview: {preview_path} and {overview_path}")
    return {
        "ok": True,
        "preview_path": str(preview_path),
        "overview_path": str(overview_path),
        "crops": crops,
        "tall_ax": tall_ax,
        "arm_ax": arm_ax,
        "col_size": [w, h],
    }


def fetch_blenderkit_thumbnails() -> list[dict[str, Any]]:
    """Fetch metadata and large thumbnails for all BlenderKit free candidates."""
    BK_THUMB_DIR.mkdir(parents=True, exist_ok=True)
    catalog: list[dict[str, Any]] = []
    for cat, slug, aid in BK_CANDIDATES:
        url = f"https://www.blenderkit.com/api/v1/search/?query=asset_base_id:{aid}"
        data = json.loads(_http_get(url, headers=UA_BROWSER, timeout=30).decode("utf-8"))
        res = data.get("results", [])
        if not res:
            print(f"[BK] Missing asset {slug} ({aid})")
            continue
        r = res[0]
        p = r.get("dictParameters") or {}
        thumb_url = r.get("thumbnailLargeUrl") or r.get("thumbnailMiddleUrl")
        ext = ".png" if thumb_url and ".png" in thumb_url.lower() else ".jpg"
        thumb_path = BK_THUMB_DIR / f"{cat}_{slug}{ext}"
        if thumb_url:
            _download_file(thumb_url, thumb_path, headers=UA_BROWSER)
        files = {
            f.get("fileType"): f.get("downloadUrl") for f in r.get("files", []) if f.get("fileType")
        }
        entry = {
            "category": cat,
            "slug": slug,
            "asset_base_id": aid,
            "name": r.get("name"),
            "license": r.get("license"),
            "is_free": r.get("isFree"),
            "face_count": p.get("faceCount"),
            "dim_m": [p.get("dimensionX"), p.get("dimensionY"), p.get("dimensionZ")],
            "author": (r.get("author") or {}).get("fullName"),
            "thumb_path": str(thumb_path) if thumb_url else None,
            "file_types": sorted(k for k in files if k),
            "download_urls": {
                k: v for k, v in files.items() if k in ("gltf", "blend", "resolution_2K")
            },
        }
        catalog.append(entry)
        print(
            f"[BK] {cat}/{slug}: '{entry['name']}' lic={entry['license']} "
            f"faces={entry['face_count']} dim={entry['dim_m']} thumb={thumb_path.name}"
        )
    (BK_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def fetch_blenderkit_models(
    selected_slugs: list[str], preferred_fmt: str = "gltf"
) -> dict[str, Any]:
    """Download selected BlenderKit free models via public BlenderKit API."""
    BK_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    catalog_path = BK_DIR / "catalog.json"
    if not catalog_path.exists():
        catalog = fetch_blenderkit_thumbnails()
    else:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    by_slug = {e["slug"]: e for e in catalog}
    by_id = {e["asset_base_id"]: e for e in catalog}
    downloaded: dict[str, Any] = {}

    for key in selected_slugs:
        entry = by_slug.get(key) or by_id.get(key)
        if not entry:
            print(f"[BK] Unknown slug/id: {key}")
            continue
        urls = entry["download_urls"]
        chosen_fmt = preferred_fmt if preferred_fmt in urls else None
        if not chosen_fmt:
            for cand in ("blend", "resolution_2K", "gltf"):
                if cand in urls:
                    chosen_fmt = cand
                    break
        if not chosen_fmt:
            raise RuntimeError(f"No usable format for {entry['slug']}: {urls}")

        # Resolve temporary CDN URL via official BlenderKit download endpoint
        api_url = f"{urls[chosen_fmt]}?scene_uuid=11111111-1111-4111-8111-111111111111"
        resp = json.loads(_http_get(api_url, headers=UA_BK, timeout=30).decode("utf-8"))
        fp = resp.get("filePath")
        if not fp:
            raise RuntimeError(f"No filePath returned for {entry['slug']}: {resp}")
        ext = Path(urllib.parse.urlparse(fp).path).suffix or ".bin"
        dst = BK_MODEL_DIR / f"{entry['category']}_{entry['slug']}_{chosen_fmt}{ext}"
        _download_file(fp, dst, headers=UA_BK)
        downloaded[entry["slug"]] = {
            "category": entry["category"],
            "name": entry["name"],
            "license": entry["license"],
            "author": entry["author"],
            "format": chosen_fmt,
            "path": str(dst),
            "size_mb": round(dst.stat().st_size / 1e6, 2),
        }

    out_manifest = BK_DIR / "downloaded_models.json"
    existing = json.loads(out_manifest.read_text(encoding="utf-8")) if out_manifest.exists() else {}
    existing.update(downloaded)
    out_manifest.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return existing


def fetch_polyhaven() -> dict[str, Any]:
    """Fetch Poly Haven 2K CC0 fabric PBRs (nor_dx for UE5) and 2K studio EXR HDRI."""
    PH_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"textures": {}, "hdris": {}}

    for tid in PH_TEXTURES:
        tdir = PH_DIR / tid
        tdir.mkdir(parents=True, exist_ok=True)
        files = json.loads(_http_get(f"https://api.polyhaven.com/files/{tid}", timeout=30).decode())
        tinfo: dict[str, str] = {}
        # Prefer PNG over JPG for normal/roughness precision; JPG ok for diffuse
        for chan, pref_ext in (
            ("Diffuse", ("png", "jpg")),
            ("nor_dx", ("png", "jpg")),
            ("Rough", ("png", "jpg")),
            ("AO", ("png", "jpg")),
        ):
            block = files.get(chan)
            if not block:
                continue
            res_block = block.get("2k") or block.get("1k")
            if not res_block:
                continue
            picked_url = None
            picked_ext = None
            for ext in pref_ext:
                if ext in res_block and "url" in res_block[ext]:
                    picked_url = res_block[ext]["url"]
                    picked_ext = ext
                    break
            if not picked_url:
                continue
            dst = tdir / f"{tid}_{chan}.{picked_ext}"
            _download_file(picked_url, dst, headers=UA_BROWSER)
            tinfo[chan] = str(dst)
        manifest["textures"][tid] = tinfo
        print(f"[PH] Texture {tid}: {sorted(tinfo.keys())}")

    for hid in PH_HDRIS:
        hdir = PH_DIR / hid
        hdir.mkdir(parents=True, exist_ok=True)
        files = json.loads(_http_get(f"https://api.polyhaven.com/files/{hid}", timeout=30).decode())
        hdri_block = files.get("hdri", {}).get("2k", {})
        if "exr" in hdri_block:
            url = hdri_block["exr"]["url"]
            dst = hdir / f"{hid}_2k.exr"
            _download_file(url, dst, headers=UA_BROWSER)
            manifest["hdris"][hid] = str(dst)
            print(f"[PH] HDRI {hid}: {dst}")
        elif "hdr" in hdri_block:
            url = hdri_block["hdr"]["url"]
            dst = hdir / f"{hid}_2k.hdr"
            _download_file(url, dst, headers=UA_BROWSER)
            manifest["hdris"][hid] = str(dst)

    (PH_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch free Studio Twin v8 assets")
    parser.add_argument(
        "--stage",
        choices=["thumbnails", "models", "ten24", "polyhaven", "all"],
        default="thumbnails",
    )
    parser.add_argument(
        "--assets",
        default="",
        help="Comma-separated BlenderKit slugs or asset_base_ids for --stage models",
    )
    parser.add_argument(
        "--format",
        choices=["gltf", "blend", "resolution_2K"],
        default="gltf",
        help="Preferred BlenderKit model format",
    )
    args = parser.parse_args()

    FREE_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("thumbnails", "all"):
        fetch_blenderkit_thumbnails()
        fetch_ten24_selective()
        fetch_polyhaven()
    if args.stage == "ten24":
        fetch_ten24_selective()
    if args.stage == "polyhaven":
        fetch_polyhaven()
    if args.stage == "models":
        slugs = [s.strip() for s in args.assets.split(",") if s.strip()]
        if not slugs:
            raise SystemExit("Pass --assets slug1,slug2,... for --stage models")
        fetch_blenderkit_models(slugs, preferred_fmt=args.format)


if __name__ == "__main__":
    main()
