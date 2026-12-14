"""OMR pipeline supporting `homr` (primary Python/ONNX) and optional `audiveris` CLI."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def rasterize_pdf(pdf_path: Path, output_dir: Path, dpi: int = 300) -> list[Path]:
    """Render each page of a PDF score into a high-resolution PNG using `pypdfium2`."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            'PDF sheet music rasterization requires pypdfium2. Install with: pip install -e ".[omr]"'
        ) from exc

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scale = dpi / 72.0
    doc = pdfium.PdfDocument(str(pdf_path))
    image_paths: list[Path] = []
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
            out_path = output_dir / f"{pdf_path.stem}_page_{idx + 1:03d}.png"
            pil_image.save(out_path)
            image_paths.append(out_path)
    finally:
        doc.close()
    return image_paths


def _run_homr(image_paths: list[Path], output_dir: Path) -> Path:
    homr_cli = shutil.which("homr")
    if not homr_cli:
        raise RuntimeError(
            'OMR backend `homr` is not installed. Install with: pip install -e ".[omr]" '
            "(or `pip install 'homr[cuda]'` for GPU acceleration)."
        )

    cmd = [homr_cli, *(str(p) for p in image_paths)]
    proc = subprocess.run(cmd, cwd=str(output_dir), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"homr failed ({proc.returncode}): {proc.stderr.strip()[-600:]}")

    xml_candidates = sorted(
        list(output_dir.glob("*.musicxml")) + list(output_dir.glob("*.xml")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not xml_candidates:
        # Check alongside first input image.
        first_dir = image_paths[0].parent
        xml_candidates = sorted(
            list(first_dir.glob(f"{image_paths[0].stem}*.musicxml")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not xml_candidates:
        raise RuntimeError("homr completed but did not emit a .musicxml file.")
    return xml_candidates[0]


def _run_audiveris(input_path: Path, output_dir: Path) -> Path:
    audiveris_cli = shutil.which("audiveris") or shutil.which("Audiveris")
    if not audiveris_cli:
        raise RuntimeError(
            "OMR backend `audiveris` was not found on PATH. Install Audiveris or use `homr`."
        )

    cmd = [audiveris_cli, "-batch", "-export", "-output", str(output_dir), str(input_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Audiveris failed ({proc.returncode}): {proc.stderr.strip()[-600:]}")

    candidates = sorted(
        list(output_dir.rglob("*.mxl")) + list(output_dir.rglob("*.musicxml")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("Audiveris completed but did not emit a .mxl/.musicxml file.")
    return candidates[0]


def run_omr(input_path: Path, output_dir: Path, backend: str = "auto") -> Path:
    """Convert a PDF or image of sheet music to MusicXML using `homr` or `audiveris`."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Sheet music file not found: {input_path}")

    chosen = backend.lower()
    if chosen == "auto":
        if shutil.which("homr"):
            chosen = "homr"
        elif shutil.which("audiveris") or shutil.which("Audiveris"):
            chosen = "audiveris"
        else:
            raise RuntimeError(
                "No OMR backend installed for scanned/PDF sheet music. "
                'Install homr with: pip install -e ".[omr]" (or install Audiveris CLI).'
            )

    if chosen == "homr":
        images = (
            rasterize_pdf(input_path, output_dir / "pages")
            if input_path.suffix.lower() == ".pdf"
            else [input_path]
        )
        return _run_homr(images, output_dir)

    if chosen == "audiveris":
        return _run_audiveris(input_path, output_dir)

    raise ValueError(f"Unknown OMR backend '{backend}'. Choose: auto, homr, audiveris.")
