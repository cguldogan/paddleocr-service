"""Turn a file (PDF, image, multi-page TIFF) into page images."""

from __future__ import annotations

import io
import threading
from pathlib import Path

from PIL import Image, ImageSequence

PDF_DPI = 200
_pdfium_lock = threading.Lock()  # pdfium is not thread-safe

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def parse_pages(spec: str | None, count: int) -> list[int]:
    """'1-3,5' -> [1, 2, 3, 5] (1-based, clipped to the document). None/'' -> all."""
    if not spec or str(spec).strip().lower() in ("all", "*"):
        return list(range(1, count + 1))
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo = int(a) if a.strip() else 1
            hi = int(b) if b.strip() else count
        else:
            lo = hi = int(part)
        if lo < 1 or hi < lo:
            raise ValueError(f"bad page range {part!r}")
        out.extend(p for p in range(lo, min(hi, count) + 1) if p not in out)
    if not out:
        raise ValueError(f"page range {spec!r} selects nothing (document has {count} pages)")
    return out


def _is_pdf(data: bytes, name: str) -> bool:
    return data[:5] == b"%PDF-" or name.lower().endswith(".pdf")


def page_count(data: bytes, name: str = "") -> int:
    if _is_pdf(data, name):
        import pypdfium2 as pdfium

        with _pdfium_lock:
            doc = pdfium.PdfDocument(data)
            try:
                return len(doc)
            finally:
                doc.close()
    with Image.open(io.BytesIO(data)) as im:
        return getattr(im, "n_frames", 1)


def load_pages(
    data: bytes,
    name: str = "",
    pages: str | None = None,
    max_pages: int | None = None,
    crop: list[float] | None = None,
) -> tuple[int, list[tuple[int, Image.Image]]]:
    """Return (total_pages, [(page_number, RGB image), ...]) for the selected pages.

    `crop` = [x0, y0, x1, y1] as fractions (0-1) of the page, applied to every page.
    """
    try:
        total = page_count(data, name)
    except Exception as e:  # pdfium / PIL decode errors
        raise DocumentError(f"cannot open {name or 'document'} as PDF or image: {e}") from e
    selected = parse_pages(pages, total)
    if max_pages is not None and len(selected) > max_pages:
        raise ValueError(
            f"{len(selected)} pages selected; the limit per call is {max_pages}. "
            "Pass a smaller page range (e.g. pages='1-10') and call again."
        )
    images: list[tuple[int, Image.Image]] = []
    if _is_pdf(data, name):
        import pypdfium2 as pdfium

        with _pdfium_lock:
            doc = pdfium.PdfDocument(data)
            try:
                for p in selected:
                    bitmap = doc[p - 1].render(scale=PDF_DPI / 72)
                    images.append((p, bitmap.to_pil().convert("RGB")))
            finally:
                doc.close()
    else:
        with Image.open(io.BytesIO(data)) as im:
            frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
        images = [(p, frames[p - 1]) for p in selected]
    if crop:
        images = [(p, _crop(img, crop)) for p, img in images]
    return total, images


def _crop(img: Image.Image, box: list[float]) -> Image.Image:
    if len(box) != 4:
        raise ValueError("crop must be [x0, y0, x1, y1] as fractions of the page")
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("crop values must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    w, h = img.size
    return img.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))


class DocumentError(ValueError):
    """A file that cannot be read or decoded; the message is meant for the caller."""


def read_path(path: str) -> tuple[bytes, str]:
    p = Path(path).expanduser()
    if not p.is_absolute():
        raise ValueError(f"path must be absolute: {path!r}")
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {p}")
    if p.suffix.lower() not in IMAGE_SUFFIXES | {".pdf"}:
        raise ValueError(f"unsupported file type {p.suffix!r}; use PDF or an image")
    try:
        return p.read_bytes(), p.name
    except PermissionError as e:
        raise DocumentError(
            f"permission denied reading {p}. macOS privacy protection blocks the service from "
            "this folder: grant Full Disk Access (or Files & Folders) to the service's python "
            "in System Settings > Privacy & Security, move the file elsewhere, or upload it "
            "to /v1/parse as multipart instead."
        ) from e
