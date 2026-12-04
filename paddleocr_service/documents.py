"""Turn a file (PDF, image, multi-page TIFF) into page images."""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass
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


def format_pages(nums: list[int]) -> str:
    """[1, 2, 3, 5, 7, 8] -> '1-3,5,7-8'."""
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(parts)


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


@dataclass
class Page:
    number: int
    image: Image.Image
    # Words from the PDF's own text layer as (text, [x0, y0, x1, y1]) in image
    # pixels, or None when there is no text layer (scans, images).
    words: list[tuple[str, list[float]]] | None = None


MIN_TEXT_LAYER_CHARS = 20


def _text_layer_words(page, scale: float) -> list[tuple[str, list[float]]] | None:
    tp = page.get_textpage()
    try:
        n = tp.count_chars()
        height = page.get_height()
        words: list[tuple[str, list[float]]] = []
        cur, box = [], None
        def flush():
            nonlocal cur, box
            if cur:
                words.append(("".join(cur), [round(v, 1) for v in box]))
            cur, box = [], None
        for i in range(n):
            ch = tp.get_text_range(i, 1)
            if not ch or ch.isspace():
                flush()
                continue
            l, b, r, t = tp.get_charbox(i)
            px = [l * scale, (height - t) * scale, r * scale, (height - b) * scale]
            box = px if box is None else [min(box[0], px[0]), min(box[1], px[1]),
                                          max(box[2], px[2]), max(box[3], px[3])]
            cur.append(ch)
        flush()
    finally:
        tp.close()
    if sum(len(w) for w, _ in words) < MIN_TEXT_LAYER_CHARS:
        return None
    return words


def text_layer_lines(words: list[tuple[str, list[float]]]) -> list[dict]:
    """Group text-layer words (in PDF order) into lines shaped like spotting items."""
    lines: list[dict] = []
    cur: list = []

    def flush():
        if cur:
            x0 = min(b[0] for _, b in cur); y0 = min(b[1] for _, b in cur)
            x1 = max(b[2] for _, b in cur); y1 = max(b[3] for _, b in cur)
            lines.append({"text": " ".join(w for w, _ in cur),
                          "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                          "bbox": [x0, y0, x1, y1]})
    for w, b in words:
        if cur:
            _, pb = cur[-1]
            h = max(pb[3] - pb[1], b[3] - b[1], 1)
            same_row = abs((b[1] + b[3]) / 2 - (pb[1] + pb[3]) / 2) < 0.5 * h
            if not same_row or b[0] < pb[0] or b[0] - pb[2] > 3 * h:
                flush()
                cur = []
        cur.append((w, b))
    flush()
    return lines


def load_pages(
    data: bytes,
    name: str = "",
    pages: str | None = None,
    max_pages: int | None = None,
    crop: list[float] | None = None,
) -> tuple[int, list[Page], list[int]]:
    """Return (total_pages, [Page, ...], remaining) for the selected pages.

    With more pages selected than `max_pages`, only the first `max_pages` are loaded
    and the rest are returned as `remaining` page numbers for a follow-up call.

    `crop` = [x0, y0, x1, y1] as fractions (0-1) of the page, applied to every page.
    """
    try:
        total = page_count(data, name)
    except Exception as e:  # pdfium / PIL decode errors
        raise DocumentError(f"cannot open {name or 'document'} as PDF or image: {e}") from e
    selected = parse_pages(pages, total)
    remaining: list[int] = []
    if max_pages is not None and len(selected) > max_pages:
        selected, remaining = selected[:max_pages], selected[max_pages:]
    out: list[Page] = []
    if _is_pdf(data, name):
        import pypdfium2 as pdfium

        scale = PDF_DPI / 72
        with _pdfium_lock:
            doc = pdfium.PdfDocument(data)
            try:
                for p in selected:
                    page = doc[p - 1]
                    img = page.render(scale=scale).to_pil().convert("RGB")
                    out.append(Page(p, img, _text_layer_words(page, scale)))
            finally:
                doc.close()
    else:
        with Image.open(io.BytesIO(data)) as im:
            frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
        out = [Page(p, frames[p - 1]) for p in selected]
    if crop:
        out = [_crop_page(pg, crop) for pg in out]
    return total, out, remaining


def _crop_page(pg: Page, box: list[float]) -> Page:
    img = _crop(pg.image, box)
    words = None
    if pg.words is not None:
        w, h = pg.image.size
        ox, oy = round(float(box[0]) * w), round(float(box[1]) * h)
        words = []
        for text, (x0, y0, x1, y1) in pg.words:
            cx, cy = (x0 + x1) / 2 - ox, (y0 + y1) / 2 - oy
            if 0 <= cx < img.size[0] and 0 <= cy < img.size[1]:
                words.append((text, [x0 - ox, y0 - oy, x1 - ox, y1 - oy]))
    return Page(pg.number, img, words)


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
