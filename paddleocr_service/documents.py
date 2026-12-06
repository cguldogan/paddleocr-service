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
    # Render resolution for PDF pages (PDF_DPI); None for images, whose DPI is unknown.
    dpi: int | None = None


MIN_TEXT_LAYER_CHARS = 20


def _text_layer_words(page, scale: float) -> list[tuple[str, list[float]]] | None:
    tp = page.get_textpage()
    try:
        n = tp.count_chars()
        if n < MIN_TEXT_LAYER_CHARS:
            return None
        height = page.get_height()
        words: list[tuple[str, list[float]]] = []
        cur: list[str] = []
        box: list[float] | None = None

        def flush():
            nonlocal cur, box
            if cur and box is not None:
                words.append(("".join(cur), [round(v, 1) for v in box]))
            cur, box = [], None

        # Read character by character: get_charbox(i) is indexed by pdfium's character
        # index, and get_text_bounded()/joined ranges do not line up with it (generated
        # or empty characters shift every later index; boxes ended up >1000 px off).
        # An empty character is a word break too.
        for i in range(n):
            ch = tp.get_text_range(i, 1)
            if not ch or ch.isspace() or ch == "\x00":
                flush()
                continue
            l, b, r, t = tp.get_charbox(i)
            px = [l * scale, (height - t) * scale, r * scale, (height - b) * scale]
            box = px if box is None else [
                min(box[0], px[0]), min(box[1], px[1]),
                max(box[2], px[2]), max(box[3], px[3]),
            ]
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


def words_in_box(
    words: list[tuple[str, list[float]]],
    box: list[int] | list[float],
    pad: float = 6.0,
) -> list[tuple[str, list[float]]]:
    """Words whose center lies within `box` (expanded by `pad` px)."""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    out = []
    for text, wb in words:
        cx, cy = (wb[0] + wb[2]) * 0.5, (wb[1] + wb[3]) * 0.5
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            out.append((text, wb))
    return out


def words_to_markdown(
    words: list[tuple[str, list[float]]],
    blocks: list[dict] | None = None,
) -> str:
    """Build reading-order Markdown directly from PDF text-layer words."""
    if not words:
        return ""
    if not blocks:
        return "\n".join(l["text"] for l in text_layer_lines(words))

    used = [False] * len(words)
    sections: list[str] = []
    for b in blocks:
        bx0, by0, bx1, by1 = b["box"]
        x0, y0, x1, y1 = bx0 - 6.0, by0 - 6.0, bx1 + 6.0, by1 + 6.0
        bwords = []
        for idx, (text, wb) in enumerate(words):
            if used[idx]:
                continue
            cx, cy = (wb[0] + wb[2]) * 0.5, (wb[1] + wb[3]) * 0.5
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                used[idx] = True
                bwords.append((text, wb))
        if not bwords:
            continue
        lines = [l["text"] for l in text_layer_lines(bwords)]
        chunk = "\n".join(lines).strip()
        if not chunk:
            continue
        label = b.get("label", "")
        if label == "doc_title" and len(lines) <= 3:
            chunk = "# " + " ".join(lines)
        elif label in ("paragraph_title", "section_title") and len(lines) <= 2:
            chunk = "## " + " ".join(lines)
        sections.append(chunk)

    leftover = [w for idx, w in enumerate(words) if not used[idx]]
    if leftover:
        extra = "\n".join(l["text"] for l in text_layer_lines(leftover)).strip()
        if extra:
            sections.append(extra)
    return "\n\n".join(sections)


class DocumentSource:
    """Lazy page loader so large PDFs render chunk-by-chunk instead of all up front."""

    def __init__(
        self,
        data: bytes,
        name: str = "",
        pages: str | None = None,
        max_pages: int | None = None,
        crop: list[float] | None = None,
    ):
        if crop is not None:
            _validate_crop(crop)
        self.name = name
        self.crop = crop
        self._is_pdf = _is_pdf(data, name)
        self._pdf = None
        self._frames: list[Image.Image] | None = None

        try:
            if self._is_pdf:
                import pypdfium2 as pdfium

                with _pdfium_lock:
                    self._pdf = pdfium.PdfDocument(data)
                    self.total = len(self._pdf)
            else:
                with Image.open(io.BytesIO(data)) as im:
                    self._frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
                self.total = len(self._frames)
        except Exception as e:
            self.close()
            raise DocumentError(f"cannot open {name or 'document'} as PDF or image: {e}") from e

        selected = parse_pages(pages, self.total)
        self.remaining: list[int] = []
        if max_pages is not None and len(selected) > max_pages:
            selected, self.remaining = selected[:max_pages], selected[max_pages:]
        self.selected = selected

    def load_slice(self, start: int, stop: int) -> list[Page]:
        nums = self.selected[start:stop]
        if not nums:
            return []
        out: list[Page] = []
        if self._is_pdf:
            scale = PDF_DPI / 72
            with _pdfium_lock:
                if self._pdf is None:
                    return []
                for p in nums:
                    page = self._pdf[p - 1]
                    img = page.render(scale=scale).to_pil().convert("RGB")
                    out.append(Page(p, img, _text_layer_words(page, scale), PDF_DPI))
        else:
            out = [Page(p, self._frames[p - 1]) for p in nums]
        if self.crop:
            out = [_crop_page(pg, self.crop) for pg in out]
        return out

    def close(self) -> None:
        if self._pdf is not None:
            with _pdfium_lock:
                self._pdf.close()
            self._pdf = None
        self._frames = None

    def __enter__(self) -> DocumentSource:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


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
    with DocumentSource(data, name, pages, max_pages, crop) as src:
        return src.total, src.load_slice(0, len(src.selected)), src.remaining


def _validate_crop(box: list[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError("crop must be [x0, y0, x1, y1] as fractions of the page")
    x0, y0, x1, y1 = (float(v) for v in box)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("crop values must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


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
    return Page(pg.number, img, words, pg.dpi)


def _crop(img: Image.Image, box: list[float]) -> Image.Image:
    x0, y0, x1, y1 = _validate_crop(box)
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
