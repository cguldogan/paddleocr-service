"""Read a page region by region when it has tables or figures.

Whole-page OCR on a page with a large table or chart often gets stuck repeating
itself or skips the figure text. Here a layout model (PP-DocLayoutV3) finds the
blocks; tables are read with the table prompt, figures and text with the OCR
prompt, each in horizontal bands small enough for the model, cut at blank rows.
All bands on a page are submitted concurrently so `Engine` batches them together.
A band that still loops is split in half once. Measurements: README, "Pages with tables
and figures".
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import documents, postprocess

MAX_PIXELS = 1003520            # the model's default pixel budget (~102 DPI on full A4)
MIN_PIXELS = 112896             # the model's minimum pixel budget
FIGURE_MAX_PIXELS = MAX_PIXELS // 2
TEXT_PIXEL_RATIO = 0.45         # ~134 DPI on 200-DPI text crops (avoids 200-DPI over-budgeting)
PAD = 10                        # px around each block
PAGE_CROP_PAD = 24              # px around full-page content union
MIN_HALVE_HEIGHT = 120          # do not split bands thinner than this
MIN_BAND = 80                   # a thinner last band is joined to the one above (slivers loop)
TABLE_LABELS = {"table"}
FIGURE_LABELS = {"chart", "image"}
NON_PLAIN_LABELS = TABLE_LABELS | FIGURE_LABELS | {"formula", "seal"}
FIGURE_NOTE = "<!-- text read from a figure; may be incomplete -->"


@dataclass
class Region:
    kind: str                   # table | figure | text
    box: list[int]
    labels: list[str] = field(default_factory=list)
    blocks: list[dict] = field(default_factory=list)   # layout blocks in reading order


def needs_routing(blocks: list[dict]) -> bool:
    return any(b["label"] in TABLE_LABELS | FIGURE_LABELS for b in blocks)


def is_plain_text_blocks(blocks: list[dict]) -> bool:
    """True when layout found blocks and none require VLM structure/math/image reading."""
    return bool(blocks) and not any(b["label"] in NON_PLAIN_LABELS for b in blocks)


def text_pixel_budget(crop_size: tuple[int, int]) -> int:
    """Proportional vision pixel budget for a 200-DPI text crop (~134 DPI target).

    Only for PDF renders (documents.PDF_DPI); images keep the model's default budget.
    """
    w, h = crop_size
    return max(MIN_PIXELS, min(MAX_PIXELS, int(w * h * TEXT_PIXEL_RATIO)))


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b) -> int:
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _union(a, b) -> list[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def content_box(
    blocks: list[dict],
    page_size: tuple[int, int],
    words: list[tuple[str, list[float]]] | None = None,
    pad: int = PAGE_CROP_PAD,
    img: Image.Image | None = None,
) -> list[int] | None:
    """Bounding box covering all detected blocks, PDF words and ink, or None if ~full page.

    `img` adds the page's ink bounding box, so a stamp, margin note or faint footer the
    layout model missed is not cropped away (on scans there are no PDF words to catch it).
    """
    if not blocks:
        return None
    w, h = page_size
    x0 = min(b["box"][0] for b in blocks)
    y0 = min(b["box"][1] for b in blocks)
    x1 = max(b["box"][2] for b in blocks)
    y1 = max(b["box"][3] for b in blocks)
    if words:
        x0 = min(x0, int(min(wb[0] for _, wb in words)))
        y0 = min(y0, int(min(wb[1] for _, wb in words)))
        x1 = max(x1, int(max(wb[2] for _, wb in words)) + 1)
        y1 = max(y1, int(max(wb[3] for _, wb in words)) + 1)
    if img is not None:
        ink = ink_box(img)
        if ink is not None:
            x0, y0 = min(x0, ink[0]), min(y0, ink[1])
            x1, y1 = max(x1, ink[2]), max(y1, ink[3])
    box = [max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)]
    if box[2] <= box[0] or box[3] <= box[1] or _area(box) >= int(0.85 * w * h):
        return None
    return box


def plan(blocks: list[dict]) -> list[Region]:
    """Group layout blocks (in reading order) into regions to read.

    Consecutive text blocks are merged into one crop as long as the merged box does
    not reach into a table or figure (that text would be read twice).
    """
    # an inline formula box inside a text box is read with that text
    blocks = [b for b in blocks if not (
        b["label"] == "formula"
        and any(o is not b and _inter(b["box"], o["box"]) > 0.7 * max(1, _area(b["box"]))
                for o in blocks))]
    special = [b["box"] for b in blocks if b["label"] in TABLE_LABELS | FIGURE_LABELS]
    regions: list[Region] = []
    cur: Region | None = None
    for b in blocks:
        kind = ("table" if b["label"] in TABLE_LABELS else
                "figure" if b["label"] in FIGURE_LABELS else "text")
        if kind == "text" and cur is not None and cur.kind == "text" and b["box"][1] >= cur.box[1] - 5:
            merged = _union(cur.box, b["box"])
            if not any(_inter(merged, s) > 0.02 * _area(s) for s in special):
                cur.box = merged
                cur.labels.append(b["label"])
                cur.blocks.append(b)
                continue
        cur = Region(kind, list(b["box"]), [b["label"]], [b])
        regions.append(cur)
    return regions


def _copy_plan(
    planned: list[Region], blocks: list[dict], words: list[tuple[str, list[float]]]
) -> dict[int, list[int]]:
    """For fast_digital: which text-layer words each plain text region copies.

    A word goes to the first region whose box holds its center, with 2 px slack rather
    than the crop padding (a caption close above a table must not take the table's
    header); never to one inside a table or figure box, and to one region only.
    Returns {region index: word indexes}.
    """
    special = [b["box"] for b in blocks if b["label"] in TABLE_LABELS | FIGURE_LABELS]

    def inside(c, box, pad=0.0):
        return box[0] - pad <= c[0] <= box[2] + pad and box[1] - pad <= c[1] <= box[3] + pad

    centers = [((wb[0] + wb[2]) * 0.5, (wb[1] + wb[3]) * 0.5) for _, wb in words]
    free = [not any(inside(c, s) for s in special) for c in centers]
    out: dict[int, list[int]] = {}
    for i, reg in enumerate(planned):
        if reg.kind != "text" or "formula" in reg.labels:
            continue
        idxs = [j for j, c in enumerate(centers) if free[j] and inside(c, reg.box, 2.0)]
        if idxs:
            for j in idxs:
                free[j] = False
            out[i] = idxs
    return out


def _ink_rows(img: Image.Image, thr: int = 200) -> np.ndarray:
    gray = img if img.mode == "L" else img.convert("L")
    return (np.asarray(gray) < thr).any(axis=1)


def _gaps_from_ink(ink: np.ndarray, min_gap: int = 6) -> list[tuple[int, int]]:
    gaps, start = [], None
    for y, v in enumerate(ink):
        if not v and start is None:
            start = y
        elif v and start is not None:
            if y - start >= min_gap:
                gaps.append((start, y))
            start = None
    return gaps


def _row_gaps(img: Image.Image, thr: int = 200, min_gap: int = 6) -> list[tuple[int, int]]:
    """Runs of blank pixel rows (y0, y1)."""
    return _gaps_from_ink(_ink_rows(img, thr), min_gap)


def _bands_with_ink(
    w: int, h: int, max_pixels: int, ink: np.ndarray | None, img: Image.Image | None = None
) -> list[tuple[int, int]]:
    max_h = max(60, int(max_pixels / max(1, w)))
    if h <= max_h:
        return [(0, h)]
    if ink is None:
        ink = _ink_rows(img)
    cuts = [(a + b) // 2 for a, b in _gaps_from_ink(ink)]
    out, y = [], 0
    while h - y > max_h:
        cand = [c for c in cuts if y + 40 < c <= y + max_h]
        c = cand[-1] if cand else y + max_h
        out.append((y, c))
        y = c
    if h - y < MIN_BAND and out:
        out[-1] = (out[-1][0], h)
    else:
        out.append((y, h))
    return out


def bands(img: Image.Image, max_pixels: int) -> list[tuple[int, int]]:
    """Split into horizontal bands of at most max_pixels, cut in blank rows where possible."""
    return _bands_with_ink(*img.size, max_pixels, None, img)


def has_ink(img: Image.Image, thr: int = 200) -> bool:
    gray = img if img.mode == "L" else img.convert("L")
    return bool((np.asarray(gray) < thr).any())


_has_ink = has_ink


def ink_box(img: Image.Image, thr: int = 200, min_px: int = 2) -> list[int] | None:
    """Bounding box of the rows and columns holding at least `min_px` dark pixels."""
    gray = img if img.mode == "L" else img.convert("L")
    dark = np.asarray(gray) < thr
    rows = np.flatnonzero(dark.sum(axis=1) >= min_px)
    cols = np.flatnonzero(dark.sum(axis=0) >= min_px)
    if not len(rows) or not len(cols):
        return None
    return [int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]


@dataclass
class Piece:
    task: str
    rec: object                 # engine.Recognition
    size: tuple[int, int]
    halved: bool = False


async def _read(
    engine,
    crop: Image.Image,
    task: str,
    band_budget: int,
    max_tokens: int,
    depth: int = 1,
    is_text: bool = False,
) -> list[Piece]:
    ink = _ink_rows(crop)
    if not ink.any():
        return []
    spans = _bands_with_ink(crop.width, crop.height, band_budget, ink)
    subs = [
        crop.crop((0, a, crop.width, b))
        for a, b in spans
        if ink[a:b].any()
    ]
    if not subs:
        return []
    recs = await asyncio.gather(*(
        asyncio.wrap_future(
            engine.submit(
                sub,
                task,
                max_tokens,
                retry=False,
                max_pixels=text_pixel_budget(sub.size) if is_text else None,
            )
        )
        for sub in subs
    ))
    pieces: list[Piece] = []
    for sub, rec in zip(subs, recs):
        if (rec.looped or rec.truncated) and depth > 0 and sub.height > MIN_HALVE_HEIGHT:
            more = await _read(
                engine,
                sub,
                task,
                sub.width * sub.height // 2 + sub.width,
                max_tokens,
                depth - 1,
                is_text=is_text,
            )
            for p in more:
                p.halved = True
            pieces.extend(more)
        else:
            pieces.append(Piece(task, rec, sub.size))
    return pieces


def _region_markdown(kind: str, pieces: list[Piece]) -> str:
    rendered = [postprocess.render(p.task, p.rec.raw, *p.size) for p in pieces]
    if kind == "table":
        # Consecutive bands with the same column count are one table: one header, rows
        # continue. A band with a different count starts a new table (never misalign columns).
        parts: list[list] = []
        for r in rendered:
            rows = [row for row in (r.get("rows") or []) if any(c != "" for c in row)]
            if rows:
                width = max(len(row) for row in rows)
                if parts and parts[-1][0] == width:
                    parts[-1][1].extend(rows)
                else:
                    parts.append([width, rows])
            elif r["markdown"].strip():
                parts.append([None, r["markdown"]])
        return "\n\n".join(postprocess.rows_to_markdown(x) if w else x for w, x in parts)
    text = "\n\n".join(r["markdown"] for r in rendered if r["markdown"].strip())
    if kind == "figure" and text:
        text = FIGURE_NOTE + "\n" + text
    return text


async def read_page(
    engine,
    img: Image.Image,
    blocks: list[dict],
    max_tokens: int,
    words: list[tuple[str, list[float]]] | None = None,
    fast_digital: bool = False,
    scale_text: bool = False,
) -> dict:
    """Read a page region by region. Returns fields shaped like a whole-page result.

    scale_text: the page is a 200-DPI PDF render, so text crops can be read at the
    lower text_pixel_budget. Off for images: a scan of unknown (often low) resolution
    lost words when shrunk further.
    """
    t0 = time.monotonic()
    planned = plan(blocks)
    copied = _copy_plan(planned, blocks, words) if fast_digital and words else {}

    async def run_region(i: int, reg: Region):
        if i in copied:
            idxs = copied[i]
            md = documents.words_to_markdown([words[j] for j in idxs], reg.blocks)
            return reg, [], md, (md, idxs)
        x0, y0, x1, y1 = reg.box
        cbox = [max(0, x0 - PAD), max(0, y0 - PAD),
                min(img.width, x1 + PAD), min(img.height, y1 + PAD)]
        crop = img.crop(tuple(cbox))
        task = "table" if reg.kind == "table" else "ocr"
        budget = FIGURE_MAX_PIXELS if reg.kind == "figure" else MAX_PIXELS
        pieces = await _read(
            engine, crop, task, budget, max_tokens, is_text=scale_text and reg.kind == "text"
        )
        return reg, pieces, _region_markdown(reg.kind, pieces), None

    region_outs = await asyncio.gather(*(run_region(i, reg) for i, reg in enumerate(planned)))

    # check_md is out_md with copied blocks blanked to spaces of the same length, so the
    # check's spans still index the page markdown (the review page marks them there).
    out_md, raws, regions_info, check_md, skip_words = [], [], [], [], []
    ptok = gen = 0
    looped = truncated = halved = stray = False
    for reg, pieces, md, digital in region_outs:
        if md:
            out_md.append(md)
            check_md.append(" " * len(md) if digital is not None else md)
        if digital is not None:
            raws.append(digital[0])
            skip_words.extend(digital[1])
            regions_info.append({
                "kind": reg.kind, "box": reg.box, "labels": reg.labels,
                "reads": 0, "looped": False, "source": "pdf_text_layer",
            })
            continue
        raws.extend(p.rec.raw for p in pieces)
        ptok += sum(p.rec.prompt_tokens for p in pieces)
        gen += sum(p.rec.generated_tokens for p in pieces)
        reg_looped = any(p.rec.looped for p in pieces)
        looped |= reg_looped
        truncated |= any(p.rec.truncated for p in pieces)
        halved |= any(p.halved for p in pieces)
        stray |= any(postprocess.LOC.search(p.rec.raw) for p in pieces if p.task != "spotting")
        regions_info.append({
            "kind": reg.kind, "box": reg.box, "labels": reg.labels,
            "reads": len(pieces), "looped": reg_looped,
        })
    out = {
        "markdown": "\n\n".join(out_md),
        "raw": "\n\n".join(raws),
        "stray_loc_tokens": bool(stray),
        "prompt_tokens": ptok,
        "generated_tokens": gen,
        "truncated": truncated and not looped,
        "looped": looped,
        "retried": halved,
        "seconds": round(time.monotonic() - t0, 2),
        "regions": regions_info,
    }
    if skip_words:
        # for app._verify_chunk: compare only the OCR'd regions (text-layer copies match
        # themselves); skip_words are indexes into `words`
        out["_check"] = {"markdown": "\n\n".join(check_md), "skip_words": sorted(skip_words)}
    return out
