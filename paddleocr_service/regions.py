"""Read a page region by region when it has tables or figures.

Whole-page OCR on a page with a large table or chart often gets stuck repeating
itself or skips the figure text. Here a layout model (PP-DocLayoutV3) finds the
blocks; tables are read with the table prompt, figures and text with the OCR
prompt, each in horizontal bands small enough for the model, cut at blank rows.
A band that still loops is split in half once.

Measured on a 92-page report: five dense pages went from 1,395 to 3,480 of 3,537
PDF words found. Text-only pages stay on the single whole-page call (same result,
faster).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import postprocess

MAX_PIXELS = 1003520            # the model's default pixel budget
FIGURE_MAX_PIXELS = MAX_PIXELS // 2
PAD = 10                        # px around each block
MIN_HALVE_HEIGHT = 120          # do not split bands thinner than this
MIN_BAND = 80                   # a thinner last band is joined to the one above (slivers loop)
TABLE_LABELS = {"table"}
FIGURE_LABELS = {"chart", "image"}
FIGURE_NOTE = "<!-- text read from a figure; may be incomplete -->"


@dataclass
class Region:
    kind: str                   # table | figure | text
    box: list[int]
    labels: list[str] = field(default_factory=list)


def needs_routing(blocks: list[dict]) -> bool:
    return any(b["label"] in TABLE_LABELS | FIGURE_LABELS for b in blocks)


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b) -> int:
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def _union(a, b) -> list[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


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
                continue
        cur = Region(kind, list(b["box"]), [b["label"]])
        regions.append(cur)
    return regions


def _row_gaps(img: Image.Image, thr: int = 200, min_gap: int = 6) -> list[tuple[int, int]]:
    """Runs of blank pixel rows (y0, y1)."""
    ink = (np.asarray(img.convert("L")) < thr).any(axis=1)
    gaps, start = [], None
    for y, v in enumerate(ink):
        if not v and start is None:
            start = y
        if v and start is not None:
            if y - start >= min_gap:
                gaps.append((start, y))
            start = None
    return gaps


def bands(img: Image.Image, max_pixels: int) -> list[tuple[int, int]]:
    """Split into horizontal bands of at most max_pixels, cut in blank rows where possible."""
    w, h = img.size
    max_h = max(60, int(max_pixels / max(1, w)))
    if h <= max_h:
        return [(0, h)]
    cuts = [(a + b) // 2 for a, b in _row_gaps(img)]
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


def _has_ink(img: Image.Image, thr: int = 200) -> bool:
    return bool((np.asarray(img.convert("L")) < thr).any())


@dataclass
class Piece:
    task: str
    rec: object                 # engine.Recognition
    size: tuple[int, int]
    halved: bool = False


async def _read(engine, crop: Image.Image, task: str, max_pixels: int, max_tokens: int,
                depth: int = 1) -> tuple[list[Piece], float]:
    pieces, wasted = [], 0.0
    for a, b in bands(crop, max_pixels):
        sub = crop.crop((0, a, crop.width, b))
        if not _has_ink(sub):
            continue
        rec = await asyncio.wrap_future(engine.submit(sub, task, max_tokens, retry=False))
        if (rec.looped or rec.truncated) and depth > 0 and sub.height > MIN_HALVE_HEIGHT:
            more, w = await _read(engine, sub, task, sub.width * sub.height // 2 + sub.width,
                                  max_tokens, depth - 1)
            for p in more:
                p.halved = True
            pieces += more
            wasted += rec.seconds + w
        else:
            pieces.append(Piece(task, rec, sub.size))
    return pieces, wasted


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


async def read_page(engine, img: Image.Image, blocks: list[dict], max_tokens: int) -> dict:
    """Read a page region by region. Returns fields shaped like a whole-page result."""
    out_md, raws, regions_info = [], [], []
    ptok = gen = 0
    seconds = 0.0
    looped = truncated = halved = stray = False
    for reg in plan(blocks):
        x0, y0, x1, y1 = reg.box
        crop = img.crop((max(0, x0 - PAD), max(0, y0 - PAD),
                         min(img.width, x1 + PAD), min(img.height, y1 + PAD)))
        task = "table" if reg.kind == "table" else "ocr"
        budget = FIGURE_MAX_PIXELS if reg.kind == "figure" else MAX_PIXELS
        pieces, wasted = await _read(engine, crop, task, budget, max_tokens)
        md = _region_markdown(reg.kind, pieces)
        if md:
            out_md.append(md)
        raws += [p.rec.raw for p in pieces]
        ptok += sum(p.rec.prompt_tokens for p in pieces)
        gen += sum(p.rec.generated_tokens for p in pieces)
        seconds += wasted + sum(p.rec.seconds for p in pieces)
        reg_looped = any(p.rec.looped for p in pieces)
        looped |= reg_looped
        truncated |= any(p.rec.truncated for p in pieces)
        halved |= any(p.halved for p in pieces)
        stray |= any(postprocess.LOC.search(p.rec.raw) for p in pieces if p.task != "spotting")
        regions_info.append({"kind": reg.kind, "box": reg.box, "labels": reg.labels,
                             "reads": len(pieces), "looped": reg_looped})
    return {
        "markdown": "\n\n".join(out_md),
        "raw": "\n\n".join(raws),
        "stray_loc_tokens": bool(stray),
        "prompt_tokens": ptok,
        "generated_tokens": gen,
        "truncated": truncated and not looped,
        "looped": looped,
        "retried": halved,
        "seconds": round(seconds, 2),
        "regions": regions_info,
    }
