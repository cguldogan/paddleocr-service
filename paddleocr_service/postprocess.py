"""Turn raw PaddleOCR-VL output into markdown / structured data."""

from __future__ import annotations

import re

LOC = re.compile(r"<\|LOC_(\d+)\|>")
OTSL_TAG = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>")


def strip_loc(text: str) -> tuple[str, bool]:
    cleaned = LOC.sub("", text)
    return cleaned, cleaned != text


def otsl_to_rows(otsl: str) -> list[list[str]]:
    """OTSL (<fcel>text<ecel><lcel><ucel><xcel><nl>) -> rows of cell strings.

    Merged cells (lcel/ucel/xcel) become empty strings, so every row keeps its
    column count; the content sits in the cell where the span starts.
    """
    rows: list[list[str]] = []
    row: list[str] = []
    parts = OTSL_TAG.split(otsl)
    # split() gives [pre, tag, text, tag, text, ...]
    i = 1
    while i < len(parts):
        tag, text = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
        if tag == "nl":
            rows.append(row)
            row = []
        elif tag == "fcel":
            row.append(text.strip())
        else:
            row.append("")
        i += 2
    if row:
        rows.append(row)
    return rows


def rows_to_markdown(rows: list[list[str]]) -> str:
    rows = [r for r in rows if any(c != "" for c in r)] or rows
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    esc = lambda c: c.replace("|", "\\|").replace("\n", " ")
    lines = []
    for i, r in enumerate(rows):
        cells = [esc(c) for c in r] + [""] * (width - len(r))
        lines.append("| " + " | ".join(cells) + " |")
        if i == 0:
            lines.append("|" + "---|" * width)
    return "\n".join(lines)


def chart_to_rows(text: str) -> list[list[str]] | None:
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2 or not all("|" in l for l in lines):
        return None
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]


def spotting_items(text: str, width: int, height: int) -> list[dict]:
    """Each line: text followed by 8 LOC tokens (x,y of 4 corners, 0-1000)."""
    items = []
    for line in text.splitlines():
        locs = [int(v) for v in LOC.findall(line)]
        content = LOC.sub("", line).strip()
        if not content and not locs:
            continue
        item: dict = {"text": content}
        if len(locs) >= 8:
            pts = locs[:8]
            item["quad"] = [
                [round(pts[k] / 1000 * width, 1), round(pts[k + 1] / 1000 * height, 1)]
                for k in range(0, 8, 2)
            ]
            xs, ys = [p[0] for p in item["quad"]], [p[1] for p in item["quad"]]
            item["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
        items.append(item)
    return items


def render(task: str, raw: str, width: int, height: int) -> dict:
    """Return {'markdown': str, 'stray_loc_tokens': bool, ...task-specific fields}."""
    if task == "spotting":
        items = spotting_items(raw, width, height)
        return {"markdown": "\n".join(i["text"] for i in items), "items": items,
                "stray_loc_tokens": False}
    text, stray = strip_loc(raw)
    out: dict = {"stray_loc_tokens": stray}
    if task == "table" and OTSL_TAG.search(text):
        rows = otsl_to_rows(text)
        out.update(markdown=rows_to_markdown(rows), rows=rows, otsl=text)
    elif task == "chart" and (rows := chart_to_rows(text)):
        out.update(markdown=rows_to_markdown(rows), rows=rows)
    elif task == "formula":
        out["markdown"] = text
        out["latex"] = text
    else:
        out["markdown"] = text
    return out
