"""Shared by the HTTP MCP endpoint (app.py) and the stdio MCP proxy (mcp_stdio.py).

Kept free of model/engine imports so the proxy starts instantly.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path("~/.local/share/paddleocr-service/results").expanduser()
MCP_MAX_PAGES = 30
MCP_INLINE_CHARS = 30_000

INSTRUCTIONS = (
    "Local document parser (PaddleOCR-VL-1.8 on Apple MLX). Use parse_document on an "
    "absolute path to a PDF or image. task='ocr' (default) returns the page text in "
    "reading order; pages with tables or figures are found by layout detection and read "
    "region by region (tables come back as Markdown tables). To re-read one element on "
    "its own, pass crop=[x0,y0,x1,y1] (fractions of the page) with task table, chart, "
    "formula or seal. task='spotting' returns text lines with pixel boxes."
)

TOOL_DOC = """Parse a PDF or image file with PaddleOCR-VL and return Markdown.

    Args:
        path: Absolute path to a PDF, PNG, JPEG, WebP, BMP, GIF or (multi-page) TIFF.
        task: ocr (page text, default; tables and figures on the page are detected and
            read region by region) | table (Markdown table of a cropped table) |
            chart (chart to data table) | formula (LaTeX) | seal (stamp text) |
            spotting (each text line with its pixel box, JSON).
        pages: 1-based page selection such as "1-3,7". Default: all pages. One call
            parses at most 30 pages and stops starting new pages after about 10 minutes;
            the result then names the pages to request next.
        crop: Optional [x0, y0, x1, y1] as fractions of the page (0-1), applied to
            every selected page, e.g. [0, 0.3, 1, 0.6] for the middle band.
        output_path: Optional absolute .md/.json/.txt path to also write the result to.
            Long results are always written to a file and summarised.
        max_tokens: Generation budget per page (default 4096).
        review: Also build an HTML review page (scan with line boxes next to the text,
            differences marked) and return its URL. Adds a second model pass per page.
        fast_digital: When True, copy a digital PDF's own text layer for plain text
            (in layout reading order) and run the VLM only on tables, figures,
            formulas and pages without a text layer. Needs layout detection; copied
            text is not checked. Default False (OCR everything and check it against
            the PDF text layer).

    PDFs that contain their own text are checked against it automatically; the
    result starts with a per-page match summary. Report any differences to the user.
    """


def to_markdown(result: dict) -> str:
    parts = []
    multi = result["total_pages"] > 1 or len(result["pages"]) > 1
    for p in result["pages"]:
        if multi:
            parts.append(f"<!-- page {p['page']} -->")
        parts.append(p["markdown"])
        warn = []
        if p.get("looped"):
            warn.append("model got stuck repeating itself (usually a chart or large table); "
                        "some text is MISSING. Crop to the element and use task=table/chart, "
                        "or read this page visually")
        elif p["truncated"]:
            warn.append("output truncated at max_tokens")
        if p["stray_loc_tokens"]:
            warn.append("model emitted box tokens; they were removed")
        if warn:
            parts.append(f"<!-- page {p['page']}: {'; '.join(warn)} -->")
    return "\n\n".join(parts).strip() + "\n"


def check_lines(result: dict) -> list[str]:
    from .verify import summary_line

    if result["task"] == "spotting":
        return []
    lines = []
    for p in result["pages"]:
        if p.get("source") == "pdf_text_layer":
            lines.append(f"page {p['page']}: text copied from the PDF's own text layer "
                         "(fast_digital), not OCR'd; nothing to check.")
            continue
        line = summary_line(p["page"], p.get("verification"), p.get("truncated", False))
        copied = sum(1 for g in p.get("regions") or [] if g.get("source") == "pdf_text_layer")
        if copied and p.get("verification") is not None:
            line += (f" (OCR'd regions only; {copied} text block(s) were copied from the "
                     "PDF text layer and are not checked.)")
        lines.append(line)
    return lines


def format_tool_result(result: dict, output_path: str | None) -> str:
    """Tool text for a /v1/parse-shaped result. Raises ValueError for a bad output_path."""
    name, task = result["file"], result["task"]
    if task == "spotting":
        body = json.dumps(
            [{"page": p["page"], "width": p["width"], "height": p["height"],
              "items": p["items"]} for p in result["pages"]],
            ensure_ascii=False, indent=1,
        )
    else:
        body = to_markdown(result)
    summary = (
        f"{name}: task={task}, pages {','.join(str(p['page']) for p in result['pages'])} "
        f"of {result['total_pages']}, {result['seconds']}s"
    )
    if any(p["truncated"] for p in result["pages"]):
        summary += " (some pages truncated; raise max_tokens)"
    looped = [str(p["page"]) for p in result["pages"] if p.get("looped")]
    if looped:
        summary += (f"\nINCOMPLETE pages {', '.join(looped)}: the model got stuck repeating "
                    "(charts/large tables); part of their text is missing.")
    if result.get("remaining_pages"):
        done = len(result["pages"])
        why = ("time limit per call" if result.get("stopped_by") == "time_budget"
               else "page limit per call")
        summary += (
            f"\nNOT FINISHED: only the first {done} selected pages were parsed ({why}). "
            f"Still to do: pages {result['remaining_pages']}. "
            f"Call parse_document again with pages=\"{result['next_pages']}\" (same other "
            "arguments) and repeat until nothing remains."
        )
    checks = check_lines(result)
    if checks:
        summary += "\nCheck against the PDF's own text:\n" + "\n".join("- " + c for c in checks)
    if result.get("review_url"):
        summary += f"\nReview page: {result['review_url']} (file: {result['review_path']})"
    if output_path is None and len(body) > MCP_INLINE_CHARS:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        ext = ".json" if task == "spotting" else ".md"
        output_path = str(RESULTS_DIR / f"{Path(name).stem}-{task}-{stamp}{ext}")
    if output_path:
        out = Path(output_path).expanduser()
        if not out.is_absolute() or out.suffix.lower() not in (".md", ".json", ".txt"):
            raise ValueError("output_path must be an absolute .md, .json or .txt path")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        summary += f"\nFull result written to {out} ({len(body)} chars)."
        if len(body) > MCP_INLINE_CHARS:
            return summary + "\n\nFirst part:\n\n" + body[:4000]
    return summary + "\n\n" + body
