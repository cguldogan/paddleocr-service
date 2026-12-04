"""Check OCR output against a PDF's own text layer.

Word order in a text layer often differs from reading order (tables, columns), so
the comparison is a bag-of-words: every text-layer token should appear in the OCR
output as often as it does in the text layer, and vice versa. Numbers are counted
separately because a wrong digit is the error that matters most.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# A token: word characters, with ., , : / % ' - allowed inside (8.4, 18,640,
# NRF-HV-2026-114, EUR/t, 15.8%). Surrounding punctuation is dropped.
TOKEN = re.compile(r"\w(?:[\w.,:/%'’\-]*[\w%])?")
MAX_LISTED = 200


def _counts(tok: str) -> bool:
    # A lone letter is usually a separator or bullet read as I/l/o; a lone digit still counts.
    return len(tok) > 1 or tok.isdigit()


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def tokens(text: str) -> list[tuple[str, int, int]]:
    """[(normalized token, start, end)] with offsets into `text`."""
    norm = unicodedata.normalize("NFKC", text)
    if len(norm) != len(text):  # offsets would drift; fall back to plain casefold
        norm = text
    return [(m.group().casefold(), m.start(), m.end()) for m in TOKEN.finditer(norm)]


def _is_number(tok: str) -> bool:
    return any(c.isdigit() for c in tok)


def compare(ocr_text: str, words: list[tuple[str, list[float]]]) -> dict:
    layer = [(t, box) for w, box in words for t in TOKEN.findall(_norm(w)) if _counts(t)]
    ocr = [x for x in tokens(ocr_text) if _counts(x[0])]
    want = Counter(t for t, _ in layer)
    got = Counter(t for t, _, _ in ocr)
    missing_c = want - got   # in the PDF text, not (often enough) in the OCR
    extra_c = got - want     # in the OCR, not in the PDF text

    missing, left = [], Counter(missing_c)
    for t, box in layer:
        if left[t] > 0:
            left[t] -= 1
            missing.append({"text": t, "box": box})
    extra, left = [], Counter(extra_c)
    for t, s, e in ocr:
        if left[t] > 0:
            left[t] -= 1
            extra.append({"text": t, "span": [s, e]})

    n_total = sum(want.values())
    n_missing = sum(missing_c.values())
    num_total = sum(c for t, c in want.items() if _is_number(t))
    num_missing = sum(c for t, c in missing_c.items() if _is_number(t))
    return {
        "source": "pdf_text_layer",
        "words_total": n_total,
        "words_matched": n_total - n_missing,
        "numbers_total": num_total,
        "numbers_matched": num_total - num_missing,
        "extra_count": len(extra),
        "status": "match" if not missing and not extra else "differences",
        "missing": missing[:MAX_LISTED],
        "extra": extra[:MAX_LISTED],
    }


def summary_line(page: int, v: dict | None) -> str:
    if v is None:
        return f"page {page}: no PDF text layer to check against (review visually)"
    head = (f"page {page}: {v['words_matched']}/{v['words_total']} words, "
            f"{v['numbers_matched']}/{v['numbers_total']} numbers match the PDF text")
    if v["status"] == "match":
        return head
    parts = []
    if v["missing"]:
        parts.append("not in OCR: " + ", ".join(m["text"] for m in v["missing"][:12]))
    if v["extra"]:
        parts.append("only in OCR: " + ", ".join(x["text"] for x in v["extra"][:12]))
    return head + " — " + "; ".join(parts)
