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


LATEX_CMD = re.compile(r"\\[A-Za-z]+")  # \Delta, \times, \mathrm ... (OCR writes math as LaTeX)
SEP = re.compile(r"[-,'’/]")
LOW_MATCH = 0.75     # below this share of PDF words found, the page needs a visual check
SKIPPED_BLOCK = 20   # this many unread words with few misreads = a skipped chart/figure


def _clean_ocr(text: str) -> tuple[str, list[int]]:
    """Drop LaTeX markup (x_{\\mathrm{ctrl}} -> xctrl) and map each kept char to its offset.

    _ ^ { } are removed only inside $...$ or right before a brace, so plain text such as
    CVCL_0399 keeps its underscore.
    """
    out, idx, i, math = [], [], 0, False
    while i < len(text):
        m = LATEX_CMD.match(text, i)
        if m:
            out.append(" "); idx.append(i); i = m.end(); continue
        c = text[i]
        if c == "$":
            math = not math
            out.append(" "); idx.append(i); i += 1; continue
        if c in "{}" or (c in "_^" and (math or text[i + 1:i + 2] == "{")):
            i += 1; continue
        out.append(c); idx.append(i); i += 1
    idx.append(len(text))
    return "".join(out), idx


def _key(tok: str) -> str:
    return SEP.sub("", tok)


def _take(c: Counter, tok: str, n: int = 1) -> None:
    c[tok] -= n
    if c[tok] <= 0:
        del c[tok]


def _reconcile(missing: Counter, extra: Counter) -> None:
    """Cancel leftovers that differ only in how words were split (in place).

    - a token with separators equals its parts on the other side
      (large-scale / large scale, 20,100 / 20 100, 6b-d / 6b d)
    - a token equals two tokens on the other side glued together, ignoring separators
      (experimental / ex perimental, zhou2,a / zhou 2,a, xctrl / x ctrl)
    - a superscript marker glued to a word (1google, acardiovascular, george4)
    Numbers are never glued to numbers, so 84 vs 8 still counts as an error.
    """
    for src, dst in ((extra, missing), (missing, extra)):
        for tok in list(src):
            parts = [p for p in SEP.split(tok) if p]
            if len(parts) < 2:
                continue
            need = Counter(parts)
            while src.get(tok, 0) > 0 and all(dst.get(p, 0) >= n for p, n in need.items()):
                _take(src, tok)
                for p, n in need.items():
                    _take(dst, p, n)

    def by_key(c: Counter) -> dict:
        d: dict = {}
        for t in c:
            d.setdefault(_key(t), []).append(t)
        return d

    def marker_ok(lone: str, other: str) -> bool:
        return len(lone) == 1 and (lone.isalpha() or not any(ch.isdigit() for ch in other))

    for src, dst in ((missing, extra), (extra, missing)):
        for tok in list(src):
            k = _key(tok)
            while src.get(tok, 0) > 0:
                idx = by_key(dst)
                hit = None
                for i in range(1, len(k)):
                    a, b = k[:i], k[i:]
                    if a.isdigit() and b[:1].isdigit():
                        continue  # never split a number
                    ta, tb = idx.get(a, [None])[0], idx.get(b, [None])[0]
                    if ta and tb and (ta != tb or dst[ta] >= 2):
                        hit = [ta, tb]
                    elif ta and marker_ok(b, a):
                        hit = [ta]
                    elif tb and marker_ok(a, b):
                        hit = [tb]
                    if hit:
                        break
                if not hit:
                    break
                _take(src, tok)
                for t in hit:
                    _take(dst, t)


def compare(ocr_text: str, words: list[tuple[str, list[float]]]) -> dict:
    clean, idx = _clean_ocr(ocr_text)
    layer = [(t, box) for w, box in words for t in TOKEN.findall(_norm(w)) if _counts(t)]
    ocr = [(t, idx[s], idx[e - 1] + 1) for t, s, e in tokens(clean) if _counts(t)]
    want = Counter(t for t, _ in layer)
    got = Counter(t for t, _, _ in ocr)
    missing_c, extra_c = want - got, got - want
    _reconcile(missing_c, extra_c)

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

    n_total = len(layer)
    num_total = sum(1 for t, _ in layer if _is_number(t))
    num_missing = sum(1 for m in missing if _is_number(m["text"]))
    share = (n_total - len(missing)) / n_total if n_total else 1.0
    skipped_block = len(missing) >= SKIPPED_BLOCK and len(missing) > 3 * max(1, len(extra))
    if not missing and not extra:
        status = "match"
    elif share < LOW_MATCH or skipped_block:
        status = "low_match"
    else:
        status = "differences"
    return {
        "source": "pdf_text_layer",
        "words_total": n_total,
        "words_matched": n_total - len(missing),
        "numbers_total": num_total,
        "numbers_matched": num_total - num_missing,
        "extra_count": len(extra),
        "status": status,
        "missing": missing[:MAX_LISTED],
        "extra": extra[:MAX_LISTED],
    }


def summary_line(page: int, v: dict | None, truncated: bool = False) -> str:
    cut = " Output was cut off at max_tokens (raise it)." if truncated else ""
    if v is None:
        return f"page {page}: no PDF text layer to check against (review visually).{cut}"
    head = (f"page {page}: {v['words_matched']}/{v['words_total']} words, "
            f"{v['numbers_matched']}/{v['numbers_total']} numbers match the PDF text")
    if v["status"] == "match":
        return head + cut
    if v["status"] == "low_match":
        misread = ""
        if v["extra"]:
            misread = (" Possible misreads: " + ", ".join(
                f"{x['text']}" for x in v["extra"][:8]) + ".")
        return (head + " — LOW: a block of PDF text was not read; usually chart/figure labels "
                "(whole-page OCR skips them) or a cut-off output. Check visually." + misread + cut)
    parts = []
    if v["missing"]:
        parts.append("not in OCR: " + ", ".join(m["text"] for m in v["missing"][:12]))
    if v["extra"]:
        parts.append("only in OCR: " + ", ".join(x["text"] for x in v["extra"][:12]))
    return head + " — " + "; ".join(parts) + cut
