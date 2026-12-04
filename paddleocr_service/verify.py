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
TOKEN = re.compile(r"(?:(?<![\w.])\.(?=\d))?\w(?:[\w.,:/%'’\-]*[\w%])?")  # .001 keeps its dot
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

# Applied to both sides, length-preserving so OCR offsets stay valid.
APOS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "′": "'"})
# doi:10.1016 / Figure:3 split at the colon; 10:30 stays whole.
COLON = re.compile(r"(?<=[^\W\d]):(?=\w)|(?<=\w):(?=[^\W\d])")
LEAD_ZERO = re.compile(r"^0(?=\.\d)")   # 0.001 == .001 (the PDF often omits the zero); 5 != .5

# Math spans. The model writes inline math as \( \) and display math as \[ \]; $ also occurs.
MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]|\$\$(.*?)\$\$|\$(.*?)\$", re.S)
MATH_ATOM = re.compile(r"[^\W\d_]+|(?:(?<![\w.])\.)?\d+(?:[.,]\d+)*(?:\\?%)?")
# Commands that print as a word (\log, \max) or as a Greek letter (\delta -> δ).
MATH_WORD_OP = re.compile(r"\\(max|min|log|ln|exp|sum|prod|arg|sin|cos|tan|lim|det)(?![A-Za-z])")
GREEK = re.compile(r"\\(alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|"
                   r"pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|"
                   r"Sigma|Upsilon|Phi|Psi|Omega)(?![A-Za-z])")
# 10^{6}: the PDF prints the exponent glued on (106).
POWER = re.compile(r"(\d+)\s*\^\s*\{?\s*(\d+)\s*\}?")
STRIP = re.compile(r"[\W_]")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


def _pre(text: str) -> str:
    return COLON.sub(" ", text.translate(APOS))


def _canon(tok: str) -> str:
    return LEAD_ZERO.sub("", tok)


def _blank(m: re.Match) -> str:
    return " " * len(m.group())


def _word_cmd(m: re.Match) -> str:
    """\\log -> ' log', \\delta -> 'δ     ' (same length, so offsets hold)."""
    name = m.group(1)
    if m.re is GREEK:
        case = "CAPITAL" if name[0].isupper() else "SMALL"
        ch = unicodedata.lookup(f"GREEK {case} LETTER {name.upper().replace('LAMBDA', 'LAMDA')}")
        return ch + " " * (len(m.group()) - 1)
    return " " + name


def _clean_ocr(text: str) -> tuple[str, list[int], list[tuple[str, int, int]], list[tuple[str, str]]]:
    """Split OCR text into plain text (with an offset map) and math atoms.

    Plain text: LaTeX markup outside math is dropped (x_{\\mathrm{ctrl}} -> x ctrl); _ ^ { }
    are removed only right before a brace, so CVCL_0399 keeps its underscore.
    Math spans: each letter run or number inside becomes an atom (token, start, end), and
    each power such as 10^{6} is listed as (base, exponent).
    """
    text = HTML_COMMENT.sub(_blank, text)  # notes such as <!-- text read from a figure -->
    text = GREEK.sub(_word_cmd, MATH_WORD_OP.sub(_word_cmd, _pre(text)))
    out, idx, atoms, powers = [], [], [], []
    spans = [(m.start(), m.end()) for m in MATH.finditer(text)]
    si, i = 0, 0
    while i < len(text):
        if si < len(spans) and i == spans[si][0]:
            a, b = spans[si]
            body = LATEX_CMD.sub(_blank, text[a:b])
            atoms += [(m.group().replace("\\", "").casefold(), a + m.start(), a + m.end())
                      for m in MATH_ATOM.finditer(body)]
            powers += POWER.findall(body)
            out.append(" "); idx.append(a); i = b; si += 1
            continue
        m = LATEX_CMD.match(text, i)
        if m:
            out.append(" "); idx.append(i); i = m.end(); continue
        c = text[i]
        if c in "{}" or (c in "_^" and text[i + 1:i + 2] == "{"):
            i += 1; continue
        out.append(c); idx.append(i); i += 1
    idx.append(len(text))
    return "".join(out), idx, atoms, powers


def _key(tok: str) -> str:
    return SEP.sub("", tok)


def _take(c: Counter, tok: str, n: int = 1) -> None:
    c[tok] -= n
    if c[tok] <= 0:
        del c[tok]


def _split_cancel(missing: Counter, extra: Counter, sep: re.Pattern | str) -> None:
    """A token with separators equals its parts on the other side
    (large-scale / large scale, 20,100 / 20 100, 6b-d / 6b d)."""
    split = sep.split if isinstance(sep, re.Pattern) else (lambda t: t.split(sep))
    for src, dst in ((extra, missing), (missing, extra)):
        for tok in list(src):
            parts = [p for p in split(tok) if p]
            if len(parts) < 2:
                continue
            need = Counter(parts)
            while src.get(tok, 0) > 0 and all(dst.get(p, 0) >= n for p, n in need.items()):
                _take(src, tok)
                for p, n in need.items():
                    _take(dst, p, n)


def _reconcile(missing: Counter, extra: Counter) -> None:
    """Cancel leftovers that differ only in how words were split (in place).

    - a token with separators equals its parts on the other side
    - a token equals two tokens on the other side glued together, ignoring separators
      (experimental / ex perimental, zhou2,a / zhou 2,a, xctrl / x ctrl)
    - a superscript marker glued to a word (1google, acardiovascular, george4): only a
      letter marker, or a digit marker that the other side also has on its own
    Numbers are never glued to numbers, so 84 vs 8 still counts as an error.
    """
    for sep in ("-", "/"):  # one separator class at a time: 2,560-dimensional
        _split_cancel(missing, extra, sep)
    _split_cancel(missing, extra, SEP)

    for src, dst in ((missing, extra), (extra, missing)):
        idx: dict[str, list[str]] = {}
        for t in dst:
            idx.setdefault(_key(t), []).append(t)

        def take_dst(t: str, _dst=dst, _idx=idx) -> None:
            _dst[t] -= 1
            if _dst[t] <= 0:
                del _dst[t]
                kt = _key(t)
                lst = _idx.get(kt)
                if lst:
                    lst.remove(t)
                    if not lst:
                        del _idx[kt]

        for tok in list(src):
            k = _key(tok)
            while src.get(tok, 0) > 0:
                hit = None
                for i in range(1, len(k)):
                    a, b = k[:i], k[i:]
                    if a.isdigit() and b[:1].isdigit():
                        continue  # never split a number
                    la, lb = idx.get(a), idx.get(b)
                    ta = la[0] if la else None
                    tb = lb[0] if lb else None
                    if ta and tb and (ta != tb or dst[ta] >= 2):
                        hit = [ta, tb]
                    elif ta and len(b) == 1 and b.isalpha():
                        hit = [ta]
                    elif tb and len(a) == 1 and a.isalpha():
                        hit = [tb]
                    if hit:
                        break
                if not hit:
                    break
                _take(src, tok)
                for t in hit:
                    take_dst(t)


def _cover(
    k: str,
    pool: Counter,
    depth: int = 6,
    candidates: list[tuple[str, str]] | None = None,
    dead: set | None = None,
) -> list[str] | None:
    """Tokens from `pool` whose concatenation (ignoring punctuation) is exactly `k`."""
    if not k:
        return []
    if depth == 0:
        return None
    if candidates is None:
        candidates = [(t, STRIP.sub("", t)) for t in pool if pool[t] > 0]
        candidates = [(t, tk) for t, tk in candidates if tk and tk in k]
    if not candidates:
        return None
    if dead is None:
        dead = set()
    state = (k, depth, tuple(pool[t] for t, _ in candidates))
    if state in dead:
        return None
    for t, tk in candidates:
        if pool[t] <= 0 or not k.startswith(tk):
            continue
        pool[t] -= 1
        rest = _cover(k[len(tk):], pool, depth - 1, candidates, dead)
        pool[t] += 1
        if rest is not None:
            return [t] + rest
    dead.add(state)
    return None


def _cover_math(missing: Counter, extra: Counter, letters: Counter) -> None:
    """A PDF word printed from math (xpseudo,m / ypert / s_m) is rebuilt from the math
    letter atoms, plus leftover OCR tokens. It must use at least one math letter, and
    pure numbers are never rebuilt from pieces."""
    for tok in sorted(missing, key=len, reverse=True):
        if not any(c.isalpha() for c in tok):
            continue
        while missing.get(tok, 0) > 0 and letters:
            hit = _cover(STRIP.sub("", tok), letters + extra)
            if not hit or not any(letters.get(t, 0) > 0 for t in hit):
                break
            _take(missing, tok)
            for t in hit:
                _take(letters if letters.get(t, 0) > 0 else extra, t)


def _join_powers(missing: Counter, extra: Counter, powers: list[tuple[str, str]]) -> None:
    """PDF 106 == OCR 10^{6}: digits compared exactly, base and exponent both leftover."""
    for base, exp in powers:
        tok = base + exp
        if missing.get(tok, 0) > 0 and extra.get(base, 0) > 0 and extra.get(exp, 0) > (base == exp):
            _take(missing, tok)
            _take(extra, base)
            _take(extra, exp)


def _explode(missing: Counter, extra: Counter) -> None:
    """Cancel leftovers part by part across separators ({2, 560-dimensional} vs
    {2,560, dimensional}); a token clears only if all its parts cancel."""
    def parts(c: Counter) -> Counter:
        return Counter(p for t, n in c.items() for p in SEP.split(t) if p for _ in range(n))

    common = parts(missing) & parts(extra)
    if not common:
        return
    for src in (missing, extra):
        avail = Counter(common)
        for tok in sorted(src, key=len, reverse=True):
            ps = Counter(p for p in SEP.split(tok) if p)
            while ps and src.get(tok, 0) > 0 and all(avail.get(p, 0) >= n for p, n in ps.items()):
                _take(src, tok)
                avail -= ps


def compare(ocr_text: str, words: list[tuple[str, list[float]]]) -> dict:
    clean, idx, atoms, powers = _clean_ocr(ocr_text)
    layer = [(_canon(t), box) for w, box in words
             for t in TOKEN.findall(_norm(_pre(w))) if _counts(t)]
    ocr = [(_canon(t), idx[s], idx[e - 1] + 1) for t, s, e in tokens(clean) if _counts(t)]
    # Numbers inside math are ordinary tokens (they always count); letters go to a pool that
    # may rebuild a PDF word, and unused ones are not reported (math has no reliable PDF text).
    ocr += [(_canon(t), s, e) for t, s, e in atoms if _is_number(t)]
    ocr.sort(key=lambda x: x[1])
    letters = Counter(t for t, _, _ in atoms if not _is_number(t))
    want = Counter(t for t, _ in layer)
    got = Counter(t for t, _, _ in ocr)
    missing_c, extra_c = want - got, got - want
    _join_powers(missing_c, extra_c, powers)
    _reconcile(missing_c, extra_c)
    _cover_math(missing_c, extra_c, letters)
    _explode(missing_c, extra_c)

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
