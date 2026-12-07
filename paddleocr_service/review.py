"""Self-contained HTML review page: page image with line boxes next to the OCR text.

- Line boxes come from a `spotting` pass; hover or click one to see what was read there.
- "Text on page" draws the recognized text over the scan, so the two can be flipped
  between (key T) to spot misreads.
- With a PDF text layer, words the OCR missed are red boxes on the page and words only
  the OCR has are red in the text.
"""

from __future__ import annotations

import base64
import html
import io
import time
from datetime import datetime
from pathlib import Path

from .tooltext import RESULTS_DIR

REVIEW_DIR = RESULTS_DIR / "reviews"
KEEP_DAYS = 30


def _img_data_uri(img) -> str:
    buf = io.BytesIO()
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    rgb.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _marked_text(text: str, extra: list[dict]) -> str:
    out, pos = [], 0
    for x in sorted(extra, key=lambda x: x["span"][0]):
        s, e = x["span"]
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark class="extra" title="not in the PDF text">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def _status(v: dict | None) -> tuple[str, str]:
    if v is None:
        return "na", "no PDF text to compare: check visually"
    if v["status"] == "match":
        return "ok", f"matches PDF text ({v['words_total']} words, {v['numbers_total']} numbers)"
    if v["status"] == "low_match":
        return "bad", (f"only {v['words_matched']}/{v['words_total']} PDF words read · "
                       "likely charts/figures or cut-off output: check visually")
    parts = []
    if v["missing"]:
        parts.append(f"{len(v['missing'])} PDF word{'s' if len(v['missing']) != 1 else ''} not found")
    if v["extra_count"]:
        parts.append(f"{v['extra_count']} OCR word{'s' if v['extra_count'] != 1 else ''} not in PDF")
    return "bad", " · ".join(parts) + f" · numbers {v['numbers_matched']}/{v['numbers_total']}"


def _caption(p: dict) -> str:
    if p.get("source") == "pdf_text_layer":
        return "Line boxes and text both come from the PDF text layer; nothing was OCR'd."
    if p.get("lines_from_pdf"):
        return "Line boxes come from the PDF text; red marks show where the OCR differs."
    return "Click a line box to see what was read there."


def _page_html(p: dict) -> str:
    w, h = p["width"], p["height"]
    v = p.get("verification")
    cls, label = _status(v)
    if p.get("source") == "pdf_text_layer":
        cls, label = "na", "copied from the PDF text layer (fast_digital): not checked"
    elif v is not None and any(g.get("source") == "pdf_text_layer" for g in p.get("regions") or []):
        label += " · OCR'd blocks only (others copied from the PDF text layer)"
    shapes = []
    from_pdf = p.get("lines_from_pdf")
    for i, it in enumerate(p.get("lines") or []):
        if "quad" not in it:
            continue
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in it["quad"])
        x0, y0, x1, y1 = it["bbox"]
        bh = max(y1 - y0, 1)
        t = html.escape(it["text"])
        shapes.append(
            f'<g class="ln" data-t="{t}"><polygon points="{pts}"><title>{t}</title></polygon>'
            + ("" if from_pdf else
               f'<g class="ovl"><rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{bh:.1f}"/>'
               f'<text x="{x0:.1f}" y="{y0 + bh * 0.8:.1f}" font-size="{bh * 0.8:.1f}" '
               f'textLength="{x1 - x0:.1f}" lengthAdjust="spacingAndGlyphs">{t}</text></g>')
            + '</g>'
        )
    for m in (v or {}).get("missing", []):
        x0, y0, x1, y1 = m["box"]
        t = html.escape(m["text"])
        shapes.append(
            f'<rect class="miss" x="{x0 - 2:.1f}" y="{y0 - 2:.1f}" width="{x1 - x0 + 4:.1f}" '
            f'height="{y1 - y0 + 4:.1f}"><title>in the PDF text but not in the OCR: {t}</title></rect>'
        )
    diff = ""
    if v and v["status"] != "match":
        miss = ", ".join(html.escape(m["text"]) for m in v["missing"]) or "none"
        extra = ", ".join(html.escape(x["text"]) for x in v["extra"]) or "none"
        diff = (f'<div class="diff"><div><b>In the PDF text, not in the OCR:</b> {miss}</div>'
                f'<div><b>Only in the OCR:</b> {extra}</div></div>')
    warn = []
    if p.get("looped"):
        warn.append("model got stuck repeating: text after the loop is missing")
    if p.get("truncated"):
        warn.append("output was cut off at max_tokens")
    if p.get("stray_loc_tokens"):
        warn.append("model emitted box tokens (removed)")
    warn_html = "".join(f'<span class="chip warn">{html.escape(x)}</span>' for x in warn)
    text = _marked_text(p["markdown"], (v or {}).get("extra", []))
    return f"""
<section class="page" id="p{p['page']}">
  <header><h2>Page {p['page']}</h2><span class="chip {cls}">{label}</span>{warn_html}</header>
  <div class="cols">
    <figure><div class="stage">
      <img src="{_img_data_uri(p['image'])}" width="{w}" height="{h}" alt="page {p['page']}">
      <svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{''.join(shapes)}</svg>
    </div><figcaption class="sel">{_caption(p)}</figcaption></figure>
    <div class="text"><pre>{text}</pre>{diff}</div>
  </div>
</section>"""


CSS = """
:root{--bg:#f6f7f9;--fg:#1d2330;--mut:#5b6474;--line:#2563eb;--bad:#d92d20;--ok:#067647;--card:#fff;--bd:#dfe3ea}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--fg:#e6e9ef;--mut:#9aa3b2;--card:#1c2028;--bd:#2c323d;--line:#6ea0ff;--bad:#ff6b5e;--ok:#4ad18a}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 -apple-system,system-ui,sans-serif;background:var(--bg);color:var(--fg)}
.top{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--bd);padding:10px 20px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.top h1{font-size:16px;margin:0 12px 0 0}.top label{color:var(--mut);cursor:pointer;user-select:none}.top .meta{color:var(--mut);margin-left:auto;font-size:13px}
.page{margin:20px;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px}
.page header{display:flex;gap:10px;align-items:center;margin-bottom:12px}.page h2{font-size:15px;margin:0}
.chip{font-size:12.5px;padding:2px 9px;border-radius:99px;border:1px solid var(--bd);color:var(--mut)}
.chip.ok{color:var(--ok);border-color:currentColor}.chip.bad,.chip.warn{color:var(--bad);border-color:currentColor}
.cols{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:18px;align-items:start}
@media (max-width:900px){.cols{grid-template-columns:1fr}}
figure{margin:0;position:sticky;top:60px}.stage{position:relative;border:1px solid var(--bd)}
.stage img{display:block;width:100%;height:auto}.stage svg{position:absolute;inset:0;width:100%;height:100%}
.ln polygon{fill:transparent;stroke:var(--line);stroke-width:2;opacity:.55;cursor:pointer}
.ln:hover polygon,.ln.on polygon{fill:rgba(37,99,235,.15);opacity:1}
.ovl{display:none}.ovl rect{fill:#fff;opacity:.93}.ovl text{fill:#0b3fae;font-family:-apple-system,system-ui,sans-serif}
body.showtext .ovl{display:inline}body:not(.boxes) .ln polygon{stroke:none}
.miss{fill:rgba(217,45,32,.18);stroke:var(--bad);stroke-width:3}body:not(.diffs) .miss{display:none}
body:not(.diffs) mark.extra{background:none;color:inherit;text-decoration:none}
.sel{font-size:13px;color:var(--mut);margin-top:6px;min-height:1.5em}
.text pre{white-space:pre-wrap;word-break:break-word;font:13.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;margin:0}
mark.extra{background:rgba(217,45,32,.16);color:var(--bad);text-decoration:underline wavy}
kbd{font:11px ui-monospace,monospace;border:1px solid var(--bd);border-radius:4px;padding:0 4px;margin-left:2px}
.diff{margin-top:14px;padding:10px 12px;border-left:3px solid var(--bad);background:rgba(217,45,32,.06);font-size:13.5px}
"""

JS = """
const b=document.body;
for(const [id,c] of [['tb','boxes'],['tt','showtext'],['td','diffs']]){
  const el=document.getElementById(id); if(!el) continue;
  const f=()=>b.classList.toggle(c,el.checked); el.addEventListener('change',f); f();}
document.addEventListener('keydown',e=>{const el=document.getElementById('tt');if(el&&(e.key==='t'||e.key==='T')){el.checked=!el.checked;el.dispatchEvent(new Event('change'));}});
document.querySelectorAll('.ln').forEach(g=>g.addEventListener('click',()=>{
  const fig=g.closest('figure');fig.querySelectorAll('.ln.on').forEach(x=>x.classList.remove('on'));
  g.classList.add('on');fig.querySelector('.sel').textContent='Read here: '+g.dataset.t;}));
"""


def build(name: str, task: str, pages: list[dict], seconds: float) -> str:
    any_layer = any(p.get("verification") for p in pages)
    any_lines = any(p.get("lines") for p in pages)
    ocr_lines = any(p.get("lines") and not p.get("lines_from_pdf") for p in pages)
    toggles = []
    if any_lines:
        toggles.append('<label><input type="checkbox" id="tb" checked> Line boxes</label>')
    if ocr_lines:
        toggles.append('<label><input type="checkbox" id="tt"> Text on page <kbd>T</kbd></label>')
    if any_layer:
        toggles.append('<label><input type="checkbox" id="td" checked> Differences</label>')
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    body = "".join(_page_html(p) for p in pages)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OCR review · {html.escape(name)}</title><style>{CSS}</style></head>
<body class="boxes diffs">
<div class="top"><h1>{html.escape(name)}</h1>{''.join(toggles)}
<span class="meta">task {html.escape(task)} · {len(pages)} page{'s' if len(pages) != 1 else ''} · {seconds}s · {stamp}</span></div>
{body}
<script>{JS}</script></body></html>"""


def save(name: str, content: str) -> Path:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - KEEP_DAYS * 86400
    for old in REVIEW_DIR.glob("*.html"):
        if old.stat().st_mtime < cutoff:
            old.unlink(missing_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(name).stem)[:60] or "document"
    path = REVIEW_DIR / f"{stem}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')[:-3]}.html"
    path.write_text(content, encoding="utf-8")
    return path
